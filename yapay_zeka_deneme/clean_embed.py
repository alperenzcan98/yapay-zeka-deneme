"""Eğitilmiş BART ile temizleme + offline embedding + Chroma kalıcı indeks."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, List

if TYPE_CHECKING:
    import torch

from .config import (
    CHROMA_PATH,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBED_MODEL,
    MODEL_DIR,
    RAW_SYNTHETIC,
)
from .synthetic import write_jsonl


def load_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def chunk_text(text: str, size: int, overlap: int) -> List[str]:
    text = re.sub(r"\s+", " ", text.strip())
    if len(text) <= size:
        return [text] if text else []
    out: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        if end >= len(text):
            break
        start = end - overlap
        if start < 0:
            start = 0
    return out


def clean_with_bart(
    messy_list: List[str],
    tokenizer,
    model,
    device: "torch.device",
    batch_size: int = 2,
    max_new_tokens: int = 256,
) -> List[str]:
    import torch

    model.eval()
    cleaned: List[str] = []
    for i in range(0, len(messy_list), batch_size):
        batch = messy_list[i : i + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                num_beams=2,
                do_sample=False,
            )
        for j, ids in enumerate(gen):
            # Sadece yeni üretilen kısım değil; BART decode genelde full sequence — input uzunluğunu çıkar
            text = tokenizer.decode(ids, skip_special_tokens=True)
            cleaned.append(text.strip())
    return cleaned


def main_index(skip_bart: bool = False, batch_size: int = 2) -> None:
    if not RAW_SYNTHETIC.is_file():
        raise SystemExit(f"Önce veri üretin. Eksik: {RAW_SYNTHETIC}")

    rows = load_jsonl(RAW_SYNTHETIC)
    messy = [r["messy"] for r in rows]
    thread_ids = [r["thread_id"] for r in rows]

    if skip_bart or not MODEL_DIR.joinpath("config.json").is_file():
        if not skip_bart:
            print(
                f"Uyarı: {MODEL_DIR} içinde model yok; 'clean' alanı kullanılıyor. "
                "Eğitim için: python -m yapay_zeka_deneme train"
            )
        cleaned_texts = [r.get("clean", r["messy"]) for r in rows]
    else:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
        model = AutoModelForSeq2SeqLM.from_pretrained(str(MODEL_DIR)).to(device)
        cleaned_texts = clean_with_bart(
            messy, tokenizer, model, device, batch_size=batch_size
        )

    # Temizlenmiş veriyi kaydet (isteğe bağlı inceleme)
    out_clean = Path(RAW_SYNTHETIC).parent / "cleaned_for_index.jsonl"
    write_jsonl(
        out_clean,
        [
            {"thread_id": tid, "cleaned": c, "messy": m}
            for tid, c, m in zip(thread_ids, cleaned_texts, messy)
        ],
    )
    print(f"Temiz metinler yazıldı: {out_clean}")

    import torch
    import chromadb
    from chromadb.utils import embedding_functions

    CHROMA_PATH.parent.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    try:
        client.delete_collection("email_chunks")
    except Exception:
        pass
    coll = client.create_collection(
        name="email_chunks",
        metadata={"hnsw:space": "cosine"},
        embedding_function=ef,
    )

    ids: List[str] = []
    documents: List[str] = []
    metadatas: List[dict] = []
    n = 0
    for tid, text in zip(thread_ids, cleaned_texts):
        for k, ch in enumerate(chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)):
            ids.append(f"{tid}__{k}")
            documents.append(ch)
            metadatas.append({"thread_id": tid, "chunk_index": k})
            n += 1

    batch = 100
    for i in range(0, len(ids), batch):
        coll.add(
            ids=ids[i : i + batch],
            documents=documents[i : i + batch],
            metadatas=metadatas[i : i + batch],
        )

    print(f"Chroma koleksiyonu 'email_chunks': {n} parça, dizin: {CHROMA_PATH}")


def _cli() -> None:
    p = argparse.ArgumentParser(description="Temizle ve Chroma'ya göm")
    p.add_argument("--skip-bart", action="store_true")
    p.add_argument("--batch-size", type=int, default=2)
    a = p.parse_args()
    main_index(skip_bart=a.skip_bart, batch_size=a.batch_size)


if __name__ == "__main__":
    _cli()
