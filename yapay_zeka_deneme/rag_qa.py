"""Chroma ile geri getirme + çıkarımsal soru-cevap (çevrimdışı modeller)."""

from __future__ import annotations

import argparse
from typing import List, Tuple

from .config import CHROMA_PATH, EMBED_MODEL, QA_MODEL


def retrieve(question: str, k: int = 5) -> Tuple[List[str], List[float]]:
    import torch
    import chromadb
    from chromadb.utils import embedding_functions

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    coll = client.get_collection(name="email_chunks", embedding_function=ef)
    res = coll.query(query_texts=[question], n_results=k)
    docs = res.get("documents") or []
    dists = res.get("distances") or []
    if not docs or not docs[0]:
        return [], []
    return docs[0], dists[0] if dists else []


def _qa_extractive(question: str, context: str) -> tuple[str, float]:
    """Transformers 5+ ile uyumlu çıkarımsal QA (SQuAD tarzı modeller)."""
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(QA_MODEL)
    model = AutoModelForQuestionAnswering.from_pretrained(QA_MODEL)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    enc = tokenizer(
        question,
        context,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        return_overflowing_tokens=False,
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc)
    start_i = int(out.start_logits.argmax())
    end_i = int(out.end_logits.argmax())
    if end_i < start_i:
        end_i = start_i
    ids = enc["input_ids"][0]
    span = ids[start_i : end_i + 1]
    answer = tokenizer.decode(span, skip_special_tokens=True).strip()
    score = float(
        (out.start_logits[0, start_i] + out.end_logits[0, end_i]).item()
    )
    if not answer:
        # Bazı çok dilli modeller boş span seçebilir; bağlamın ilk anlamlı parçasını dene
        full = tokenizer.decode(ids, skip_special_tokens=True)
        if "[SEP]" in full:
            tail = full.split("[SEP]", 1)[-1].strip()
            answer = tail[:280] + ("…" if len(tail) > 280 else "")
        else:
            answer = full[:280] + ("…" if len(full) > 280 else "")
    return answer, score


def answer_question(question: str, k: int = 5) -> None:
    passages, scores = retrieve(question, k=k)
    if not passages:
        print("Dizin boş veya bulunamadı. Önce: python -m yapay_zeka_deneme index")
        return

    context = "\n\n".join(f"[Parça {i+1}]\n{p}" for i, p in enumerate(passages))

    print("--- En yakın parçalar (özet) ---")
    for i, (p, s) in enumerate(zip(passages, scores)):
        prev = p[:200] + ("…" if len(p) > 200 else "")
        print(f"  {i+1}. (uzaklık/skor: {s:.4f}) {prev}")

    print("\n--- Soru-cevap modeli ---")
    try:
        ans, sc = _qa_extractive(question, context)
        print(f"Cevap: {ans}")
        print(f"Logit tabanlı skor: {sc:.4f}")
    except Exception as e:
        print(f"Soru-cevap modeli yüklenemedi ({e}). Sadece geri getirme gösterildi.")


def main_ask() -> None:
    p = argparse.ArgumentParser(description="Dizine soru sor")
    p.add_argument("question", nargs="?", default="", help="Soru metni")
    p.add_argument("-k", type=int, default=5, help="Kaç parça getirilecek")
    args = p.parse_args()
    q = args.question.strip()
    if not q:
        q = input("Soru: ").strip()
    if not q:
        return
    answer_question(q, k=args.k)


if __name__ == "__main__":
    main_ask()
