"""Chroma ile geri getirme + çıkarımsal soru-cevap (çevrimdışı modeller)."""

from __future__ import annotations

import argparse
from typing import List, Tuple

import torch
from transformers import pipeline

from .config import CHROMA_PATH, EMBED_MODEL, QA_MODEL


def retrieve(question: str, k: int = 5) -> Tuple[List[str], List[float]]:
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


def build_qa_pipeline():
    device = 0 if torch.cuda.is_available() else -1
    return pipeline(
        "question-answering",
        model=QA_MODEL,
        tokenizer=QA_MODEL,
        device=device,
    )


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
        qa = build_qa_pipeline()
        result = qa(question=question, context=context)
        print(f"Cevap: {result['answer']}")
        print(f"Güven skoru: {result['score']:.4f}")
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
