"""RAG (Retrieval-Augmented Generation) soru-cevap modülü.

Akış:
  1. Kullanıcı sorusu → ChromaDB similarity search → ilgili e-postalar
  2. Alınan e-postalar bağlam olarak Gemini 2.5 Flash'a gönderilir
  3. Gemini doğal dilde cevap üretir
"""

from __future__ import annotations

import sys
from typing import List, Tuple

import chromadb
from chromadb.utils import embedding_functions

from .config import (
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBED_MODEL,
    GEMINI_API_KEY,
    GEMINI_MODEL,
)


# ---------------------------------------------------------------------------
# Retrieval: ChromaDB similarity search
# ---------------------------------------------------------------------------

def retrieve(
    question: str,
    k: int = 5,
) -> Tuple[List[str], List[dict], List[float]]:
    """Soruya en yakın k maili ChromaDB'den getirir.

    Returns:
        (documents, metadatas, distances) üçlüsü.
        documents: her maili temsil eden tam metin
        metadatas: her mailin metadata dict'i (sender, subject, timestamp vs.)
        distances: cosine uzaklık skorları (düşük = daha yakın)
    """
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"

    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL,
        device=device,
    )

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    try:
        collection = client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=ef,
        )
    except Exception:
        return [], [], []

    result = collection.query(
        query_texts=[question],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    docs = (result.get("documents") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    dists = (result.get("distances") or [[]])[0]

    return docs, metas, dists


# ---------------------------------------------------------------------------
# Generation: Gemini 2.5 Flash
# ---------------------------------------------------------------------------

def _build_context(docs: List[str], metas: List[dict]) -> str:
    """Alınan mail parçalarından Gemini için yapılandırılmış bir bağlam oluşturur."""
    parts: List[str] = []
    for i, (doc, meta) in enumerate(zip(docs, metas), start=1):
        header = (
            f"[Mail {i}] "
            f"Konu: {meta.get('subject', '—')} | "
            f"Tarih: {meta.get('timestamp', '—')} | "
            f"Gönderen: {meta.get('sender_name', '—')} | "
            f"Alıcı: {meta.get('receiver_name', '—')}"
        )
        parts.append(f"{header}\n{doc}")
    return "\n\n---\n\n".join(parts)


def _generate_with_gemini(question: str, context: str) -> str:
    """Bağlam ve soruyu Gemini 2.5 Flash'a göndererek cevap üretir."""
    if not GEMINI_API_KEY:
        return (
            "GEMINI_API_KEY tanımlı değil. Lütfen .env dosyasına "
            "GEMINI_API_KEY=<anahtarınız> satırını ekleyin."
        )

    try:
        from google import genai
    except ImportError:
        return (
            "google-genai paketi bulunamadı. "
            "Kurmak için: pip install google-genai"
        )

    client = genai.Client(api_key=GEMINI_API_KEY)

    prompt = f"""Aşağıda bir şirketin iç e-posta arşivinden alınan ilgili e-postalar bulunmaktadır.
Bu e-postaları dikkatlice incele ve kullanıcının sorusunu Türkçe olarak doğru ve eksiksiz yanıtla.

Eğer cevap e-postalarda açıkça yer almıyorsa bunu belirt; asla tahmin veya uydurma yapma.

=== İLGİLİ E-POSTALAR ===
{context}

=== KULLANICI SORUSU ===
{question}

=== CEVAP ==="""

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
        return response.text.strip()
    except Exception as exc:
        return f"Gemini API hatası: {exc}"


# ---------------------------------------------------------------------------
# Ana soru-cevap fonksiyonu
# ---------------------------------------------------------------------------

def answer_question(question: str, k: int = 5) -> None:
    """Soruyu ChromaDB'den retrieval yaparak Gemini ile yanıtlar.

    Args:
        question: Kullanıcının Türkçe sorusu.
        k: Kaç mail getirileceği.
    """
    if not CHROMA_PATH.exists():
        print(
            "ChromaDB indeksi bulunamadı. Önce çalıştırın:\n"
            "  python -m yapay_zeka_deneme index"
        )
        return

    print(f"\nSoru: {question}")
    print("ChromaDB'den ilgili e-postalar aranıyor…\n")

    docs, metas, dists = retrieve(question, k=k)

    if not docs:
        print(
            "Sonuç bulunamadı. İndeks boş olabilir.\n"
            "Önce çalıştırın: python -m yapay_zeka_deneme index"
        )
        return

    # Alınan mailleri özetle göster
    print(f"{'─' * 60}")
    print(f"  En yakın {len(docs)} mail (cosine uzaklığı):")
    print(f"{'─' * 60}")
    for i, (meta, dist) in enumerate(zip(metas, dists), start=1):
        print(
            f"  {i}. [{dist:.4f}] "
            f"{meta.get('subject', '—')} | "
            f"{meta.get('timestamp', '—')} | "
            f"{meta.get('sender_name', '—')} → {meta.get('receiver_name', '—')}"
        )
    print(f"{'─' * 60}\n")

    # Bağlamı oluştur ve Gemini'ye gönder
    context = _build_context(docs, metas)
    print("Gemini ile cevap üretiliyor…\n")
    answer = _generate_with_gemini(question, context)

    print(f"{'═' * 60}")
    print("CEVAP:")
    print(f"{'═' * 60}")
    print(answer)
    print(f"{'═' * 60}\n")


# ---------------------------------------------------------------------------
# CLI giriş noktası
# ---------------------------------------------------------------------------

def main_ask() -> None:
    """Komut satırı giriş noktası."""
    import argparse

    parser = argparse.ArgumentParser(description="E-posta arşivine soru sor (RAG)")
    parser.add_argument("question", nargs="?", default="", help="Soru metni")
    parser.add_argument("-k", type=int, default=5, help="Kaç mail getirileceği (varsayılan: 5)")
    args = parser.parse_args()

    question = args.question.strip()
    if not question:
        question = input("Soru: ").strip()
    if not question:
        sys.exit("Soru girilmedi.")

    answer_question(question, k=args.k)


if __name__ == "__main__":
    main_ask()
