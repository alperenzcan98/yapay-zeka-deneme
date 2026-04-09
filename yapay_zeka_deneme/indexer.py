"""ChromaDB indeksleme modülü.

Sentetik e-postaları okur ve her maili tam metadata ile ChromaDB'ye kaydeder.
Benzerlik araması (similarity search) sırasında filtreleme ve bağlam
oluşturmanın doğru çalışması için her metadata alanı ayrıca document
metnine de eklenir.
"""

from __future__ import annotations

import sys
from typing import List

import chromadb
from chromadb.utils import embedding_functions

from .config import (
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBED_MODEL,
    RAW_EMAILS,
)
from .synthetic import load_emails


# ---------------------------------------------------------------------------
# Yardımcı: document metni oluşturma
# ---------------------------------------------------------------------------

def _build_document(mail: dict) -> str:
    """Bir mail dict'inden aranabilir ve bağlam zengin bir metin üretir.

    Hem document içeriği hem de metadata alanları bu metne yansıtılır;
    böylece similarity search sırasında filtreleme ve bağlam oluşturma
    daha sağlıklı çalışır.
    """
    return (
        f"Konu: {mail['subject']}\n"
        f"Tarih: {mail['timestamp']}\n"
        f"Gönderen: {mail['sender_name']} <{mail['sender_email']}> [{mail.get('sender_dept', '')}]\n"
        f"Alıcı: {mail['receiver_name']} <{mail['receiver_email']}>\n"
        f"Thread: {mail['thread_id']} (mail {mail['position_in_thread'] + 1})\n\n"
        f"{mail['body']}"
    )


# ---------------------------------------------------------------------------
# Ana indeksleme fonksiyonu
# ---------------------------------------------------------------------------

def index_emails(emails: List[dict], *, reset: bool = True) -> None:
    """Mail listesini ChromaDB'ye ekler.

    Args:
        emails: synthetic.generate_dataset() tarafından üretilen mail listesi.
        reset: True ise mevcut koleksiyonu silerek baştan oluşturur.
    """
    # GPU varsa kullan, yoksa CPU
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"

    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL,
        device=device,
    )

    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
        embedding_function=ef,
    )

    ids: List[str] = []
    documents: List[str] = []
    metadatas: List[dict] = []

    for mail in emails:
        ids.append(mail["mail_id"])
        documents.append(_build_document(mail))
        # ChromaDB metadata'sı yalnızca str / int / float / bool kabul eder
        metadatas.append({
            "mail_id": mail["mail_id"],
            "thread_id": mail["thread_id"],
            "sender_name": mail["sender_name"],
            "sender_email": mail["sender_email"],
            "sender_dept": mail.get("sender_dept", ""),
            "receiver_name": mail["receiver_name"],
            "receiver_email": mail["receiver_email"],
            "subject": mail["subject"],
            "timestamp": mail["timestamp"],
            "body": mail["body"],
            "position_in_thread": mail["position_in_thread"],
        })

    # Büyük veri setleri için toplu ekleme (ChromaDB batch limiti)
    BATCH_SIZE = 500
    total = len(ids)
    for start in range(0, total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total)
        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )
        print(f"  İndekslendi: {end}/{total}", end="\r", flush=True)

    print(f"\nChroma koleksiyonu '{COLLECTION_NAME}': {total} mail → {CHROMA_PATH}")


# ---------------------------------------------------------------------------
# CLI giriş noktası
# ---------------------------------------------------------------------------

def main_index() -> None:
    """Komut satırı giriş noktası: JSONL'ı okur ve ChromaDB'ye yükler."""
    if not RAW_EMAILS.is_file():
        sys.exit(
            f"E-posta verisi bulunamadı: {RAW_EMAILS}\n"
            "Önce veri üretin: python -m yapay_zeka_deneme generate"
        )

    print(f"Okunuyor: {RAW_EMAILS}")
    emails = load_emails(RAW_EMAILS)
    print(f"{len(emails)} mail yüklendi. ChromaDB indeksleniyor…")
    index_emails(emails)
