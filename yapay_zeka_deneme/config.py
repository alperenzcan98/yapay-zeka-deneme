"""Proje genelinde kullanılan sabitler ve yol tanımları."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Proje kökündeki .env dosyasını yükle (varsa)
load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# Sentetik e-postaların kaydedileceği JSONL dosyası
RAW_EMAILS = DATA_DIR / "emails.jsonl"

# ChromaDB kalıcı depolama dizini (proje kökünde, data/ dışında)
CHROMA_PATH = ROOT / "chroma_db"

# ChromaDB koleksiyon ismi
COLLECTION_NAME = "emails"

# Embedding modeli (değiştirilmiyor)
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Gemini ayarları
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL: str = "gemini-2.5-flash"
