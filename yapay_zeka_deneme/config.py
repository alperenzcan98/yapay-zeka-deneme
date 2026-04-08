from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_SYNTHETIC = DATA_DIR / "synthetic_emails.jsonl"
TRAIN_JSONL = DATA_DIR / "train.jsonl"
VAL_JSONL = DATA_DIR / "val.jsonl"
MODEL_DIR = ROOT / "models" / "bart_email_cleaner"
CHROMA_PATH = DATA_DIR / "chroma_db"
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
BART_MODEL = "facebook/bart-base"
QA_MODEL = "deepset/xlm-roberta-base-squad2"

CHUNK_SIZE = 450
CHUNK_OVERLAP = 80
