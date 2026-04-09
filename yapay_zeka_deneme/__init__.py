"""Sentetik kurumsal e-posta üretimi ve Gemini 2.5 Flash tabanlı RAG soru-cevap sistemi.

Akış:
  generate  → Sentetik e-postalar üretilir (synthetic.py)
  index     → E-postalar ChromaDB'ye yüklenir (indexer.py)
  ask       → Similarity search + Gemini ile cevap üretilir (rag_qa.py)
"""

__version__ = "0.2.0"
