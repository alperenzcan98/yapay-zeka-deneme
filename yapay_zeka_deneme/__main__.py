"""CLI giriş noktası.

Kullanım:
  python -m yapay_zeka_deneme generate [--samples N] [--seed S]
  python -m yapay_zeka_deneme index
  python -m yapay_zeka_deneme ask [<soru>] [-k N]
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m yapay_zeka_deneme",
        description="Sentetik e-posta → ChromaDB → Gemini RAG soru-cevap",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # --- generate ---
    gen = sub.add_parser("generate", help="Sentetik e-posta veri seti üret")
    gen.add_argument(
        "--samples",
        type=int,
        default=1500,
        help="Üretilecek thread sayısı (varsayılan: 1500)",
    )
    gen.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Rastgele tohum (varsayılan: 42)",
    )

    # --- index ---
    sub.add_parser("index", help="E-postaları ChromaDB'ye yükle")

    # --- ask ---
    ask = sub.add_parser("ask", help="E-posta arşivine soru sor (RAG)")
    ask.add_argument("question", nargs="?", default="", help="Soru metni")
    ask.add_argument(
        "-k",
        type=int,
        default=5,
        help="Kaç mail getirileceği (varsayılan: 5)",
    )

    args = parser.parse_args()

    # ------------------------------------------------------------------ #
    if args.cmd == "generate":
        from .synthetic import generate_dataset, save_emails
        from .config import RAW_EMAILS, DATA_DIR

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        emails = generate_dataset(args.samples, args.seed)
        save_emails(RAW_EMAILS, emails)
        n_threads = len({m["thread_id"] for m in emails})
        print(
            f"Üretildi: {len(emails)} mail, {n_threads} thread\n"
            f"Kayıt: {RAW_EMAILS}"
        )
        return

    # ------------------------------------------------------------------ #
    if args.cmd == "index":
        from .indexer import main_index

        main_index()
        return

    # ------------------------------------------------------------------ #
    if args.cmd == "ask":
        from .rag_qa import answer_question

        question = (args.question or "").strip()
        if not question:
            question = input("Soru: ").strip()
        if question:
            answer_question(question, k=args.k)
        return


if __name__ == "__main__":
    main()
