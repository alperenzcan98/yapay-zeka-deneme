"""CLI: generate | train | index | ask"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m yapay_zeka_deneme",
        description="Sentetik e-posta → BART → Chroma → soru-cevap",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="Sentetik veri seti üret")
    g.add_argument("--samples", type=int, default=1500)
    g.add_argument("--seed", type=int, default=42)

    t = sub.add_parser("train", help="BART fine-tune (messy→clean)")
    t.add_argument("--epochs", type=float, default=1.0)
    t.add_argument("--batch-size", type=int, default=4)
    t.add_argument("--lr", type=float, default=3e-5)

    i = sub.add_parser("index", help="Temizle ve Chroma indeksi oluştur")
    i.add_argument("--skip-bart", action="store_true")
    i.add_argument("--batch-size", type=int, default=2)

    a = sub.add_parser("ask", help="Dizine soru sor")
    a.add_argument("question", nargs="?", default="")
    a.add_argument("-k", type=int, default=5)

    args = parser.parse_args()

    if args.cmd == "generate":
        from .synthetic import generate_dataset, main_generate, train_val_split, write_jsonl
        from .config import DATA_DIR, RAW_SYNTHETIC, TRAIN_JSONL, VAL_JSONL

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        rows = generate_dataset(args.samples, args.seed)
        write_jsonl(RAW_SYNTHETIC, rows)
        train, val = train_val_split(rows, 0.1, args.seed)
        write_jsonl(TRAIN_JSONL, train)
        write_jsonl(VAL_JSONL, val)
        print(f"Yazıldı: {RAW_SYNTHETIC} ({len(rows)} satır), train={len(train)} val={len(val)}")
        return

    if args.cmd == "train":
        from .train_bart import main_train

        main_train(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        return

    if args.cmd == "index":
        from .clean_embed import main_index

        main_index(skip_bart=args.skip_bart, batch_size=args.batch_size)
        return

    if args.cmd == "ask":
        from .rag_qa import answer_question

        q = (args.question or "").strip()
        if not q:
            q = input("Soru: ").strip()
        if q:
            answer_question(q, k=args.k)
        return


if __name__ == "__main__":
    main()
