"""Command line entry point for the fine-tuning lab.

    python cli.py train
    python cli.py train --base-model distilgpt2 --epochs 1     # quick CPU smoke test
    python cli.py generate "Explain what RAG is in one sentence."
"""
import argparse
from src.config import Config
from src.train import train
from src.generate import generate


def main():
    parser = argparse.ArgumentParser(description="LoRA instruction fine-tuning lab.")
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="Fine-tune the base model with LoRA")
    t.add_argument("--base-model", default=None)
    t.add_argument("--epochs", type=float, default=None)
    t.add_argument("--output-dir", default=None)

    g = sub.add_parser("generate", help="Generate with the trained adapter")
    g.add_argument("instruction")
    g.add_argument("--input", default="")
    g.add_argument("--adapter", default=None, help="Path to the saved adapter dir")

    args = parser.parse_args()
    cfg = Config()

    if args.command == "train":
        if args.base_model:
            cfg.base_model = args.base_model
        if args.epochs:
            cfg.epochs = args.epochs
        if args.output_dir:
            cfg.output_dir = args.output_dir
        train(cfg)

    elif args.command == "generate":
        if args.adapter:
            cfg.output_dir = args.adapter
        print(generate(cfg, args.instruction, args.input))


if __name__ == "__main__":
    main()
