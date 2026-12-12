"""Command-line interface; run from the repository root."""
import argparse
import os


def main():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    parser = argparse.ArgumentParser(description="5G throughput prediction study lab")
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download", help="Download and verify the public dataset")
    download.add_argument("--archive", default="data/raw/5G-production-dataset.zip")
    prepare = sub.add_parser("prepare", help="Prepare sessions and windows without data leakage")
    prepare.add_argument("--archive", default="data/raw/5G-production-dataset.zip")
    prepare.add_argument("--output", default="data/processed/main")
    prepare.add_argument("--history", type=int, default=10)
    prepare.add_argument("--seed", type=int, default=42)
    train = sub.add_parser("train", help="Compare conditions using validation data only")
    train.add_argument("--data", default="data/processed/main")
    train.add_argument("--config", default="configs/experiments.json")
    train.add_argument("--output", required=True)
    evaluate = sub.add_parser("evaluate", help="Evaluate only the selected model on the test set")
    evaluate.add_argument("--data", default="data/processed/main")
    evaluate.add_argument("--run", required=True)
    args = parser.parse_args()
    if args.command == "download":
        from .data import download
        print(download(args.archive))
    elif args.command == "prepare":
        from .data import prepare
        prepare(args.archive, args.output, args.history, args.seed)
    elif args.command == "train":
        from .experiment import run
        run(args.data, args.config, args.output)
    else:
        from .experiment import evaluate
        evaluate(args.data, args.run)


if __name__ == "__main__":
    main()
