"""Evaluate a labeled CSV/JSONL split with the configured checkpoint, without training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from train_xlmr_prep import (
    DEFAULT_UNVERIFIED_THRESHOLD,
    TRAINING_MAX_LENGTH,
    active_xlm_model_id,
    evaluate_checkpoint,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Labeled validation or independent test CSV/JSONL split.",
    )
    parser.add_argument("--model-id", default=active_xlm_model_id())
    parser.add_argument("--max-length", type=int, default=TRAINING_MAX_LENGTH)
    parser.add_argument(
        "--unverified-threshold",
        type=float,
        default=DEFAULT_UNVERIFIED_THRESHOLD,
    )
    parser.add_argument("--split-name", default="Evaluation")
    args = parser.parse_args(argv)
    if not 0.0 <= args.unverified_threshold <= 1.0:
        parser.error("--unverified-threshold must be between 0 and 1.")

    try:
        evaluate_checkpoint(
            args.model_id,
            args.dataset,
            max_length=args.max_length,
            unverified_threshold=args.unverified_threshold,
            split_name=args.split_name,
        )
    except (OSError, ValueError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
