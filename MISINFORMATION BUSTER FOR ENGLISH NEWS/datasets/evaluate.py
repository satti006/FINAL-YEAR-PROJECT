"""Evaluation harness for multilingual (English, Urdu, Pashto, Roman) misinformation detection."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "misinformation-buster-backend"
sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("DISABLE_LIVE_RAG", "true")
os.environ.setdefault("DISABLE_XAI_LLM", "true")

import main as backend  # noqa: E402


def main() -> None:
    samples_path = Path(__file__).resolve().parent / "multilingual_samples.json"
    samples = json.loads(samples_path.read_text(encoding="utf-8"))

    correct = 0
    per_lang: dict[str, list[bool]] = {}
    for sample in samples:
        res = backend.classify(sample["text"], sample["language"])
        is_match = res["verdict"] == sample["label"]
        correct += int(is_match)
        per_lang.setdefault(sample["language"], []).append(is_match)
        print(
            f"[{sample['id']}] lang={sample['language']} expected={sample['label']} "
            f"pred={res['verdict']} score={res['score']}% clickbait={res['clickbait_index']}"
        )

    accuracy = correct / max(1, len(samples)) * 100
    print(f"\nOverall sample accuracy: {correct}/{len(samples)} ({accuracy:.1f}%)")
    for lang, results in per_lang.items():
        print(f"  - {lang}: {sum(results)}/{len(results)} ({sum(results) / len(results) * 100:.1f}%)")


if __name__ == "__main__":
    main()
