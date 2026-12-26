from __future__ import annotations

import csv
import json
import unittest
import sys
import tempfile
from pathlib import Path

DATASETS_DIR = Path(__file__).resolve().parents[1]
if str(DATASETS_DIR) not in sys.path:
    sys.path.insert(0, str(DATASETS_DIR))

from prepare_dataset import (
    DatasetValidationError,
    build_groups,
    grouped_splits,
    read_dataset,
    validate_records,
    write_splits,
)


def make_record(index: int, language: str, label: str) -> dict[str, str]:
    return {
        "id": f"{language}-{label}-{index}",
        "text": (
            f"Article {index} reports a unique public policy announcement "
            f"with details for language {language} and class {label}."
        ),
        "title": f"Unique report {language} {label} {index}",
        "language": language,
        "label": label,
        "source": f"Publisher {index % 7}",
        "date": "2025-01-01",
        "event_id": "",
    }


class PrepareDatasetTests(unittest.TestCase):
    def test_rejects_unknown_language_and_label(self):
        record = make_record(1, "en", "REAL")
        record["language"] = "roman"
        record["label"] = "UNVERIFIED"
        with self.assertRaisesRegex(DatasetValidationError, "unsupported language"):
            validate_records([record])

    def test_rejects_missing_values_and_conflicting_exact_duplicate_labels(self):
        missing = make_record(1, "en", "REAL")
        missing["source"] = " "
        with self.assertRaisesRegex(DatasetValidationError, "missing values"):
            validate_records([missing])

        first = make_record(1, "en", "REAL")
        second = make_record(2, "ur", "FAKE")
        second["text"] = first["text"]
        records = validate_records([first, second])
        with self.assertRaisesRegex(DatasetValidationError, "conflicting labels"):
            build_groups(records)

    def test_reads_csv_and_jsonl_records(self):
        record = make_record(1, "en", "REAL")
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            csv_path = folder / "articles.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=record.keys())
                writer.writeheader()
                writer.writerow(record)
            jsonl_path = folder / "articles.jsonl"
            jsonl_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

            self.assertEqual(read_dataset(csv_path)[0]["id"], record["id"])
            self.assertEqual(read_dataset(jsonl_path)[0]["id"], record["id"])

    def test_same_event_and_exact_duplicates_share_a_group(self):
        first = make_record(1, "en", "REAL")
        second = make_record(2, "en", "REAL")
        second["event_id"] = "shared-event"
        third = make_record(3, "ur", "FAKE")
        third["event_id"] = "shared-event"
        fourth = make_record(4, "ps", "REAL")
        fourth["text"] = first["text"]
        records = validate_records([first, second, third, fourth])

        groups, _, _, _ = build_groups(records)

        self.assertEqual(groups[1], groups[2])
        self.assertEqual(groups[0], groups[3])

    def test_grouped_splits_keep_all_groups_in_one_partition(self):
        records = [
            make_record(index, language, label)
            for language in ("en", "ur", "ps")
            for label in ("REAL", "FAKE")
            for index in range(30)
        ]
        records = validate_records(records)
        groups, _, _, _ = build_groups(records)

        splits = grouped_splits(
            records,
            groups,
            seed=42,
            minimum_per_language_label=1,
        )
        self.assertGreater(len(splits["train"]) / len(records), 0.60)
        self.assertLess(len(splits["train"]) / len(records), 0.80)
        for split_name in ("validation", "test"):
            ratio = len(splits[split_name]) / len(records)
            self.assertGreater(ratio, 0.08)
            self.assertLess(ratio, 0.22)
        group_sets = {
            name: {
                groups[records.index(row)]
                for row in split_records
            }
            for name, split_records in splits.items()
        }
        self.assertFalse(group_sets["train"] & group_sets["validation"])
        self.assertFalse(group_sets["train"] & group_sets["test"])
        self.assertFalse(group_sets["validation"] & group_sets["test"])

    def test_near_duplicates_are_reported_and_grouped(self):
        first = make_record(1, "en", "REAL")
        first["text"] = (
            "The national council published a detailed report about agricultural "
            "funding, regional transport plans, and public infrastructure projects "
            "for the coming fiscal year."
        )
        second = make_record(2, "en", "REAL")
        second["text"] = first["text"].replace("published", "publishedd")
        records = validate_records([first, second])

        groups, _, _, near_pairs = build_groups(records, near_duplicate_threshold=0.92)

        self.assertTrue(near_pairs)
        self.assertEqual(groups[0], groups[1])

    def test_split_writer_does_not_overwrite_existing_split(self):
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            (output_dir / "train.jsonl").write_text("preserve me", encoding="utf-8")
            with self.assertRaisesRegex(DatasetValidationError, "Refusing to overwrite"):
                write_splits(
                    output_dir,
                    {"train": [], "validation": [], "test": []},
                )
            self.assertEqual(
                (output_dir / "train.jsonl").read_text(encoding="utf-8"),
                "preserve me",
            )


if __name__ == "__main__":
    unittest.main()
