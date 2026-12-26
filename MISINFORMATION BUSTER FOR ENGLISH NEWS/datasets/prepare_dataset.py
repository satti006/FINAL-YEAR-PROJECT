"""Validate multilingual news labels and write leakage-resistant grouped splits."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path
from random import Random
from typing import Any


LANGUAGES = ("en", "ur", "ps")
LABELS = ("REAL", "FAKE")
REQUIRED_COLUMNS = ("id", "text", "title", "language", "label", "source", "date")
OUTPUT_COLUMNS = (*REQUIRED_COLUMNS, "event_id")


class DatasetValidationError(ValueError):
    """Raised when input data cannot safely be prepared."""


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: int, right: int) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return
        if self.rank[root_left] < self.rank[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if self.rank[root_left] == self.rank[root_right]:
            self.rank[root_left] += 1


def read_dataset(path: Path) -> list[dict[str, Any]]:
    """Read CSV or JSONL records without changing their source text."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise DatasetValidationError("CSV file has no header row.")
            missing_columns = sorted(set(REQUIRED_COLUMNS) - set(reader.fieldnames))
            if missing_columns:
                raise DatasetValidationError(
                    f"CSV is missing required columns: {', '.join(missing_columns)}"
                )
            return [dict(row) for row in reader]
    if suffix in {".jsonl", ".ndjson"}:
        records = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DatasetValidationError(
                        f"Invalid JSON on line {line_number}: {exc.msg}"
                    ) from exc
                if not isinstance(record, dict):
                    raise DatasetValidationError(
                        f"JSONL line {line_number} must contain a JSON object."
                    )
                missing_columns = sorted(set(REQUIRED_COLUMNS) - set(record))
                if missing_columns:
                    raise DatasetValidationError(
                        f"JSONL line {line_number} is missing required columns: "
                        f"{', '.join(missing_columns)}"
                    )
                records.append(record)
        return records
    raise DatasetValidationError("Input must be a .csv, .jsonl, or .ndjson file.")


def _parse_date(value: str, row_number: int) -> str:
    try:
        if len(value) == 10:
            return date.fromisoformat(value).isoformat()
        return datetime.fromisoformat(value.replace("Z", "+00:00")).isoformat()
    except ValueError as exc:
        raise DatasetValidationError(
            f"Row {row_number}: date must be an ISO date or datetime, got {value!r}."
        ) from exc


def validate_records(raw_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize metadata fields and reject incomplete or invalid labels."""
    if not raw_records:
        raise DatasetValidationError("Dataset has no records.")

    records: list[dict[str, Any]] = []
    errors: list[str] = []
    seen_ids: set[str] = set()
    for row_number, raw in enumerate(raw_records, start=1):
        missing = [
            column
            for column in REQUIRED_COLUMNS
            if raw.get(column) is None or not str(raw.get(column)).strip()
        ]
        if missing:
            errors.append(f"Row {row_number}: missing values in {', '.join(missing)}.")
            continue

        record = {column: str(raw[column]).strip() for column in REQUIRED_COLUMNS}
        record["language"] = record["language"].lower()
        record["label"] = record["label"].upper()
        record["event_id"] = str(raw.get("event_id") or "").strip() or None

        if record["language"] not in LANGUAGES:
            errors.append(
                f"Row {row_number}: unsupported language {record['language']!r}; "
                f"use {'|'.join(LANGUAGES)}."
            )
        if record["label"] not in LABELS:
            errors.append(
                f"Row {row_number}: invalid label {record['label']!r}; use REAL or FAKE."
            )
        if not _normalize_for_matching(record["title"]):
            errors.append(f"Row {row_number}: title must contain letters or numbers.")
        if record["id"] in seen_ids:
            errors.append(f"Row {row_number}: duplicate id {record['id']!r}.")
        seen_ids.add(record["id"])
        try:
            record["date"] = _parse_date(record["date"], row_number)
        except DatasetValidationError as exc:
            errors.append(str(exc))
        records.append(record)

    if errors:
        raise DatasetValidationError("\n".join(errors))
    return records


def _normalize_for_matching(value: str) -> str:
    normalized = unicodedata.normalize("NFC", value).casefold()
    return re.sub(r"[^\w]+", " ", normalized, flags=re.UNICODE).strip()


def _char_shingles(value: str, width: int = 5) -> set[str]:
    compact = " ".join(_normalize_for_matching(value).split())
    if len(compact) < 40:
        return set()
    if len(compact) <= width:
        return {compact}
    return {compact[index : index + width] for index in range(len(compact) - width + 1)}


def find_duplicate_pairs(
    records: list[dict[str, Any]], near_duplicate_threshold: float
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Return exact-text groups and candidate near duplicates using character shingles."""
    exact_groups: dict[str, list[int]] = defaultdict(list)
    shingles_by_index: dict[int, set[str]] = {}
    normalized_text_by_index: dict[int, str] = {}
    for index, record in enumerate(records):
        normalized_text = _normalize_for_matching(record["text"])
        normalized_text_by_index[index] = normalized_text
        if normalized_text:
            exact_groups[normalized_text].append(index)
        shingles_by_index[index] = _char_shingles(record["text"])

    exact_pairs = [
        (indices[0], index)
        for indices in exact_groups.values()
        if len(indices) > 1
        for index in indices[1:]
    ]

    postings: dict[str, list[int]] = defaultdict(list)
    candidate_shared: Counter[tuple[int, int]] = Counter()
    posting_limit = max(100, len(records) // 10)
    for index, shingles in shingles_by_index.items():
        candidates: set[int] = set()
        for shingle in shingles:
            prior = postings[shingle]
            if len(prior) < posting_limit:
                candidates.update(prior)
        for other in candidates:
            candidate_shared[(other, index)] += len(
                shingles & shingles_by_index[other]
            )
        for shingle in shingles:
            if len(postings[shingle]) < posting_limit:
                postings[shingle].append(index)

    near_pairs = []
    for (left, right), shared_count in candidate_shared.items():
        if normalized_text_by_index[left] == normalized_text_by_index[right]:
            continue
        left_shingles = shingles_by_index[left]
        right_shingles = shingles_by_index[right]
        union_count = len(left_shingles | right_shingles)
        similarity = shared_count / union_count if union_count else 0.0
        if similarity >= near_duplicate_threshold:
            near_pairs.append((left, right))
    return exact_pairs, near_pairs


def build_groups(
    records: list[dict[str, Any]],
    near_duplicate_threshold: float = 0.92,
) -> tuple[
    list[str],
    list[tuple[str, str]],
    list[tuple[str, str]],
    list[tuple[str, str]],
]:
    """Group events, normalized-title fallbacks, and duplicate articles together."""
    union_find = _UnionFind(len(records))
    key_owner: dict[str, int] = {}
    for index, record in enumerate(records):
        if record["event_id"]:
            keys = (f"event:{record['event_id'].casefold()}",)
        else:
            keys = (f"title:{_normalize_for_matching(record['title'])}",)
        for key in keys:
            prior = key_owner.setdefault(key, index)
            union_find.union(prior, index)

    exact_pairs, near_pairs = find_duplicate_pairs(records, near_duplicate_threshold)
    for left, right in exact_pairs + near_pairs:
        union_find.union(left, right)

    roots = [union_find.find(index) for index in range(len(records))]
    root_ids: dict[int, str] = {}
    groups = []
    for root in roots:
        if root not in root_ids:
            root_ids[root] = f"group-{len(root_ids) + 1:06d}"
        groups.append(root_ids[root])

    exact_conflicts = [
        (records[left]["id"], records[right]["id"])
        for left, right in exact_pairs
        if records[left]["label"] != records[right]["label"]
    ]
    near_conflicts = [
        (records[left]["id"], records[right]["id"])
        for left, right in near_pairs
        if records[left]["label"] != records[right]["label"]
    ]
    if exact_conflicts:
        pairs = ", ".join(f"{left}/{right}" for left, right in exact_conflicts)
        raise DatasetValidationError(
            f"Exact duplicate text has conflicting labels ({pairs}); review the labels."
        )
    exact_ids = [
        (records[left]["id"], records[right]["id"]) for left, right in exact_pairs
    ]
    near_ids = [
        (records[left]["id"], records[right]["id"]) for left, right in near_pairs
    ]
    return groups, exact_ids, near_conflicts, near_ids


def grouped_splits(
    records: list[dict[str, Any]],
    groups: list[str],
    *,
    seed: int = 42,
    minimum_per_language_label: int = 10,
) -> dict[str, list[dict[str, Any]]]:
    """Create approximate 70/15/15 row splits while keeping groups intact."""
    if minimum_per_language_label < 1:
        raise DatasetValidationError("Minimum per language/label count must be at least 1.")
    grouped_indexes: dict[str, list[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        grouped_indexes[group].append(index)
    if len(grouped_indexes) < 3:
        raise DatasetValidationError("At least three independent groups are needed to split.")

    split_names = ("train", "validation", "test")
    ratios = {"train": 0.70, "validation": 0.15, "test": 0.15}
    group_counts = {
        group: Counter(
            (records[index]["language"], records[index]["label"])
            for index in indexes
        )
        for group, indexes in grouped_indexes.items()
    }
    total_counts = Counter(
        (record["language"], record["label"]) for record in records
    )
    targets = {
        split: {
            cell: count * ratios[split] for cell, count in total_counts.items()
        }
        for split in split_names
    }
    assigned: dict[str, Counter[tuple[str, str]]] = {
        split: Counter() for split in split_names
    }
    assigned_indexes: dict[str, list[int]] = {split: [] for split in split_names}

    rng = Random(seed)
    group_order = list(grouped_indexes)
    rng.shuffle(group_order)
    group_order.sort(key=lambda group: len(grouped_indexes[group]), reverse=True)
    for group in group_order:
        group_size = len(grouped_indexes[group])

        def assignment_cost(split: str) -> float:
            score = 0.0
            for cell, total in total_counts.items():
                target = targets[split][cell]
                before = assigned[split][cell]
                after = assigned[split][cell] + group_counts[group][cell]
                score += (after - target) ** 2 - (before - target) ** 2
            target_total = len(records) * ratios[split]
            before_total = len(assigned_indexes[split])
            after_total = before_total + group_size
            score += (after_total - target_total) ** 2 - (before_total - target_total) ** 2
            return score

        selected_split = min(
            split_names,
            key=lambda split: (assignment_cost(split), split_names.index(split)),
        )
        assigned[selected_split].update(group_counts[group])
        assigned_indexes[selected_split].extend(grouped_indexes[group])

    splits = {
        split: [records[index] for index in sorted(assigned_indexes[split])]
        for split in split_names
    }
    print_split_counts(splits)

    deficient = []
    for split_name, split_records in splits.items():
        counts = Counter(
            (record["language"], record["label"]) for record in split_records
        )
        for language in LANGUAGES:
            for label in LABELS:
                count = counts[(language, label)]
                if count < minimum_per_language_label:
                    deficient.append(
                        f"{split_name}/{language}/{label}={count} "
                        f"(minimum {minimum_per_language_label})"
                    )
    if deficient:
        raise DatasetValidationError(
            "Minimum per-language/per-label split counts were not met: "
            + "; ".join(deficient)
            + ". Add reviewed examples/groups or lower the explicit minimum."
        )
    return splits


def print_split_counts(splits: dict[str, list[dict[str, Any]]]) -> None:
    for split_name, records in splits.items():
        print(f"\n{split_name}: {len(records)} articles")
        counts = Counter((row["language"], row["label"]) for row in records)
        for language in LANGUAGES:
            real_count = counts[(language, "REAL")]
            fake_count = counts[(language, "FAKE")]
            print(
                f"  {language}: REAL={real_count} FAKE={fake_count} "
                f"TOTAL={real_count + fake_count}"
            )


def write_splits(output_dir: Path, splits: dict[str, list[dict[str, Any]]]) -> None:
    destinations = [output_dir / f"{split_name}.jsonl" for split_name in splits]
    existing = [str(path) for path in destinations if path.exists()]
    if existing:
        raise DatasetValidationError(
            "Refusing to overwrite existing split files: "
            + ", ".join(existing)
            + ". Choose a fresh output directory."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, records in splits.items():
        destination = output_dir / f"{split_name}.jsonl"
        with destination.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(
                    json.dumps(
                        {column: record.get(column) for column in OUTPUT_COLUMNS},
                        ensure_ascii=False,
                    )
                    + "\n"
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Reviewed .csv or .jsonl dataset")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--minimum-per-language-label", type=int, default=10)
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.92)
    args = parser.parse_args(argv)

    if not 0.5 <= args.near_duplicate_threshold <= 1.0:
        parser.error("--near-duplicate-threshold must be between 0.5 and 1.0.")
    try:
        records = validate_records(read_dataset(args.input))
        groups, exact_pairs, near_conflicts, near_pairs = build_groups(
            records, args.near_duplicate_threshold
        )
        if exact_pairs:
            print(
                f"Warning: grouped {len(exact_pairs)} exact duplicate pair(s); "
                "review for repeated records."
            )
        if near_pairs:
            print(
                f"Warning: grouped {len(near_pairs)} near-duplicate pair(s); "
                "review them for label consistency."
            )
        if near_conflicts:
            print(
                f"Warning: {len(near_conflicts)} near-duplicate pair(s) have "
                "different labels; manually adjudicate before training."
            )
        splits = grouped_splits(
            records,
            groups,
            seed=args.seed,
            minimum_per_language_label=args.minimum_per_language_label,
        )
        write_splits(args.output_dir, splits)
    except (DatasetValidationError, OSError) as exc:
        print(f"Dataset preparation failed: {exc}", file=sys.stderr)
        return 2

    print(f"\nPrepared grouped splits in {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
