"""Explicit GPU training/evaluation scaffold; importing this module never trains."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1] / "misinformation-buster-backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from xlmr_config import (  # noqa: E402
    MODEL_CHUNK_OVERLAP,
    MODEL_CHUNK_TOKENS,
    active_xlm_model_id,
)

from prepare_dataset import (  # noqa: E402
    DatasetValidationError,
    build_groups,
    read_dataset,
    validate_records,
)


# Training sees one truncated window per article. Keep it equal to the backend's
# 448-token inference window; production splits longer articles into overlapping
# 448-token windows with 64-token overlap, which validation below also emulates.
TRAINING_MAX_LENGTH = MODEL_CHUNK_TOKENS
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "xlmr_finetuned"
DEFAULT_UNVERIFIED_THRESHOLD = 0.60


def canonical_label(label: str) -> str | None:
    normalized = str(label).strip().upper()
    if normalized in {"REAL", "LEGIT", "LEGITIMATE"}:
        return "REAL"
    if normalized == "FAKE":
        return "FAKE"
    return None


def checkpoint_label_maps(config: Any) -> tuple[dict[int, str], dict[str, int]]:
    """Resolve semantics from the active checkpoint while preserving its class IDs."""
    raw_mapping = getattr(config, "id2label", {}) or {}
    id2label: dict[int, str] = {}
    for raw_id, raw_label in raw_mapping.items():
        try:
            label_id = int(raw_id)
        except (TypeError, ValueError):
            continue
        semantic_label = canonical_label(str(raw_label))
        if semantic_label:
            id2label[label_id] = semantic_label

    if set(id2label.values()) != {"REAL", "FAKE"} or len(id2label) != 2:
        raw_mapping = getattr(config, "label2id", {}) or {}
        id2label = {}
        for raw_label, raw_id in raw_mapping.items():
            semantic_label = canonical_label(str(raw_label))
            try:
                label_id = int(raw_id)
            except (TypeError, ValueError):
                continue
            if semantic_label:
                id2label[label_id] = semantic_label

    if set(id2label.values()) != {"REAL", "FAKE"} or len(id2label) != 2:
        raise ValueError(
            "Active checkpoint must explicitly map exactly one REAL/Legit class "
            "and one FAKE class in id2label or label2id; refusing to guess class IDs."
        )
    label2id = {label: label_id for label_id, label in id2label.items()}
    return id2label, label2id


def load_prepared_split(path: Path) -> list[dict[str, Any]]:
    return validate_records(read_dataset(path))


def validate_split_separation(
    splits: dict[str, list[dict[str, Any]]],
) -> None:
    """Refuse leakage if an event/title or near-duplicate group crosses split files."""
    combined: list[dict[str, Any]] = []
    owners: list[str] = []
    seen_ids: set[str] = set()
    for split_name, records in splits.items():
        for record in records:
            if record["id"] in seen_ids:
                raise ValueError(
                    f"Record ID {record['id']!r} appears in more than one split."
                )
            seen_ids.add(record["id"])
            combined.append(record)
            owners.append(split_name)

    groups, _, _, _ = build_groups(combined)
    group_owners: dict[str, set[str]] = defaultdict(set)
    for group, owner in zip(groups, owners):
        group_owners[group].add(owner)
    leakage = [
        f"{group} in {', '.join(sorted(owner_names))}"
        for group, owner_names in group_owners.items()
        if len(owner_names) > 1
    ]
    if leakage:
        raise ValueError(
            "Event/title or duplicate groups cross split files: "
            + "; ".join(leakage[:10])
        )


def _article_text(record: dict[str, Any]) -> str:
    return str(record["text"]).strip()


def _token_chunks(
    text: str,
    tokenizer: Any,
    *,
    max_length: int = TRAINING_MAX_LENGTH,
    overlap: int = MODEL_CHUNK_OVERLAP,
) -> list[tuple[str, int]]:
    if max_length <= overlap:
        raise ValueError("max_length must be larger than the backend chunk overlap.")
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if not token_ids:
        return [(text, 1)]

    stride = max_length - overlap
    chunks = []
    covered_until = 0
    for start in range(0, len(token_ids), stride):
        end = min(start + max_length, len(token_ids))
        chunk_text = tokenizer.decode(
            token_ids[start:end], skip_special_tokens=True
        ).strip()
        if chunk_text:
            new_tokens = end - max(start, covered_until)
            chunks.append((chunk_text, max(1, new_tokens)))
        covered_until = end
        if end == len(token_ids):
            break
    return chunks or [(text, 1)]


def _prediction_label_id(label: str, id2label: dict[int, str]) -> int:
    normalized = str(label).strip().upper()
    if normalized.startswith("LABEL_"):
        try:
            label_id = int(normalized.removeprefix("LABEL_"))
        except ValueError:
            label_id = -1
        if label_id in id2label:
            return label_id
    semantic_label = canonical_label(normalized)
    if semantic_label is None:
        raise ValueError(f"Checkpoint returned unsupported class label {label!r}.")
    for label_id, configured_label in id2label.items():
        if configured_label == semantic_label:
            return label_id
    raise ValueError(f"Checkpoint has no ID for class {semantic_label}.")


def _predict_records(
    model: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    id2label: dict[int, str],
    *,
    max_length: int = TRAINING_MAX_LENGTH,
) -> list[dict[str, Any]]:
    from transformers import pipeline

    device = 0 if __import__("torch").cuda.is_available() else -1
    classifier = pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        device=device,
    )
    all_chunks: list[str] = []
    chunk_owners: list[tuple[int, int]] = []
    for record_index, record in enumerate(records):
        for chunk, weight in _token_chunks(
            _article_text(record),
            tokenizer,
            max_length=max_length,
            overlap=MODEL_CHUNK_OVERLAP,
        ):
            all_chunks.append(chunk)
            chunk_owners.append((record_index, weight))

    raw_outputs = classifier(
        all_chunks,
        truncation=True,
        max_length=max_length,
        batch_size=8,
        top_k=None,
    )
    if raw_outputs and isinstance(raw_outputs[0], dict):
        raw_outputs = [[item] for item in raw_outputs]

    real_by_record: dict[int, float] = defaultdict(float)
    weight_by_record: dict[int, int] = defaultdict(int)
    for (record_index, weight), output in zip(chunk_owners, raw_outputs):
        real_probability = 0.0
        for prediction in output:
            label_id = _prediction_label_id(prediction["label"], id2label)
            if id2label[label_id] == "REAL":
                real_probability = float(prediction["score"])
                break
        real_by_record[record_index] += real_probability * weight
        weight_by_record[record_index] += weight

    results = []
    for index, record in enumerate(records):
        if not weight_by_record[index]:
            raise ValueError(f"No model output was produced for record {record['id']!r}.")
        real_probability = real_by_record[index] / weight_by_record[index]
        fake_probability = 1.0 - real_probability
        confidence = max(real_probability, fake_probability)
        predicted_label = "REAL" if real_probability > 0.5 else "FAKE"
        results.append(
            {
                "record": record,
                "predicted_label": predicted_label,
                "real_probability": real_probability,
                "confidence": confidence,
            }
        )
    return results


def log_classification_metrics(
    predictions: list[dict[str, Any]],
    label2id: dict[str, int],
    *,
    split_name: str,
) -> None:
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    print(f"\n{split_name} classification metrics (binary classes; no abstention):")
    by_language: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for prediction in predictions:
        by_language[prediction["record"]["language"]].append(prediction)

    ordered_labels = [label2id["FAKE"], label2id["REAL"]]
    for language in ("en", "ur", "ps"):
        subset = by_language.get(language, [])
        if not subset:
            print(f"  {language}: no records")
            continue
        actual = [label2id[item["record"]["label"]] for item in subset]
        predicted = [label2id[item["predicted_label"]] for item in subset]
        precision, recall, f1, _ = precision_recall_fscore_support(
            actual,
            predicted,
            labels=ordered_labels,
            average="macro",
            zero_division=0,
        )
        matrix = confusion_matrix(actual, predicted, labels=ordered_labels)
        print(
            f"  {language}: macro_f1={f1:.4f} macro_precision={precision:.4f} "
            f"macro_recall={recall:.4f} confusion[FAKE,REAL]="
            f"{matrix.tolist()}"
        )


def log_unverified_threshold(
    predictions: list[dict[str, Any]],
    *,
    threshold: float,
    split_name: str,
) -> None:
    """Report validation-selected abstention coverage without changing app behavior."""
    print(
        f"\n{split_name} UNVERIFIED threshold check "
        f"(abstain when confidence <= {threshold:.2f}):"
    )
    by_language: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for prediction in predictions:
        by_language[prediction["record"]["language"]].append(prediction)
    by_language["overall"] = predictions
    for language in ("en", "ur", "ps", "overall"):
        subset = by_language.get(language, [])
        if not subset:
            continue
        covered = [item for item in subset if item["confidence"] > threshold]
        correct = sum(
            item["predicted_label"] == item["record"]["label"] for item in covered
        )
        coverage = len(covered) / len(subset)
        selective_accuracy = correct / len(covered) if covered else 0.0
        print(
            f"  {language}: coverage={coverage:.4f} "
            f"selective_accuracy={selective_accuracy:.4f} "
            f"unverified={len(subset) - len(covered)}/{len(subset)}"
        )


def evaluate_checkpoint(
    model_id: str,
    dataset_path: Path,
    *,
    max_length: int = TRAINING_MAX_LENGTH,
    unverified_threshold: float = DEFAULT_UNVERIFIED_THRESHOLD,
    split_name: str = "Evaluation",
) -> None:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if max_length != MODEL_CHUNK_TOKENS:
        raise ValueError(
            f"max_length must match backend MODEL_CHUNK_TOKENS "
            f"({MODEL_CHUNK_TOKENS}) for aligned evaluation."
        )
    records = load_prepared_split(dataset_path)
    config_model = AutoModelForSequenceClassification.from_pretrained(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    id2label, label2id = checkpoint_label_maps(config_model.config)
    predictions = _predict_records(
        config_model,
        tokenizer,
        records,
        id2label,
        max_length=max_length,
    )
    log_classification_metrics(predictions, label2id, split_name=split_name)
    log_unverified_threshold(
        predictions,
        threshold=unverified_threshold,
        split_name=split_name,
    )


def _metric_callback(label2id: dict[str, int]):
    from sklearn.metrics import precision_recall_fscore_support

    ordered_labels = [label2id["FAKE"], label2id["REAL"]]

    def compute_metrics(evaluation_prediction: Any) -> dict[str, float]:
        logits = evaluation_prediction.predictions
        if isinstance(logits, tuple):
            logits = logits[0]
        predicted = np.argmax(logits, axis=-1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            evaluation_prediction.label_ids,
            predicted,
            labels=ordered_labels,
            average="macro",
            zero_division=0,
        )
        return {
            "macro_f1": float(f1),
            "macro_precision": float(precision),
            "macro_recall": float(recall),
        }

    return compute_metrics


def run_training(
    *,
    train_path: Path,
    validation_path: Path,
    test_path: Path,
    model_id: str,
    output_dir: Path,
    max_length: int = TRAINING_MAX_LENGTH,
    epochs: int = 5,
    unverified_threshold: float = DEFAULT_UNVERIFIED_THRESHOLD,
) -> None:
    import torch
    from datasets import Dataset
    from transformers import (
        AutoConfig,
        AutoModelForSequenceClassification,
        AutoTokenizer,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Training requires a CUDA-enabled PyTorch environment. "
            "No training was started."
        )
    if max_length != MODEL_CHUNK_TOKENS:
        raise ValueError(
            f"max_length must match backend MODEL_CHUNK_TOKENS "
            f"({MODEL_CHUNK_TOKENS}) for this scaffold."
        )
    source_path = Path(model_id)
    if source_path.exists() and source_path.resolve() == output_dir.resolve():
        raise ValueError("Output directory must not overwrite the source checkpoint.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory already contains files: {output_dir}. "
            "Choose a fresh output directory to preserve prior checkpoints."
        )

    train_rows = load_prepared_split(train_path)
    validation_rows = load_prepared_split(validation_path)
    test_rows = load_prepared_split(test_path)
    validate_split_separation(
        {
            "train": train_rows,
            "validation": validation_rows,
            "test": test_rows,
        }
    )

    # Baseline is measured on validation data before any fine-tuning starts.
    evaluate_checkpoint(
        model_id,
        validation_path,
        max_length=max_length,
        unverified_threshold=unverified_threshold,
        split_name="Baseline validation",
    )

    config = AutoConfig.from_pretrained(model_id)
    id2label, label2id = checkpoint_label_maps(config)
    config.id2label = id2label
    config.label2id = label2id
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        config=config,
    )

    def tokenize_batch(batch: dict[str, list[str]]) -> dict[str, Any]:
        encoded = tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )
        encoded["labels"] = batch["labels"]
        return encoded

    def make_dataset(rows: list[dict[str, Any]]) -> Any:
        source = Dataset.from_list(
            [
                {
                    "text": _article_text(row),
                    "labels": label2id[row["label"]],
                }
                for row in rows
            ]
        )
        return source.map(
            tokenize_batch,
            batched=True,
            remove_columns=source.column_names,
        )

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=8,
        learning_rate=2e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        fp16=True,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=make_dataset(train_rows),
        eval_dataset=make_dataset(validation_rows),
        processing_class=tokenizer,
        compute_metrics=_metric_callback(label2id),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    (output_dir / "training_metadata.json").write_text(
        json.dumps(
            {
                "base_model": model_id,
                "id2label": id2label,
                "label2id": label2id,
                "max_length": max_length,
                "backend_chunk_overlap": MODEL_CHUNK_OVERLAP,
                "unverified_threshold": unverified_threshold,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    final_model = trainer.model
    validation_predictions = _predict_records(
        final_model,
        tokenizer,
        validation_rows,
        id2label,
        max_length=max_length,
    )
    log_classification_metrics(
        validation_predictions,
        label2id,
        split_name="Fine-tuned validation",
    )
    log_unverified_threshold(
        validation_predictions,
        threshold=unverified_threshold,
        split_name="Fine-tuned validation",
    )

    # The independent test set is evaluated only after all choices are frozen.
    test_predictions = _predict_records(
        final_model,
        tokenizer,
        test_rows,
        id2label,
        max_length=max_length,
    )
    log_classification_metrics(
        test_predictions,
        label2id,
        split_name="Independent test",
    )
    log_unverified_threshold(
        test_predictions,
        threshold=unverified_threshold,
        split_name="Independent test (validation-frozen threshold)",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="store_true",
        help="Explicitly run baseline evaluation and GPU fine-tuning.",
    )
    parser.add_argument("--train", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--model-id", default=active_xlm_model_id())
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-length", type=int, default=TRAINING_MAX_LENGTH)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument(
        "--unverified-threshold",
        type=float,
        default=DEFAULT_UNVERIFIED_THRESHOLD,
    )
    args = parser.parse_args(argv)

    if not args.run:
        parser.print_help()
        print("\nNo training was started. Pass --run explicitly in a separate GPU environment.")
        return 0
    if not all((args.train, args.validation, args.test)):
        parser.error("--run requires --train, --validation, and --test split files.")
    if not 0.0 <= args.unverified_threshold <= 1.0:
        parser.error("--unverified-threshold must be between 0 and 1.")

    run_training(
        train_path=args.train,
        validation_path=args.validation,
        test_path=args.test,
        model_id=args.model_id,
        output_dir=args.output_dir,
        max_length=args.max_length,
        epochs=args.epochs,
        unverified_threshold=args.unverified_threshold,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
