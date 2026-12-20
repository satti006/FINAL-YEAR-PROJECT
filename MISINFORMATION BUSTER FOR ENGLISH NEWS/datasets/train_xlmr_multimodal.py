"""Colab/Kaggle T4 GPU fine-tuning template for XLM-RoBERTa on English, Urdu, Pashto & Roman script news."""

from __future__ import annotations

import json
from pathlib import Path


def build_training_records(dataset_path: Path) -> list[dict]:
    samples = json.loads(dataset_path.read_text(encoding="utf-8"))
    label_map = {"FAKE": 0, "REAL": 1}
    return [
        {
            "text": f"[{item['language']}] {item['title']} — {item['text']}",
            "label": label_map[item["label"]],
        }
        for item in samples
    ]


def train_colab_xlmr(
    dataset_path: str = "datasets/multilingual_samples.json",
    base_model: str = "xlm-roberta-base",
    output_dir: str = "./xlmr-misinfo-multilingual",
    epochs: int = 3,
) -> None:
    """Fine-tune XLM-RoBERTa using Hugging Face Trainer (intended for Google Colab / Kaggle T4 GPU)."""
    from datasets import Dataset  # type: ignore
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    records = build_training_records(Path(dataset_path))
    dataset = Dataset.from_list(records)
    tokenizer = AutoTokenizer.from_pretrained(base_model)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=256)

    tokenized = dataset.map(tokenize, batched=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=2,
        id2label={0: "FAKE", 1: "REAL"},
        label2id={"FAKE": 0, "REAL": 1},
    )
    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=8,
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_steps=10,
        save_strategy="epoch",
        fp16=True,
    )
    trainer = Trainer(model=model, args=args, train_dataset=tokenized)
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)


if __name__ == "__main__":
    print(
        "Colab/Kaggle T4 GPU training script ready. Run `train_colab_xlmr()` after mounting your labeled "
        "English/Urdu/Pashto/Roman dataset."
    )
