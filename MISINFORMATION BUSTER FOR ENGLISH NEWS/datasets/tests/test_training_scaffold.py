from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

DATASETS_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = DATASETS_DIR.parent / "misinformation-buster-backend"
for directory in (DATASETS_DIR, BACKEND_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from train_xlmr_prep import (  # noqa: E402
    TRAINING_MAX_LENGTH,
    checkpoint_label_maps,
    validate_split_separation,
)
from xlmr_config import (  # noqa: E402
    DEFAULT_XLM_MODEL_ID,
    MODEL_CHUNK_TOKENS,
    active_xlm_model_id,
)


class TrainingScaffoldTests(unittest.TestCase):
    def test_checkpoint_mapping_preserves_active_class_ids(self):
        config = SimpleNamespace(id2label={0: "Legit", 1: "Fake"}, label2id={})

        id2label, label2id = checkpoint_label_maps(config)

        self.assertEqual(id2label, {0: "REAL", 1: "FAKE"})
        self.assertEqual(label2id, {"REAL": 0, "FAKE": 1})

    def test_generic_labels_are_not_guessed_without_semantic_mapping(self):
        config = SimpleNamespace(
            id2label={0: "LABEL_0", 1: "LABEL_1"},
            label2id={"LABEL_0": 0, "LABEL_1": 1},
        )

        with self.assertRaisesRegex(ValueError, "refusing to guess"):
            checkpoint_label_maps(config)

    def test_training_window_matches_backend_chunk_size(self):
        self.assertEqual(TRAINING_MAX_LENGTH, MODEL_CHUNK_TOKENS)

    def test_split_loader_rejects_an_event_crossing_split_files(self):
        first = {
            "id": "first",
            "text": "The council has announced a new infrastructure project.",
            "title": "Council infrastructure announcement",
            "language": "en",
            "label": "REAL",
            "source": "Publisher A",
            "date": "2025-01-01",
            "event_id": "same-event",
        }
        second = {**first, "id": "second", "source": "Publisher B"}

        with self.assertRaisesRegex(ValueError, "cross split files"):
            validate_split_separation(
                {"train": [first], "test": [second]}
            )

    def test_default_checkpoint_is_preserved_unless_overridden(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(active_xlm_model_id(), DEFAULT_XLM_MODEL_ID)
        with patch.dict(os.environ, {"XLM_MODEL_ID": "local/model-checkpoint"}):
            self.assertEqual(active_xlm_model_id(), "local/model-checkpoint")


if __name__ == "__main__":
    unittest.main()
