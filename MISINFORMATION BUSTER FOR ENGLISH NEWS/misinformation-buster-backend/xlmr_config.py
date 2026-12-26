"""Shared XLM-R model and sequence-length configuration."""

import os


DEFAULT_XLM_MODEL_ID = "desirekkorda/multilingual-fake-news-xlmr-v3"
MODEL_CHUNK_TOKENS = 448
MODEL_CHUNK_OVERLAP = 64


def active_xlm_model_id() -> str:
    """Return the configured model, defaulting to the production checkpoint."""
    configured = os.getenv("XLM_MODEL_ID", "").strip()
    return configured or DEFAULT_XLM_MODEL_ID
