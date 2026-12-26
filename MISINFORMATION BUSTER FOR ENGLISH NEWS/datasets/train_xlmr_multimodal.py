"""Deprecated entry point retained to prevent use of the old inverted label map.

Use ``prepare_dataset.py`` followed by ``train_xlmr_prep.py --run`` with a
reviewed dataset. The current checkpoint maps ID 0 to REAL and ID 1 to FAKE.
"""

if __name__ == "__main__":
    print(
        "This training template is deprecated. Prepare a reviewed dataset with "
        "prepare_dataset.py, then use train_xlmr_prep.py --run. "
        "No model was trained."
    )
