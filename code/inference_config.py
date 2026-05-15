from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from project_paths import (
    SUBMISSION_PATH,
    TEST_CHECKPOINT_PATH,
    TEST_INPUT_PATH,
    TEST_PARTIAL_PATH,
    TEST_PREDICTION_PATH,
    TRAIN_PATH,
    VAL_CHECKPOINT_PATH,
    VAL_INPUT_PATH,
    VAL_PARTIAL_PATH,
    VAL_PREDICTION_PATH,
)


@dataclass(frozen=True)
class InferenceDatasetConfig:
    split: str
    input_path: Path
    train_path: Path
    output_path: Path
    checkpoint_path: Path
    partial_output_path: Path
    clear_input_labels: bool
    submission_path: Path | None = None
    auto_evaluate: bool = False


DATASET_CONFIGS = {
    "test": InferenceDatasetConfig(
        split="test",
        input_path=TEST_INPUT_PATH,
        train_path=TRAIN_PATH,
        output_path=TEST_PREDICTION_PATH,
        checkpoint_path=TEST_CHECKPOINT_PATH,
        partial_output_path=TEST_PARTIAL_PATH,
        clear_input_labels=False,
        submission_path=SUBMISSION_PATH,
    ),
    "val": InferenceDatasetConfig(
        split="val",
        input_path=VAL_INPUT_PATH,
        train_path=TRAIN_PATH,
        output_path=VAL_PREDICTION_PATH,
        checkpoint_path=VAL_CHECKPOINT_PATH,
        partial_output_path=VAL_PARTIAL_PATH,
        clear_input_labels=True,
        submission_path=None,
        auto_evaluate=True,
    ),
}


def get_dataset_config(split: str) -> InferenceDatasetConfig:
    normalized = split.strip().lower()
    if normalized not in DATASET_CONFIGS:
        raise ValueError(f"Unsupported split: {split}. Expected one of: {', '.join(sorted(DATASET_CONFIGS))}")
    return DATASET_CONFIGS[normalized]
