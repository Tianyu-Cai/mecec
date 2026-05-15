from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MECEC_DATA_DIR = ROOT / "data" / "MECEC"
OUTPUT_DIR = ROOT / "output"
RESULT_DIR = OUTPUT_DIR / "result"
SUBMISSION_DIR = OUTPUT_DIR / "submission"
LOG_DIR = OUTPUT_DIR / "log"
CACHE_DIR = OUTPUT_DIR / "cache"

TEST_INPUT_PATH = MECEC_DATA_DIR / "processed" / "test.json"
VAL_INPUT_PATH = MECEC_DATA_DIR / "processed" / "val.json"
TRAIN_PATH = MECEC_DATA_DIR / "original_data" / "train.json"

TEST_PREDICTION_PATH = RESULT_DIR / "test_pred.json"
VAL_PREDICTION_PATH = RESULT_DIR / "val_pred.json"
SUBMISSION_PATH = SUBMISSION_DIR / "submission.json"

TEST_CHECKPOINT_PATH = CACHE_DIR / "test_inference_checkpoint.json"
TEST_PARTIAL_PATH = CACHE_DIR / "test_inference_partial.json"
VAL_CHECKPOINT_PATH = CACHE_DIR / "val_inference_checkpoint.json"
VAL_PARTIAL_PATH = CACHE_DIR / "val_inference_partial.json"

MECEC_INFERENCE_LOG_PATH = LOG_DIR / "mecec_inference.log"
EVALUATION_LOG_PATH = LOG_DIR / "evaluate_val_metrics.log"
VAL_PREP_LOG_PATH = LOG_DIR / "prepare_val_dataset.log"


def build_submission_path(output_path: Path) -> Path:
    suffix = output_path.suffix or ".json"
    return SUBMISSION_DIR / f"{output_path.stem}_submission{suffix}"


def ensure_project_dirs() -> None:
    for path in (OUTPUT_DIR, RESULT_DIR, SUBMISSION_DIR, LOG_DIR, CACHE_DIR):
        path.mkdir(parents=True, exist_ok=True)
