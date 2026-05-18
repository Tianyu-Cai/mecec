import json
import random
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "MECEC" / "sft" / "mecec_train_alpaca_background.json"
TRAIN_OUTPUT_PATH = PROJECT_ROOT / "data" / "MECEC" / "sft" / "mecec_train_alpaca_background_train.json"
VAL_OUTPUT_PATH = PROJECT_ROOT / "data" / "MECEC" / "sft" / "mecec_train_alpaca_background_val.json"
LOG_PATH = PROJECT_ROOT / "data" / "MECEC" / "sft" / "mecec_train_alpaca_background_split_log.json"

TRAIN_RATIO = 0.8
RANDOM_SEED = 42


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main() -> None:
    data = load_json(INPUT_PATH)
    shuffled_data = list(data)
    random.Random(RANDOM_SEED).shuffle(shuffled_data)

    train_size = int(len(shuffled_data) * TRAIN_RATIO)
    train_data = shuffled_data[:train_size]
    val_data = shuffled_data[train_size:]

    save_json(TRAIN_OUTPUT_PATH, train_data)
    save_json(VAL_OUTPUT_PATH, val_data)

    log = {
        "input_file": str(INPUT_PATH),
        "train_output_file": str(TRAIN_OUTPUT_PATH),
        "val_output_file": str(VAL_OUTPUT_PATH),
        "total_samples": len(data),
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "train_ratio": TRAIN_RATIO,
        "val_ratio": 1 - TRAIN_RATIO,
        "random_seed": RANDOM_SEED,
    }
    save_json(LOG_PATH, log)

    print(f"Total samples: {len(data)}")
    print(f"Train samples: {len(train_data)}")
    print(f"Val samples: {len(val_data)}")
    print(f"Train file: {TRAIN_OUTPUT_PATH}")
    print(f"Val file: {VAL_OUTPUT_PATH}")
    print(f"Log file: {LOG_PATH}")


if __name__ == "__main__":
    main()
