
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "MECEC" / "original_data" / "train.json"
OUTPUT_PATH = PROJECT_ROOT / "data" / "MECEC" / "original_data" / "train_new.json"

INVALID_GPT_LABEL = "The emotion is expressed due to the situation described in the dialogue."


def clean_item(item: dict) -> dict:
    cleaned = dict(item)
    emotion = cleaned.get("emotion")
    if isinstance(emotion, str):
        cleaned["emotion"] = emotion.lower()
    return cleaned


def main() -> None:
    with INPUT_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)

    cleaned_data = [
        clean_item(item)
        for item in data
        if item.get("gpt_label") not in (None, "", INVALID_GPT_LABEL)
    ]

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(cleaned_data, f, ensure_ascii=False, indent=2)

    print(f"Input samples: {len(data)}")
    print(f"Output samples: {len(cleaned_data)}")
    print(f"Removed samples: {len(data) - len(cleaned_data)}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
