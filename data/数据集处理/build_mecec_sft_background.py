import json
import re
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "MECEC" / "processed" / "train.json"
OUTPUT_DIR = PROJECT_ROOT / "data" / "MECEC" / "sft"
OUTPUT_PATH = OUTPUT_DIR / "mecec_train_alpaca_background.json"
LOG_PATH = OUTPUT_DIR / "mecec_train_alpaca_background_log.json"

INSTRUCTION = (
    "Generate one concise English explanation for the cause of the target utterance's emotion. "
    "Focus only on the conversational cause and output one short natural sentence."
)

SKIP_REASON_BY_FIELD = {
    "emotion": "missing_or_error_emotion",
    "target_utterance": "missing_or_error_target_utterance",
    "background": "missing_or_error_background",
    "gpt_label": "missing_or_error_gpt_label",
}


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def clean_single_line_field(value: Any) -> str:
    text = normalize_newlines("" if value is None else str(value)).strip()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_background(value: Any) -> str:
    text = normalize_newlines("" if value is None else str(value)).strip()
    lines = []
    for line in text.split("\n"):
        cleaned_line = re.sub(r"[ \t\f\v]+", " ", line).strip()
        if cleaned_line:
            lines.append(cleaned_line)
    return "\n".join(lines)


def is_missing_or_error(value: str) -> bool:
    return not value or value.upper() == "ERROR"


def build_input(emotion: str, target_utterance: str, background: str) -> str:
    return (
        f"Emotion: {emotion}\n\n"
        f"Target utterance:\n{target_utterance}\n\n"
        f"Dialogue context:\n{background}"
    )


def main() -> None:
    data = load_json(INPUT_PATH)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sft_data = []
    skip_reasons = {reason: [] for reason in SKIP_REASON_BY_FIELD.values()}

    for index, sample in enumerate(data):
        sample_id = sample.get("id", f"index_{index}") if isinstance(sample, dict) else f"index_{index}"
        emotion = clean_single_line_field(sample.get("emotion")) if isinstance(sample, dict) else ""
        target_utterance = clean_single_line_field(sample.get("target_utterance")) if isinstance(sample, dict) else ""
        background = clean_background(sample.get("background")) if isinstance(sample, dict) else ""
        gpt_label = clean_single_line_field(sample.get("gpt_label")).lower() if isinstance(sample, dict) else ""

        cleaned_fields = {
            "emotion": emotion,
            "target_utterance": target_utterance,
            "background": background,
            "gpt_label": gpt_label,
        }
        invalid_reasons = [
            SKIP_REASON_BY_FIELD[field]
            for field, value in cleaned_fields.items()
            if is_missing_or_error(value)
        ]

        if invalid_reasons:
            for reason in invalid_reasons:
                skip_reasons[reason].append({"id": sample_id, "reason": reason})
            continue

        sft_data.append(
            {
                "instruction": INSTRUCTION,
                "input": build_input(emotion, target_utterance, background),
                "output": gpt_label,
            }
        )

    log = {
        "input_file": str(INPUT_PATH),
        "output_file": str(OUTPUT_PATH),
        "total_samples": len(data),
        "written_samples": len(sft_data),
        "skipped_samples": len(data) - len(sft_data),
        "skip_reasons": skip_reasons,
    }

    save_json(OUTPUT_PATH, sft_data)
    save_json(LOG_PATH, log)

    print(f"Total samples: {log['total_samples']}")
    print(f"Written samples: {log['written_samples']}")
    print(f"Skipped samples: {log['skipped_samples']}")
    print(f"Output file: {OUTPUT_PATH}")
    print(f"Log file: {LOG_PATH}")


if __name__ == "__main__":
    main()
