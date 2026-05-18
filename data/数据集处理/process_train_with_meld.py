import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MECEC_TRAIN_PATH = PROJECT_ROOT / "data" / "MECEC" / "processed" / "train.json"
MELD_TRAIN_PATH = PROJECT_ROOT / "data" / "MELD" / "train.json"
MELD_TEST_PATH = PROJECT_ROOT / "data" / "MELD" / "test.json"
OUTPUT_PATH = PROJECT_ROOT / "data" / "MECEC" / "processed" / "train_processed.json"
ERROR_REPORT_PATH = PROJECT_ROOT / "data" / "MECEC" / "processed" / "train_processed_errors.json"

ERROR = "ERROR"
FUZZY_MATCH_THRESHOLD = 0.72
OUTPUT_FIELD_ORDER = (
    "id",
    "video",
    "emotion",
    "target_utterance",
    "background",
    "dialogue_history",
    "gpt_label",
)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def build_conversation_index(meld_data: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    return {int(item["conversation_ID"]): item for item in meld_data}


def parse_id(sample_id: str) -> tuple[str, int, int] | None:
    parts = sample_id.split("_")
    if parts[0] == "t":
        if len(parts) != 3:
            return None
        source, conversation_id, utterance_id = "test", parts[1], parts[2]
    else:
        if len(parts) != 2:
            return None
        source, conversation_id, utterance_id = "train", parts[0], parts[1]

    try:
        return source, int(conversation_id), int(utterance_id)
    except ValueError:
        return None


def normalize_text(text: Any) -> str:
    text = "" if text is None else str(text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def split_target_utterance(target_utterance: Any) -> tuple[str, str]:
    target_utterance = "" if target_utterance is None else str(target_utterance)
    speaker, separator, text = target_utterance.partition(":")
    if not separator:
        return "", target_utterance.strip()
    return speaker.strip(), text.strip()


def text_similarity(left: str, right: str) -> float:
    left_norm = normalize_text(left)
    right_norm = normalize_text(right)
    if not left_norm and not right_norm:
        return 1.0
    if not left_norm or not right_norm:
        return 0.0
    if left_norm in right_norm or right_norm in left_norm:
        return 1.0

    sequence_ratio = SequenceMatcher(None, left_norm, right_norm).ratio()
    left_tokens = left_norm.split()
    right_tokens = right_norm.split()
    left_counts = {token: left_tokens.count(token) for token in set(left_tokens)}
    right_counts = {token: right_tokens.count(token) for token in set(right_tokens)}
    overlap = sum(min(left_counts.get(token, 0), right_counts.get(token, 0)) for token in left_counts)
    precision = overlap / len(left_tokens) if left_tokens else 0.0
    recall = overlap / len(right_tokens) if right_tokens else 0.0
    token_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return max(sequence_ratio, token_f1)


def target_matches(original_target: Any, meld_utterance: dict[str, Any]) -> tuple[bool, float]:
    original_speaker, original_text = split_target_utterance(original_target)
    meld_speaker = str(meld_utterance.get("speaker", "")).strip()
    meld_text = str(meld_utterance.get("text", "")).strip()

    speaker_matches = normalize_text(original_speaker) == normalize_text(meld_speaker)
    similarity = text_similarity(original_text, meld_text)
    return speaker_matches and similarity >= FUZZY_MATCH_THRESHOLD, similarity


def format_utterance(utterance: dict[str, Any]) -> str:
    speaker = str(utterance.get("speaker", "")).strip()
    text = str(utterance.get("text", "")).strip()
    return f"{speaker}: {text}"


def format_dialogue(conversation: list[dict[str, Any]], stop_index: int | None = None) -> str:
    if stop_index is None:
        selected_utterances = conversation
    else:
        selected_utterances = conversation[: stop_index + 1]

    return " \n ".join(format_utterance(utterance) for utterance in selected_utterances)


def order_output_item(item: dict[str, Any]) -> dict[str, Any]:
    return {field: item.get(field, "") for field in OUTPUT_FIELD_ORDER}


def main() -> None:
    mecec_train = load_json(MECEC_TRAIN_PATH)
    meld_indexes = {
        "train": build_conversation_index(load_json(MELD_TRAIN_PATH)),
        "test": build_conversation_index(load_json(MELD_TEST_PATH)),
    }

    processed = []
    errors: dict[str, Any] = {
        "id_parse_errors": [],
        "missing_conversation": [],
        "missing_utterance": [],
        "emotion_mismatch": [],
        "target_mismatch": [],
    }

    for sample in mecec_train:
        sample_id = str(sample.get("id", ""))
        parsed_id = parse_id(sample_id)
        if parsed_id is None:
            errors["id_parse_errors"].append(sample_id)
            continue

        source, conversation_id, utterance_id = parsed_id
        conversation_item = meld_indexes[source].get(conversation_id)
        if conversation_item is None:
            errors["missing_conversation"].append(sample_id)
            continue

        conversation = conversation_item.get("conversation", [])
        if utterance_id < 0 or utterance_id >= len(conversation):
            errors["missing_utterance"].append(sample_id)
            continue
        utterance = conversation[utterance_id]

        output_item = dict(sample)
        meld_emotion = str(utterance.get("emotion", "")).lower()
        original_emotion = str(sample.get("emotion", "")).lower()
        if original_emotion != meld_emotion:
            errors["emotion_mismatch"].append(
                {
                    "id": sample_id,
                    "original_emotion": original_emotion,
                    "meld_emotion": meld_emotion,
                }
            )
        output_item["emotion"] = meld_emotion

        is_target_match, similarity = target_matches(sample.get("target_utterance"), utterance)
        if not is_target_match:
            errors["target_mismatch"].append(
                {
                    "id": sample_id,
                    "original_target_utterance": sample.get("target_utterance"),
                    "meld_target_utterance": format_utterance(utterance),
                    "text_similarity": round(similarity, 4),
                }
            )
            continue
        else:
            output_item["target_utterance"] = format_utterance(utterance)
            output_item["dialogue_history"] = format_dialogue(conversation)
            output_item["background"] = format_dialogue(conversation, utterance_id)

        gpt_label = output_item.get("gpt_label", "")
        output_item["gpt_label"] = gpt_label.lower() if isinstance(gpt_label, str) else gpt_label
        processed.append(order_output_item(output_item))

    error_summary = {
        "total_samples": len(mecec_train),
        "output_samples": len(processed),
        "removed_samples": len(mecec_train) - len(processed),
        "id_parse_errors": len(errors["id_parse_errors"]),
        "missing_conversation": len(errors["missing_conversation"]),
        "missing_utterance": len(errors["missing_utterance"]),
        "emotion_mismatch": len(errors["emotion_mismatch"]),
        "target_mismatch": len(errors["target_mismatch"]),
    }
    report = {"summary": error_summary, "details": errors}

    save_json(OUTPUT_PATH, processed)
    save_json(ERROR_REPORT_PATH, report)

    print(json.dumps(error_summary, ensure_ascii=False, indent=2))
    print(f"Saved processed data to: {OUTPUT_PATH}")
    print(f"Saved error report to: {ERROR_REPORT_PATH}")


if __name__ == "__main__":
    main()
