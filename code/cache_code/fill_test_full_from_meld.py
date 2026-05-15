from __future__ import annotations

import json
import re
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
TEST_FULL_PATH = ROOT_DIR / "data" / "MECEC" / "processed" / "test_full.json"
MELD_TRAIN_PATH = ROOT_DIR / "data" / "MELD" / "train.json"


def load_json_list(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def dump_json_list(path: Path, data: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def parse_test_id(sample_id: str) -> tuple[str, str]:
    """Extract conversation_ID and utterance_ID from ids like 111_17 or t_51_1."""
    matches = re.findall(r"\d+", str(sample_id))
    if len(matches) < 2:
        raise ValueError(f"Cannot parse conversation/utterance ids from: {sample_id}")
    return matches[-2], matches[-1]


def normalize_video_name(sample_id: str) -> str:
    return f"{str(sample_id).strip()}.pkl"


def build_meld_index(meld_items: list[dict]) -> dict[str, dict]:
    index: dict[str, dict] = {}
    for item in meld_items:
        conversation_id = str(item.get("conversation_ID", "")).strip()
        if conversation_id:
            index[conversation_id] = item
    return index


def build_history(conversation: list[dict]) -> str:
    lines: list[str] = []
    for turn in conversation:
        speaker = str(turn.get("speaker", "")).strip()
        text = str(turn.get("text", "")).strip()
        lines.append(f"{speaker}: {text}")
    return "\n".join(lines)


def fill_records(test_items: list[dict], meld_index: dict[str, dict]) -> tuple[list[dict], dict]:
    filled_items: list[dict] = []
    stats = {
        "total": len(test_items),
        "targeted_null_emotion": 0,
        "filled_from_meld": 0,
        "missing_conversation": [],
        "missing_utterance": [],
    }

    for item in test_items:
        sample_id = str(item.get("id", "")).strip()
        conversation_id, utterance_id = parse_test_id(sample_id)
        conversation_item = meld_index.get(conversation_id)

        updated_item = dict(item)
        updated_item["video"] = normalize_video_name(sample_id)

        if updated_item.get("emotion") is not None:
            filled_items.append(updated_item)
            continue

        stats["targeted_null_emotion"] += 1

        if conversation_item is None:
            updated_item["emotion"] = None
            updated_item["target_utterance"] = None
            updated_item["dialogue_history"] = None
            stats["missing_conversation"].append(sample_id)
            filled_items.append(updated_item)
            continue

        conversation = conversation_item.get("conversation", [])
        matched_turn = None
        for turn in conversation:
            if str(turn.get("utterance_ID", "")).strip() == utterance_id:
                matched_turn = turn
                break

        if matched_turn is None:
            updated_item["emotion"] = None
            updated_item["target_utterance"] = None
            updated_item["dialogue_history"] = build_history(conversation)
            stats["missing_utterance"].append(sample_id)
            filled_items.append(updated_item)
            continue

        updated_item["emotion"] = matched_turn.get("emotion")
        updated_item["target_utterance"] = matched_turn.get("text")
        updated_item["dialogue_history"] = build_history(conversation)
        stats["filled_from_meld"] += 1
        filled_items.append(updated_item)

    return filled_items, stats


def main() -> None:
    test_items = load_json_list(TEST_FULL_PATH)
    meld_items = load_json_list(MELD_TRAIN_PATH)
    meld_index = build_meld_index(meld_items)

    filled_items, stats = fill_records(test_items, meld_index)
    dump_json_list(TEST_FULL_PATH, filled_items)

    print("=" * 80)
    print("TEST_FULL FILL REPORT")
    print("=" * 80)
    print(f"Output file: {TEST_FULL_PATH}")
    print(f"MELD train file: {MELD_TRAIN_PATH}")
    print()
    print(f"Total records: {stats['total']}")
    print(f"Targeted null emotion records: {stats['targeted_null_emotion']}")
    print(f"Filled from MELD: {stats['filled_from_meld']}")
    print(f"Missing conversation_ID: {len(stats['missing_conversation'])}")
    if stats["missing_conversation"]:
        print(f"  IDs (first 10): {stats['missing_conversation'][:10]}")
        if len(stats["missing_conversation"]) > 10:
            print(f"  ... and {len(stats['missing_conversation']) - 10} more")
    print(f"Missing utterance_ID: {len(stats['missing_utterance'])}")
    if stats["missing_utterance"]:
        print(f"  IDs (first 10): {stats['missing_utterance'][:10]}")
        if len(stats["missing_utterance"]) > 10:
            print(f"  ... and {len(stats['missing_utterance']) - 10} more")


if __name__ == "__main__":
    main()