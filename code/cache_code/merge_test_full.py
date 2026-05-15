from __future__ import annotations

import json
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
ORIGINAL_PATH = ROOT_DIR / "data" / "MECEC" / "processed" / "test.json"
ERROR_PATH = ROOT_DIR / "data" / "MECEC" / "jsons_error" / "test.json"
OUTPUT_PATH = ROOT_DIR / "data" / "MECEC" / "processed" / "test_full.json"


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


def base_id(raw_id: str) -> str:
    value = str(raw_id).strip()
    changed = True
    while changed:
        changed = False
        for prefix in ("test_", "t_"):
            if value.startswith(prefix):
                value = value[len(prefix) :]
                changed = True
    return value


def build_missing_record(error_item: dict) -> dict:
    return {
        "id": error_item["id"],
        "video": error_item["video"],
        "emotion": None,
        "target_utterance": None,
        "dialogue_history": None,
        "gpt_label": "",
    }


def merge_datasets(original_items: list[dict], error_items: list[dict]) -> tuple[list[dict], dict]:
    merged_items: list[dict] = []
    replaced_ids: list[str] = []
    missing_ids: list[str] = []
    original_index = 0

    for error_item in error_items:
        if original_index < len(original_items):
            original_item = original_items[original_index]
            if base_id(original_item["id"]) == base_id(error_item["id"]):
                merged_item = dict(original_item)
                merged_item["id"] = error_item["id"]
                merged_items.append(merged_item)
                original_index += 1

                if str(original_item.get("id", "")) != str(error_item.get("id", "")):
                    replaced_ids.append(f"{original_item['id']} -> {error_item['id']}")
                continue

        merged_items.append(build_missing_record(error_item))
        missing_ids.append(error_item["id"])

    unmatched_original_ids = [item["id"] for item in original_items[original_index:]]

    stats = {
        "original_count": len(original_items),
        "error_count": len(error_items),
        "output_count": len(merged_items),
        "replaced_count": len(replaced_ids),
        "replaced_ids": replaced_ids,
        "missing_count": len(missing_ids),
        "missing_ids": missing_ids,
        "unmatched_original_count": len(unmatched_original_ids),
        "unmatched_original_ids": unmatched_original_ids,
    }
    return merged_items, stats


def main() -> None:
    original_items = load_json_list(ORIGINAL_PATH)
    error_items = load_json_list(ERROR_PATH)

    merged_items, stats = merge_datasets(original_items, error_items)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dump_json_list(OUTPUT_PATH, merged_items)

    print("=" * 80)
    print("TEST DATASET MERGE REPORT")
    print("=" * 80)
    print(f"Original file: {ORIGINAL_PATH}")
    print(f"Error file: {ERROR_PATH}")
    print(f"Output file: {OUTPUT_PATH}")
    print()
    print(f"Original count: {stats['original_count']}")
    print(f"Error count: {stats['error_count']}")
    print(f"Output count: {stats['output_count']}")
    print()
    print(f"ID replacements: {stats['replaced_count']}")
    if stats["replaced_ids"]:
        print(f"  Replaced IDs (first 10): {stats['replaced_ids'][:10]}")
        if len(stats["replaced_ids"]) > 10:
            print(f"  ... and {len(stats['replaced_ids']) - 10} more")
    print()
    print(f"Missing items added: {stats['missing_count']}")
    if stats["missing_ids"]:
        print(f"  Missing IDs (first 10): {stats['missing_ids'][:10]}")
        if len(stats["missing_ids"]) > 10:
            print(f"  ... and {len(stats['missing_ids']) - 10} more")
    print()
    print(f"Unmatched original items kept out of output: {stats['unmatched_original_count']}")
    if stats["unmatched_original_ids"]:
        print(f"  Unmatched original IDs (first 10): {stats['unmatched_original_ids'][:10]}")
        if len(stats["unmatched_original_ids"]) > 10:
            print(f"  ... and {len(stats['unmatched_original_ids']) - 10} more")


if __name__ == "__main__":
    main()