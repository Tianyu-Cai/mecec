from __future__ import annotations

import json
import sys
from pathlib import Path


def read_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc


def load_json_list(path: Path) -> list[dict]:
    data = read_json(path)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}, got {type(data).__name__}.")
    return data


def load_label_map(path: Path, label_field: str) -> dict[str, str]:
    data = load_json_list(path)
    result: dict[str, str] = {}
    missing_id = 0
    missing_label = 0

    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Expected object at {path}[{index}], got {type(item).__name__}.")

        sample_id = str(item.get("id", "")).strip()
        label = str(item.get(label_field, "")).strip()
        if not sample_id:
            missing_id += 1
            continue
        if not label:
            missing_label += 1
        result[sample_id] = label

    if missing_id:
        print(f"Warning: skipped {missing_id} rows without id in {path}", file=sys.stderr)
    if missing_label:
        print(f"Warning: found {missing_label} rows with empty {label_field!r} in {path}", file=sys.stderr)
    return result


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize_test_id(raw_id: str) -> str:
    raw_id = raw_id.strip()
    if raw_id.startswith("test_"):
        return raw_id[len("test_") :]
    return raw_id


def records_to_submission(records: list[dict], label_field: str = "gpt_label") -> list[dict]:
    submission: list[dict] = []
    for item in records:
        sample_id = normalize_test_id(str(item.get("id", "")))
        prediction = str(item.get(label_field, "")).strip()
        if not sample_id:
            continue
        submission.append({"id": sample_id, "prediction": prediction})
    return submission


def merge_predictions(samples: list[dict], predictions_by_id: dict[str, str], label_field: str = "gpt_label") -> list[dict]:
    merged: list[dict] = []
    for sample in samples:
        sample_copy = dict(sample)
        sample_id = str(sample_copy.get("id", "")).strip()
        if sample_id in predictions_by_id:
            sample_copy[label_field] = predictions_by_id[sample_id]
        merged.append(sample_copy)
    return merged
