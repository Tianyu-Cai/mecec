from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from project_paths import ROOT

"""
模块：prepare_val_dataset.py
功能：从训练集中构建一个验证集（val split），并为每个验证样本找到最合适的对话来源（MELD 的 train/test/valid）。
主要职责：
- 根据设定的 split ratio 随机抽取 val；
- 对每个样本根据 conversation_ID 到 MELD 的不同数据源中检索对话；
- 计算匹配分数并选择最佳来源，写入 `data/MECEC/val.json` 与 `data/MECEC/processed/val.json`；
- 输出简单的报告以帮助人工检查。
"""

MECEC_TRAIN_PATH = ROOT / "data" / "MECEC" / "train.json"
MECEC_VAL_PATH = ROOT / "data" / "MECEC" / "val.json"
MELD_TRAIN_PATH = ROOT / "data" / "MELD" / "train.json"
MELD_TEST_PATH = ROOT / "data" / "MELD" / "test.json"
MELD_VALID_PATH = ROOT / "data" / "MELD" / "valid.json"
PROCESSED_VAL_PATH = ROOT / "data" / "MECEC" / "processed" / "val.json"

PUNCT_RE = re.compile(r"[,!?.;:\'\"—–-]+")
SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    text = text.lower()
    text = SPACE_RE.sub(" ", text).strip()
    text = PUNCT_RE.sub("", text)
    return text


def extract_target_content(target_utterance: str) -> str:
    if ":" in target_utterance:
        return target_utterance.split(":", 1)[1].strip()
    return target_utterance.strip()


def match_score(target_content: str, dialogue_history: str) -> float:
    if not target_content or not dialogue_history:
        return 0.0

    normalized_content = normalize_text(target_content)
    normalized_history = normalize_text(dialogue_history)

    if not normalized_content or not normalized_history:
        return 0.0

    if normalized_content in normalized_history:
        return 2.0

    words = normalized_content.split()
    if not words:
        return 0.0

    meaningful = [word for word in words if len(word) > 2]
    if not meaningful:
        meaningful = words

    found_count = sum(1 for word in meaningful if word in normalized_history)
    ratio = found_count / len(meaningful)
    return ratio


def extract_conversation_id(sample_id: str) -> int:
    parts = sample_id.split("_")
    for part in reversed(parts[:-1] if len(parts) > 1 else parts):
        if part.isdigit():
            return int(part)
    raise ValueError(f"No numeric conversation id found in sample id: {sample_id}")


def format_conversation(conversation: list[dict]) -> str:
    lines = []
    for utterance in conversation:
        speaker = str(utterance.get("speaker", "")).strip().lower()
        text = str(utterance.get("text", "")).strip()
        lines.append(f"{speaker}: {text}")
    return "\n".join(lines)


def build_lookup(data: list[dict]) -> dict[int, dict]:
    lookup = {}
    for item in data:
        conv_id = item.get("conversation_ID")
        if conv_id is None:
            continue
        lookup[int(conv_id)] = item
    return lookup


def pick_best_source(
    sample: dict,
    conv_id: int,
    train_lookup: dict[int, dict],
    test_lookup: dict[int, dict],
    valid_lookup: dict[int, dict],
) -> tuple[str, str]:
    target = extract_target_content(str(sample.get("target_utterance", "")))

    candidates = [
        ("valid", valid_lookup.get(conv_id), 3),
        ("test", test_lookup.get(conv_id), 2),
        ("train", train_lookup.get(conv_id), 1),
    ]

    scored: list[tuple[float, int, str, str]] = []
    for source_name, item, priority in candidates:
        if item is None:
            continue
        history = format_conversation(item.get("conversation", []))
        score = match_score(target, history)
        scored.append((score, priority, source_name, history))

    if not scored:
        raise KeyError(f"conversation_ID {conv_id} not found in MELD train/test/valid")

    # Prefer higher matching score; tie-break by priority valid > test > train.
    best_score, _, best_source, best_history = max(scored, key=lambda x: (x[0], x[1]))

    # If no fuzzy evidence found at all, still keep a deterministic fallback by source priority.
    if best_score <= 0:
        fallback = max(scored, key=lambda x: x[1])
        return fallback[2], fallback[3]

    return best_source, best_history


def build_val_split(train_data: list[dict], split_ratio: float, seed: int) -> list[dict]:
    if not 0 < split_ratio < 1:
        raise ValueError("split_ratio must be between 0 and 1")

    data_copy = list(train_data)
    rng = random.Random(seed)
    rng.shuffle(data_copy)
    val_size = max(1, int(len(data_copy) * split_ratio))
    return data_copy[:val_size]


def validate_samples(samples: list[dict]) -> tuple[list[str], float]:
    mismatches: list[str] = []
    for sample in samples:
        target = extract_target_content(str(sample.get("target_utterance", "")))
        history = str(sample.get("dialogue_history", ""))
        score = match_score(target, history)
        if score < 0.7 and score != 2.0:
            mismatches.append(str(sample.get("id", "")))

    total = len(samples)
    match_rate = ((total - len(mismatches)) / total) * 100 if total else 0.0
    return mismatches, match_rate


def process_val_data(split_ratio: float, seed: int) -> None:
    # 开始构建 val split，并加载 MELD 三个来源用于查找对话历史
    train_data = json.loads(MECEC_TRAIN_PATH.read_text(encoding="utf-8"))
    meld_train = json.loads(MELD_TRAIN_PATH.read_text(encoding="utf-8"))
    meld_test = json.loads(MELD_TEST_PATH.read_text(encoding="utf-8"))
    meld_valid = json.loads(MELD_VALID_PATH.read_text(encoding="utf-8"))

    val_data = build_val_split(train_data, split_ratio=split_ratio, seed=seed)

    train_lookup = build_lookup(meld_train)
    test_lookup = build_lookup(meld_test)
    valid_lookup = build_lookup(meld_valid)

    source_counter = Counter()
    processed_val: list[dict] = []

    # 开始逐条样本匹配最合适的 dialogue_history 来源
    for sample in val_data:
        sample_id = str(sample.get("id", ""))
        conv_id = extract_conversation_id(sample_id)

        source_name, dialogue_history = pick_best_source(
            sample=sample,
            conv_id=conv_id,
            train_lookup=train_lookup,
            test_lookup=test_lookup,
            valid_lookup=valid_lookup,
        )

        updated = dict(sample)
        updated["dialogue_history"] = dialogue_history
        processed_val.append(updated)
        source_counter[source_name] += 1

    MECEC_VAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROCESSED_VAL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 开始写出原始 val 和处理后的 processed val
    MECEC_VAL_PATH.write_text(json.dumps(val_data, ensure_ascii=False, indent=2), encoding="utf-8")
    PROCESSED_VAL_PATH.write_text(json.dumps(processed_val, ensure_ascii=False, indent=2), encoding="utf-8")

    # 开始生成检查报告，方便人工确认匹配质量
    mismatches, match_rate = validate_samples(processed_val)

    print("=" * 80)
    print("VAL DATASET PREPARATION REPORT")
    print("=" * 80)
    print(f"Train total: {len(train_data)}")
    print(f"Val split ratio: {split_ratio:.2%}")
    print(f"Val total: {len(val_data)}")
    print(f"Source usage: {dict(source_counter)}")
    print(f"Validation mismatches: {len(mismatches)}")
    print(f"Validation match rate: {match_rate:.2f}%")
    print(f"Saved: {MECEC_VAL_PATH}")
    print(f"Saved: {PROCESSED_VAL_PATH}")

    if mismatches:
        print("\nMismatched sample ids (top 20):")
        for sample_id in mismatches[:20]:
            print(f"  {sample_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare MECEC val split and processed val data")
    parser.add_argument("--split-ratio", type=float, default=0.1, help="Validation split ratio from train.json")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible split")
    args = parser.parse_args()

    process_val_data(split_ratio=args.split_ratio, seed=args.seed)
