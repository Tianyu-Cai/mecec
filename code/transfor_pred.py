from __future__ import annotations

import argparse
from pathlib import Path

from json_io import load_json_list, records_to_submission, write_json
from project_paths import TEST_PREDICTION_PATH, build_submission_path, ensure_project_dirs

ensure_project_dirs()


DEFAULT_INPUT = TEST_PREDICTION_PATH
DEFAULT_OUTPUT = build_submission_path(DEFAULT_INPUT)

"""
模块：transfor_pred.py
功能：将 `output/result/test_pred.json`（或指定路径）转换为评测/提交需要的 `submission.json` 格式。
说明：该脚本用于兼容旧流程或一次性批量转换，重构后主流程通常会直接写出 submission.json。
"""


def normalize_id(raw_id: str) -> str:
	if raw_id.startswith("test_"):
		return raw_id[len("test_") :]
	return raw_id


def convert_records(records: list[dict]) -> list[dict]:
	# 开始把原始预测结果转换成 submission 标准格式
	converted: list[dict] = []
	for item in records:
		sample_id = normalize_id(str(item.get("id", "")).strip())
		prediction = str(item.get("gpt_label", "")).strip()
		if not sample_id:
			continue
		converted.append({"id": sample_id, "prediction": prediction})
	return converted


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Convert test_pred.json to submission.json format")
	parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input prediction json path")
	parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output submission json path")
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	# 开始读取预测文件并写出 submission
	data = load_json_list(args.input)
	converted = convert_records(data)

	write_json(args.output, converted)

	print(f"Converted {len(converted)} records")
	print(f"Saved to: {args.output}")


if __name__ == "__main__":
	main()
