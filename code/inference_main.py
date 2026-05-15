from __future__ import annotations

import argparse
from pathlib import Path

from inference_config import get_dataset_config
from mecec_inference import (
    DEFAULT_CONTEXT_CHAR_LIMIT,
    DEFAULT_EXAMPLE_CHAR_LIMIT,
    DEFAULT_EXAMPLE_K,
    DEFAULT_MODEL,
    DEFAULT_NUM_CTX,
    DEFAULT_NUM_PREDICT,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_REQUEST_TIMEOUT,
    DEFAULT_RETRY_INTERVAL,
    DEFAULT_RETRY_TIMES,
    DEFAULT_SAVE_EVERY,
    DEFAULT_SLEEP_BETWEEN_CALLS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    InferenceRunner,
)
from project_paths import ensure_project_dirs

"""
模块：inference_main.py
功能：统一的推理入口，支持通过 `--split test|val` 在测试集与验证集之间切换。
主要职责：
- 解析通用的命令行参数（模型、超参、路径覆盖等）；
- 根据 split 加载对应的数据与 checkpoint 配置；
- 初始化 `InferenceRunner` 并启动推理流程；

说明：该文件是对原有 `mecec_inference.py` 的包装入口，便于统一管理运行参数与输出目录。
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MECEC inference entry point for test/val splits")
    parser.add_argument("--split", choices=("test", "val"), default="test", help="Dataset split to run")
    parser.add_argument("--sample-id", type=str, default=None, help="Process only one sample id")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N selected samples")
    parser.add_argument("--resume", action="store_true", default=True, help="Resume from checkpoint")
    parser.add_argument("--no-resume", action="store_false", dest="resume", help="Ignore checkpoint and restart")
    parser.add_argument("--dry-run", action="store_true", help="Print prompt and exit")
    parser.add_argument("--in-place", action="store_true", help="Write predictions back to the input file")
    parser.add_argument("--host", type=str, default=DEFAULT_OLLAMA_HOST, help="Ollama host URL")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Ollama model name")
    parser.add_argument("--timeout", type=int, default=DEFAULT_REQUEST_TIMEOUT, help="Request timeout in seconds")
    parser.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX, help="Ollama num_ctx")
    parser.add_argument("--num-predict", type=int, default=DEFAULT_NUM_PREDICT, help="Ollama num_predict")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=DEFAULT_TOP_P, help="Top-p sampling")
    parser.add_argument("--retry-times", type=int, default=DEFAULT_RETRY_TIMES, help="Retry count")
    parser.add_argument("--retry-interval", type=int, default=DEFAULT_RETRY_INTERVAL, help="Retry interval in seconds")
    parser.add_argument("--context-char-limit", type=int, default=DEFAULT_CONTEXT_CHAR_LIMIT, help="Dialogue history character limit")
    parser.add_argument("--example-char-limit", type=int, default=DEFAULT_EXAMPLE_CHAR_LIMIT, help="Example dialogue history character limit")
    parser.add_argument("--example-k", type=int, default=DEFAULT_EXAMPLE_K, help="Number of few-shot examples")
    parser.add_argument("--save-every", type=int, default=DEFAULT_SAVE_EVERY, help="Checkpoint interval in new samples")
    parser.add_argument("--sleep-between-calls", type=float, default=DEFAULT_SLEEP_BETWEEN_CALLS, help="Sleep time between requests")
    parser.add_argument("--input-path", type=Path, default=None, help="Override the split input path")
    parser.add_argument("--train-path", type=Path, default=None, help="Override the training reference path")
    parser.add_argument("--output-path", type=Path, default=None, help="Override the output path")
    parser.add_argument("--checkpoint-path", type=Path, default=None, help="Override the checkpoint path")
    parser.add_argument("--partial-output-path", type=Path, default=None, help="Override the partial output path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    ensure_project_dirs()
    args = parse_args(argv)
    # 根据 split 选择对应的数据、checkpoint 和输出位置
    config = get_dataset_config(args.split)

    # 构建推理执行器并把命令行参数传进去
    runner = InferenceRunner(
        ollama_host=args.host,
        model=args.model,
        timeout=args.timeout,
        num_ctx=args.num_ctx,
        num_predict=args.num_predict,
        temperature=args.temperature,
        top_p=args.top_p,
        retry_times=args.retry_times,
        retry_interval=args.retry_interval,
        context_char_limit=args.context_char_limit,
        example_char_limit=args.example_char_limit,
        example_k=args.example_k,
        save_every=args.save_every,
        sleep_between_calls=args.sleep_between_calls,
        in_place=args.in_place,
        input_path=args.input_path or config.input_path,
        train_path=args.train_path or config.train_path,
        output_path=args.output_path or config.output_path,
        checkpoint_path=args.checkpoint_path or config.checkpoint_path,
        partial_output_path=args.partial_output_path or config.partial_output_path,
        resume=args.resume,
        clear_input_labels=config.clear_input_labels,
        auto_evaluate=config.auto_evaluate,
    )
    # 开始执行推理或 dry-run
    runner.run(sample_id=args.sample_id, limit=args.limit, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
