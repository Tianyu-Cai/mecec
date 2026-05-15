from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from json_io import load_json_list, merge_predictions, records_to_submission, write_json
from ollama_client import OllamaClient
from project_paths import (
    MECEC_INFERENCE_LOG_PATH,
    build_submission_path,
    TEST_CHECKPOINT_PATH,
    TEST_INPUT_PATH,
    TEST_PARTIAL_PATH,
    TEST_PREDICTION_PATH,
    TRAIN_PATH as PROJECT_TRAIN_PATH,
    ensure_project_dirs,
)

"""
模块：mecec_inference.py
功能：MECEC 任务的推理核心实现。
主要职责：
- 加载输入样本（test/val），并从训练集中检索 few-shot 示例；
- 构建 prompt 并调用 Ollama 接口获取模型输出；
- 支持断点续跑（checkpoint）和中间结果保存；
- 合并并写出预测结果，同时额外生成 submission 格式文件。

说明：此处为代码级中文注释，便于团队成员快速理解模块结构和职责，
      不会修改原有逻辑或行为。
"""

ROOT = Path(__file__).resolve().parents[1]
ensure_project_dirs()

TEST_PATH = TEST_INPUT_PATH
TRAIN_PATH = PROJECT_TRAIN_PATH
OUTPUT_PATH = TEST_PREDICTION_PATH
CHECKPOINT_PATH = TEST_CHECKPOINT_PATH
PARTIAL_OUTPUT_PATH = TEST_PARTIAL_PATH

DEFAULT_OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://192.168.123.2:11434")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:122b")
DEFAULT_REQUEST_TIMEOUT = int(os.getenv("OLLAMA_REQUEST_TIMEOUT", "600"))
DEFAULT_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "5120"))  # 最大上下文
DEFAULT_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "64"))
DEFAULT_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.2"))
DEFAULT_TOP_P = float(os.getenv("OLLAMA_TOP_P", "0.9"))
DEFAULT_RETRY_TIMES = int(os.getenv("OLLAMA_RETRY_TIMES", "2"))
DEFAULT_RETRY_INTERVAL = int(os.getenv("OLLAMA_RETRY_INTERVAL", "5"))
DEFAULT_EXAMPLE_K = int(os.getenv("MECEC_EXAMPLE_K", "2"))
DEFAULT_SLEEP_BETWEEN_CALLS = float(os.getenv("OLLAMA_SLEEP_BETWEEN_CALLS", "0.2"))
DEFAULT_CONTEXT_CHAR_LIMIT = int(os.getenv("MECEC_CONTEXT_CHAR_LIMIT", "3000"))
DEFAULT_EXAMPLE_CHAR_LIMIT = int(os.getenv("MECEC_EXAMPLE_CHAR_LIMIT", "3000"))
DEFAULT_SAVE_EVERY = int(os.getenv("MECEC_SAVE_EVERY", "10"))

GENERIC_FALLBACK = "The emotion is expressed due to the situation described in the dialogue."

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(MECEC_INFERENCE_LOG_PATH, encoding="utf-8")],
)
logger = logging.getLogger("mecec_inference")

TOKEN_RE = re.compile(r"[a-z']+")
SPACE_RE = re.compile(r"\s+")
LEADING_LABEL_RE = re.compile(r"^(?:output|label|explanation)\s*:\s*", re.IGNORECASE)


@dataclass(frozen=True)
class Example:
    id: str
    emotion: str
    target_utterance: str
    dialogue_history: str
    gpt_label: str
    target_tokens: frozenset[str]
    history_tokens: frozenset[str]


@dataclass(frozen=True)
class Sample:
    id: str
    video: str
    emotion: str
    target_utterance: str
    dialogue_history: str
    gpt_label: str


def load_json(path: Path) -> list[dict]:
    return load_json_list(path)


def normalize_text(text: str) -> str:
    text = text.lower()
    text = SPACE_RE.sub(" ", text).strip()
    return text


def tokenize(text: str) -> frozenset[str]:
    tokens = {token for token in TOKEN_RE.findall(normalize_text(text)) if len(token) > 2}
    return frozenset(tokens)


def shorten_text(text: str, max_chars: int) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]


def extract_target_content(target_utterance: str) -> str:
    if ":" in target_utterance:
        return target_utterance.split(":", 1)[1].strip()
    return target_utterance.strip()


def clean_generated_label(text: str) -> str:
    text = text.strip().strip('"').strip("'")
    text = LEADING_LABEL_RE.sub("", text)
    text = SPACE_RE.sub(" ", text).strip()
    if not text:
        return GENERIC_FALLBACK
    if text.endswith(("-", ":")):
        text = text.rstrip("-: ").strip()
    return text or GENERIC_FALLBACK


class ExampleBank:
    def __init__(self, train_path: Path):
        self.examples = self._load_examples(train_path)
        self.by_emotion: dict[str, list[Example]] = {}
        for example in self.examples:
            self.by_emotion.setdefault(example.emotion, []).append(example)

    def _load_examples(self, train_path: Path) -> list[Example]:
        raw = load_json(train_path)
        examples: list[Example] = []
        for sample in raw:
            gpt_label = str(sample.get("gpt_label", "")).strip()
            if not gpt_label:
                continue
            target_utterance = str(sample.get("target_utterance", "")).strip()
            dialogue_history = str(sample.get("dialogue_history", "")).strip()
            examples.append(
                Example(
                    id=str(sample.get("id", "")),
                    emotion=str(sample.get("emotion", "")).strip().lower(),
                    target_utterance=target_utterance,
                    dialogue_history=dialogue_history,
                    gpt_label=gpt_label,
                    target_tokens=tokenize(target_utterance),
                    history_tokens=tokenize(dialogue_history),
                )
            )
        return examples

    @staticmethod
    def _score(query_target_tokens: frozenset[str], query_history_tokens: frozenset[str], candidate: Example) -> float:
        target_overlap = len(query_target_tokens & candidate.target_tokens)
        history_overlap = len(query_history_tokens & candidate.history_tokens)
        label_bonus = 0.3 if not candidate.gpt_label.startswith(GENERIC_FALLBACK) else 0.0
        return (target_overlap * 2.0) + history_overlap + label_bonus

    def select_examples(self, sample: Sample, k: int = 2) -> list[Example]:
        query_target_tokens = tokenize(extract_target_content(sample.target_utterance))
        query_history_tokens = tokenize(sample.dialogue_history)

        candidates = self.by_emotion.get(sample.emotion, self.examples)
        scored = sorted(
            candidates,
            key=lambda candidate: self._score(query_target_tokens, query_history_tokens, candidate),
            reverse=True,
        )

        chosen: list[Example] = []
        chosen_ids: set[str] = set()
        for candidate in scored:
            if candidate.id == sample.id or candidate.id in chosen_ids:
                continue
            chosen.append(candidate)
            chosen_ids.add(candidate.id)
            if len(chosen) >= k:
                break

        if len(chosen) < k:
            for candidate in self.examples:
                if candidate.id == sample.id or candidate.id in chosen_ids:
                    continue
                chosen.append(candidate)
                chosen_ids.add(candidate.id)
                if len(chosen) >= k:
                    break

        return chosen


class InferenceRunner:
    def __init__(
        self,
        ollama_host: str,
        model: str,
        timeout: int,
        num_ctx: int,
        num_predict: int,
        temperature: float,
        top_p: float,
        retry_times: int,
        retry_interval: int,
        context_char_limit: int,
        example_char_limit: int,
        example_k: int,
        save_every: int,
        sleep_between_calls: float,
        in_place: bool,
        input_path: Path = TEST_PATH,
        train_path: Path = TRAIN_PATH,
        output_path: Path = OUTPUT_PATH,
        checkpoint_path: Path = CHECKPOINT_PATH,
        partial_output_path: Path = PARTIAL_OUTPUT_PATH,
        resume: bool = True,
        clear_input_labels: bool = False,
        auto_evaluate: bool = False,
    ):
        self.input_path = input_path
        self.train_path = train_path
        self.output_path = output_path
        self.checkpoint_path = checkpoint_path
        self.partial_output_path = partial_output_path
        self.resume = resume
        self.clear_input_labels = clear_input_labels
        self.auto_evaluate = auto_evaluate
        self.bank = ExampleBank(self.train_path)        # shot 池
        self.client = OllamaClient(ollama_host, model, timeout)
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.temperature = temperature
        self.top_p = top_p
        self.retry_times = retry_times
        self.retry_interval = retry_interval
        self.context_char_limit = context_char_limit
        self.example_char_limit = example_char_limit
        self.example_k = max(1, example_k)
        self.save_every = save_every
        self.sleep_between_calls = max(0.0, sleep_between_calls)
        self.in_place = in_place
        self.samples = self._load_samples()
        self.results_by_id = self._load_checkpoint()
        self.processed_ids = set(self.results_by_id)

    def _load_samples(self) -> list[Sample]:
        # 开始加载当前 split 的输入样本
        raw = load_json(self.input_path)
        samples: list[Sample] = []
        for item in raw:
            source_label = str(item.get("gpt_label", "")).strip()
            if self.clear_input_labels:
                source_label = ""
            samples.append(
                Sample(
                    id=str(item.get("id", "")),
                    video=str(item.get("video", "")),
                    emotion=str(item.get("emotion", "")).strip().lower(),
                    target_utterance=str(item.get("target_utterance", "")).strip(),
                    dialogue_history=str(item.get("dialogue_history", "")).strip(),
                    gpt_label=source_label,
                )
            )
        return samples

    def _load_checkpoint(self) -> dict[str, str]:
        if not self.resume:
            return {}
        if not self.checkpoint_path.exists():
            return {}
        try:
            # 开始读取断点，便于继续上一次未完成的推理
            checkpoint = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
            results = checkpoint.get("results", [])
            loaded: dict[str, str] = {}
            for item in results:
                sample_id = str(item.get("id", ""))
                label = str(item.get("gpt_label", ""))
                if sample_id:
                    loaded[sample_id] = label
            logger.info("Loaded checkpoint with %d completed samples", len(loaded))
            return loaded
        except Exception as exc:
            logger.warning("Failed to load checkpoint: %s", exc)
            return {}

    def _save_checkpoint(self) -> None:
        # 开始保存中间结果，保证断点续跑可用
        results = [{"id": sample_id, "gpt_label": label} for sample_id, label in self.results_by_id.items()]
        checkpoint = {
            "timestamp": time.time(),
            "processed_count": len(results),
            "results": results,
        }
        write_json(self.checkpoint_path, checkpoint)
        write_json(self.partial_output_path, results)

    def _merge_and_write_output(self) -> list[dict]:
        # 开始合并预测结果，并同时写出原始结果与 submission 格式文件
        merged = merge_predictions(
            [
                {
                    "id": sample.id,
                    "video": sample.video,
                    "emotion": sample.emotion,
                    "target_utterance": sample.target_utterance,
                    "dialogue_history": sample.dialogue_history,
                    "gpt_label": sample.gpt_label,
                }
                for sample in self.samples
            ],
            self.results_by_id,
        )
        target_path = self.input_path if self.in_place else self.output_path
        write_json(target_path, merged)
        submission_path = build_submission_path(self.output_path)
        write_json(submission_path, records_to_submission(merged))
        logger.info("Saved output to %s", target_path)
        logger.info("Saved submission to %s", submission_path)
        return merged

    def _run_auto_evaluation(self, merged: list[dict]) -> None:
        if not self.auto_evaluate:
            return

        try:
            from evaluate_val_metrics import evaluate_records
        except Exception as exc:
            logger.warning("Auto evaluation skipped because evaluate_val_metrics could not be imported: %s", exc)
            return

        try:
            # 开始自动评估 val 结果，优先计算 ROUGE + BERTScore
            gold_records = load_json(self.input_path)
            metrics = evaluate_records(
                gold_records=gold_records,
                pred_records=merged,
                label_field="gpt_label",
                skip_bertscore=False,
                rescale=False,
                bert_model="H:\\model\\bert-base-uncased",
                batch_size=16,
                device="cuda:0",
                local_files_only=True,
            )
        except Exception as exc:
            logger.warning("Auto evaluation with BERTScore failed, retrying ROUGE only: %s", exc)
            try:
                # BERTScore 不可用时，自动降级为只算 ROUGE
                gold_records = load_json(self.input_path)
                metrics = evaluate_records(
                    gold_records=gold_records,
                    pred_records=merged,
                    label_field="gpt_label",
                    skip_bertscore=True,
                    rescale=False,
                    bert_model=None,
                    batch_size=16,
                    device="cuda:0",
                    local_files_only=False,
                )
            except Exception as fallback_exc:
                logger.warning("Auto evaluation failed completely: %s", fallback_exc)
                return

        logger.info(
            "Auto val evaluation done: 测试样本数=%s, ROUGE-1=%.4f, ROUGE-2=%.4f, ROUGE-L=%.4f%s",
            metrics["evaluated_samples"],
            metrics["rouge1_f1"],
            metrics["rouge2_f1"],
            metrics["rougeL_f1"],
            "" if metrics["bert_f1"] is None else f", BERTScore={metrics['bert_f1']:.4f}",
        )

    def _build_system_prompt(self) -> str:
        return (
            "You are writing gold-standard multimodal emotion cause explanation in conversation annotations."
            "For each example, generate one concise English sentence explaining the most likely cause of the target utterance’s emotion, based on the dialogue context."
            "The explanation should identify the concrete conversational trigger, event, remark, misunderstanding, conflict, joke, surprise, disappointment, or social interaction that caused the target speaker’s reaction. If the cause is not explicit, give the most conservative plausible explanation supported by the context."
            "Keep the style short, direct, and annotation-like. Prefer one sentence under 30 words. Avoid generic explanations such as “because of the situation” or “because of what happened.” Avoid simply paraphrasing the target utterance. Do not mention the task, the model, the dataset, or the emotion label unless necessary. Do not include reasoning steps, bullet points, hedging, or alternative causes. Do not add unsupported visual, audio, or background details."
            "Output only the final label text."
        )

    def _build_user_prompt(self, sample: Sample, examples: list[Example]) -> str:
        history = shorten_text(sample.dialogue_history, self.context_char_limit)
        
        blocks = []
        blocks.append("Reference examples:")
        for idx, example in enumerate(examples, 1):
            example_history = shorten_text(example.dialogue_history, self.example_char_limit)
            blocks.append(
                f"Example {idx}\n"
                f"Dialogue history: {example_history}\n"
                f"Target utterance: {example.target_utterance}\n"
                f"Emotion: {example.emotion}\n"
                f"Label: {example.gpt_label}"
            )

        blocks.append(
            "Now write the label for this sample:\n"
            f"Dialogue history: {history}\n"
            f"Target utterance: {sample.target_utterance}\n"
            f"Emotion: {sample.emotion}\n"
            "Label:"
        )

        return "\n\n".join(blocks)

    def _call_model(self, sample: Sample, examples: list[Example]) -> str:
        messages = [
            {"role": "system", "content": self._build_system_prompt()},
            {"role": "user", "content": self._build_user_prompt(sample, examples)},
        ]

        last_error: Exception | None = None
        for attempt in range(self.retry_times + 1):
            try:
                raw = self.client.chat(
                    messages=messages,
                    num_ctx=self.num_ctx,
                    num_predict=self.num_predict,
                    temperature=self.temperature,
                    top_p=self.top_p,
                )
                if not raw:
                    raise ValueError("Empty response from Ollama")
                return clean_generated_label(raw)
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Sample %s failed on attempt %d/%d: %s",
                    sample.id,
                    attempt + 1,
                    self.retry_times + 1,
                    exc,
                )
                if attempt < self.retry_times:
                    time.sleep(self.retry_interval)

        raise RuntimeError(f"Failed to generate label for {sample.id}: {last_error}")

    def run(self, sample_id: str | None, limit: int | None, dry_run: bool) -> None:
        to_process = self.samples
        if sample_id:
            to_process = [sample for sample in to_process if sample.id == sample_id]
            if not to_process:
                raise KeyError(f"Sample id not found: {sample_id}")
        if limit is not None:
            to_process = to_process[:limit]

        logger.info("Total samples selected: %d", len(to_process))
        logger.info("Already completed: %d", len(self.processed_ids))

        if dry_run:
            # 开始打印 prompt 预览，便于调试不发请求
            sample = to_process[0]
            examples = self.bank.select_examples(sample, k=self.example_k)
            print(self._build_system_prompt())
            print("\n" + "=" * 80 + "\n")
            print(self._build_user_prompt(sample, examples))
            return

        processed_now = 0
        start_time = time.time()

        # 开始正式推理流程
        for sample in to_process:
            if sample.id in self.processed_ids:
                logger.info("Skipping already processed sample %s", sample.id)
                continue

            examples = self.bank.select_examples(sample, k=self.example_k)  # 从池子里找K个shot
            label = self._call_model(sample, examples)  # 调用LLM进行few shot推理
            self.results_by_id[sample.id] = label
            self.processed_ids.add(sample.id)
            processed_now += 1

            logger.info("Processed %s -> %s", sample.id, label[:120])

            if processed_now % self.save_every == 0:
                self._save_checkpoint()
                logger.info("Checkpoint saved after %d new samples", processed_now)

            time.sleep(self.sleep_between_calls)

        self._save_checkpoint()
        merged = self._merge_and_write_output()

        # 推理完成后，如果是 val，就顺手跑一遍自动评估
        if self.auto_evaluate:
            self._run_auto_evaluation(merged)

        elapsed = time.time() - start_time
        logger.info("Finished %d new samples in %.2f minutes", processed_now, elapsed / 60)
        logger.info("Completed samples in output: %d / %d", len(self.results_by_id), len(self.samples))

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MECEC LLM inference runner")
    parser.add_argument("--sample-id", type=str, default=None, help="Process only one sample id")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N selected samples")
    parser.add_argument("--resume", action="store_true", default=True, help="Resume from checkpoint")
    parser.add_argument("--no-resume", action="store_false", dest="resume", help="Ignore checkpoint and restart")
    parser.add_argument("--dry-run", action="store_true", help="Print the prompt for inspection and exit")
    parser.add_argument("--in-place", action="store_true", help="Write output back to data/MECEC/processed/test.json")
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
    parser.add_argument("--save-every", type=int, default=DEFAULT_SAVE_EVERY, help="Checkpoint interval in new samples")
    parser.add_argument("--example-k", type=int, default=DEFAULT_EXAMPLE_K, help="Number of few-shot examples")
    parser.add_argument("--sleep-between-calls", type=float, default=DEFAULT_SLEEP_BETWEEN_CALLS, help="Sleep time between requests")
    parser.add_argument("--input-path", type=Path, default=TEST_PATH, help="Input dataset path")
    parser.add_argument("--train-path", type=Path, default=TRAIN_PATH, help="Reference train dataset path")
    parser.add_argument("--output-path", type=Path, default=OUTPUT_PATH, help="Output dataset path")
    parser.add_argument("--checkpoint-path", type=Path, default=CHECKPOINT_PATH, help="Checkpoint file path")
    parser.add_argument("--partial-output-path", type=Path, default=PARTIAL_OUTPUT_PATH, help="Partial output file path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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
        input_path=args.input_path,
        train_path=args.train_path,
        output_path=args.output_path,
        checkpoint_path=args.checkpoint_path,
        partial_output_path=args.partial_output_path,
        resume=args.resume,
        clear_input_labels=False,
    )
    runner.run(sample_id=args.sample_id, limit=args.limit, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
