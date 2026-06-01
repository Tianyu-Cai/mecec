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
GENERIC_LABEL_PATTERNS = (
    "situation described in the dialogue",
    "due to the situation",
)
BAD_ENCODING_MARKERS = ("â", "", "�")
MIN_EXAMPLE_LABEL_WORDS = int(os.getenv("MECEC_MIN_EXAMPLE_LABEL_WORDS", "5"))
MAX_EXAMPLE_LABEL_WORDS = int(os.getenv("MECEC_MAX_EXAMPLE_LABEL_WORDS", "30"))
# 修改目的：为 val-1013 的短标签风格实验提供长度阈值。
# 功能说明：短风格 shot 只选高质量且词数不超过该阈值的 label，用于约束模型输出更短、更贴近 gold。
MAX_SHORT_STYLE_LABEL_WORDS = int(os.getenv("MECEC_SHORT_STYLE_LABEL_WORDS", "16"))
# 修改目的：为第三步 local context query 检索实验提供窗口大小配置。
# 功能说明：该参数只影响 few-shot 检索打分，不改变最终发送给模型的 prompt 上下文格式。
LOCAL_CONTEXT_WINDOW = int(os.getenv("MECEC_LOCAL_CONTEXT_WINDOW", "4"))
# 修改目的：为无法定位目标话语的样本提供稳定兜底检索上下文长度。
# 功能说明：当 dialogue_history 不是多行格式或找不到 target 时，仅用尾部局部文本做检索 query，减少远处噪声。
LOCAL_CONTEXT_FALLBACK_CHARS = int(os.getenv("MECEC_LOCAL_CONTEXT_FALLBACK_CHARS", "1200"))
# 软过滤配置：通用模板不再删除，而是作为低优先级候选，兼顾自动指标中的通用 gold 风格。
GENERIC_LABEL_SCORE_PENALTY = float(os.getenv("MECEC_GENERIC_LABEL_SCORE_PENALTY", "1.5"))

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
    # 标记 shot 是否为高质量解释；通用模板会保留，但在检索排序中降权。
    is_high_quality: bool
    target_tokens: frozenset[str]
    history_tokens: frozenset[str]
    # 修改目的：保存训练样例的局部上下文 tokens，用于第三步 local context query 检索。
    # 功能说明：检索时让 query 局部上下文与 candidate 局部上下文对齐，减少长 history 中远处无关词的干扰。
    local_history_tokens: frozenset[str]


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


# 函数作用：规范化话语文本，供 local context query 定位 target 所在行。
def normalize_utterance_for_match(text: str) -> str:
    return SPACE_RE.sub(" ", text.strip().lower())


# 修改目的：构建第三步 local context query 检索使用的局部上下文。
# 功能说明：只抽取 target 前后若干句作为 shot 检索依据；不改变最终 prompt 中展示给模型的完整上下文格式。
def build_local_context_query(dialogue_history: str, target_utterance: str) -> str:
    lines = [line.strip() for line in dialogue_history.splitlines() if line.strip()]
    if not lines:
        return shorten_text(dialogue_history, LOCAL_CONTEXT_FALLBACK_CHARS)

    target_norm = normalize_utterance_for_match(target_utterance)
    target_content_norm = normalize_utterance_for_match(extract_target_content(target_utterance))
    matched_index: int | None = None

    for index, line in enumerate(lines):
        line_norm = normalize_utterance_for_match(line)
        line_content_norm = normalize_utterance_for_match(extract_target_content(line))
        if line_norm == target_norm or (target_content_norm and line_content_norm == target_content_norm):
            matched_index = index

    if matched_index is None:
        return shorten_text(dialogue_history, LOCAL_CONTEXT_FALLBACK_CHARS)

    start = max(0, matched_index - LOCAL_CONTEXT_WINDOW)
    end = min(len(lines), matched_index + LOCAL_CONTEXT_WINDOW + 1)
    return "\n".join(lines[start:end])


def clean_generated_label(text: str) -> str:
    text = text.strip().strip('"').strip("'")
    text = LEADING_LABEL_RE.sub("", text)
    text = SPACE_RE.sub(" ", text).strip()
    if not text:
        return GENERIC_FALLBACK
    if text.endswith(("-", ":")):
        text = text.rstrip("-: ").strip()
    return text or GENERIC_FALLBACK

# 函数作用：统一 label 空白符，避免过滤和 prompt 中混入不规则换行或连续空格。
def normalize_label(label: str) -> str:
    return SPACE_RE.sub(" ", label.strip())


# 函数作用：统计 label 的英文词数，供质量过滤和短风格 shot 筛选共同复用。
def count_label_words(label: str) -> int:
    return len(TOKEN_RE.findall(normalize_label(label).lower()))


# 函数作用：识别通用模板 label；这类 shot 会保留，但在排序中降低优先级。
def is_generic_example_label(label: str) -> bool:
    normalized = normalize_label(label).lower()
    return any(pattern in normalized for pattern in GENERIC_LABEL_PATTERNS)


# 函数作用：判断 label 是否可作为 few-shot 候选；空标签、乱码和异常长度会被过滤。
def is_usable_example_label(label: str) -> bool:
    label = normalize_label(label)
    label = SPACE_RE.sub(" ", label.strip())
    if not label:
        return False

    normalized = label.lower()
    if any(marker in label for marker in BAD_ENCODING_MARKERS):
        return False

    word_count = count_label_words(normalized)
    if word_count < MIN_EXAMPLE_LABEL_WORDS or word_count > MAX_EXAMPLE_LABEL_WORDS:
        return False

    return True


# 函数作用：判断 label 是否为高质量 shot；高质量 shot 会优先进入 prompt。
def is_quality_example_label(label: str) -> bool:
    return is_usable_example_label(label) and not is_generic_example_label(label)


# 函数作用：判断 label 是否适合作为短风格 shot；要求高质量且长度接近 val-1013 的短具体解释。
def is_short_style_example_label(label: str) -> bool:
    return is_quality_example_label(label) and count_label_words(label) <= MAX_SHORT_STYLE_LABEL_WORDS


class ExampleBank:
    def __init__(self, train_path: Path):
        self.examples = self._load_examples(train_path)
        self.by_emotion: dict[str, list[Example]] = {}
        self.high_quality_examples = [example for example in self.examples if example.is_high_quality]
        self.generic_examples = [example for example in self.examples if not example.is_high_quality]
        # 修改目的：为 val-1013 的 concrete + short-style shot 组合实验建立短标签高质量示例池。
        # 功能说明：这些示例必须是具体解释且长度较短，用作第二个 shot 来约束模型输出更短、更贴近 gold。
        self.short_style_examples = [
            example for example in self.high_quality_examples if is_short_style_example_label(example.gpt_label)
        ]
        self.high_quality_by_emotion: dict[str, list[Example]] = {}
        self.generic_by_emotion: dict[str, list[Example]] = {}
        self.short_style_by_emotion: dict[str, list[Example]] = {}
        for example in self.examples:
            self.by_emotion.setdefault(example.emotion, []).append(example)
            # 按 emotion 拆分高质量 shot 和通用模板 shot，便于软过滤分阶段召回。
            if example.is_high_quality:
                self.high_quality_by_emotion.setdefault(example.emotion, []).append(example)
                if is_short_style_example_label(example.gpt_label):
                    self.short_style_by_emotion.setdefault(example.emotion, []).append(example)
            else:
                self.generic_by_emotion.setdefault(example.emotion, []).append(example)
        # 修改目的：记录短风格 shot 池规模，便于确认 concrete + short-style 实验配置是否生效。
        # 功能说明：如果该数量异常偏低，需要调大 MECEC_SHORT_STYLE_LABEL_WORDS 或回退普通 k=2 策略。
        logger.info(
            "Short-style few-shot pool ready: total=%d, emotions=%s, max_words=%d",
            len(self.short_style_examples),
            {emotion: len(items) for emotion, items in sorted(self.short_style_by_emotion.items())},
            MAX_SHORT_STYLE_LABEL_WORDS,
        )

    def _load_examples(self, train_path: Path) -> list[Example]:
        raw = load_json(train_path)
        examples: list[Example] = []
        skipped_low_quality = 0
        kept_generic = 0
        for sample in raw:
            gpt_label = normalize_label(str(sample.get("gpt_label", "")))
            # 只过滤不可用 label；通用模板作为低优先级 shot 保留下来用于风格对齐。
            if not is_usable_example_label(gpt_label):
                skipped_low_quality += 1
                continue
            is_high_quality = is_quality_example_label(gpt_label)
            if not is_high_quality:
                kept_generic += 1
            target_utterance = str(sample.get("target_utterance", "")).strip()
            dialogue_history = str(sample.get("dialogue_history", "")).strip()
            examples.append(
                Example(
                    id=str(sample.get("id", "")),
                    emotion=str(sample.get("emotion", "")).strip().lower(),
                    target_utterance=target_utterance,
                    dialogue_history=dialogue_history,
                    gpt_label=gpt_label,
                    is_high_quality=is_high_quality,
                    target_tokens=tokenize(target_utterance),
                    history_tokens=tokenize(dialogue_history),
                    local_history_tokens=tokenize(build_local_context_query(dialogue_history, target_utterance)),
                )
            )
        logger.info(
            "Loaded %d usable few-shot examples from %s; high-quality=%d, generic=%d, skipped=%d",
            len(examples),
            train_path,
            len(examples) - kept_generic,
            kept_generic,
            skipped_low_quality,
        )
        return examples

    @staticmethod
    def _score(query_target_tokens: frozenset[str], query_history_tokens: frozenset[str], candidate: Example) -> float:
        target_overlap = len(query_target_tokens & candidate.target_tokens)
        # 修改目的：第三步 local context query 检索只比较目标附近上下文，而不是整段 history。
        # 功能说明：候选样例也使用局部上下文 tokens，可降低远处人物名、场景词对 shot 排序的噪声。
        history_overlap = len(query_history_tokens & candidate.local_history_tokens)
        # 高质量 shot 轻微加分，通用模板 shot 降权，避免 prompt 被泛化标签主导。
        label_bonus = 0.3 if candidate.is_high_quality else -GENERIC_LABEL_SCORE_PENALTY
        return (target_overlap * 2.0) + history_overlap + label_bonus

    # 函数作用：按当前样本与候选 shot 的词面重合度排序，是 few-shot 检索的核心排序函数。
    def _rank_examples(
        self,
        candidates: list[Example],
        query_target_tokens: frozenset[str],
        query_history_tokens: frozenset[str],
    ) -> list[Example]:
        return sorted(
            candidates,
            key=lambda candidate: self._score(query_target_tokens, query_history_tokens, candidate),
            reverse=True,
        )

    # 函数作用：从一批候选 shot 中按排序结果补足 chosen，并避免当前样本和重复样本。
    def _append_ranked_examples(
        self,
        chosen: list[Example],
        chosen_ids: set[str],
        candidates: list[Example],
        sample_id: str,
        k: int,
        query_target_tokens: frozenset[str],
        query_history_tokens: frozenset[str],
    ) -> None:
        for candidate in self._rank_examples(candidates, query_target_tokens, query_history_tokens):
            if candidate.id == sample_id or candidate.id in chosen_ids:
                continue
            chosen.append(candidate)
            chosen_ids.add(candidate.id)
            if len(chosen) >= k:
                break

    # 函数作用：为当前样本选择 few-shot 示例，采用“高质量优先、通用模板兜底”的软过滤策略。
    def select_examples(self, sample: Sample, k: int = 2) -> list[Example]:
        query_target_tokens = tokenize(extract_target_content(sample.target_utterance))
        # 修改目的：第三步 local context query 检索只用目标话语附近上下文选 shot。
        # 功能说明：prompt 仍然使用完整 dialogue_history；这里仅改变检索 query，便于独立观察 shot 排序带来的指标变化。
        query_history_tokens = tokenize(build_local_context_query(sample.dialogue_history, sample.target_utterance))

        chosen: list[Example] = []
        chosen_ids: set[str] = set()

        if k == 2:
            # 修改目的：启用 val-1013 的 k=2 concrete + short-style shot 组合实验。
            # 功能说明：第一个 shot 优先负责语义相关性，第二个 shot 优先负责短标签风格约束；
            # 这样既保留具体原因定位，又减少模型生成过长解释的倾向。
            self._append_ranked_examples(
                chosen,
                chosen_ids,
                self.high_quality_by_emotion.get(sample.emotion, []),
                sample.id,
                1,
                query_target_tokens,
                query_history_tokens,
            )

            # 修改目的：同 emotion 的短风格 shot 优先作为第二个示例。
            # 功能说明：避免直接使用 generic shot，改用短而具体的 gold 风格示例贴近 val-1013。
            self._append_ranked_examples(
                chosen,
                chosen_ids,
                self.short_style_by_emotion.get(sample.emotion, []),
                sample.id,
                2,
                query_target_tokens,
                query_history_tokens,
            )

            # 修改目的：当同 emotion 短风格 shot 不足时，从全局短风格池补足第二个示例。
            # 功能说明：保证 k=2 组合策略尽量成立，同时避免因为 emotion 稀疏导致示例不足。
            if len(chosen) < 2:
                self._append_ranked_examples(
                    chosen,
                    chosen_ids,
                    self.short_style_examples,
                    sample.id,
                    2,
                    query_target_tokens,
                    query_history_tokens,
                )

            # 修改目的：如果语义 shot 或短风格 shot 仍不足，再退回高质量池补齐。
            # 功能说明：保持原软过滤策略的稳定性，不让 prompt 示例数量不足。
            if len(chosen) < 2:
                self._append_ranked_examples(
                    chosen,
                    chosen_ids,
                    self.high_quality_examples,
                    sample.id,
                    2,
                    query_target_tokens,
                    query_history_tokens,
                )

            # 修改目的：最后才使用通用模板 shot 兜底。
            # 功能说明：val-1013 的 gold 以具体解释为主，因此 generic shot 只作为极端兜底。
            if len(chosen) < 2:
                self._append_ranked_examples(
                    chosen,
                    chosen_ids,
                    self.generic_examples,
                    sample.id,
                    2,
                    query_target_tokens,
                    query_history_tokens,
                )

            return chosen

        # 第一阶段：优先选择同 emotion 的高质量 shot，保证示例既相关又具体。
        self._append_ranked_examples(
            chosen,
            chosen_ids,
            self.high_quality_by_emotion.get(sample.emotion, []),
            sample.id,
            k,
            query_target_tokens,
            query_history_tokens,
        )

        # 第二阶段：如果同 emotion 高质量 shot 不足，再从全局高质量 shot 中补足。
        if len(chosen) < k:
            self._append_ranked_examples(
                chosen,
                chosen_ids,
                self.high_quality_examples,
                sample.id,
                k,
                query_target_tokens,
                query_history_tokens,
            )

        # 第三阶段：仍不足时才使用同 emotion 的通用模板 shot，用于贴近 val gold 的短模板风格。
        if len(chosen) < k:
            self._append_ranked_examples(
                chosen,
                chosen_ids,
                self.generic_by_emotion.get(sample.emotion, []),
                sample.id,
                k,
                query_target_tokens,
                query_history_tokens,
            )

        # 第四阶段：最后从全局通用模板 shot 兜底，避免极端情况下 prompt 示例不足。
        if len(chosen) < k:
            self._append_ranked_examples(
                chosen,
                chosen_ids,
                self.generic_examples,
                sample.id,
                k,
                query_target_tokens,
                query_history_tokens,
            )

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

    # 修改目的：针对 val-1013 构建 style-skeleton system prompt。
    # 功能说明：val-1013 的 gold 更常见 “The reason he/she was ... was that ...” 句式；
    # 因此在保留 generic-suppressed 约束的基础上，进一步约束输出骨架以提升 ROUGE-L 的长序列重合。
    def _build_system_prompt(self) -> str:
        return (
            "You are writing gold-standard multimodal emotion cause explanation in conversation annotations. "
            "For each example, generate one concise English sentence explaining the most likely cause of the target utterance's emotion, based on the dialogue context. "
            "If the dialogue clearly contains a concrete trigger, identify the event, remark, misunderstanding, conflict, joke, surprise, disappointment, or social interaction that caused the target speaker's reaction. "
            "If the cause is vague or implicit, give the shortest conservative cause supported by nearby dialogue instead of using a generic placeholder. "
            "Keep the style short, direct, and annotation-like. Use one short sentence, preferably 8 to 18 words. "
            "Prefer val-label style: \"The reason he/she was [emotion adjective] was that ...\" or \"The reason for his/her [emotion noun] was that ...\". "
            "Use natural emotion words when they fit: angry, happy, sad, surprised, afraid, or disgusted. "
            "Avoid \"The emotion is expressed ...\" and avoid phrases like \"concrete conversational trigger\". "
            f"Do not output the generic placeholder \"{GENERIC_FALLBACK}\" unless there is truly no usable contextual evidence. "
            "Avoid simply paraphrasing the target utterance. Do not mention the task, the model, the dataset, or the emotion label unless necessary. "
            "Do not include reasoning steps, bullet points, hedging, or alternative causes. Do not add unsupported visual, audio, or background details. "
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
