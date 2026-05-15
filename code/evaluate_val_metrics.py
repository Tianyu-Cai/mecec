from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import mean

from json_io import load_json_list, load_label_map
from project_paths import EVALUATION_LOG_PATH, VAL_INPUT_PATH, VAL_PREDICTION_PATH, ensure_project_dirs

ensure_project_dirs()

ROOT = Path(__file__).resolve().parents[1]
VAL_GOLD_PATH = VAL_INPUT_PATH
VAL_PRED_PATH = VAL_PREDICTION_PATH

"""
模块：evaluate_val_metrics.py
功能：评估 MECEC 预测结果的质量指标。
主要职责：
- 加载 gold 与 pred 文件（JSON 列表格式）；
- 计算 ROUGE-1/2/L 的 F1 指标；
- 可选地计算 BERTScore（支持本地模型路径与层数推断）；
- 提供命令行参数来控制评估行为（跳过 BERTScore、指定模型等）。

使用说明：
- 若本机无法联网或未安装模型，可使用 `--skip-bertscore` 仅计算 ROUGE；
"""


def resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def load_labels(path: Path, label_field: str) -> dict[str, str]:
    return load_label_map(path, label_field)


def detect_label_field(records: list[dict], preferred_field: str = "gpt_label") -> str:
    if not records:
        return preferred_field

    first_record = next((item for item in records if isinstance(item, dict)), None)
    if first_record is None:
        return preferred_field

    if preferred_field in first_record and str(first_record.get(preferred_field, "")).strip():
        return preferred_field
    if "prediction" in first_record and str(first_record.get("prediction", "")).strip():
        return "prediction"
    return preferred_field


def _filter_valid_pairs(gold: dict[str, str], pred: dict[str, str]) -> tuple[list[str], int]:
    common_ids = sorted(set(gold.keys()) & set(pred.keys()))
    if not common_ids:
        raise ValueError("No overlapping sample ids between gold and prediction files.")

    valid_ids = [sample_id for sample_id in common_ids if pred[sample_id].strip() and gold[sample_id].strip()]
    skipped_empty = len(common_ids) - len(valid_ids)
    if not valid_ids:
        raise ValueError("No non-empty prediction labels found. Run inference first.")
    return valid_ids, skipped_empty


def evaluate_records(
    gold_records: list[dict],
    pred_records: list[dict],
    label_field: str,
    skip_bertscore: bool,
    rescale: bool,
    bert_model: str | None,
    batch_size: int,
    device: str | None,
    local_files_only: bool,
) -> dict[str, float | int | str | None]:
    # gold 默认读取 gpt_label；pred 允许自动兼容 submission 的 prediction 字段
    # 只比较 gold 和 pred 中都存在且非空的样本，空预测不计入指标
    gold = {str(item.get("id", "")).strip(): str(item.get(label_field, "")).strip() for item in gold_records if str(item.get("id", "")).strip()}
    pred_field = detect_label_field(pred_records, label_field)
    pred = {str(item.get("id", "")).strip(): str(item.get(pred_field, "")).strip() for item in pred_records if str(item.get("id", "")).strip()}

    valid_ids, skipped_empty = _filter_valid_pairs(gold, pred)
    y_true = [gold[sample_id] for sample_id in valid_ids]
    y_pred = [pred[sample_id] for sample_id in valid_ids]

    try:
        rouge_scorer = import_rouge_scorer()
    except ImportError as exc:
        raise ImportError(
            "Missing dependency: rouge-score. Install it in the active environment with "
            "`python -m pip install rouge-score`."
        ) from exc

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    rouge1_f = []
    rouge2_f = []
    rougeL_f = []
    # 开始计算 ROUGE 指标
    for ref, hyp in zip(y_true, y_pred):
        scores = scorer.score(ref, hyp)
        rouge1_f.append(scores["rouge1"].fmeasure)
        rouge2_f.append(scores["rouge2"].fmeasure)
        rougeL_f.append(scores["rougeL"].fmeasure)

    bert_f1 = None
    if not skip_bertscore:
        try:
            if local_files_only:
                os.environ["TRANSFORMERS_OFFLINE"] = "1"
                os.environ["HF_HUB_OFFLINE"] = "1"
                os.environ["HF_DATASETS_OFFLINE"] = "1"
            disable_transformers_torchvision()
            bert_score = import_bert_score()
        except ImportError as exc:
            raise ImportError(
                "Missing dependency: bert-score. Install it in the active environment with "
                "`python -m pip install bert-score`."
            ) from exc

        bert_kwargs = {
            "lang": "en",
            "verbose": True,
            "batch_size": batch_size,
            "rescale_with_baseline": rescale,
        }
        if bert_model:
            model_path = Path(bert_model)
            if model_path.exists() and model_path.is_dir():
                num_layers = extract_num_layers_from_config(model_path)
                if num_layers:
                    bert_kwargs["num_layers"] = num_layers
                    bert_kwargs["model_type"] = str(model_path.resolve())
                else:
                    raise ValueError(f"Cannot determine num_hidden_layers from {model_path / 'config.json'}")
            else:
                bert_kwargs["model_type"] = bert_model
        if device:
            # If user asked for a CUDA device but it's not available, fall back to cpu
            try:
                import torch

                if str(device).startswith("cuda") and not torch.cuda.is_available():
                    print(f"Warning: CUDA not available, falling back to cpu instead of {device}")
                    bert_kwargs["device"] = "cpu"
                else:
                    bert_kwargs["device"] = device
            except Exception:
                bert_kwargs["device"] = device
        try:
            # 开始计算 BERTScore，失败时由外层决定是否降级
            _, _, f1 = bert_score(y_pred, y_true, **bert_kwargs)
            # f1 is a torch tensor of per-sample scores; take mean
            bert_f1 = float(f1.mean().item())
        except Exception as exc:
            raise RuntimeError(
                "BERTScore failed while loading/running the transformer model. "
                "If this machine cannot reach HuggingFace, run once with network access "
                "or use a local cached model with `--bert-model <path-or-model-name> "
                "--local-files-only`. To compute ROUGE only, add `--skip-bertscore`. "
                f"Original error: {exc}"
            ) from exc

    return {
        "overlapped_samples": len(set(gold.keys()) & set(pred.keys())),
        "skipped_empty_samples": skipped_empty,
        "evaluated_samples": len(valid_ids),
        "pred_label_field": pred_field,
        "rouge1_f1": mean(rouge1_f),
        "rouge2_f1": mean(rouge2_f),
        "rougeL_f1": mean(rougeL_f),
        "bert_f1": bert_f1,
        "gold_count": len(gold),
        "pred_count": len(pred),
    }


def add_user_site_to_path() -> bool:
    import site
    import sys

    user_site = site.getusersitepackages()
    if user_site and Path(user_site).exists() and user_site not in sys.path:
        sys.path.append(user_site)
        return True
    return False


def import_rouge_scorer():
    try:
        from rouge_score import rouge_scorer

        return rouge_scorer
    except ImportError:
        if add_user_site_to_path():
            from rouge_score import rouge_scorer

            return rouge_scorer
        raise


def import_bert_score():
    try:
        from bert_score import score as bert_score

        return bert_score
    except ImportError:
        if add_user_site_to_path():
            from bert_score import score as bert_score

            return bert_score
        raise


def disable_transformers_torchvision() -> None:
    """Text-only BERTScore does not need torchvision, which is often mismatched with torch."""
    try:
        import transformers
        import transformers.utils.import_utils as import_utils
    except Exception:
        return

    def _not_available() -> bool:
        return False

    import_utils.is_torchvision_available = _not_available
    import_utils.is_torchvision_v2_available = _not_available
    setattr(transformers.utils, "is_torchvision_available", _not_available)
    setattr(transformers.utils, "is_torchvision_v2_available", _not_available)


def extract_num_layers_from_config(model_path: Path) -> int | None:
    """Extract num_hidden_layers from local model config.json."""
    config_file = model_path / "config.json"
    if not config_file.exists():
        return None
    try:
        config_data = json.loads(config_file.read_text(encoding="utf-8"))
        return config_data.get("num_hidden_layers")
    except Exception:
        return None


def evaluate(
    gold_path: Path,
    pred_path: Path,
    label_field: str,
    skip_bertscore: bool,
    rescale: bool,
    bert_model: str | None,
    batch_size: int,
    device: str | None,
    local_files_only: bool,
) -> None:
    # 开始读取 gold 和 prediction 文件并输出最终指标报告
    gold_records = load_json_list(gold_path)
    pred_records = load_json_list(pred_path)
    try:
        metrics = evaluate_records(
            gold_records,
            pred_records,
            label_field,
            skip_bertscore,
            rescale,
            bert_model,
            batch_size,
            device,
            local_files_only,
        )
    except Exception as exc:
        if skip_bertscore:
            raise
        print(f"Warning: BERTScore evaluation failed, fallback to ROUGE only: {exc}")
        metrics = evaluate_records(
            gold_records,
            pred_records,
            label_field,
            True,
            rescale,
            bert_model,
            batch_size,
            device,
            local_files_only,
        )

    print("=" * 80)
    print("VAL METRIC REPORT")
    print("=" * 80)
    print(f"Gold file: {gold_path}")
    print(f"Pred file: {pred_path}")
    print(f"Prediction label field: {metrics['pred_label_field']}")
    print(f"Overlapped samples: {metrics['overlapped_samples']}")
    print(f"Skipped empty samples: {metrics['skipped_empty_samples']}")
    print(f"Evaluated samples: {metrics['evaluated_samples']}")
    print()
    print(f"ROUGE-1 F1: {metrics['rouge1_f1']:.4f}")
    print(f"ROUGE-2 F1: {metrics['rouge2_f1']:.4f}")
    print(f"ROUGE-L F1: {metrics['rougeL_f1']:.4f}")
    if metrics["bert_f1"] is None:
        print("BERTScore F1: skipped")
    else:
        print(f"BERTScore F1: {metrics['bert_f1']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate val predictions with ROUGE and BERTScore")
    parser.add_argument("--gold-path", type=Path, default=VAL_GOLD_PATH, help="Gold val file path")
    parser.add_argument("--pred-path", type=Path, default=VAL_PRED_PATH, help="Predicted val file path")
    parser.add_argument("--label-field", default="gpt_label", help="JSON field containing the reference/predicted text")
    parser.add_argument("--skip-bertscore", action="store_true", help="Only compute ROUGE metrics")
    parser.add_argument("--bert-model", default=None, help="BERTScore model name or local model path (default: use HuggingFace default model)")
    parser.add_argument("--batch-size", type=int, default=16, help="BERTScore batch size")
    parser.add_argument("--device", default="cpu", help="Torch device for BERTScore, for example cuda:0 or cpu")
    parser.add_argument("--rescale", action="store_true", help="Enable rescale_with_baseline for BERTScore")
    parser.add_argument("--local-files-only", action="store_true", help="Only use locally cached HuggingFace files for BERTScore")
    args = parser.parse_args()

    evaluate(
        resolve_path(args.gold_path),
        resolve_path(args.pred_path),
        args.label_field,
        args.skip_bertscore,
        args.rescale,
        args.bert_model,
        args.batch_size,
        args.device,
        args.local_files_only,
    )


if __name__ == "__main__":
    main()
