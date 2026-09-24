"""离线比较普通 RAG 与问题拆解 RAG 的实验结果。

只读取已有 JSON，不调用 RAGFlow、LLM 或 RAGAS。运行后在 results/analysis/
生成配对明细、分组汇总和待人工复核的案例清单。
"""

import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean, median


EVALUATION_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVALUATION_DIR / "results"
OUTPUT_DIR = RESULTS_DIR / "analysis"

QUESTIONS_FILE = EVALUATION_DIR / "question.json"
BASELINE_FILE = RESULTS_DIR / "baseline_results.json"
DECOMPOSITION_FILE = RESULTS_DIR / "decomposition_results.json"
# 文件名沿用最初 6 道题的小批量实验；现在里面保存的是全量评分。
RAGAS_FILE = RESULTS_DIR / "ragas_scores_6.json"

METRICS = (
    "faithfulness",
    "factual_correctness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)
QUESTION_TYPES = ("atomic", "compositional", "multi_evidence")
TIE_TOLERANCE = 1e-9


def load_list(path):
    """读取一个 JSON 列表，发现格式错误时指出文件名。"""
    with path.open("r", encoding="utf-8") as file:
        records = json.load(file)
    if not isinstance(records, list):
        raise ValueError(f"{path.name} 最外层必须是列表")
    return records


def index_records(records, fields, label):
    """建立索引，并阻止重复题号或重复 (题号, 方法) 被悄悄覆盖。"""
    indexed = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"{label} 中存在非对象记录")
        key = tuple(record.get(field) for field in fields)
        if any(not value for value in key):
            raise ValueError(f"{label} 中有记录缺少 {fields}: {record}")
        if key in indexed:
            raise ValueError(f"{label} 中有重复记录: {key}")
        indexed[key] = record
    return indexed


def number(record, field):
    """评分或耗时必须是真实、有限的数字。"""
    value = record.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{record.get('id')} 的 {field} 不是数字: {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{record.get('id')} 的 {field} 不是有限数字")
    return float(value)


def validate_source(records, question_index, label, expected_strategy=None):
    """防止题目被改过后，仍拿旧实验结果与新测试集配对。"""
    for record in records:
        question_id = record["id"]
        question = question_index.get((question_id,))
        if question is None:
            raise ValueError(f"{label} 中的 {question_id} 不在 question.json 中")
        for field in ("type", "question"):
            if record.get(field) != question.get(field):
                raise ValueError(f"{label} 中 {question_id} 的 {field} 与 question.json 不一致")
        if expected_strategy and record.get("strategy") != expected_strategy:
            raise ValueError(f"{label} 中 {question_id} 的 strategy 不应为 {record.get('strategy')}")


def make_pair(question, baseline_score, decomposition_score, baseline_raw, decomposition_raw):
    """把同一道题的两条评分排在同一行。"""
    question_id = question["id"]
    for score in (baseline_score, decomposition_score):
        if score.get("type") != question["type"]:
            raise ValueError(f"{question_id} 的问题类型在测试集和评分中不一致")

    baseline_latency = number(baseline_score, "latency_seconds")
    decomposition_latency = number(decomposition_score, "latency_seconds")
    if baseline_latency <= 0:
        raise ValueError(f"{question_id} 的 Baseline 耗时必须大于 0")

    sub_question_count = len(decomposition_raw.get("sub_questions") or [])
    successful_subquestion_count = decomposition_raw.get(
        "successful_subquestion_count", 0
    )
    if (
        not isinstance(successful_subquestion_count, int)
        or not 0 <= successful_subquestion_count <= sub_question_count
    ):
        raise ValueError(f"{question_id} 的子问题检索成功数量不合法")

    row = {
        "id": question_id,
        "type": question["type"],
        "question": question["question"],
        "baseline_latency_seconds": baseline_latency,
        "decomposition_latency_seconds": decomposition_latency,
        "delta_latency_seconds": decomposition_latency - baseline_latency,
        "latency_ratio": decomposition_latency / baseline_latency,
        "baseline_chunk_count": len(baseline_raw.get("retrieved_chunks") or []),
        "decomposition_chunk_count": len(decomposition_raw.get("retrieved_chunks") or []),
        "sub_question_count": sub_question_count,
        "successful_subquestion_count": successful_subquestion_count,
        "partial_subquestion_retrieval": (
            successful_subquestion_count < sub_question_count
        ),
    }
    for metric in METRICS:
        baseline_value = number(baseline_score, metric)
        decomposition_value = number(decomposition_score, metric)
        row[f"baseline_{metric}"] = baseline_value
        row[f"decomposition_{metric}"] = decomposition_value
        row[f"delta_{metric}"] = decomposition_value - baseline_value
    return row


def summarize(pairs):
    """只在配对题上计算均值，保证两种方法比较的是同一批题。"""
    if not pairs:
        return {"paired_questions": 0, "metrics": {}, "latency": {}}

    metric_summary = {}
    for metric in METRICS:
        baseline_values = [row[f"baseline_{metric}"] for row in pairs]
        decomposition_values = [row[f"decomposition_{metric}"] for row in pairs]
        differences = [row[f"delta_{metric}"] for row in pairs]
        metric_summary[metric] = {
            "baseline_mean": round(fmean(baseline_values), 4),
            "decomposition_mean": round(fmean(decomposition_values), 4),
            "mean_paired_delta": round(fmean(differences), 4),
            "decomposition_wins": sum(value > TIE_TOLERANCE for value in differences),
            "ties": sum(abs(value) <= TIE_TOLERANCE for value in differences),
            "decomposition_losses": sum(value < -TIE_TOLERANCE for value in differences),
        }

    baseline_times = [row["baseline_latency_seconds"] for row in pairs]
    decomposition_times = [row["decomposition_latency_seconds"] for row in pairs]
    baseline_mean = fmean(baseline_times)
    decomposition_mean = fmean(decomposition_times)
    return {
        "paired_questions": len(pairs),
        "metrics": metric_summary,
        "latency": {
            "baseline_mean_seconds": round(baseline_mean, 2),
            "decomposition_mean_seconds": round(decomposition_mean, 2),
            "baseline_median_seconds": round(median(baseline_times), 2),
            "decomposition_median_seconds": round(median(decomposition_times), 2),
            "mean_paired_extra_seconds": round(
                fmean(row["delta_latency_seconds"] for row in pairs), 2
            ),
            "ratio_of_means": round(decomposition_mean / baseline_mean, 2),
        },
    }


def build_review_candidates(pairs, failures):
    """分数下降较大的题只是复核候选，不能自动判定为坏案例。"""
    candidates = []
    for metric in ("factual_correctness", "context_recall", "faithfulness"):
        ordered = sorted(pairs, key=lambda row: row[f"delta_{metric}"])
        for row in ordered[:3]:
            delta = row[f"delta_{metric}"]
            if delta < -TIE_TOLERANCE:
                candidates.append({
                    "reason": f"{metric} 下降",
                    "id": row["id"],
                    "type": row["type"],
                    "question": row["question"],
                    "delta": round(delta, 4),
                })
    for failure in failures:
        candidates.append({
            "reason": f"{failure['strategy']} 流程失败: {failure['status']}",
            "id": failure["id"],
            "type": failure.get("type", ""),
            "question": failure.get("question", ""),
            "delta": "",
        })
    for row in pairs:
        if row["partial_subquestion_retrieval"]:
            candidates.append({
                "reason": (
                    "部分子问题未检索到资料: "
                    f"{row['successful_subquestion_count']}/{row['sub_question_count']}"
                ),
                "id": row["id"],
                "type": row["type"],
                "question": row["question"],
                "delta": "",
            })
    return candidates


def save_csv(path, rows, fields):
    # utf-8-sig 方便在 Windows 上用 Excel 打开中文 CSV。
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    questions = load_list(QUESTIONS_FILE)
    baseline_results = load_list(BASELINE_FILE)
    decomposition_results = load_list(DECOMPOSITION_FILE)
    ragas_scores = load_list(RAGAS_FILE)

    question_index = index_records(questions, ("id",), "question.json")
    baseline_index = index_records(baseline_results, ("id",), "Baseline 原始结果")
    decomposition_index = index_records(
        decomposition_results, ("id",), "Decomposition 原始结果"
    )
    score_index = index_records(ragas_scores, ("id", "strategy"), "RAGAS 评分")
    validate_source(baseline_results, question_index, "Baseline 原始结果", "baseline")
    validate_source(
        decomposition_results, question_index,
        "Decomposition 原始结果", "decomposition",
    )
    validate_source(ragas_scores, question_index, "RAGAS 评分")

    failures = []
    for strategy, results in (
        ("baseline", baseline_results),
        ("decomposition", decomposition_results),
    ):
        for result in results:
            if result.get("status") != "success":
                failures.append({
                    "id": result["id"],
                    "type": result.get("type", ""),
                    "strategy": strategy,
                    "status": result.get("status", "unknown"),
                    "reason": result.get("failure_reason", ""),
                    "question": result.get("question", ""),
                })

    pairs = []
    unpaired = []
    for question in questions:
        question_id = question["id"]
        baseline_raw = baseline_index.get((question_id,))
        decomposition_raw = decomposition_index.get((question_id,))
        baseline_score = score_index.get((question_id, "baseline"))
        decomposition_score = score_index.get((question_id, "decomposition"))

        if (
            baseline_raw and decomposition_raw
            and baseline_raw.get("status") == "success"
            and decomposition_raw.get("status") == "success"
            and baseline_score and decomposition_score
            and baseline_score.get("status") == "success"
            and decomposition_score.get("status") == "success"
        ):
            pairs.append(make_pair(
                question, baseline_score, decomposition_score,
                baseline_raw, decomposition_raw,
            ))
        else:
            unpaired.append({
                "id": question_id,
                "type": question["type"],
                "baseline_run_status": baseline_raw.get("status") if baseline_raw else "missing",
                "decomposition_run_status": (
                    decomposition_raw.get("status") if decomposition_raw else "missing"
                ),
                "baseline_ragas_status": (
                    baseline_score.get("status") if baseline_score else "missing"
                ),
                "decomposition_ragas_status": (
                    decomposition_score.get("status") if decomposition_score else "missing"
                ),
            })

    summary = {
        "counts": {
            "questions": len(questions),
            "baseline_results": len(baseline_results),
            "decomposition_results": len(decomposition_results),
            "ragas_scores": len(ragas_scores),
            "ragas_success": sum(
                score.get("status") == "success" for score in ragas_scores
            ),
            "paired_questions": len(pairs),
            "unpaired_questions": len(unpaired),
            "baseline_statuses": dict(Counter(
                result.get("status", "unknown") for result in baseline_results
            )),
            "decomposition_statuses": dict(Counter(
                result.get("status", "unknown") for result in decomposition_results
            )),
        },
        "overall": summarize(pairs),
        "by_type": {
            question_type: summarize([
                row for row in pairs if row["type"] == question_type
            ])
            for question_type in QUESTION_TYPES
        },
        "flow_failures": failures,
        "partial_subquestion_retrieval": [
            {
                "id": row["id"],
                "successful": row["successful_subquestion_count"],
                "total": row["sub_question_count"],
            }
            for row in pairs if row["partial_subquestion_retrieval"]
        ],
        "unpaired_questions": unpaired,
        "notes": [
            "分数与耗时均值只基于同题号的成功配对，不能把 47 条评分当作 47 道独立题。",
            "流程失败单独列出，不将失败题记为 0 分，也不从实验结论中隐去。",
            "耗时来自原始 RAG 运行，不包含后续 RAGAS 评分时间。",
            "现有结果未记录 token 用量，因此不能据此计算真实 API 成本。",
            "chunk 数量仅供排查；现有结果没有 chunk ID/排序/金标准证据，不能严格计算 Evidence Recall@K。",
            "RAGAS 分数和待复核清单是辅助判断，关键案例仍需人工检查答案与证据。",
        ],
    }

    review_candidates = build_review_candidates(pairs, failures)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pair_fields = list(pairs[0]) if pairs else ["id", "type", "question"]
    save_csv(OUTPUT_DIR / "paired_comparison.csv", pairs, pair_fields)
    save_csv(
        OUTPUT_DIR / "review_candidates.csv", review_candidates,
        ["reason", "id", "type", "question", "delta"],
    )
    with (OUTPUT_DIR / "analysis_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print(f"测试题：{len(questions)}；成功配对：{len(pairs)}；未配对：{len(unpaired)}")
    for question_type in QUESTION_TYPES:
        group = summary["by_type"][question_type]
        print(f"{question_type}：{group['paired_questions']} 道成功配对")
    for item in unpaired:
        print(
            f"未配对：{item['id']}，"
            f"拆解状态={item['decomposition_run_status']}，"
            f"拆解评分={item['decomposition_ragas_status']}"
        )
    print(f"配对明细：{OUTPUT_DIR / 'paired_comparison.csv'}")
    print(f"分组汇总：{OUTPUT_DIR / 'analysis_summary.json'}")
    print(f"人工复核候选：{OUTPUT_DIR / 'review_candidates.csv'}")


if __name__ == "__main__":
    main()
