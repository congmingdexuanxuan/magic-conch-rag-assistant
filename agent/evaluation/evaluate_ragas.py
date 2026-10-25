import asyncio
import json
import os
from pathlib import Path
import argparse

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.embeddings.base import embedding_factory
from ragas.metrics.collections import (
    Faithfulness,
    FactualCorrectness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
)


EVALUATION_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVALUATION_DIR.parent

# 让 RAGAS 评价刚跑完的新版结果
BASELINE_RESULTS_FILE = EVALUATION_DIR / "results" / "baseline_results.json"
DECOMPOSITION_RESULTS_FILE = EVALUATION_DIR / "results" / "decomposition_results_v2.json"

# 读取项目根目录中的 .env
load_dotenv(PROJECT_ROOT / ".env")

# 本轮新版 Decomposition 的评分结果
# 旧实验的评分文件，里面已有24条 Baseline 评分
OLD_RAGAS_SCORES_FILE = EVALUATION_DIR / "results" / "ragas_scores_6.json"

# 新版实验的评分文件
RAGAS_SCORES_FILE = EVALUATION_DIR / "results" / "ragas_scores_v2.json"

TEST_IDS = ["q01", "q05", "q09", "q13", "q17", "q20"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="使用 RAGAS 评价指定实验结果。"
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
        default=EVALUATION_DIR / "results",
        help="实验结果所在目录。",
    )
    parser.add_argument(
        "--question-id",
        action="append",
        default=[],
        help="只评价指定题目，可重复使用。",
    )
    parser.add_argument(
        "--strategy",
        choices=["all", "baseline", "decomposition_v2"],
        default="all",
        help="只评价指定策略，默认评价全部策略。",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="最多评价多少条样本。",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只检查样本和上下文，不调用 RAGAS 模型。",
    )

    return parser.parse_args()


def load_results(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        results = json.load(file)

    if not isinstance(results, list):
        raise ValueError(f"{file_path.name} 最外层必须是列表")

    return results


def build_retrieved_contexts(result):
    """
    获取真正的检索 chunk，并按照原有顺序去重。
    """
    raw_chunks = result.get("retrieved_chunks") or []

    contexts = []
    seen = set()

    for chunk in raw_chunks:
        text = str(chunk or "").strip()

        if text and text not in seen:
            seen.add(text)
            contexts.append(text)

    # 兼容旧实验结果：
    # 如果没有保存 retrieved_chunks，就退回 documents。
    if not contexts:
        documents = str(result.get("documents") or "").strip()

        if documents and documents not in seen:
            seen.add(documents)
            contexts.append(documents)

    # 视觉题的技术结论来自 VLM 对原图的结构化核验。
    # 如果不加入这一项，RAGAS 会错误地认为视觉答案
    # 没有检索证据支持。
    visual_evidence_text = str(
        result.get("visual_evidence_text") or ""
    ).strip()

    if visual_evidence_text and visual_evidence_text not in seen:
        seen.add(visual_evidence_text)
        contexts.append(visual_evidence_text)

    return contexts


# 将前面讲问题分解和不分解得到的答案的json文件提取一下，
# 然后返回 RAGAS 使用的数据结构。
def convert_to_ragas_sample(result):
    if result.get("status") != "success":
        return None

    question = str(result.get("question") or "").strip()
    answer = str(result.get("answer") or "").strip()
    reference_answer = str(result.get("reference_answer") or "").strip()

    return {
        "user_input": question,
        "response": answer,
        "retrieved_contexts": build_retrieved_contexts(result),
        "reference": reference_answer,

        # 用于后续制作对比表
        "id": result.get("id", ""),
        "type": result.get("type", ""),
        "strategy": result.get("strategy", ""),
        "latency_seconds": result.get("latency_seconds", 0),
        "difficulty": result.get("difficulty", ""),
        "modality": result.get("modality", ""),
        "scope": result.get("scope", ""),
        "standard_no": result.get("standard_no", []),
        "source_file": result.get("source_file", ""),
        "source_section": result.get("source_section", ""),
        "pdf_pages": result.get("pdf_pages", {}),
        "required_evidence": result.get("required_evidence", []),
        "asset_refs": result.get("asset_refs", []),
        "verification": result.get("verification", ""),
        "visual_evidence_count": len(result.get("visual_evidences") or []),
        "subquestion_count": len(result.get("sub_questions") or []),
    }


async def score_first_sample(sample):
    """
    使用 RAGAS 对一条样本计算五项指标。
    sample
      ↓
    读取模型配置
      ↓
    创建 judge LLM / embedding
      ↓
    创建 5 个 RAGAS metric
      ↓
    分别 ascore(...)
      ↓
    拿到 5 个结果
      ↓
    return 一个 scores 字典
    """
    api_key = os.getenv("LLM_API_KEY")

    # 硅基流动官方文档把 https://api.siliconflow.cn/v1 定义为 API 的基础地址
    # 后面跟上具体的接口发送post请求
    base_url = os.getenv("LLM_BASE_URL", "https://api.siliconflow.cn/v1")

    model_name = os.getenv("LLM_MODEL")
    embedding_model = os.getenv("RAGAS_EMBED_MODEL")

    if not api_key:
        raise RuntimeError("没有读取到 LLM_API_KEY，请检查 .env")

    if not model_name:
        raise RuntimeError("没有读取到 LLM_MODEL，请检查 .env")

    if not embedding_model:
        raise RuntimeError("没有读取到 RAGAS_EMBED_MODEL，请检查 .env")

    # 与模型服务通信的客户端对象
    client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    try:
        # 用于判断答案和资料质量的大模型
        # model=model_name：选用 .env 中配置的模型。
        # provider="openai"：告诉 RAGAS 按 OpenAI 兼容接口使用这个客户端；
        # 不代表模型一定由 OpenAI 提供。
        # client=client：使用前面配置好地址和密钥的客户端。
        # temperature=0.0：尽量减少生成的随机性，但不能保证每次评分完全相同。
        # max_tokens=8192：限制模型最多输出的 token 数，
        # 不代表每次都会用掉 8192 个。
        judge_llm = llm_factory(
            model=model_name,
            provider="openai",
            client=client,
            temperature=0.0,
            max_tokens=8192,
        )

        # Answer Relevancy 需要的 Embedding 模型
        judge_embeddings = embedding_factory(
            provider="openai",
            model=embedding_model,
            client=client,
            interface="modern",
        )

        # 忠实度评分器
        faithfulness_metric = Faithfulness(llm=judge_llm)

        # 模型回答
        # vs
        # 参考答案
        factual_correctness_metric = FactualCorrectness(
            llm=judge_llm,
            mode="f1",
        )

        # 回答到底和用户的问题相关不相关。
        answer_relevancy_metric = AnswerRelevancy(
            llm=judge_llm,
            embeddings=judge_embeddings,
            strictness=3,
        )

        # 检索出来的这些 chunks 中，真正有用的内容是不是排得好、占比高。
        context_precision_metric = ContextPrecision(llm=judge_llm)

        # 为了回答问题所需要的重要信息，检索结果有没有找全。
        context_recall_metric = ContextRecall(llm=judge_llm)

        print(
            "\n正在让 RAGAS 评价："
            f"{sample['id']} - {sample['strategy']}"
        )

        print("  [1/5] 正在计算 Faithfulness...")
        faithfulness_result = await faithfulness_metric.ascore(
            user_input=sample["user_input"],
            response=sample["response"],
            retrieved_contexts=sample["retrieved_contexts"],
        )

        print("  [2/5] 正在计算 Factual Correctness...")
        factual_correctness_result = await factual_correctness_metric.ascore(
            response=sample["response"],
            reference=sample["reference"],
        )

        print("  [3/5] 正在计算 Answer Relevancy...")
        answer_relevancy_result = await answer_relevancy_metric.ascore(
            user_input=sample["user_input"],
            response=sample["response"],
        )

        print("  [4/5] 正在计算 Context Precision...")
        context_precision_result = await context_precision_metric.ascore(
            user_input=sample["user_input"],
            reference=sample["reference"],
            retrieved_contexts=sample["retrieved_contexts"],
        )

        print("  [5/5] 正在计算 Context Recall...")
        context_recall_result = await context_recall_metric.ascore(
            user_input=sample["user_input"],
            reference=sample["reference"],
            retrieved_contexts=sample["retrieved_contexts"],
        )

        return {
            "faithfulness": float(faithfulness_result.value),
            "factual_correctness": float(factual_correctness_result.value),
            "answer_relevancy": float(answer_relevancy_result.value),
            "context_precision": float(context_precision_result.value),
            "context_recall": float(context_recall_result.value),
        }

    # 不管评分成功还是失败，最后都把客户端正确关闭，
    # 因为如果出现网络连接或者其他问题如果失败了要关闭
    # 每处理一个样本都会创建一个client，会用到类似socket http等网络资源
    finally:
        await client.close()


# 主流程需要调用 RAGAS 的异步评分接口，
# 后面会使用 await score_first_sample(...)，
# 因此 main() 必须定义为 async 函数
async def main(args):
    run_dir = args.run_dir.expanduser().resolve()

    baseline_results_file = run_dir / "baseline_results.json"
    decomposition_results_file = run_dir / "decomposition_results_v2.json"
    ragas_scores_file = run_dir / "ragas_scores_v2.json"

    if not baseline_results_file.is_file():
        raise FileNotFoundError(
            f"找不到 Baseline 结果：{baseline_results_file}"
        )

    if not decomposition_results_file.is_file():
        raise FileNotFoundError(
            f"找不到 Decomposition 结果：{decomposition_results_file}"
        )

    # baseline_results.json：普通 RAG 的 24 条运行结果
    baseline_results = load_results(baseline_results_file)

    # decomposition_results.json：问题拆解 RAG 的 24 条运行结果
    decomposition_results = load_results(decomposition_results_file)

    all_results = baseline_results + decomposition_results

    ragas_samples = []
    failed_results = []

    for result in all_results:
        # 把原始实验结果转换成 RAGAS 能看懂的数据格式。
        sample = convert_to_ragas_sample(result)

        # 把训练失败的放到失败的list，失败在工程里面可以找到为什么失败
        if sample is None:
            failed_results.append(result)
        else:
            ragas_samples.append(sample)

    print("原始实验结果数量：", len(all_results))
    print("可以交给 RAGAS 的样本数量：", len(ragas_samples))
    print("流程失败的结果数量：", len(failed_results))

    for failed_result in failed_results:
        print(
            "失败记录：",
            failed_result.get("id"),
            failed_result.get("strategy"),
            failed_result.get("status"),
        )

    # 准备本轮 RAGAS 评测使用的样本
    # 准备本轮 RAGAS 评测使用的样本
    selected_samples = list(ragas_samples)

    if args.question_id:
        requested_ids = set(args.question_id)

        selected_samples = [
            sample
            for sample in selected_samples
            if sample["id"] in requested_ids
        ]

        found_ids = {sample["id"] for sample in selected_samples}
        missing_ids = requested_ids - found_ids

        if missing_ids:
            raise ValueError(
                "没有找到以下题目：" + ", ".join(sorted(missing_ids))
            )

    if args.strategy != "all":
        selected_samples = [
            sample
            for sample in selected_samples
            if sample["strategy"] == args.strategy
        ]

    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit 必须大于 0。")

        selected_samples = selected_samples[:args.limit]

    if not selected_samples:
        raise ValueError("筛选后没有可供 RAGAS 评价的样本。")

    print("实验目录：", run_dir)

    if args.dry_run:
        print("\nRAGAS dry-run 样本：")

        for sample in selected_samples:
            print(
                "  ",
                sample["id"],
                sample["strategy"],
                "contexts=",
                len(sample["retrieved_contexts"]),
            )

        print(
            "\ndry-run 完成，"
            "没有调用评分模型，也没有写入评分结果。"
        )
        return

    # 如果以前已经运行过，就读取已有评分，避免重复跑评测，
    # 把已经算过的结果接着用
    if ragas_scores_file.exists():
        # 如果新版评分已经运行过，就接着上次的结果继续
        score_records = load_results(ragas_scores_file)

    elif (
        run_dir == (EVALUATION_DIR / "results").resolve()
        and OLD_RAGAS_SCORES_FILE.exists()
    ):
        # 新版第一次运行时，复用旧实验中已经完成的
        # 24 条 Baseline 评分，避免重复花钱评价
        old_score_records = load_results(OLD_RAGAS_SCORES_FILE)

        score_records = [
            record
            for record in old_score_records
            if (
                record.get("strategy") == "baseline"
                and record.get("status") == "success"
            )
        ]

        print("已复用旧 Baseline 评分数量：", len(score_records))

    else:
        score_records = []

    # 记录已经成功完成的题目和实验方法
    successful_keys = {
        (record.get("id"), record.get("strategy"))
        for record in score_records
        if record.get("status") == "success"
    }

    print("\n本轮准备评价的记录数量：", len(selected_samples))

    for sample in selected_samples:
        current_key = (sample["id"], sample["strategy"])

        if current_key in successful_keys:
            print(
                "\n跳过已经成功的评分：",
                sample["id"],
                sample["strategy"],
            )
            continue

        record_metadata = {
            "id": sample["id"],
            "type": sample["type"],
            "strategy": sample["strategy"],
            "question": sample["user_input"],
            "reference_answer": sample["reference"],
            "latency_seconds": sample["latency_seconds"],
            "difficulty": sample["difficulty"],
            "modality": sample["modality"],
            "scope": sample["scope"],
            "standard_no": sample["standard_no"],
            "source_file": sample["source_file"],
            "source_section": sample["source_section"],
            "pdf_pages": sample["pdf_pages"],
            "required_evidence": sample["required_evidence"],
            "asset_refs": sample["asset_refs"],
            "verification": sample["verification"],
            "retrieved_context_count": len(sample["retrieved_contexts"]),
            "visual_evidence_count": sample["visual_evidence_count"],
            "subquestion_count": sample["subquestion_count"],
        }

        try:
            scores = await score_first_sample(sample)

            print(
                "Faithfulness 忠实度：",
                round(scores["faithfulness"], 4),
            )
            print(
                "Factual Correctness 事实正确性：",
                round(scores["factual_correctness"], 4),
            )
            print(
                "Answer Relevancy 答案相关性：",
                round(scores["answer_relevancy"], 4),
            )
            print(
                "Context Precision 上下文精确率：",
                round(scores["context_precision"], 4),
            )
            print(
                "Context Recall 上下文召回率：",
                round(scores["context_recall"], 4),
            )

            record = {
                **record_metadata,
                "status": "success",
                **scores,
            }

        except Exception as error:
            print(f"RAGAS 评价失败：{error}")

            record = {
                **record_metadata,
                "status": "ragas_failed",
                "error": str(error),
            }

        # 删除当前样本以前保存的失败记录，
        # 避免重试后产生两条重复数据
        score_records = [
            old_record
            for old_record in score_records
            if (
                old_record.get("id"),
                old_record.get("strategy"),
            ) != current_key
        ]
        score_records.append(record)

        # 每完成一条就保存一次，防止中途失败后
        # 已经完成的评分全部丢失
        ragas_scores_file.parent.mkdir(parents=True, exist_ok=True)

        with open(ragas_scores_file, "w", encoding="utf-8") as file:
            # 把 Python 对象转换成 JSON，然后直接写到文件里。
            json.dump(
                score_records,
                file,
                ensure_ascii=False,
                indent=2,
            )

        print(
            "当前评分进度：",
            f"{len(score_records)}/{len(selected_samples)}",
        )

    print("\nDecomposition v2 全量评价完成！")
    print("评分结果保存在：", ragas_scores_file)


if __name__ == "__main__":
    asyncio.run(main(parse_args()))