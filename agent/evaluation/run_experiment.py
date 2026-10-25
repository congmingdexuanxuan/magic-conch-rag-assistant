"""
实验监考脚本：

question.json
    -> test_case
    -> 分别运行 Baseline / Decomposition
    -> Agent 通过 state 传递中间数据
    -> 整理成 result
    -> 保存到 results/*.json
test_case
→ question.json 中的一道题，包含问题、参考答案、证据标注

state
→ 节点运行过程中传来传去的“公文包”

result
→ 一条实验完成后保存进 JSON 的实验记录

Baseline:
    retrieve -> generate

Decomposition:
    decompose -> review -> retrieve_subquestions
    -> merge_evidence -> generate

注意：
    这里主要控制实验流程，
    真正的 Agent 节点实现来自 agent_loop_test.py。
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path
import argparse
import re

# 当前 run_experiment.py 所在的 evaluation 目录
EVALUATION_DIR = Path(__file__).resolve().parent

# Python 项目根目录，也就是 magic_conch_agent
PROJECT_ROOT = EVALUATION_DIR.parent

# 让 evaluation 目录里的程序可以导入上一层的 agent_loop_test.py
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from agent_loop_test import (
    retrieve_node,
    generate_node,
    decompose_question_node,
    review_decomposition_node,
    retrieve_subquestions_node,
    merge_evidence_node,
    visual_evidence_node,
)

# 测试问题文件的位置，这里只是拼接出了路径没有读取数据
QUESTIONS_FILE = EVALUATION_DIR / "question.json"

# 实验结果保存目录
RESULTS_DIR = EVALUATION_DIR / "results"

# 两种实验方法分别保存
BASELINE_RESULTS_FILE = (
    RESULTS_DIR / "baseline_results.json"
)

DECOMPOSITION_RESULTS_FILE = (
    RESULTS_DIR / "decomposition_results_v2.json"
)

# 每一道测试题都必须包含这些字段
REQUIRED_FIELDS = {
    "id",
    "type",
    "question",
    "reference_answer",
    "required_evidence",
    "source_file",
    "source_section"
}

# 目前允许的三种问题类型
ALLOWED_TYPES = {
    "atomic",
    "compositional",
    "multi_evidence"
}


BENCHMARK_METADATA_FIELDS = (
    "scope",
    "modality",
    "difficulty",
    "standard_no",
    "pdf_pages",
    "asset_refs",
    "sources",
    "verification",
)

def get_benchmark_metadata(test_case):
    """
    保留新评测题库中的分组和证据标注。

    这些字段不会发送给 Agent，
    只会在实验结束后保存到结果中。
    """

    return {
        field_name: test_case[field_name]
        for field_name in BENCHMARK_METADATA_FIELDS
        if field_name in test_case
    }

def parse_args():
    parser = argparse.ArgumentParser(
        description="运行 Baseline 与 Decomposition 对照实验。"
    )

    parser.add_argument(
        "--questions-file",
        type=Path,
        default=QUESTIONS_FILE,
        help="问题集 JSON 文件路径。",
    )

    parser.add_argument(
        "--run-name",
        default="",
        help="实验名称；自定义题库必须指定，用于隔离实验结果。",
    )

    parser.add_argument(
        "--question-id",
        action="append",
        dest="question_ids",
        default=[],
        help="只运行指定题号，可以重复使用。",
    )

    parser.add_argument(
        "--limit",
        type=int,
        help="筛选后只取前 N 道题。",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只检查题库和参数，不调用模型和 RAGFlow。",
    )
    parser.add_argument(
        "--strategy",
        choices=(
            "baseline",
            "decomposition",
            "both",
        ),
        default="both",
        help="选择要运行的实验策略。",
    )

    return parser.parse_args()


# 把json数据加载进来
def load_questions(file_path=QUESTIONS_FILE):
    """
    读取并检查 question.json。
    如果数据格式有问题，程序会直接指出是哪一道题。
    """

    with open(file_path, "r", encoding="utf-8") as file:
        questions = json.load(file)

    # 最外层必须是列表，因为里面保存了多道题，上面load那里并不能保证返回的是list
    # 是靠json文件来确定的json文件最外层写的是什么他load出来就是什么
    if not isinstance(questions, list):
        raise ValueError("question.json 最外层必须是一个列表")

    question_ids = []

    for index, item in enumerate(questions, start=1):
        # 每一道题必须是一个字典
        if not isinstance(item, dict):
            raise ValueError(f"第 {index} 道题不是 JSON 对象")

        # 检查是否缺少字段
        missing_fields = REQUIRED_FIELDS - item.keys()

        if missing_fields:
            raise ValueError(
                f"第 {index} 道题缺少字段：{missing_fields}"
            )

        # 检查问题类型是否正确
        if item["type"] not in ALLOWED_TYPES:
            raise ValueError(
                f"{item['id']} 的问题类型不正确：{item['type']}"
            )

        # required_evidence 必须是列表
        if not isinstance(item["required_evidence"], list):
            raise ValueError(
                f"{item['id']} 的 required_evidence 必须是列表"
            )

        question_ids.append(item["id"])

    # 检查是否出现重复题号
    if len(question_ids) != len(set(question_ids)):
        raise ValueError("question.json 中存在重复的题目 id")

    return questions


# 在这个程序当中state只是一个普通的dict要和langgraph那里区分langgraph是一个更抽象的状态容器
def build_initial_state(question):
    """
    为一次实验创建全新的 AgentState。

    每道题、每种实验方法都应该使用新的 State，
    避免上一道题的数据影响下一道题。
    """

    return {
        # 用户最初的问题
        "question": question,

        # 普通检索及 rewrite 使用的字段
        "queries": [],
        "documents": "",
        "answer": "",
        "retry_count": 0,

        # 空字符串表示这次实验从新的 RAGFlow 会话开始
        "ragflow_session_id": "",

        # 普通 RAG 不进行问题拆解
        "question_type": "simple",

        # 复杂问题拆解相关字段，目前保持为空
        "sub_questions_draft": [],
        "sub_questions": [],
        "decomposition_status": "not_run",
        "decomposition_issues": [],
        "sub_evidences": [],
        "retrieved_chunks": [],
        "merged_documents": "",

        # 视觉检索与核验结果
        "visual_requests": [],
        "visual_evidences": [],
        "visual_evidence_text": "",
    }

def run_baseline(test_case):
    """
    运行普通 RAG：

    原问题
      -> retrieve_node
      -> generate_node
    """

    print("\n" + "=" * 70)
    print(
        f"[Baseline] 开始测试："
        f"{test_case['id']} - {test_case['question']}"
    )
    print("=" * 70)

    # 只把用户问题放入 AgentState
    # reference_answer 和 required_evidence 不会发送给 Agent
    # 每一道题都新建一份 State，防止上一道题的：检索资料、RAGFlow 会话、子问题之类的东西污染下一题
    # 这里没有把 reference_answer 交给 Agent，所以 Agent 不会偷看标准答案。
    state = build_initial_state(
        question=test_case["question"]
    )
    # 用来计时
    start_time = time.perf_counter()

    # 第一步：检索知识库
    retrieve_result = retrieve_node(state)

    # 把 retrieve_node 返回的新数据放回 State，这里在langgraph当中是由langgraph弄得这里要自己update
    state.update(retrieve_result)

    # 取出本次真正检索到的 chunks
    retrieved_chunks = (
            state.get("retrieved_chunks") or []
    )

    # 没有 chunk，说明没有得到可用于实验的知识库证据
    if not retrieved_chunks:
        status = "retrieval_failed"
        failure_reason = state.get(
            "documents",
            "没有检索到有效资料"
        )

        # 实验中不允许大模型脱离证据继续回答
        state["answer"] = ""

        print(
            "[Baseline] 没有检索到有效 chunk，"
            "本次不调用 generate_node。"
        )

    else:

        status = "success"
        failure_reason = ""

        # 子问题证据合并后，如果发现视觉资产，先核验原图。
        if state.get("visual_requests"):
            visual_result = visual_evidence_node(state)
            state.update(visual_result)

        # 根据文字证据和视觉核验证据回答原问题。
        generate_result = generate_node(state)
        state.update(generate_result)



    elapsed_seconds = time.perf_counter() - start_time

    # 整理本次实验结果
    result = {
        "id": test_case["id"],
        "type": test_case["type"],
        "strategy": "baseline",
        "status": status,
        "failure_reason": failure_reason,
        "question": test_case["question"],

        # 下面三个字段是标准答案，只用于实验结束后的比较
        "reference_answer": test_case["reference_answer"],
        "required_evidence": test_case["required_evidence"],
        "source_file": test_case["source_file"],
        "source_section": test_case["source_section"],
        **get_benchmark_metadata(test_case),

        # Agent 实际检索到的内容
        "retrieved_chunks": retrieved_chunks,
        "documents": state.get(
            "documents",
            ""
        ),
        "visual_requests": state.get("visual_requests") or [],
        "visual_evidences": state.get("visual_evidences") or [],
        "visual_evidence_text": state.get("visual_evidence_text", ""),

        # Agent 最终生成的答案
        "answer": state.get(
            "answer",
            ""
        ),

        # 本次运行时间
        "latency_seconds": round(
            elapsed_seconds,
            2
        )
    }

    return result


def collect_subquestion_chunks(sub_evidences):
    """
    把所有子问题检索到的 chunks 收集到一个列表中。

    sub_evidences 仍然保留每个子问题和资料之间的对应关系；
    这里收集出的列表主要用于统计和保存实验结果。
    """

    all_chunks = []

    for evidence in sub_evidences:
        chunks = evidence.get("chunks", []) or []

        for chunk in chunks:
            chunk_text = str(chunk or "").strip()

            if chunk_text:
                all_chunks.append(chunk_text)

    return all_chunks

def run_decomposition(test_case):
    """
    运行 Question Decomposition RAG：

    原问题
      -> decompose_question_node
      -> review_decomposition_node
      -> retrieve_subquestions_node
      -> merge_evidence_node
      -> generate_node
    """

    print("\n" + "=" * 70)
    print(
        f"[Decomposition] 开始测试："
        f"{test_case['id']} - {test_case['question']}"
    )
    print("=" * 70)

    # 为对照组创建一份全新的 State
    # 不继承 baseline 的 session 和检索资料
    state = build_initial_state(
        question=test_case["question"]
    )

    # 实验中强制执行问题拆解
    state["question_type"] = "complex"

    start_time = time.perf_counter()

    # 第一步：生成候选子问题
    decompose_result = decompose_question_node(state)
    state.update(decompose_result)

    draft_sub_questions = (
        state.get("sub_questions_draft") or []
    )

    # 第二步：审查候选子问题，并在必要时修复一次
    review_result = review_decomposition_node(state)
    state.update(review_result)

    sub_questions = state.get("sub_questions") or []

    # 提前定义，保证后面整理结果时一定存在
    sub_evidences = []
    retrieved_chunks = []
    successful_subquestion_count = 0

    # 拆解失败时，不退回 baseline
    # 因为本实验需要如实记录拆解失败
    if not sub_questions:
        status = "decomposition_failed"
        decomposition_issues = (
            state.get("decomposition_issues") or []
        )
        failure_reason = (
            "; ".join(decomposition_issues)
            or "没有得到合法的 2～5 个子问题"
        )
        state["answer"] = ""

        print(
            "[Decomposition] 问题拆解失败，"
            "本次不进行检索和生成。"
        )

    else:
        # 第三步：逐个检索所有子问题
        retrieval_result = retrieve_subquestions_node(state)
        state.update(retrieval_result)

        sub_evidences = state.get("sub_evidences") or []

        # 第四步：合并、去重所有子问题的资料
        merge_result = merge_evidence_node(state)
        state.update(merge_result)

        # 把所有子问题的原始 chunks 收集起来
        retrieved_chunks = collect_subquestion_chunks(
            sub_evidences
        )

        # 统计有多少子问题真正检索到了资料
        successful_subquestion_count = sum(
            1
            for evidence in sub_evidences
            if evidence.get("chunks")
        )

        # 所有子问题都没有检索到证据
        if not retrieved_chunks:
            status = "retrieval_failed"
            failure_reason = (
                "所有子问题都没有检索到有效 chunk"
            )
            state["answer"] = ""

            print(
                "[Decomposition] 没有检索到有效 chunk，"
                "本次不调用 generate_node。"
            )

        else:
            status = "success"
            failure_reason = ""

            # 子问题证据合并后，如果发现视觉资产，先核验原图。
            if state.get("visual_requests"):
                visual_result = visual_evidence_node(state)
                state.update(visual_result)

            # 根据文字证据和视觉核验证据回答原问题。
            generate_result = generate_node(state)
            state.update(generate_result)
    elapsed_seconds = time.perf_counter() - start_time

    result = {
        "id": test_case["id"],
        "type": test_case["type"],
        "strategy": "decomposition_v2",
        "status": status,
        "failure_reason": failure_reason,
        "question": test_case["question"],

        # 标准答案，只用于实验结束后的评价
        "reference_answer": test_case["reference_answer"],
        "required_evidence": test_case["required_evidence"],
        "source_file": test_case["source_file"],
        "source_section": test_case["source_section"],
        **get_benchmark_metadata(test_case),
        # 拆解过程
        "draft_sub_questions": draft_sub_questions,
        "sub_questions": sub_questions,
        "decomposition_status": state.get(
            "decomposition_status",
            "not_run"
        ),
        "decomposition_issues": (
            state.get("decomposition_issues") or []
        ),
        "sub_evidences": sub_evidences,
        "successful_subquestion_count": (
            successful_subquestion_count
        ),

        # 检索和合并结果
        "retrieved_chunks": retrieved_chunks,
        "merged_documents": state.get(
            "merged_documents",
            ""
        ),
        "documents": state.get(
            "documents",
            ""
        ),
        "visual_requests": state.get("visual_requests") or [],
        "visual_evidences": state.get("visual_evidences") or [],
        "visual_evidence_text": state.get("visual_evidence_text", ""),
        # 最终答案和耗时
        "answer": state.get(
            "answer",
            ""
        ),
        "latency_seconds": round(
            elapsed_seconds,
            2
        )
    }

    return result

def load_existing_results(file_path):
    """
    读取以前已经完成的实验结果。

    第一次运行时文件不存在，返回空列表。
    """

    if not file_path.exists():
        return []

    with open(file_path, "r", encoding="utf-8") as file:
        results = json.load(file)

    if not isinstance(results, list):
        raise ValueError(
            f"{file_path.name} 最外层必须是列表"
        )

    return results


def save_results(file_path, results):

    """
    把当前实验结果立即保存到 JSON。

    先写入临时文件，再替换正式文件，
    避免程序恰好在写文件时中断导致文件损坏。
    """

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = file_path.with_suffix(
        file_path.suffix + ".tmp"
    )

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=2
        )

    temporary_path.replace(file_path)


def upsert_result(results, new_result):
    """
    保存新结果。

    如果这道题以前有失败记录，就用新结果替换；
    如果没有，就添加到结果列表。
    然后再根据id进行排序
    """

    updated_results = [
        result
        for result in results
        if result.get("id") != new_result["id"]
    ]

    updated_results.append(new_result)

    # 按照 q01、q02……的顺序保存
    updated_results.sort(
        key=lambda result: result["id"]
    )

    return updated_results


def build_runtime_error_result(
    test_case,
    strategy,
    error
):
    """
    某道题发生意外时，保存错误信息，这里需要传入的信息是当前是哪道题，跑的是哪种实验以及异常对象
    然后继续运行后面的题目。
    """

    return {
        "id": test_case["id"],
        "type": test_case["type"],
        "strategy": strategy,
        "status": "runtime_error",
        "failure_reason": (
            f"{type(error).__name__}: {error}"
        ),
        "question": test_case["question"],
        "reference_answer": (
            test_case["reference_answer"]
        ),
        "required_evidence": (
            test_case["required_evidence"]
        ),
        "source_file": test_case["source_file"],
        "source_section": (
            test_case["source_section"]
        ),
        **get_benchmark_metadata(test_case),
        "retrieved_chunks": [],
        "documents": "",
        "answer": "",
        "latency_seconds": None
    }


def main():
    args = parse_args()

    questions_file = args.questions_file.expanduser().resolve()
    default_questions_file = QUESTIONS_FILE.resolve()

    if not questions_file.is_file():
        raise FileNotFoundError(
            f"找不到问题集文件：{questions_file}"
        )

    if questions_file != default_questions_file:
        if not args.run_name:
            raise ValueError(
                "使用自定义题库时必须指定 --run-name，"
                "避免和旧实验结果混在一起。"
            )

    if args.run_name:
        if (
            args.run_name in {".", ".."}
            or not re.fullmatch(
                r"[A-Za-z0-9._-]+",
                args.run_name,
            )
        ):
            raise ValueError(
                "run-name 只能包含英文字母、数字、"
                "点、下划线和短横线。"
            )

        current_results_dir = (
            RESULTS_DIR / args.run_name
        )
        baseline_results_file = (
            current_results_dir
            / "baseline_results.json"
        )
        decomposition_results_file = (
            current_results_dir
            / "decomposition_results_v2.json"
        )
    else:
        baseline_results_file = (
            BASELINE_RESULTS_FILE
        )
        decomposition_results_file = (
            DECOMPOSITION_RESULTS_FILE
        )

    # 把问题导入
    questions = load_questions(questions_file)

    # 按题号筛选，保持题库原有顺序。
    if args.question_ids:
        requested_ids = set(args.question_ids)
        available_ids = {
            item["id"]
            for item in questions
        }

        unknown_ids = sorted(
            requested_ids - available_ids
        )

        if unknown_ids:
            raise ValueError(
                "问题集中不存在这些题号："
                + ", ".join(unknown_ids)
            )

        questions = [
            item
            for item in questions
            if item["id"] in requested_ids
        ]

    # 限制本次运行数量。
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError(
                "--limit 必须大于 0"
            )

        questions = questions[:args.limit]

    if not questions:
        raise ValueError(
            "筛选后没有可运行的问题"
        )

    # 这里Counter用来当作计数器计算atomic和compositional还有multi_evidence的数量
    type_counts = Counter(
        item["type"] for item in questions
    )
    # 前面那里load检查没问题，就是外面是list还有是不是json什么的
    print("测试数据集检查通过！")
    print(f"问题总数：{len(questions)}")

    for question_type in sorted(ALLOWED_TYPES):
        print(
            f"{question_type}："
            f"{type_counts[question_type]} 道"
        )

    print(f"问题集：{questions_file}")
    print(
        "Baseline 结果："
        f"{baseline_results_file}"
    )
    print(
        "Decomposition 结果："
        f"{decomposition_results_file}"
    )

    if args.dry_run:
        print(
            "dry-run 检查完成，"
            "没有调用模型、RAGFlow，也没有写入结果。"
        )
        return

    # 读取以前已经保存的结果，如果是第一次运行文件还不存在的话就是返回一个空list
    baseline_results = load_existing_results(
        baseline_results_file
    )

    decomposition_results = load_existing_results(
        decomposition_results_file
    )

    # runtime_error 代表上次没有正常完成，
    # 因此下次启动时需要重新尝试
    # 已经完成的baseline问题
    completed_baseline_ids = {
        result["id"]
        for result in baseline_results
        if result.get("status") != "runtime_error"
    }
    # 已经完成的decomposition问题
    completed_decomposition_ids = {
        result["id"]
        for result in decomposition_results
        if result.get("status") != "runtime_error"
    }

    # 自动遍历全部24道题
    for index, test_case in enumerate(
        questions,
        start=1
    ):
        question_id = test_case["id"]

        print("\n" + "#" * 70)
        print(
            f"总进度：{index}/{len(questions)}"
            f"    当前题目：{question_id}"
        )
        print("#" * 70)

        # 普通RAG已经运行过的问题跳过
        if args.strategy not in {
            "baseline",
            "both",
        }:
            print(
                f"[跳过] 本次未选择 Baseline。"
            )

        elif question_id in completed_baseline_ids:
            print(
                f"[跳过] {question_id} 的 "
                f"Baseline 已经完成。"
            )
        # 运行普通RAG对问题检索
        else:
            try:
                baseline_result = run_baseline(
                    test_case
                )

            except Exception as error:
                print(
                    f"[Baseline] {question_id} "
                    f"发生异常：{error}"
                )

                baseline_result = (
                    build_runtime_error_result(
                        test_case,
                        "baseline",
                        error
                    )
                )

            baseline_results = upsert_result(
                baseline_results,
                baseline_result
            )

            save_results(
                baseline_results_file,
                baseline_results
            )

            if (
                baseline_result["status"]
                != "runtime_error"
            ):
                completed_baseline_ids.add(
                    question_id
                )

            print(
                f"[已保存] {question_id} Baseline，"
                f"状态：{baseline_result['status']}"
            )

        # =====================================
        # 运行问题拆解 RAG
        # =====================================
        if args.strategy not in {
            "decomposition",
            "both",
        }:
            print(
                "[跳过] 本次未选择 "
                "Decomposition。"
            )

        elif (
            question_id
            in completed_decomposition_ids
        ):
            print(
                f"[跳过] {question_id} 的 "
                f"Decomposition 已经完成。"
            )

        else:
            try:
                decomposition_result = (
                    run_decomposition(test_case)
                )

            except Exception as error:
                print(
                    f"[Decomposition] {question_id} "
                    f"发生异常：{error}"
                )

                decomposition_result = (
                    build_runtime_error_result(
                        test_case,
                        "decomposition_v2",
                        error
                    )
                )

            decomposition_results = upsert_result(
                decomposition_results,
                decomposition_result
            )

            save_results(
                decomposition_results_file,
                decomposition_results
            )

            if (
                decomposition_result["status"]
                != "runtime_error"
            ):
                completed_decomposition_ids.add(
                    question_id
                )

            print(
                f"[已保存] {question_id} "
                f"Decomposition v2，状态："
                f"{decomposition_result['status']}"
            )

    # 全部运行结束后的汇总
    baseline_status_counts = Counter(
        result.get("status")
        for result in baseline_results
    )

    decomposition_status_counts = Counter(
        result.get("status")
        for result in decomposition_results
    )

    print("\n" + "=" * 70)
    print("本轮实验运行结束！")
    print(
        "Baseline 状态统计：",
        dict(baseline_status_counts)
    )
    print(
        "Decomposition v2 状态统计：",
        dict(decomposition_status_counts)
    )
    print(
        "Baseline 结果：",
        baseline_results_file
    )
    print(
        "Decomposition v2 结果：",
        decomposition_results_file
    )


if __name__ == "__main__":
    main()
