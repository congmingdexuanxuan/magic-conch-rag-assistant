"""
只测试问题拆解和审查修复，不调用 RAGFlow，
也不生成最终答案。

流程：

原问题
  -> decompose_question_node
  -> review_decomposition_node
  -> 打印候选问题和最终问题
"""

from run_experiment import (
    load_questions,
    build_initial_state
)

from agent_loop_test import (
    decompose_question_node,
    review_decomposition_node
)


TARGET_IDS = [
    "q14",
    "q17",
    "q19",
    "q10",
    "q18",
]


questions = {
    item["id"]: item
    for item in load_questions()
}


for question_id in TARGET_IDS:
    case = questions[question_id]

    state = build_initial_state(
        case["question"]
    )

    # 第一次拆解
    decompose_result = decompose_question_node(
        state
    )
    state.update(decompose_result)

    # 审查并按需修复一次
    review_result = review_decomposition_node(
        state
    )
    state.update(review_result)

    draft_questions = (
        state.get("sub_questions_draft")
        or []
    )

    final_questions = (
        state.get("sub_questions")
        or []
    )

    print("\n" + "=" * 70)
    print(
        f"{question_id} "
        f"{case['question']}"
    )

    print(
        f"\n第一次拆解："
        f"{len(draft_questions)} 个"
    )

    for index, question in enumerate(
        draft_questions,
        start=1
    ):
        print(f"  {index}. {question}")

    print(
        "\n审查状态：",
        state.get("decomposition_status")
    )

    print(
        f"最终子问题："
        f"{len(final_questions)} 个"
    )

    for index, question in enumerate(
        final_questions,
        start=1
    ):
        print(f"  {index}. {question}")

    issues = (
        state.get("decomposition_issues")
        or []
    )

    if issues:
        print("\n发现的问题：")

        for issue in issues:
            print(f"  - {issue}")