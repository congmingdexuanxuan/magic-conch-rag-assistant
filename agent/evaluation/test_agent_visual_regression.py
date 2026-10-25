"""逐个运行 LangGraph 视觉问答回归用例。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )


from agent_loop_test import app


EXPECTED_ASSET_REF = (
    "sl105-2007-siliconflow-v1"
    "::page-0029-table-01"
)


# 每组中的关键词只需命中一个；
# 但不同关键词组必须全部满足。
TEST_CASES: dict[
    str,
    dict[str, Any],
] = {
    "can": {
        "description": "○—可",
        "question": (
            "磷化底漆作为下层涂料时，"
            "氯化橡胶类涂料能否作为上层涂料？"
        ),
        "expect_visual": True,
        "visual_marker_groups": (
            (
                "可以",
                "可配套",
                "允许",
            ),
        ),
        "answer_marker_groups": (
            (
                "可以",
                "可配套",
                "允许",
            ),
        ),
    },

    "conditional": {
        "description": "△—根据条件而定",
        "question": (
            "磷化底漆作为下层涂料时，"
            "环氧云铁涂料能否作为上层涂料？"
        ),
        "expect_visual": True,
        "visual_marker_groups": (
            (
                "根据条件",
                "条件而定",
                "视条件",
            ),
            (
                "涂覆间隔",
                "间隔时间",
            ),
        ),
        "answer_marker_groups": (
            (
                "根据条件",
                "条件而定",
                "视条件",
            ),
            (
                "涂覆间隔",
                "间隔时间",
            ),
        ),
    },

    "cannot": {
        "description": "×—不可",
        "question": (
            "磷化底漆作为下层涂料时，"
            "氟碳涂料能否作为上层涂料？"
        ),
        "expect_visual": True,
        "visual_marker_groups": (
            (
                "不可",
                "不能",
                "不可以",
                "不允许",
            ),
        ),
        "answer_marker_groups": (
            (
                "不可",
                "不能",
                "不可以",
                "不允许",
            ),
        ),
    },

    "text": {
        "description": "普通文字条款，不应调用 VLM",
        "question": (
            "牺牲阳极阴极保护系统施工结束后，"
            "应核查阳极安装的哪些内容？"
        ),
        "expect_visual": False,
        "visual_marker_groups": (),
        "answer_marker_groups": (
            ("数量",),
            ("位置",),
            ("连接",),
        ),
    },
}


class RegressionTestError(
    RuntimeError
):
    """单个回归用例没有满足预期。"""


def build_initial_state(
    question: str,
) -> dict[str, Any]:
    """为每个用例创建全新会话状态。"""

    return {
        "question": question,
        "queries": [],
        "documents": "",
        "answer": "",
        "retry_count": 0,
        "ragflow_session_id": "",

        "question_type": "simple",
        "sub_questions": [],
        "sub_questions_draft": [],
        "sub_evidences": [],
        "decomposition_status": "not_run",
        "decomposition_issues": [],

        "retrieved_chunks": [],
        "merged_documents": "",

        "visual_requests": [],
        "visual_evidences": [],
        "visual_evidence_text": "",
    }


def find_missing_marker_groups(
    text: str,
    marker_groups: tuple[
        tuple[str, ...],
        ...,
    ],
) -> list[tuple[str, ...]]:
    """找出完全没有命中的关键词组。"""

    normalized_text = str(
        text
        or ""
    ).replace(
        " ",
        "",
    )

    missing_groups: list[
        tuple[str, ...]
    ] = []

    for marker_group in marker_groups:
        found = any(
            marker.replace(
                " ",
                "",
            ) in normalized_text
            for marker in marker_group
        )

        if not found:
            missing_groups.append(
                marker_group
            )

    return missing_groups


def collect_visual_evidence_text(
    visual_evidences: list[
        dict[str, Any]
    ],
) -> str:
    """把视觉证据的关键文字拼接起来用于验收。"""

    parts: list[str] = []

    for evidence in visual_evidences:
        parts.append(
            str(
                evidence.get("answer")
                or ""
            )
        )

        parts.append(
            str(
                evidence.get("reason")
                or ""
            )
        )

        observations = (
            evidence.get("observations")
            or []
        )

        parts.extend(
            str(item)
            for item in observations
        )

    return "\n".join(parts)


def run_case(
    case_name: str,
) -> None:
    """真实运行一个指定用例。"""

    case = TEST_CASES[case_name]
    question = str(case["question"])

    print(
        "\n========================================"
    )
    print(
        f"回归用例：{case_name}"
    )
    print(
        f"预期类型：{case['description']}"
    )
    print(
        f"测试问题：{question}"
    )
    print(
        "本次将使用新的 RAGFlow 会话。\n"
    )

    final_state = app.invoke(
        build_initial_state(
            question
        ),
        config={
            "recursion_limit": 40,
        },
    )

    visual_requests = list(
        final_state.get(
            "visual_requests"
        )
        or []
    )

    visual_evidences = list(
        final_state.get(
            "visual_evidences"
        )
        or []
    )

    final_answer = str(
        final_state.get("answer")
        or ""
    ).strip()

    print(
        "\n---------- 回归结果摘要 ----------"
    )
    print(
        "问题类型："
        f"{final_state.get('question_type')}"
    )
    print(
        "检索重试次数："
        f"{final_state.get('retry_count')}"
    )
    print(
        "视觉请求数量："
        f"{len(visual_requests)}"
    )
    print(
        "视觉核验数量："
        f"{len(visual_evidences)}"
    )

    for index, evidence in enumerate(
        visual_evidences,
        start=1,
    ):
        print(
            f"视觉结果 {index}："
            f"status={evidence.get('status')}，"
            f"accepted={evidence.get('accepted')}，"
            f"answer={evidence.get('answer')}"
        )

    print(
        "\n最终答案："
    )
    print(
        final_answer
        or "无"
    )

    expect_visual = bool(
        case["expect_visual"]
    )

    if expect_visual:
        if not visual_requests:
            raise RegressionTestError(
                "该用例应该使用视觉证据，"
                "但没有产生视觉请求。"
            )

        asset_refs = {
            str(
                request.get("asset_ref")
                or ""
            )
            for request in visual_requests
        }

        if (
            EXPECTED_ASSET_REF
            not in asset_refs
        ):
            raise RegressionTestError(
                "没有召回预期视觉资产："
                f"{EXPECTED_ASSET_REF}"
            )

        accepted_evidences = [
            evidence
            for evidence in visual_evidences
            if (
                evidence.get("accepted")
                and str(
                    evidence.get(
                        "asset_ref"
                    )
                    or ""
                ) == EXPECTED_ASSET_REF
            )
        ]

        if not accepted_evidences:
            raise RegressionTestError(
                "已经召回图片，"
                "但没有视觉结果通过可信检查。"
            )

        visual_text = (
            collect_visual_evidence_text(
                accepted_evidences
            )
        )

        missing_visual_groups = (
            find_missing_marker_groups(
                visual_text,
                case[
                    "visual_marker_groups"
                ],
            )
        )

        if missing_visual_groups:
            raise RegressionTestError(
                "视觉证据没有包含预期含义，"
                f"缺少关键词组："
                f"{missing_visual_groups}"
            )

    else:
        if visual_requests:
            asset_refs = [
                str(
                    request.get(
                        "asset_ref"
                    )
                    or ""
                )
                for request
                in visual_requests
            ]

            raise RegressionTestError(
                "普通文字问题仍然产生了"
                "视觉请求，说明目前存在"
                "不必要的 VLM 调用。"
                f"视觉资产：{asset_refs}"
            )

        if visual_evidences:
            raise RegressionTestError(
                "普通文字问题不应产生"
                "视觉核验结果。"
            )

    if not final_answer:
        raise RegressionTestError(
            "最终答案为空。"
        )

    missing_answer_groups = (
        find_missing_marker_groups(
            final_answer,
            case[
                "answer_marker_groups"
            ],
        )
    )

    if missing_answer_groups:
        raise RegressionTestError(
            "最终答案没有包含预期含义，"
            f"缺少关键词组："
            f"{missing_answer_groups}"
        )

    print(
        f"\n测试结果："
        f"{case_name} 通过。"
    )


def parse_args() -> argparse.Namespace:
    """读取命令行选择的测试用例。"""

    parser = argparse.ArgumentParser(
        description=(
            "逐个运行视觉问答回归用例。"
        )
    )

    parser.add_argument(
        "--case",
        required=True,
        choices=sorted(
            TEST_CASES.keys()
        ),
        help=(
            "选择 can、conditional、"
            "cannot 或 text。"
        ),
    )

    return parser.parse_args()


def main() -> None:
    """命令行入口。"""

    args = parse_args()

    run_case(
        args.case
    )


if __name__ == "__main__":
    main()