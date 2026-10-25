"""测试视觉问题在 LangGraph 中的完整处理链路。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


# 项目根目录：
# D:\magic_conch\magic_conch_agent
PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)

# 保证直接运行当前文件时，
# 可以导入项目根目录中的模块。
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )


from agent_loop_test import app


QUESTION = (
    "磷化底漆作为下层涂料时，"
    "氯化橡胶类涂料能否作为上层涂料？"
)

EXPECTED_ASSET_REF = (
    "sl105-2007-siliconflow-v1"
    "::page-0029-table-01"
)


class AgentVisualFlowTestError(
    RuntimeError
):
    """整条视觉问答链路测试失败。"""


def build_initial_state() -> dict[str, Any]:
    """创建一个不携带旧会话的初始状态。"""

    return {
        "question": QUESTION,
        "queries": [],
        "documents": "",
        "answer": "",
        "retry_count": 0,

        # 使用空字符串，确保本次测试
        # 从新的 RAGFlow 会话开始。
        "ragflow_session_id": "",

        # 问题分类和拆解相关字段。
        "question_type": "simple",
        "sub_questions": [],
        "sub_questions_draft": [],
        "sub_evidences": [],
        "decomposition_status": "not_run",
        "decomposition_issues": [],

        # 检索结果字段。
        "retrieved_chunks": [],
        "merged_documents": "",

        # 视觉处理字段。
        "visual_requests": [],
        "visual_evidences": [],
        "visual_evidence_text": "",
    }


def simplify_visual_requests(
    visual_requests: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """只保留适合在控制台查看的视觉请求字段。"""

    return [
        {
            "asset_ref": str(
                request.get("asset_ref")
                or ""
            ),
            "question": str(
                request.get("question")
                or ""
            ),
        }
        for request in visual_requests
    ]


def simplify_visual_evidences(
    visual_evidences: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """隐藏冗长内容，只显示关键核验结果。"""

    summaries: list[
        dict[str, Any]
    ] = []

    for evidence in visual_evidences:
        source = (
            evidence.get("source")
            or {}
        )

        summaries.append({
            "asset_ref": evidence.get(
                "asset_ref"
            ),
            "status": evidence.get(
                "status"
            ),
            "accepted": evidence.get(
                "accepted"
            ),
            "image_relevant": evidence.get(
                "image_relevant"
            ),
            "answer": evidence.get(
                "answer"
            ),
            "reason": evidence.get(
                "reason"
            ),
            "source_file": source.get(
                "source_file"
            ),
            "page_number": source.get(
                "page_number"
            ),
            "model": evidence.get(
                "model"
            ),
        })

    return summaries


def main() -> None:
    """运行一次真实的端到端视觉问答测试。"""

    print(
        "\n========== 整链路视觉问答测试 =========="
    )
    print(f"测试问题：{QUESTION}")
    print(
        "提醒：本次将真实调用 RAGFlow、"
        "LLM 和 VLM。\n"
    )

    initial_state = (
        build_initial_state()
    )

    final_state = app.invoke(
        initial_state,
        config={
            # 即使发生检索重写循环，
            # 也为工作流保留足够的步数。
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

    visual_evidence_text = str(
        final_state.get(
            "visual_evidence_text"
        )
        or ""
    ).strip()

    final_answer = str(
        final_state.get("answer")
        or ""
    ).strip()

    print(
        "\n---------- 路由结果 ----------"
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
        "是否取得 RAGFlow 会话："
        f"{bool(final_state.get('ragflow_session_id'))}"
    )

    print(
        "\n---------- 视觉请求 ----------"
    )
    print(
        json.dumps(
            simplify_visual_requests(
                visual_requests
            ),
            ensure_ascii=False,
            indent=2,
        )
    )

    print(
        "\n---------- 视觉核验结果 ----------"
    )
    print(
        json.dumps(
            simplify_visual_evidences(
                visual_evidences
            ),
            ensure_ascii=False,
            indent=2,
        )
    )

    print(
        "\n---------- 提供给生成节点的视觉证据 ----------"
    )
    print(
        visual_evidence_text
        or "无"
    )

    print(
        "\n---------- 最终答案 ----------"
    )
    print(
        final_answer
        or "无"
    )

    # 下面开始执行自动验收。
    if not visual_requests:
        raise AgentVisualFlowTestError(
            "RAGFlow 没有召回视觉目录 chunk，"
            "因此没有产生 visual_requests。"
        )

    asset_refs = {
        str(
            request.get("asset_ref")
            or ""
        )
        for request in visual_requests
    }

    if EXPECTED_ASSET_REF not in asset_refs:
        raise AgentVisualFlowTestError(
            "召回了视觉请求，但没有找到"
            f"预期资产：{EXPECTED_ASSET_REF}"
        )

    if not visual_evidences:
        raise AgentVisualFlowTestError(
            "已经产生视觉请求，"
            "但没有得到任何视觉核验结果。"
        )

    accepted_evidences = [
        evidence
        for evidence in visual_evidences
        if evidence.get("accepted")
    ]

    if not accepted_evidences:
        raise AgentVisualFlowTestError(
            "VLM 返回了结果，"
            "但没有任何结果通过可信检查。"
        )

    if not visual_evidence_text:
        raise AgentVisualFlowTestError(
            "视觉核验已完成，"
            "但没有生成可供最终模型使用的证据文字。"
        )

    if not final_answer:
        raise AgentVisualFlowTestError(
            "工作流执行结束，"
            "但最终答案为空。"
        )

    print(
        "\n测试结果：通过。"
    )
    print(
        "RAGFlow 视觉目录、本地图片、VLM "
        "和最终生成节点已经成功连通。"
    )


if __name__ == "__main__":
    main()