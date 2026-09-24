"""
问题拆解检索测试脚本。

本文件用于验证：
新版 Question Decomposition Prompt 生成的子问题，
是否能够改善 RAGFlow 的知识库证据召回效果。

本脚本执行流程：
1. 从 question.json 读取指定测试问题；
2. 调用 decompose_question_node 生成子问题；
3. 调用 retrieve_subquestions_node 分别检索各子问题；
4. 汇总每个子问题检索到的 chunks；
5. 自动判断是否召回目标证据。

注意：
- 本脚本只测试“问题拆解 + 知识库检索”；
- 不合并证据；
- 不生成最终答案；
- 不调用 RAGAS；
- 不修改或覆盖原有实验结果文件；
- 运行前需要启动 Docker 和 RAGFlow。
"""
import re

from run_experiment import (
    load_questions,
    build_initial_state
)

from agent_loop_test import (
    decompose_question_node,
    review_decomposition_node,
    retrieve_subquestions_node
)

# 当前只测试 q19
TARGET_IDS = ["q19"]


def contains_q19_stability_evidence(text):
    """
    判断一个 chunk 是否包含 q19 需要的
    “明渠流速仪法稳定时间不少于30分钟”证据。
    """

    normalized_text = re.sub(
        r"\s+",
        "",
        str(text or "")
    ).lower()

    # 有的 chunk 会包含条款号，有的只包含条款正文
    if "3.1.7" in normalized_text:
        return True

    if "稳定时间不宜少于30" in normalized_text:
        return True

    if (
        "稳定时间" in normalized_text
        and "30min" in normalized_text
    ):
        return True

    return False


def make_preview(text, limit=1000):
    """
    把很长的 chunk 压缩成便于查看的预览。
    """

    compact_text = " ".join(
        str(text or "").split()
    )

    if len(compact_text) <= limit:
        return compact_text

    return compact_text[:limit] + "……"


def main():
    # 读取 question.json，并转换成按照题号查找的字典
    question_by_id = {
        item["id"]: item
        for item in load_questions()
    }

    for question_id in TARGET_IDS:
        test_case = question_by_id[question_id]

        print("\n" + "=" * 80)
        print(f"开始测试：{question_id}")
        print(f"原始问题：{test_case['question']}")
        print("=" * 80)

        # 创建一份全新的 State
        state = build_initial_state(
            test_case["question"]
        )

        # 本次强制测试复杂问题拆解路线
        state["question_type"] = "complex"

        # 第一步：使用新版 Prompt 拆解问题
        decompose_result = decompose_question_node(
            state
        )
        state.update(decompose_result)
        # 第二步：审查并按需修复第一次拆解
        review_result = review_decomposition_node(
            state
        )
        state.update(review_result)
        sub_questions = (
            state.get("sub_questions") or []

        )

        if not sub_questions:
            print(
                "\n拆解失败，没有合法子问题，"
                "本次不再进行检索。"
            )
            continue

        print("\n准备使用以下子问题进行真实检索：")

        for index, sub_question in enumerate(
            sub_questions,
            start=1
        ):
            print(f"{index}. {sub_question}")

        # 第二步：分别检索每一个子问题
        retrieval_result = retrieve_subquestions_node(
            state
        )
        state.update(retrieval_result)

        sub_evidences = (
            state.get("sub_evidences") or []
        )

        # 直接命中：
        # “稳定/等待”子问题自己检索到了30min证据。
        direct_evidence_hits = []

        # 偶然命中：
        # 其他子问题返回的大chunk顺带包含30min证据。
        incidental_evidence_hits = []

        print("\n" + "=" * 80)
        print("各子问题检索结果汇总")
        print("=" * 80)

        for sub_index, evidence in enumerate(
                sub_evidences,
                start=1
        ):
            sub_question = evidence.get(
                "sub_question",
                ""
            )

            chunks = evidence.get("chunks") or []

            # 判断当前子问题是否负责检索稳定时间。
            is_stability_question = any(
                keyword in sub_question
                for keyword in (
                    "稳定",
                    "等待",
                    "时长",
                    "时间"
                )
            )

            print(
                f"\n子问题 {sub_index}："
                f"{sub_question}"
            )
            print(f"检索到的 chunk 数量：{len(chunks)}")

            for chunk_index, chunk in enumerate(
                    chunks,
                    start=1
            ):
                is_target_evidence = (
                    contains_q19_stability_evidence(
                        chunk
                    )
                )

                if is_target_evidence:
                    hit_record = {
                        "sub_question": sub_question,
                        "chunk_index": chunk_index,
                        "chunk": chunk
                    }

                    if is_stability_question:
                        direct_evidence_hits.append(
                            hit_record
                        )
                        marker = "【直接命中目标证据】"
                    else:
                        incidental_evidence_hits.append(
                            hit_record
                        )
                        marker = "【偶然命中目标证据】"

                else:
                    marker = "【普通候选证据】"

                # 稳定时间子问题的所有chunk都显示；
                # 其他子问题只显示偶然命中的chunk。
                if (
                        is_stability_question
                        or is_target_evidence
                ):
                    print(
                        f"\n  {marker} "
                        f"Chunk {chunk_index}"
                    )
                    print(
                        "  "
                        + make_preview(chunk)
                    )

        print("\n" + "=" * 80)
        print("q19 目标证据检查结果")
        print("=" * 80)

        if direct_evidence_hits:
            print(
                "直接命中成功：负责检索稳定时间的"
                "子问题找到了“稳定时间不少于30分钟”"
                "相关证据。"
            )

            for hit_index, hit in enumerate(
                    direct_evidence_hits,
                    start=1
            ):
                print(
                    f"\n直接命中 {hit_index} 来自子问题："
                )
                print(hit["sub_question"])
                print(
                    f"对应 Chunk："
                    f"{hit['chunk_index']}"
                )

            if incidental_evidence_hits:
                print(
                    "\n此外，其他子问题也偶然带回了"
                    "相同的目标证据。"
                )

                for hit_index, hit in enumerate(
                        incidental_evidence_hits,
                        start=1
                ):
                    print(
                        f"\n偶然命中 {hit_index} 来自子问题："
                    )
                    print(hit["sub_question"])
                    print(
                        f"对应 Chunk："
                        f"{hit['chunk_index']}"
                    )

        elif incidental_evidence_hits:
            print(
                "仅偶然命中：总证据池中虽然出现了"
                "“稳定时间不少于30分钟”，"
                "但负责稳定时间的子问题没有直接找到它。"
            )
            print(
                "本次应判定为：目标子问题定向检索失败。"
            )

            for hit_index, hit in enumerate(
                    incidental_evidence_hits,
                    start=1
            ):
                print(
                    f"\n偶然命中 {hit_index} 来自子问题："
                )
                print(hit["sub_question"])
                print(
                    f"对应 Chunk："
                    f"{hit['chunk_index']}"
                )

        else:
            print(
                "完全未命中：所有子问题的检索结果中，"
                "都没有发现“稳定时间不少于30分钟”"
                "相关证据。"
            )


if __name__ == "__main__":
    main()