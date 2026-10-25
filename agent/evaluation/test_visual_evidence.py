"""测试视觉目录到结构化视觉证据的完整连接。"""

from __future__ import annotations

import json
import sys
from pathlib import Path


# 确保直接运行本文件时也能导入项目中的 vision 包。
PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )


from vision.visual_evidence import (
    run_visual_evidence,
)


OUTPUT_DIR = (
    PROJECT_ROOT
    / "ingestion"
    / "output"
    / "sl105-2007-siliconflow-v1"
)

CHUNKS_PATH = (
    OUTPUT_DIR
    / "chunks.json"
)

QUESTION = (
    "磷化底漆作为下层涂料时，"
    "氯化橡胶类涂料能否作为上层涂料？"
)

EXPECTED_ASSET_REF = (
    "sl105-2007-siliconflow-v1"
    "::page-0029-table-01"
)


def load_visual_chunk_texts() -> list[str]:
    """从 chunks.json 中读取视觉目录 chunks。"""

    if not CHUNKS_PATH.is_file():
        raise FileNotFoundError(
            f"没有找到切块结果：{CHUNKS_PATH}"
        )

    records = json.loads(
        CHUNKS_PATH.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(
        records,
        list,
    ):
        raise RuntimeError(
            "chunks.json 顶层不是列表。"
        )

    visual_chunk_texts = [
        str(
            record.get(
                "content"
            )
            or ""
        )
        for record in records
        if (
            isinstance(
                record,
                dict,
            )
            and str(
                record.get(
                    "id"
                )
                or ""
            ).startswith(
                "visual-"
            )
        )
    ]

    if not visual_chunk_texts:
        raise RuntimeError(
            "chunks.json 中没有找到视觉 chunk。"
        )

    return visual_chunk_texts


def main() -> None:
    """执行一次真实的视觉证据核验。"""

    visual_chunk_texts = (
        load_visual_chunk_texts()
    )

    print(
        f"找到视觉 chunks："
        f"{len(visual_chunk_texts)}"
    )

    print(
        f"测试问题：{QUESTION}"
    )

    print(
        "正在执行视觉证据核验，"
        "本次最多调用一次 VLM..."
    )

    (
        visual_requests,
        visual_evidences,
        visual_evidence_text,
    ) = run_visual_evidence(
        visual_chunk_texts,
        question=QUESTION,
        max_requests=1,
    )

    print(
        "\n视觉请求："
    )

    print(
        json.dumps(
            visual_requests,
            ensure_ascii=False,
            indent=2,
        )
    )

    print(
        "\n结构化视觉证据："
    )

    print(
        json.dumps(
            visual_evidences,
            ensure_ascii=False,
            indent=2,
        )
    )

    print(
        "\n提供给最终生成节点的文字："
    )

    print(
        visual_evidence_text
    )

    if len(visual_requests) != 1:
        raise RuntimeError(
            "预期提取 1 个视觉请求，"
            f"实际得到 {len(visual_requests)} 个。"
        )

    if (
        visual_requests[0][
            "asset_ref"
        ]
        != EXPECTED_ASSET_REF
    ):
        raise RuntimeError(
            "提取到的 asset_ref 不正确。"
        )

    if len(visual_evidences) != 1:
        raise RuntimeError(
            "预期得到 1 条视觉证据，"
            f"实际得到 {len(visual_evidences)} 条。"
        )

    evidence = (
        visual_evidences[0]
    )

    if not evidence.get(
        "accepted"
    ):
        raise RuntimeError(
            "视觉证据没有通过自动验收："
            f"status={evidence.get('status')}, "
            f"reason={evidence.get('reason')}, "
            f"error={evidence.get('error')}"
        )

    if not evidence.get(
        "answer"
    ):
        raise RuntimeError(
            "视觉证据通过验收，"
            "但没有返回答案。"
        )

    print(
        "\n测试结果：通过。"
    )

    print(
        "视觉目录已经成功连接到"
        "本地图片和 VLM。"
    )


if __name__ == "__main__":
    main()