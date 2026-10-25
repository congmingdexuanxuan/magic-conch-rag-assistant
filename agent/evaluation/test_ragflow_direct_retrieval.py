import os
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests
from dotenv import load_dotenv


# ============================================================
# 1. 固定测试数据
# ============================================================



# 使用已经验证成功的视觉问题，便于比较新旧检索路径。
QUESTION = (
    "磷化底漆作为下层涂料时，"
    "氯化橡胶类涂料能否作为上层涂料？"
)

# 期待召回的视觉资产编号。
EXPECTED_ASSET_REF = (
    "sl105-2007-siliconflow-v1::"
    "page-0029-table-01"
)


class DirectRetrievalTestError(RuntimeError):
    """直接检索测试失败。"""


# ============================================================
# 2. 读取项目配置
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"

load_dotenv(ENV_PATH)

DATASET_ID = os.getenv(
    "RAGFLOW_DATASET_ID",
    "",
).strip()

RAGFLOW_API_KEY = os.getenv(
    "RAGFLOW_API_KEY",
    "",
).strip()

# 优先使用专门的基础地址；
# 如果没有，就继续兼容项目原来的 RAGFLOW_URL。
RAGFLOW_CONFIGURED_URL = (
    os.getenv("RAGFLOW_BASE_URL", "").strip()
    or os.getenv("RAGFLOW_URL", "").strip()
)


def derive_api_base_url(configured_url: str) -> str:
    """
    将下面这些形式统一整理成 RAGFlow API 基础地址：

    http://localhost
    http://localhost/api/v1
    http://localhost/api/v1/chats/xxx/completions

    最终都会得到：
    http://localhost/api/v1
    """

    configured_url = configured_url.strip().rstrip("/")

    if not configured_url:
        raise DirectRetrievalTestError(
            "没有读取到 RAGFLOW_BASE_URL 或 RAGFLOW_URL。"
        )

    parsed = urlsplit(configured_url)

    if not parsed.scheme or not parsed.netloc:
        raise DirectRetrievalTestError(
            f"RAGFlow URL 不合法：{configured_url}"
        )

    api_marker = "/api/v1"
    path = parsed.path

    if api_marker in path:
        path = path[
            : path.index(api_marker) + len(api_marker)
        ]
    else:
        path = api_marker

    return f"{parsed.scheme}://{parsed.netloc}{path}"


def get_chunk_content(chunk: dict) -> str:
    """
    兼容不同 RAGFlow 版本可能使用的内容字段名。
    正常情况下首先使用 content。
    """

    content = (
        chunk.get("content")
        or chunk.get("content_with_weight")
        or chunk.get("content_ltks")
        or ""
    )

    return str(content).strip()


def format_score(value: object) -> str:
    """把相似度整理成容易阅读的格式。"""

    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "-"


# ============================================================
# 3. 调用 RAGFlow 的直接检索接口
# ============================================================

def main() -> None:
    if not ENV_PATH.exists():
        raise DirectRetrievalTestError(
            f"没有找到配置文件：{ENV_PATH}"
        )

    if not RAGFLOW_API_KEY:
        raise DirectRetrievalTestError(
            "没有读取到 RAGFLOW_API_KEY。"
        )
    if not DATASET_ID:
        raise DirectRetrievalTestError(
            "没有读取到 RAGFLOW_DATASET_ID。"
        )
    api_base_url = derive_api_base_url(
        RAGFLOW_CONFIGURED_URL
    )

    retrieval_url = f"{api_base_url}/retrieval"

    headers = {
        "Authorization": (
            f"Bearer {RAGFLOW_API_KEY}"
        ),
        "Content-Type": "application/json",
    }

    payload = {
        "question": QUESTION,
        "dataset_ids": [DATASET_ID],
        "page": 1,
        "page_size": 8,
        "similarity_threshold": 0.2,
        "vector_similarity_weight": 0.3,
        "top_k": 1024,
    }

    print(f"RAGFlow 直接检索地址：{retrieval_url}")
    print(f"测试知识库 ID：{DATASET_ID}")
    print(f"测试问题：{QUESTION}")
    print("正在请求直接检索接口……")

    started_at = time.perf_counter()

    try:
        response = requests.post(
            retrieval_url,
            headers=headers,
            json=payload,
            timeout=(10, 120),
        )
    except requests.RequestException as error:
        raise DirectRetrievalTestError(
            f"无法连接 RAGFlow：{error}"
        ) from error

    elapsed_seconds = (
        time.perf_counter() - started_at
    )

    if not response.ok:
        raise DirectRetrievalTestError(
            "RAGFlow 直接检索返回错误：\n"
            f"HTTP {response.status_code}\n"
            f"{response.text[:1000]}"
        )

    try:
        response_data = response.json()
    except ValueError as error:
        raise DirectRetrievalTestError(
            "RAGFlow 返回的不是合法 JSON：\n"
            f"{response.text[:1000]}"
        ) from error

    if response_data.get("code") not in (0, "0"):
        raise DirectRetrievalTestError(
            "RAGFlow API 返回失败：\n"
            f"{response_data}"
        )

    data = response_data.get("data")

    if not isinstance(data, dict):
        raise DirectRetrievalTestError(
            "返回结果中的 data 不是对象。\n"
            f"顶层字段：{list(response_data.keys())}"
        )

    chunks = data.get("chunks", [])

    if not isinstance(chunks, list):
        raise DirectRetrievalTestError(
            "返回结果中的 data.chunks 不是列表。\n"
            f"data 字段：{list(data.keys())}"
        )

    print(
        f"\n直接检索完成，耗时："
        f"{elapsed_seconds:.2f} 秒"
    )
    print(
        f"RAGFlow 报告的总结果数："
        f"{data.get('total', len(chunks))}"
    )
    print(f"本次返回 chunks：{len(chunks)}")

    matched_rank = None

    for rank, chunk in enumerate(chunks, start=1):
        if not isinstance(chunk, dict):
            continue

        content = get_chunk_content(chunk)

        if EXPECTED_ASSET_REF in content:
            matched_rank = rank

        dataset_value = (
            chunk.get("dataset_id")
            or chunk.get("kb_id")
            or "-"
        )

        document_value = (
            chunk.get("document_name")
            or chunk.get("docnm_kw")
            or chunk.get("document_id")
            or "-"
        )

        preview = " ".join(content.split())
        preview = preview[:240]

        print(f"\n—— 第 {rank} 条 ——")
        print(
            "混合相似度："
            f"{format_score(chunk.get('similarity'))}"
        )
        print(
            "关键词相似度："
            f"{format_score(chunk.get('term_similarity'))}"
        )
        print(
            "向量相似度："
            f"{format_score(chunk.get('vector_similarity'))}"
        )
        print(f"知识库：{dataset_value}")
        print(f"文档：{document_value}")
        print(f"内容预览：{preview}")

    print("\n========================================")

    if matched_rank is None:
        raise DirectRetrievalTestError(
            "接口可以使用，但没有召回预期的视觉资产：\n"
            f"{EXPECTED_ASSET_REF}"
        )

    print("测试结果：通过。")
    print(
        "预期视觉资产已被召回，"
        f"位于第 {matched_rank} 条。"
    )
    print(
        "这说明可以绕过 RAGFlow 的答案生成，"
        "直接取得知识库 chunks。"
    )


if __name__ == "__main__":
    try:
        main()
    except DirectRetrievalTestError as error:
        print(f"\n测试结果：失败。\n{error}")
        raise SystemExit(1)