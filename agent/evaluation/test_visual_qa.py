
from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
"""
读取现有表C-1 PNG
→ 转成Base64
→ 连同一个问题发送给VLM
→ 要求返回行、列、符号、图例和结论
→ 在控制台打印JSON结果
"""
"""单张规范表格的 VLM 问答测试。

这个文件只验证：
本地图片 -> Base64 -> SiliconFlow VLM -> 结构化视觉证据。

暂时不连接 RAGFlow、LangGraph、Java 后端或前端。
"""

# 当前项目根目录：
# D:\magic_conch\magic_conch_agent
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 加载项目根目录下的 .env。
load_dotenv(PROJECT_ROOT / ".env")

# 本次测试使用的表 C-1 图片。
IMAGE_PATH = (
    PROJECT_ROOT
    / "ingestion"
    / "output"
    / "sl105-2007-siliconflow-v1"
    / "assets"
    / "tables"
    / "page_0029_table_01.png"
)

# 第一条固定测试问题。
QUESTION = (
    "磷化底漆作为下层涂料时，"
    "氯化橡胶类涂料能否作为上层涂料？"
)

# 这几个值只用于检查模型是否正确读到了表格，
# 不会发送给模型，避免模型直接照抄预期答案。
EXPECTED_ROW = "磷化底漆"
EXPECTED_COLUMN_KEYWORD = "氯化橡胶"
EXPECTED_CELL_SYMBOL = "○"
EXPECTED_LEGEND_MEANING = "可"


class VisualQATestError(RuntimeError):
    """单图视觉问答测试失败。"""


def image_to_data_uri(image_path: Path) -> str:
    """读取本地 PNG，并转换为接口可以接收的 Base64 Data URI。"""

    if not image_path.is_file():
        raise VisualQATestError(
            f"没有找到测试图片：{image_path}"
        )

    image_bytes = image_path.read_bytes()
    encoded_image = base64.b64encode(
        image_bytes
    ).decode("ascii")

    return (
        "data:image/png;base64,"
        f"{encoded_image}"
    )


def build_prompt(question: str) -> str:
    """生成严格的规范表格核验提示词。"""

    return f"""
你是一个负责核验水利工程规范图表的视觉助手。

你将看到：
- 标准：SL 105-2007
- PDF页码：29
- 表格：表 C-1 涂料配套性参考表
- 一张该表格的原始裁图

用户问题：
{question}

请严格执行以下步骤：

1. 判断图片是否确实包含能够回答问题的表格。
2. 找到“涂于下层的涂料”中的目标行。
3. 找到“涂于上层的涂料”中的目标列。
4. 读取行列交叉位置的原始符号。
5. 根据图片中的表格图例解释该符号。
6. 不得根据常识、外部知识或猜测补充答案。
7. 如果行名、列名、交叉符号或图例有任何一项看不清，
   status 必须返回 unreadable。
8. 如果问题表达存在多个可能对象，
   status 必须返回 ambiguous。
9. 如果图片与问题无关或图片不能回答问题，
   status 必须返回 not_answerable。

只返回一个 JSON 对象，不要使用 Markdown 代码块，
不要输出 JSON 以外的解释。

JSON 格式必须为：

{{
  "status": "answered | ambiguous | not_answerable | unreadable",
  "image_relevant": true,
  "row_label": "实际读取到的行名，无法确认时为 null",
  "column_label": "实际读取到的列名，无法确认时为 null",
  "cell_symbol": "交叉格原始符号，无法确认时为 null",
  "legend_meaning": "图例对应含义，无法确认时为 null",
  "answer": "简短结论，不能回答时为 null",
  "reason": "说明使用了哪一行、哪一列、哪个符号和哪条图例",
  "needs_human_review": false,
  "source": {{
    "standard_no": "SL 105-2007",
    "page": 29,
    "clause": "表C-1",
    "asset_id": "page-0029-table-01"
  }}
}}
""".strip()


def remove_json_fence(raw_text: str) -> str:
    """兼容模型偶尔返回的 ```json 代码块。"""

    cleaned = raw_text.strip()

    cleaned = re.sub(
        r"^```(?:json)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )

    cleaned = re.sub(
        r"\s*```$",
        "",
        cleaned,
    )

    # 如果模型在 JSON 前后夹带少量文字，
    # 尝试只截取最外层的大括号。
    json_start = cleaned.find("{")
    json_end = cleaned.rfind("}")

    if (
        json_start >= 0
        and json_end > json_start
    ):
        cleaned = cleaned[
            json_start : json_end + 1
        ]

    return cleaned.strip()


def call_vlm(
    *,
    image_path: Path,
    question: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """调用 SiliconFlow VLM，并返回解析结果与接口用量。"""

    api_key = (
        os.getenv("VLM_API_KEY", "").strip()
        or os.getenv("LLM_API_KEY", "").strip()
    )

    base_url = (
        os.getenv("VLM_BASE_URL", "").strip()
        or os.getenv("LLM_BASE_URL", "").strip()
        or "https://api.siliconflow.cn/v1"
    ).rstrip("/")

    model = os.getenv(
        "VLM_MODEL",
        "",
    ).strip()

    if not api_key:
        raise VisualQATestError(
            "没有读取到 VLM_API_KEY 或 LLM_API_KEY。"
        )

    if not model:
        raise VisualQATestError(
            "没有读取到 VLM_MODEL，"
            "请检查项目根目录下的 .env。"
        )

    data_uri = image_to_data_uri(
        image_path
    )

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": data_uri,
                            "detail": "high",
                        },
                    },
                    {
                        "type": "text",
                        "text": build_prompt(
                            question
                        ),
                    },
                ],
            }
        ],
        "stream": False,
        "temperature": 0,
        "max_tokens": 1000,

    }

    print(f"VLM 模型：{model}")
    print(f"测试图片：{image_path}")
    print(f"用户问题：{question}")
    print("正在请求 SiliconFlow VLM...\n")

    try:
        response = requests.post(
            f"{base_url}/chat/completions",
            headers={
                "Authorization": (
                    f"Bearer {api_key}"
                ),
                "Content-Type": (
                    "application/json"
                ),
            },
            json=payload,
            timeout=(10, 180),
        )
    except requests.RequestException as error:
        raise VisualQATestError(
            f"VLM 网络请求失败：{error}"
        ) from error

    if not response.ok:
        raise VisualQATestError(
            "VLM 接口返回错误："
            f"HTTP {response.status_code}\n"
            f"{response.text}"
        )

    try:
        response_data = response.json()
    except ValueError as error:
        raise VisualQATestError(
            "VLM 接口返回的不是合法 JSON："
            f"\n{response.text}"
        ) from error

    try:
        raw_content = response_data[
            "choices"
        ][0]["message"]["content"]
    except (
        KeyError,
        IndexError,
        TypeError,
    ) as error:
        raise VisualQATestError(
            "VLM 返回结构中没有找到回答内容："
            f"\n{json.dumps(response_data, ensure_ascii=False, indent=2)}"
        ) from error

    cleaned_content = remove_json_fence(
        str(raw_content)
    )

    try:
        result = json.loads(
            cleaned_content
        )
    except json.JSONDecodeError as error:
        raise VisualQATestError(
            "VLM 回答无法解析为 JSON："
            f"\n{raw_content}"
        ) from error

    usage = response_data.get(
        "usage",
        {},
    )

    return result, usage


def normalize_text(value: Any) -> str:
    """删除常见空格，方便进行确定性比较。"""

    return re.sub(
        r"\s+",
        "",
        str(value or ""),
    )


def validate_result(
    result: dict[str, Any],
) -> list[str]:
    """检查模型是否正确读取了第一条测试题。"""

    issues: list[str] = []

    status = normalize_text(
        result.get("status")
    ).lower()

    row_label = normalize_text(
        result.get("row_label")
    )

    column_label = normalize_text(
        result.get("column_label")
    )

    cell_symbol = normalize_text(
        result.get("cell_symbol")
    )

    legend_meaning = normalize_text(
        result.get("legend_meaning")
    )

    if status != "answered":
        issues.append(
            f"status 应为 answered，实际为：{status or '空'}"
        )

    if EXPECTED_ROW not in row_label:
        issues.append(
            "没有正确找到“磷化底漆”行："
            f"{row_label or '空'}"
        )

    if (
        EXPECTED_COLUMN_KEYWORD
        not in column_label
    ):
        issues.append(
            "没有正确找到氯化橡胶类涂料列："
            f"{column_label or '空'}"
        )

    if cell_symbol != EXPECTED_CELL_SYMBOL:
        issues.append(
            "交叉格符号不正确："
            f"预期 {EXPECTED_CELL_SYMBOL}，"
            f"实际 {cell_symbol or '空'}"
        )

    if (
        EXPECTED_LEGEND_MEANING
        not in legend_meaning
        or "不可" in legend_meaning
        or "条件" in legend_meaning
    ):
        issues.append(
            "图例含义不正确："
            f"{legend_meaning or '空'}"
        )

    source = result.get("source")

    if not isinstance(source, dict):
        issues.append(
            "source 不是合法对象。"
        )
    else:
        if (
            normalize_text(
                source.get("standard_no")
            )
            != "SL105-2007"
        ):
            issues.append(
                "标准号不正确。"
            )

        if source.get("page") != 29:
            issues.append(
                "PDF页码不正确。"
            )

        if (
            normalize_text(
                source.get("clause")
            )
            != "表C-1"
        ):
            issues.append(
                "表号不正确。"
            )

        if (
            normalize_text(
                source.get("asset_id")
            )
            != "page-0029-table-01"
        ):
            issues.append(
                "asset_id 不正确。"
            )

    return issues


def main() -> None:
    """运行第一条单图视觉问答测试。"""

    result, usage = call_vlm(
        image_path=IMAGE_PATH,
        question=QUESTION,
    )

    print("VLM 结构化结果：")
    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\n接口用量：")
    print(
        json.dumps(
            usage,
            ensure_ascii=False,
            indent=2,
        )
    )

    issues = validate_result(
        result
    )

    if issues:
        print("\n测试结果：未通过")
        for index, issue in enumerate(
            issues,
            start=1,
        ):
            print(
                f"  {index}. {issue}"
            )
    else:
        print(
            "\n测试结果：通过。"
            "模型正确读取了目标行、目标列、"
            "交叉符号和图例含义。"
        )


if __name__ == "__main__":
    main()