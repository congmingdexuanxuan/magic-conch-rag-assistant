"""清理已经保存的 OCR 结果。

只读取本地 JSON，不调用模型。
生成 page_clean.md，保留原始 JSON 和 page.md。
"""

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.siliconflow_ocr import clean_ocr_markdown


# 这是我们刚才核对过的第 20 页识别结果。
RESULT_FILE = (
    PROJECT_ROOT
    / "ingestion"
    / "output"
    / "siliconflow_smoke"
    / "20261005_155437_522468"
    / "page_result.json"
)


def main() -> None:
    # 第一步：读取已经保存的 JSON。
    result = json.loads(
        RESULT_FILE.read_text(encoding="utf-8")
    )

    raw_text = result["markdown"]

    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("保存的结果里没有有效的识别文字。")

    # 第二步：调用清理函数，只处理文本，不发送网络请求。
    cleaned_text = clean_ocr_markdown(raw_text)

    if not cleaned_text:
        raise ValueError("清理后正文为空，停止保存，请检查清理规则。")

    # 第三步：在同一个目录中生成新的 Markdown 文件。
    output_file = RESULT_FILE.with_name("page_clean.md")

    # x 模式：只允许新建。
    # 如果文件已存在，就报错停止，避免覆盖之前的内容。
    with output_file.open("x", encoding="utf-8") as file:
        file.write(cleaned_text + "\n")

    print(f"处理的 PDF 页码：{result['source_page']}")
    print(f"清理前定位标记数：{raw_text.count('<|ref|>')}")
    print(f"清理后定位标记数：{cleaned_text.count('<|ref|>')}")

    if "<|ref|>" in cleaned_text or "<|det|>" in cleaned_text:
        print("提醒：仍有未处理的标记，需要检查后再用于切块。")

    print("\n清理后的正文：")
    print(cleaned_text)

    print(f"\n新文件保存位置：{output_file}")
    print("原始文件未修改。本次只清理格式，没有修正错字。")


if __name__ == "__main__":
    main()