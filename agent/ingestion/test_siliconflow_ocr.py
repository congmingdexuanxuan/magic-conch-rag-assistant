"""单页 OCR 测试。

运行时只识别指定的一页，不切块、不上传 RAGFlow。
每次成功后创建新的结果目录，不覆盖之前的测试结果。
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv


# 找到项目根目录，让 PyCharm 直接运行本文件时也能正确导入模块。
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.siliconflow_ocr import (
    DOCUMENT_MARKDOWN_PROMPT,
    crop_normalized_region,
    extract_image_regions,
    ocr_pdf_page,
    render_pdf_page,
    replace_image_tags_with_links,
)

# 要测试的原始 PDF。
PDF_PATH = Path(
    r"C:\Users\dacongmingxuanxuan\Desktop"
    r"\SLT 548-2025-pages\规范"
    r"\SL105-2007 水工金属结构防腐蚀规范.pdf"
)

PAGE_NUMBER = 29


def main() -> None:
    # 第一步：读取项目 .env 中的配置。
    load_dotenv(PROJECT_ROOT / ".env")

    api_key = os.getenv("OCR_API_KEY", "").strip()
    base_url = os.getenv("OCR_BASE_URL", "").strip()
    model = os.getenv("OCR_MODEL", "").strip()

    if not all([api_key, base_url, model]):
        raise ValueError(
            "OCR 配置不完整，请检查 .env 中的 "
            "OCR_API_KEY、OCR_BASE_URL、OCR_MODEL。"
        )

    # 不打印 API Key，避免密钥出现在日志中。
    print(f"测试文件：{PDF_PATH.name}")
    print(f"测试页码：{PAGE_NUMBER}")
    print(f"OCR 模型：{model}")

    # 第二步：为本次测试创建独立的输出目录。
    run_name = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        PROJECT_ROOT
        / "ingestion"
        / "output"
        / "siliconflow_smoke"
        / run_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    # 第三步：把指定 PDF 页面以较高分辨率渲染成 PNG。
    page_image_path = (
        output_dir
        / f"page_{PAGE_NUMBER:04d}.png"
    )

    render_info = render_pdf_page(
        pdf_path=PDF_PATH,
        page_number=PAGE_NUMBER,
        output_path=page_image_path,
        dpi=288,
    )

    # 只裁剪第 23 页中的表格区域，
    # 减少页眉、页脚和空白区域对 OCR 的干扰。
    table_image_path = (
        output_dir
        / f"page_{PAGE_NUMBER:04d}_table.png"
    )

    crop_normalized_region(
        page_image_path=page_image_path,
        bbox=[120, 190, 890, 700],
        output_path=table_image_path,
        padding_pixels=0,
    )

    print(f"OCR 输入图片：{table_image_path}")

    # 第四步：把裁剪后的表格图片发送给云端 OCR。
    result = ocr_pdf_page(
        pdf_path=PDF_PATH,
        page_number=PAGE_NUMBER,
        page_image_path=table_image_path,
        api_key=api_key,
        base_url=base_url,
        model=model,
        prompt_text=DOCUMENT_MARKDOWN_PROMPT,
    )
    # 第五步：从 OCR 原始结果中提取图片坐标。
    image_regions = extract_image_regions(
        result["raw_markdown"]
    )

    print(
        f"[图片] 检测到 "
        f"{len(image_regions)} 个图片区域。"
    )

    image_assets = []

    # 根据每个图片坐标，从完整页面 PNG 中裁图。
    for region in image_regions:
        image_index = region["index"]

        cropped_image_path = (
            output_dir
            / "assets"
            / "figures"
            / (
                f"page_{PAGE_NUMBER:04d}"
                f"_figure_{image_index:02d}.png"
            )
        )

        crop_info = crop_normalized_region(
            page_image_path=page_image_path,
            bbox=region["bbox"],
            output_path=cropped_image_path,
        )

        relative_path = (
            cropped_image_path
            .relative_to(output_dir)
            .as_posix()
        )

        image_asset = {
            "asset_id": (
                f"page-{PAGE_NUMBER:04d}"
                f"-figure-{image_index:02d}"
            ),
            "type": "figure",
            "page_number": PAGE_NUMBER,
            "bbox": region["bbox"],
            "relative_path": relative_path,
            "crop_info": crop_info,
        }

        image_assets.append(image_asset)

        print(
            f"[图片] 已保存第 {image_index} 张："
            f"{cropped_image_path}"
        )

    # 暂时把图片信息一起存进 page_result.json，
    # 便于检查本次测试结果。
    result["image_regions"] = image_regions
    result["image_assets"] = image_assets
    # 第六步：把图片定位标签替换成 Markdown 图片链接。
    result["markdown"] = replace_image_tags_with_links(
        result["markdown"],
        image_regions=image_regions,
        image_assets=image_assets,
    )
    json_path = output_dir / "page_result.json"
    markdown_path = output_dir / "page.md"

    # 保存完整结果，包含页码、用量和接口原始响应。
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 单独保存识别文字，方便直接打开查看。
    markdown_path.write_text(
        result["markdown"],
        encoding="utf-8",
    )

    print("\n识别返回的文字：")
    print(result["markdown"])

    print("\n接口返回的用量：")
    print(result["usage"])

    print(f"\n完整结果：{json_path}")
    print(f"识别文字：{markdown_path}")
    print(f"页面图片：{render_info['image_path']}")
    print(
        "页面尺寸："
        f"{render_info['width']} × "
        f"{render_info['height']} 像素"
    )
    print(f"渲染 DPI：{render_info['dpi']}")
    print("单页测试结束，尚未切块或上传 RAGFlow。")


if __name__ == "__main__":
    main()