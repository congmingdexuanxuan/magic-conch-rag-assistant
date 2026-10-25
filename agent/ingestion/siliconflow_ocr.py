"""通过硅基流动的 DeepSeek-OCR，识别 PDF 中指定的一页。

当前阶段：
1. 从原 PDF 中取出一页。
2. 将这一页编码成 Base64。
3. 调用 OCR 接口。
4. 返回识别文字，并保留原始页码。

这里只定义函数，不会自动运行。
暂时不负责切块、保存文件或上传 RAGFlow。和mistral的那个其实差不多
"""

from __future__ import annotations
import pymupdf
import base64
import io
import json
import re
from pathlib import Path
from typing import Any

import requests
from PIL import Image
from pypdf import PdfReader, PdfWriter
import time
DOCUMENT_MARKDOWN_PROMPT = (# 原来的默认模式，识别标题、表格和版面；
    "<image>\n"
    "<|grounding|>"
    "Convert the document to markdown."
)

FREE_OCR_PROMPT = (# 不依赖版面分类，尽量直接转写看到的文字。
    "<image>\n"
    "Free OCR."
)


class SiliconFlowOCRError(RuntimeError):
    """OCR 请求失败，或者返回内容不完整。"""
def _atomic_write_json(
    path: Path,
    data: Any,
) -> None:
    """先写入临时文件，再替换正式 JSON，避免中断后留下半个文件。"""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary_path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    temporary_path.replace(path)

'''
PDF路径 + 页码 + 输出路径
→ page_0008.png
→ 图片宽度和高度
'''
def render_pdf_page(
    pdf_path: str | Path,
    *,
    page_number: int,
    output_path: str | Path,
    dpi: int = 144,
) -> dict[str, Any]:
    """把 PDF 中指定的一页渲染成 PNG，并返回页面图片信息。

    page_number 按人的阅读习惯从 1 开始。
    本函数只负责本地页面渲染，不调用 OCR 接口。
    """

    # 将传入的路径统一转换成绝对 Path。
    pdf_path = Path(pdf_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()

    # 检查原始 PDF 是否存在。
    if not pdf_path.is_file():
        raise FileNotFoundError(f"找不到 PDF：{pdf_path}")

    # DPI 必须是正数。
    if dpi <= 0:
        raise ValueError("dpi 必须大于 0。")

    # 打开 PDF。离开 with 后会自动关闭文件。
    with pymupdf.open(str(pdf_path)) as document:
        total_pages = document.page_count

        # 用户输入的页码从 1 开始。
        if not 1 <= page_number <= total_pages:
            raise ValueError(
                f"PDF 共 {total_pages} 页，"
                f"page_number 必须在 1～{total_pages} 之间。"
            )

        # PyMuPDF 的页面下标从 0 开始，因此需要减 1。
        page = document.load_page(page_number - 1)

        # PDF 默认坐标按照 72 DPI 计算。
        # 144 DPI 相当于横向和纵向都放大 2 倍。
        zoom = dpi / 72
        matrix = pymupdf.Matrix(zoom, zoom)

        # alpha=False 表示不保存透明背景，页面背景保持白色。
        # 这里就是把pdf的某一页按照设置渲染成像素图
        pixmap = page.get_pixmap(
            matrix=matrix,
            alpha=False,
        )

        # 如果输出文件夹不存在，就自动创建。
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # 保存完整页面 PNG。
        pixmap.save(str(output_path))

        # 在关闭 PDF 前保存需要返回的尺寸信息。
        width = pixmap.width
        height = pixmap.height

    return {
        "source_file": str(pdf_path),
        "page_number": page_number,
        "total_pages": total_pages,
        "image_path": str(output_path),
        "width": width,
        "height": height,
        "dpi": dpi,
    }


def crop_normalized_region(
    page_image_path: str | Path,
    *,
    bbox: list[int] | tuple[int, int, int, int],
    output_path: str | Path,
    coordinate_max: int = 999,
    padding_pixels: int = 8,
) -> dict[str, Any]:
    """按照 OCR 的归一化坐标，从页面图片中裁出一个区域。"""

    page_image_path = Path(
        page_image_path
    ).expanduser().resolve()

    output_path = Path(
        output_path
    ).expanduser().resolve()

    if not page_image_path.is_file():
        raise FileNotFoundError(
            f"找不到页面图片：{page_image_path}"
        )

    if len(bbox) != 4:
        raise ValueError(
            "bbox 必须包含四个坐标："
            "[x1, y1, x2, y2]。"
        )

    if coordinate_max <= 0:
        raise ValueError(
            "coordinate_max 必须大于 0。"
        )

    if padding_pixels < 0:
        raise ValueError(
            "padding_pixels 不能小于 0。"
        )

    x1, y1, x2, y2 = bbox

    if not (
        0 <= x1 < x2 <= coordinate_max
        and 0 <= y1 < y2 <= coordinate_max
    ):
        raise ValueError(
            "bbox 坐标无效，坐标应处于 "
            f"0～{coordinate_max} 之间，"
            "并且 x1 < x2、y1 < y2。"
        )

    with Image.open(page_image_path) as page_image:
        page_width, page_height = page_image.size

        # DeepSeek-OCR 的坐标位于 0～999 范围内，
        # 这里将其换算成页面图片的真实像素坐标。
        left = round(
            x1 / coordinate_max * page_width
        )
        top = round(
            y1 / coordinate_max * page_height
        )
        right = round(
            x2 / coordinate_max * page_width
        )
        bottom = round(
            y2 / coordinate_max * page_height
        )

        # 稍微向四周扩展，避免裁掉图形边缘。
        left = max(
            0,
            left - padding_pixels,
        )
        top = max(
            0,
            top - padding_pixels,
        )
        right = min(
            page_width,
            right + padding_pixels,
        )
        bottom = min(
            page_height,
            bottom + padding_pixels,
        )

        pixel_bbox = (
            left,
            top,
            right,
            bottom,
        )

        cropped_image = page_image.crop(
            pixel_bbox
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        cropped_image.save(output_path)

        crop_width, crop_height = (
            cropped_image.size
        )

        cropped_image.close()

    return {
        "page_image_path": str(page_image_path),
        "output_path": str(output_path),
        "normalized_bbox": list(bbox),
        "pixel_bbox": list(pixel_bbox),
        "page_size": [
            page_width,
            page_height,
        ],
        "crop_size": [
            crop_width,
            crop_height,
        ],
        "coordinate_max": coordinate_max,
        "padding_pixels": padding_pixels,
    }

def extract_image_regions(
    raw_markdown: str,
) -> list[dict[str, Any]]:
    """从 DeepSeek-OCR 原始结果中提取图片区域及其坐标。"""

    # 匹配以下格式：
    # <|ref|>image<|/ref|>
    # <|det|>[[177, 254, 823, 500]]<|/det|>
    image_pattern = re.compile(
        r"<\|ref\|>image<\|/ref\|>"
        r"\s*"
        r"<\|det\|>\[\[\s*"
        r"(\d+)\s*,\s*"
        r"(\d+)\s*,\s*"
        r"(\d+)\s*,\s*"
        r"(\d+)\s*"
        r"\]\]<\|/det\|>"
    )

    regions: list[dict[str, Any]] = []

    for index, match in enumerate(
        image_pattern.finditer(raw_markdown),
        start=1,
    ):
        bbox = [
            int(match.group(1)),
            int(match.group(2)),
            int(match.group(3)),
            int(match.group(4)),
        ]

        regions.append(
            {
                "index": index,
                "type": "image",
                "bbox": bbox,

                # 保存完整原始标签，
                # 以后替换成 Markdown 图片链接时会使用。
                "raw_tag": match.group(0),

                # 保存标签在原始文字中的位置，
                # 便于以后进行精确替换和排错。
                "start": match.start(),
                "end": match.end(),
            }
        )

    return regions

def _has_unbalanced_table_html(
    html: str,
) -> bool:
    """判断表格 HTML 的常见标签数量是否前后对应。"""

    lowered = html.lower()

    return any(
        lowered.count(
            f"<{tag_name}"
        )
        != lowered.count(
            f"</{tag_name}>"
        )
        for tag_name in (
            "table",
            "tr",
            "td",
            "th",
        )
    )


def extract_table_regions(
    raw_markdown: str,
) -> list[dict[str, Any]]:
    """提取每个表格的坐标、HTML 和原文位置。"""

    marker_pattern = re.compile(
        r"<\|ref\|>table<\|/ref\|>"
        r"\s*"
        r"<\|det\|>\[\[\s*"
        r"(\d+)\s*,\s*"
        r"(\d+)\s*,\s*"
        r"(\d+)\s*,\s*"
        r"(\d+)\s*"
        r"\]\]<\|/det\|>"
    )

    markers = list(
        marker_pattern.finditer(
            raw_markdown
        )
    )

    regions: list[dict[str, Any]] = []

    for index, marker in enumerate(
        markers,
        start=1,
    ):
        segment_start = marker.end()

        segment_end = (
            markers[index].start()
            if index < len(markers)
            else len(raw_markdown)
        )

        segment = raw_markdown[
            segment_start:segment_end
        ]

        opening_match = re.search(
            r"<table\b",
            segment,
            flags=re.IGNORECASE,
        )

        # 有定位框但没有 HTML 时不擅自删除内容。
        if opening_match is None:
            continue

        html_start = (
            segment_start
            + opening_match.start()
        )

        html_tail = raw_markdown[
            html_start:segment_end
        ]

        closing_matches = list(
            re.finditer(
                r"</table\s*>",
                html_tail,
                flags=re.IGNORECASE,
            )
        )

        if closing_matches:
            html_end = (
                html_start
                + closing_matches[-1].end()
            )
        else:
            # 如果连最外层 </table> 都不存在，
            # 最多截取到后面的下一个定位标签。
            next_grounding = re.search(
                r"\n\s*<\|ref\|>",
                html_tail,
            )

            html_end = (
                html_start
                + next_grounding.start()
                if next_grounding
                else segment_end
            )

        table_html = raw_markdown[
            html_start:html_end
        ]

        regions.append(
            {
                "index": index,
                "type": "table",
                "bbox": [
                    int(marker.group(1)),
                    int(marker.group(2)),
                    int(marker.group(3)),
                    int(marker.group(4)),
                ],
                "html_start": html_start,
                "html_end": html_end,
                "html": table_html,
                "malformed": (
                    _has_unbalanced_table_html(
                        table_html
                    )
                ),
            }
        )

    return regions


def replace_malformed_tables_with_images(
    raw_markdown: str,
    *,
    table_regions: list[dict[str, Any]],
    output_dir: str | Path,
    page_image_path: str | Path,
    page_number: int,
) -> tuple[str, list[dict[str, Any]]]:
    """把 HTML 损坏的表格替换成原始页面裁图。"""

    output_dir = Path(
        output_dir
    ).expanduser().resolve()

    page_image_path = Path(
        page_image_path
    ).expanduser().resolve()

    try:
        relative_page_image_path = (
            page_image_path
            .relative_to(output_dir)
            .as_posix()
        )
    except ValueError as error:
        raise ValueError(
            "页面图片必须位于 output_dir 内部。"
        ) from error

    table_assets: list[dict[str, Any]] = []

    replacements: list[
        tuple[int, int, str]
    ] = []

    for region in table_regions:
        if not region.get("malformed"):
            continue

        table_index = region.get("index")
        bbox = region.get("bbox")
        html_start = region.get("html_start")
        html_end = region.get("html_end")

        if not isinstance(table_index, int):
            raise ValueError(
                "损坏表格缺少有效的 index。"
            )

        if not (
            isinstance(bbox, list)
            and len(bbox) == 4
        ):
            raise ValueError(
                "损坏表格缺少有效的 bbox。"
            )

        if not (
            isinstance(html_start, int)
            and isinstance(html_end, int)
            and html_start < html_end
        ):
            raise ValueError(
                "损坏表格缺少有效的原文位置。"
            )

        table_image_path = (
            output_dir
            / "assets"
            / "tables"
            / (
                f"page_{page_number:04d}"
                f"_table_{table_index:02d}.png"
            )
        )

        crop_info = crop_normalized_region(
            page_image_path=page_image_path,
            bbox=bbox,
            output_path=table_image_path,
            padding_pixels=32,
        )

        relative_table_image_path = (
            table_image_path
            .relative_to(output_dir)
            .as_posix()
        )

        portable_crop_info = dict(crop_info)

        portable_crop_info[
            "page_image_path"
        ] = relative_page_image_path

        portable_crop_info[
            "output_path"
        ] = relative_table_image_path

        fallback_markdown = (
            "\n\n"
            "> 该表格的 OCR HTML 结构不完整，"
            "已改用原始页面裁图。"
            "表内精确关系请以图片和原 PDF 为准。\n\n"
            f"![第 {page_number} 页表格 "
            f"{table_index}]"
            f"({relative_table_image_path})"
            "\n\n"
        )

        replacements.append(
            (
                html_start,
                html_end,
                fallback_markdown,
            )
        )

        table_assets.append(
            {
                "asset_id": (
                    f"page-{page_number:04d}"
                    f"-table-{table_index:02d}"
                ),
                "type": "table_fallback",
                "page_number": page_number,
                "table_index": table_index,
                "bbox": bbox,
                "area_ratio": round(
                    normalized_bbox_area_ratio(
                        bbox
                    ),
                    4,
                ),
                "relative_path": (
                    relative_table_image_path
                ),
                "review_status": "needs_review",
                "review_reasons": [
                    "malformed_table_html",
                    "image_fallback",
                ],
                "crop_info": (
                    portable_crop_info
                ),
            }
        )

    updated_markdown = raw_markdown

    # 从后向前替换，避免前面的替换改变后续位置。
    for start, end, replacement in sorted(
        replacements,
        key=lambda item: item[0],
        reverse=True,
    ):
        updated_markdown = (
            updated_markdown[:start]
            + replacement
            + updated_markdown[end:]
        )

    return updated_markdown, table_assets



def normalized_bbox_area_ratio(
    bbox: list[int],
    *,
    coordinate_size: int = 1000,
) -> float:
    """计算一个定位框占整张页面的面积比例。"""

    if len(bbox) != 4:
        return 0.0

    x1, y1, x2, y2 = bbox

    width = max(0, x2 - x1)
    height = max(0, y2 - y1)

    page_area = coordinate_size * coordinate_size

    if page_area <= 0:
        return 0.0

    return (width * height) / page_area

def replace_image_tags_with_links(
    markdown: str,
    *,
    image_regions: list[dict[str, Any]],
    image_assets: list[dict[str, Any]],
) -> str:
    """把 OCR 图片定位标签替换成 Markdown 图片链接。"""

    if len(image_regions) != len(image_assets):
        raise ValueError(
            "图片区域数量与图片资产数量不一致："
            f"{len(image_regions)} != "
            f"{len(image_assets)}"
        )

    updated_markdown = markdown

    for region, asset in zip(
        image_regions,
        image_assets,
    ):
        raw_tag = region.get("raw_tag")
        image_index = region.get("index")

        relative_path = asset.get(
            "relative_path"
        )

        page_number = asset.get(
            "page_number"
        )

        if not isinstance(raw_tag, str):
            raise ValueError(
                "图片区域缺少有效的 raw_tag。"
            )

        if not isinstance(relative_path, str):
            raise ValueError(
                "图片资产缺少有效的 relative_path。"
            )

        if raw_tag not in updated_markdown:
            raise ValueError(
                "在清理后的 Markdown 中找不到"
                f"第 {image_index} 个图片标签。"
            )

        markdown_image = (
            f"![第 {page_number} 页图片 "
            f"{image_index}]"
            f"({relative_path})"
        )

        # 每次只替换一个标签，避免相同标签导致误替换。
        updated_markdown = updated_markdown.replace(
            raw_tag,
            markdown_image,
            1,
        )

    return updated_markdown

# 生成视觉资产
def process_page_assets(
    page_result: dict[str, Any],
    *,
    output_dir: str | Path,
    page_image_path: str | Path,
    page_number: int,
) -> dict[str, Any]:
    """处理单页 OCR 中的图片，并返回加入图片资产后的页面结果。"""

    output_dir = Path(
        output_dir
    ).expanduser().resolve()

    page_image_path = Path(
        page_image_path
    ).expanduser().resolve()

    if page_number < 1:
        raise ValueError(
            "page_number 必须从 1 开始。"
        )

    raw_markdown = page_result.get(
        "raw_markdown"
    )

    if not isinstance(raw_markdown, str):
        raise ValueError(
            "页面结果中缺少 raw_markdown。"
        )

    # 先逐个检查表格。
    # HTML 损坏的表格会被替换成原始页面裁图，
    # 正常表格仍然保留为 HTML 文本。
    table_regions = extract_table_regions(
        raw_markdown
    )

    (
        raw_markdown_with_table_fallbacks,
        table_assets,
    ) = replace_malformed_tables_with_images(
        raw_markdown,
        table_regions=table_regions,
        output_dir=output_dir,
        page_image_path=page_image_path,
        page_number=page_number,
    )

    # 无论是刚取得的结果还是缓存结果，
    # 都使用当前版本的规则重新清理原始 Markdown。
    cleaned_markdown = clean_ocr_markdown(
        raw_markdown_with_table_fallbacks
    )

    try:
        relative_page_image_path = (
            page_image_path
            .relative_to(output_dir)
            .as_posix()
        )
    except ValueError as error:
        raise ValueError(
            "页面图片必须保存在本次文档的 "
            "output_dir 目录内部。"
        ) from error

    image_regions = extract_image_regions(
        raw_markdown
    )

    image_assets: list[dict[str, Any]] = []
    """
    小图，占页面不到 35%
    → 照常单独裁剪

    大图，占页面至少 35%
    → 不相信可能不完整的框
    → Markdown 直接链接完整页面图片
    → 标记 large_visual_region
    """
    for region in image_regions:
        image_index = region["index"]
        detected_bbox = region["bbox"]

        area_ratio = normalized_bbox_area_ratio(
            detected_bbox
        )

        # 大面积图片通常可能是复杂表格、整页工程图，
        # 此时 OCR 给出的框可能不完整。
        use_full_page = area_ratio >= 0.35

        if use_full_page:
            relative_asset_path = (
                relative_page_image_path
            )

            asset_type = "page_visual"

            portable_crop_info = {
                "page_image_path": (
                    relative_page_image_path
                ),
                "output_path": (
                    relative_page_image_path
                ),
                "normalized_bbox": [
                    0,
                    0,
                    999,
                    999,
                ],
                "detected_bbox": detected_bbox,
                "coordinate_max": 999,
                "used_full_page": True,
            }

            review_reasons = [
                "large_visual_region"
            ]

        else:
            cropped_image_path = (
                output_dir
                / "assets"
                / "figures"
                / (
                    f"page_{page_number:04d}"
                    f"_figure_{image_index:02d}.png"
                )
            )

            crop_info = crop_normalized_region(
                page_image_path=page_image_path,
                bbox=detected_bbox,
                output_path=cropped_image_path,
            )

            relative_asset_path = (
                cropped_image_path
                .relative_to(output_dir)
                .as_posix()
            )

            asset_type = "figure"

            # 对外保存相对路径，
            # 避免换电脑以后绝对路径失效。
            portable_crop_info = dict(
                crop_info
            )

            portable_crop_info[
                "page_image_path"
            ] = relative_page_image_path

            portable_crop_info[
                "output_path"
            ] = relative_asset_path

            review_reasons = []

        image_assets.append(
            {
                "asset_id": (
                    f"page-{page_number:04d}"
                    f"-visual-{image_index:02d}"
                ),
                "type": asset_type,
                "page_number": page_number,

                # bbox 保留 OCR 最初检测到的位置，
                # 便于以后排查模型为什么判断错误。
                "bbox": detected_bbox,

                "area_ratio": round(
                    area_ratio,
                    4,
                ),
                "relative_path": (
                    relative_asset_path
                ),
                "review_status": (
                    "needs_review"
                ),
                "review_reasons": (
                    review_reasons
                ),
                "crop_info": (
                    portable_crop_info
                ),
            }
        )

    markdown_with_images = (
        replace_image_tags_with_links(
            cleaned_markdown,
            image_regions=image_regions,
            image_assets=image_assets,
        )
    )

    # 普通插图和异常表格裁图都属于页面图片资产。
    # 必须在普通图片标签替换完成后再合并，
    # 否则图片区域数量和资产数量会不一致。
    all_image_assets = [
        *image_assets,
        *table_assets,
    ]

    processed_page = dict(page_result)

    processed_page.update(
        {
            "source_page": page_number,
            "page_image_path": (
                relative_page_image_path
            ),
            "image_regions": image_regions,
            "table_regions": table_regions,
            "table_assets": table_assets,
            "image_assets": all_image_assets,
            "markdown": markdown_with_images,
        }
    )

    return processed_page

def has_page_visual_asset(
    page_result: dict[str, Any],
) -> bool:
    """判断页面是否包含需要保留整页图的复杂视觉内容。"""

    image_assets = page_result.get(
        "image_assets"
    )

    if not isinstance(image_assets, list):
        return False

    return any(
        isinstance(asset, dict)
        and asset.get("type") == "page_visual"
        for asset in image_assets
    )

def clean_ocr_markdown(raw_text: str) -> str:
    """清理当前已确认的正文、标题定位标记。

    只删除独立成行的：
    text / title / sub_title / image_caption / equation /
    table / table_caption / table_footnote
    标签及其单个整数坐标框。

    image 标签暂时保留，供后续替换成 Markdown 图片链接。

    保留正文、公式、HTML 表格和其他未知标记。
    不修正错字，不调用模型，不读写文件。
    """

    # 统一换行符，方便按行匹配。
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    # 匹配类似下面的一整行：
    # <|ref|>text<|/ref|><|det|>[[208, 45, 817, 99]]<|/det|>
    pattern = (
        r"^[ \t]*"
        r"<\|ref\|>(?:text|title|sub_title|image_caption|equation|table|table_caption|table_footnote)<\|/ref\|>"
        r"[ \t]*<\|det\|>\[\["
        r"[ \t]*\d+[ \t]*,[ \t]*\d+[ \t]*,"
        r"[ \t]*\d+[ \t]*,[ \t]*\d+[ \t]*"
        r"\]\]<\|/det\|>[ \t]*(?:\n|$)"
    )

    # 把匹配到的标记行替换成空字符串。
    # MULTILINE 表示按每一行的开头进行匹配。
    cleaned_text = re.sub(
        pattern,
        "",
        text,
        flags=re.MULTILINE,
    )

    # 删除原 PDF 中独立成行的来源水印。
    watermark_pattern = (
        r"^[ \t]*(?:#{1,6}[ \t]*)?"
        r"夏天来了文档"
        r"[ \t]*(?:\n|$)"
    )

    cleaned_text = re.sub(
        watermark_pattern,
        "",
        cleaned_text,
        flags=re.MULTILINE,
    )


    return cleaned_text.strip()

def _make_page_data_uri(
    reader: PdfReader,
    page_number: int,
) -> str:
    """取出指定页，生成包含 Base64 数据的字符串。

    page_number 按人的习惯从 1 开始；
    reader.pages 的下标从 0 开始。
    """
    writer = PdfWriter()
    writer.add_page(reader.pages[page_number - 1])

    # 在内存中生成单页 PDF，不创建临时 PDF 文件。
    with io.BytesIO() as buffer:
        writer.write(buffer)
        pdf_bytes = buffer.getvalue()

    # 将 PDF 二进制转换成能放入 JSON 的字符串。
    encoded = base64.b64encode(pdf_bytes).decode("ascii")

    return f"data:application/pdf;base64,{encoded}"

def _make_image_data_uri(
    image_path: str | Path,
) -> str:
    """读取本地页面图片，转换成接口可接收的 Base64 Data URI。"""

    image_path = Path(
        image_path
    ).expanduser().resolve()

    if not image_path.is_file():
        raise FileNotFoundError(
            f"找不到页面图片：{image_path}"
        )

    media_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }

    media_type = media_types.get(
        image_path.suffix.lower()
    )

    if media_type is None:
        raise ValueError(
            "页面图片只支持 PNG、JPG、JPEG 或 WEBP。"
        )

    image_bytes = image_path.read_bytes()

    encoded = base64.b64encode(
        image_bytes
    ).decode("ascii")

    return (
        f"data:{media_type};base64,{encoded}"
    )

def ocr_pdf_page(
    pdf_path: str | Path,
    *,
    page_number: int,
    page_image_path: str | Path | None = None,
    api_key: str,
    base_url: str = "https://api.siliconflow.cn/v1",
    model: str = "deepseek-ai/DeepSeek-OCR",
    prompt_text: str = DOCUMENT_MARKDOWN_PROMPT,
    max_tokens: int = 4096,
    timeout_seconds: int = 180,
) -> dict[str, Any]:
    """识别 PDF 的一页，返回页码、文字和接口原始结果。

    只有调用这个函数时，才会发送网络请求。
    本函数不自动重试，方便第一次测试时观察错误和控制调用次数。
    """

    # 第一步：检查参数，打开 PDF。
    pdf_path = Path(pdf_path).expanduser().resolve()

    if not pdf_path.is_file():
        raise FileNotFoundError(f"找不到 PDF：{pdf_path}")

    api_key = api_key.strip()
    if not api_key:
        raise SiliconFlowOCRError("没有提供硅基流动 API Key。")

    if max_tokens <= 0 or timeout_seconds <= 0:
        raise ValueError("max_tokens 和 timeout_seconds 必须大于 0。")

    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)

    if not 1 <= page_number <= total_pages:
        raise ValueError(
            f"PDF 共 {total_pages} 页，"
            f"page_number 必须在 1～{total_pages} 之间。"
        )


    # 第二步：准备发送给 OCR 的页面内容。
    # 如果提供了渲染后的页面图片，就发送该图片。
    # 如果没有提供，则保留原来的单页 PDF 方式。
    if page_image_path is not None:
        data_uri = _make_image_data_uri(
            page_image_path
        )
    else:
        data_uri = _make_page_data_uri(
            reader,
            page_number,
        )

    # 第三步：准备接口地址、身份凭证和请求内容。
    endpoint = f"{base_url.strip().rstrip('/')}/chat/completions"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "stream": False,
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": data_uri,
                        },
                    },
                    {
                        "type": "text",
                        "text": prompt_text,
                    },
                ],
            }
        ],
    }

    print(
        f"[OCR] 正在识别 {pdf_path.name} "
        f"的第 {page_number}/{total_pages} 页..."
    )

    # 第四步：发送一次请求，读取返回的 JSON。
    # timeout 分别设置连接超时与读取超时，不是任务总时长上限。
    try:
        with requests.post(
            endpoint,
            headers=headers,
            json=payload,
            timeout=(20, timeout_seconds),
        ) as response:
            response.raise_for_status()
            result = response.json()

    except requests.RequestException as error:
        raise SiliconFlowOCRError(
            f"OCR 网络请求失败：{error}"
        ) from error

    except ValueError as error:
        raise SiliconFlowOCRError(
            "接口没有返回合法的 JSON。"
        ) from error

    # 第五步：检查是否真的拿到了完整文字。
    if not isinstance(result, dict):
        raise SiliconFlowOCRError("接口返回的 JSON 不是对象。")

    choices = result.get("choices")
    if not isinstance(choices, list) or not choices:
        raise SiliconFlowOCRError("接口返回中没有有效的 choices。")

    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        raise SiliconFlowOCRError("choices 中的结果格式不正确。")

    finish_reason = first_choice.get("finish_reason")

    if finish_reason == "length":
        raise SiliconFlowOCRError(
            "OCR 输出达到长度限制，可能被截断；"
            "本次不能当作完整结果使用。"
        )

    if finish_reason != "stop":
        raise SiliconFlowOCRError(
            f"OCR 没有正常结束：finish_reason={finish_reason!r}"
        )

    message = first_choice.get("message")
    if not isinstance(message, dict):
        raise SiliconFlowOCRError("接口返回中没有有效的 message。")

    # 取出模型返回的原始文字。
    raw_markdown = message.get("content")

    if not isinstance(raw_markdown, str) or not raw_markdown.strip():
        raise SiliconFlowOCRError("OCR 没有返回有效的识别文字。")

    # 清理已支持的定位标记，不改写正文,这里只有一些简单的文字清理standard_chunker才是大清洗
    # 而且有些标签需要保留例如定位图片的那里
    cleaned_markdown = clean_ocr_markdown(raw_markdown)

    if not cleaned_markdown:
        raise SiliconFlowOCRError(
            "清理后正文为空，请检查 OCR 输出和清理规则。"
        )

    # 未支持的标记先保留，并提醒检查，避免误删内容。
    # 而且有些标签需要保留例如定位图片的那里这里定位比较粗
    if "<|ref|>" in cleaned_markdown or "<|det|>" in cleaned_markdown:
        print("[OCR] 提醒：仍有未处理的定位标记，切块前需要检查。")

    print(
        f"[OCR] 第 {page_number} 页返回完成，"
        f"清理后文字长度：{len(cleaned_markdown)} 个字符。"
    )

    return {
        "source_file": str(pdf_path),
        "source_total_pages": total_pages,
        "source_page": page_number,
        "model": model,

        # 原始文字：保留，方便核对识别过程。
        "raw_markdown": raw_markdown,

        # 清理后的正文：供后续保存、切块使用。
        "markdown": cleaned_markdown,

        "usage": result.get("usage") or {},
        "raw_response": result,
    }

def _saved_page_is_complete(
    page_result: dict[str, Any],
    *,
    output_dir: Path,
    page_number: int,
) -> bool:
    """检查已经保存的页面结果及其图片文件是否完整。"""

    if page_result.get("source_page") != page_number:
        return False

    if not isinstance(
        page_result.get("markdown"),
        str,
    ):
        return False
    saved_markdown = page_result["markdown"]
    # 旧缓存中仍有已知来源水印时，
    # 复用云端原始返回重新执行本地清理。
    watermark_pattern = (
        r"^[ \t]*(?:#{1,6}[ \t]*)?"
        r"夏天来了文档"
        r"[ \t]*(?:\n|$)"
    )

    if re.search(
        watermark_pattern,# 按照什么规则找。
        saved_markdown,# 去哪里找，也就是缓存中保存的页面 Markdown。
        flags=re.MULTILINE,# 就相当于for循环每个raw了
    ):
        return False
    # 缓存中仍有未处理的定位标签时，
    # 复用云端原始返回重新执行本地清洗，这个是ocr模型输出的定位标记如果出现这个代表没清理干净或者没清理
    if (
        "<|ref|>" in saved_markdown
        or "<|det|>" in saved_markdown
    ):
        return False
    # 旧缓存中仍有结构损坏的 HTML 表格时，
    # 重新复用云端原始返回执行本地图片兜底，这里主要是检查标签对应的如果有标签不对应的说明损坏
    # 不把这个页面视为已经处理完成。
    if _has_unbalanced_table_html(
            saved_markdown
    ):
        return False

    def relative_file_exists(
        relative_path: Any,# 整页 PNG 图片的相对路径
    ) -> bool:
        if not isinstance(relative_path, str):
            return False

        file_path = (
            output_dir
            / relative_path
        ).resolve()

        try:
            file_path.relative_to(output_dir)
        except ValueError:
            return False

        return file_path.is_file()

    if not relative_file_exists(
        page_result.get("page_image_path")
    ):
        return False

    image_assets = page_result.get(
        "image_assets"
    )

    if not isinstance(image_assets, list):
        return False

    for asset in image_assets:
        if not isinstance(asset, dict):
            return False
        # 旧版表格兜底图只保留了 8 像素边距，
        # 可能裁掉表格底部注释，需要重新执行本地裁图。
        if asset.get("type") == "table_fallback":
            crop_info = asset.get("crop_info")

            if (
                not isinstance(crop_info, dict)
                or crop_info.get("padding_pixels")
                != 32
            ):
                return False
        # 旧版图片资产没有 area_ratio。
        # 遇到旧数据时重新执行本地页面后处理，
        # 但仍然复用已经保存的云端 OCR 返回。
        if not isinstance(
            asset.get("area_ratio"),
            (int, float),
        ):
            return False

        if not relative_file_exists(
            asset.get("relative_path")
        ):
            return False
    # 复杂视觉页面除了原图，还必须有 Free OCR 文字，
    # 否则不能视为完整缓存。
    # 区域较小：单独裁图，登记为 figure。
    # 区域占页面至少 35%：可能是大图或复杂视觉内容，
    # 为避免裁掉重要部分，直接引用整页 PNG，登记为 page_visual。
    if has_page_visual_asset(page_result):
        free_ocr = page_result.get(
            "free_ocr"
        )

        if not isinstance(free_ocr, dict):
            return False

        free_ocr_markdown = free_ocr.get(
            "markdown"
        )

        if (
            not isinstance(free_ocr_markdown, str)
            or not free_ocr_markdown.strip()
        ):
            return False

        if not relative_file_exists(
            free_ocr.get("raw_result_path")
        ):
            return False
    return True


def ocr_pdf(
    pdf_path: str | Path, # 输入 PDF 的路径，支持字符串或 Path 对象。
    # 处理结果的保存目录。
    # 用于保存页面 PNG、逐页 OCR 缓存、裁图和整本汇总结果。
    output_dir: str | Path,
    *,
    api_key: str,
    base_url: str = "https://api.siliconflow.cn/v1",# OCR 服务的基础地址，不是本地文件路径。
    # OCR 模型名称。
    model: str = "deepseek-ai/DeepSeek-OCR",
    # 每次 OCR 请求允许生成的最大输出 token 数。
    max_tokens: int = 4096,
    # 每次 OCR 网络请求读取响应时的超时时间，单位为秒。
    # 当前底层连接超时另设为 20 秒。
    # 这里不是整本 PDF 处理的总时长上限。
    timeout_seconds: int = 180,
    # 一次页面 OCR 操作失败后，允许的额外重试次数。
    # 默认 2：首次尝试失败后最多再试 2 次，共最多 3 次尝试。
    max_retries: int = 2,
    # 是否允许复用已有 OCR 缓存。
    # True：检查并复用已有完成页或云端原始返回。
    # False：不通过这些缓存跳过 OCR，重新处理。
    resume: bool = True,
    # PDF 页面渲染为 PNG 时使用的分辨率。
    # 数值越大，通常图片像素越多，文件和处理开销也越大。
    dpi: int = 144,
) -> dict[str, Any]:
    """逐页识别整本 PDF，并保存可断点恢复的结构化结果。"""
    # 把传入的 PDF 路径统一整理成一个绝对路径的 Path 对象，方便后面检查和打开文件。
    pdf_path = Path(pdf_path).expanduser().resolve()

    output_dir = Path(output_dir).expanduser().resolve()

    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"找不到 PDF：{pdf_path}"
        )

    if max_retries < 0:
        raise ValueError(
            "max_retries 不能小于 0。"
        )
    # 总共多少页
    with pymupdf.open(str(pdf_path)) as document:
        total_pages = document.page_count

    pages_dir = output_dir / "pages" # 保存完整页面PNG
    raw_dir = output_dir / "ocr_raw" # 保存ocr接口返回记录
    completed_pages_dir = output_dir / "ocr_pages" # 保存页面处理结果缓存

    collected_pages: list[dict[str, Any]] = [] # 收集每一页的处理结果
    usage_records: list[dict[str, Any]] = [] # 收集接口用量记录
    all_image_assets: list[dict[str, Any]] = [] # 收集整本的图片资产登记信息

    for page_number in range(1,total_pages + 1,):
        print(
            f"\n[整本 OCR] 正在处理 "
            f"{page_number}/{total_pages} 页"
        )
        # 当前页的完整 PNG 图片路径
        page_image_path = pages_dir / f"page_{page_number:04d}.png"

        # 当前页的主要 OCR 返回记录路径
        raw_result_path = raw_dir / f"page_{page_number:04d}_response.json"

        # 当前页的补充 Free OCR 返回记录路径
        free_ocr_result_path = raw_dir / f"page_{page_number:04d}_free_ocr.json"

        # 当前页经过本地整理后的处理结果路径
        completed_page_path = completed_pages_dir / f"page_{page_number:04d}.json"
        processed_page: dict[str, Any] | None = None

        # 完成页、整页图片和裁剪图片都存在时，
        # 才允许直接跳过这一页。
        if resume and completed_page_path.is_file():
            try:
                saved_page = json.loads(
                    completed_page_path.read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                saved_page = None

            if isinstance(saved_page, dict) and _saved_page_is_complete(
                    saved_page,
                    output_dir=output_dir,
                    page_number=page_number,
            ):
                print(
                    f"[整本 OCR] 跳过完整页面：{page_number}/{total_pages}"
                )
                processed_page = saved_page

        # 没有完整页面结果：先准备整页图片
        if processed_page is None:
            # 页面图不存在，或者要求重新运行时，重新渲染。
            if (
                not resume # 这个是上面哪个是否允许服用之前保存在本地的结果
                or not page_image_path.is_file() # 检查PNG是否已经存在
            ):
                render_pdf_page(
                    pdf_path=pdf_path,
                    page_number=page_number,
                    output_path=page_image_path,
                    dpi=dpi,
                )

            # 如果已经保存了云端 OCR 返回，就直接复用，
            # 只重新做本地裁图和 Markdown 处理。
            if resume and raw_result_path.is_file():
                print(
                    f"[整本 OCR] 复用第 "
                    f"{page_number} 页云端返回。"
                )

                page_result = json.loads(
                    raw_result_path.read_text(
                        encoding="utf-8"
                    )
                )
            # 这边就是需要ocr
            else:
                page_result = None

                for attempt in range(
                    max_retries + 1
                ):
                    try:
                        # 真正的ocr请求
                        page_result = ocr_pdf_page(
                            pdf_path=pdf_path,
                            page_number=page_number,
                            page_image_path=page_image_path,
                            api_key=api_key,
                            base_url=base_url,
                            model=model,
                            max_tokens=max_tokens,
                            timeout_seconds=timeout_seconds,
                        )
                        break

                    except SiliconFlowOCRError as error:
                        if attempt >= max_retries:
                            raise

                        wait_seconds = min(
                            30,
                            3 * (2 ** attempt),
                        )

                        print(
                            f"[整本 OCR] 第 {page_number} 页"
                            f"请求失败，{wait_seconds} 秒后重试："
                            f"{error}"
                        )

                        time.sleep(wait_seconds)

                if not isinstance(page_result, dict):
                    raise SiliconFlowOCRError(
                        f"第 {page_number} 页"
                        "没有得到有效结果。"
                    )

                # 云端返回立刻保存。
                # 后面的本地裁图失败，也不需要重新付费 OCR。
                _atomic_write_json(
                    raw_result_path,
                    page_result,
                )

            processed_page = process_page_assets(
                page_result,
                output_dir=output_dir,
                page_image_path=page_image_path,
                page_number=page_number,
            )
            # 如果当前页被识别成大面积视觉内容，
            # 再执行一次 Free OCR，补充可检索文字。
            if has_page_visual_asset(processed_page):
                free_ocr_result: (
                    dict[str, Any] | None
                ) = None

                # 优先复用之前保存的 Free OCR 返回。
                if (
                    resume
                    and free_ocr_result_path.is_file()
                ):
                    try:
                        loaded_free_ocr = json.loads(
                            free_ocr_result_path.read_text(
                                encoding="utf-8"
                            )
                        )
                    except (OSError, ValueError):
                        loaded_free_ocr = None

                    if isinstance(
                        loaded_free_ocr,
                        dict,
                    ):
                        free_ocr_result = (
                            loaded_free_ocr
                        )

                        print(
                            f"[整本 OCR] 复用第 "
                            f"{page_number} 页 Free OCR 返回。"
                        )

                # 没有可用缓存时，才请求一次云端接口。
                if free_ocr_result is None:
                    print(
                        f"[整本 OCR] 第 {page_number} 页"
                        "包含大面积视觉内容，"
                        "开始补充 Free OCR。"
                    )

                    for attempt in range(
                        max_retries + 1
                    ):
                        try:
                            free_ocr_result = (
                                ocr_pdf_page(
                                    pdf_path=pdf_path,
                                    page_number=page_number,
                                    page_image_path=(
                                        page_image_path
                                    ),
                                    api_key=api_key,
                                    base_url=base_url,
                                    model=model,
                                    max_tokens=max_tokens,
                                    timeout_seconds=(
                                        timeout_seconds
                                    ),
                                    prompt_text=(
                                        FREE_OCR_PROMPT
                                    ),
                                )
                            )
                            break

                        except SiliconFlowOCRError as error:
                            if attempt >= max_retries:
                                raise

                            wait_seconds = min(
                                30,
                                3 * (2 ** attempt),
                            )

                            print(
                                f"[整本 OCR] 第 "
                                f"{page_number} 页 "
                                "Free OCR 请求失败，"
                                f"{wait_seconds} 秒后重试："
                                f"{error}"
                            )

                            time.sleep(wait_seconds)

                    if not isinstance(
                        free_ocr_result,
                        dict,
                    ):
                        raise SiliconFlowOCRError(
                            f"第 {page_number} 页"
                            "没有得到有效的 Free OCR 结果。"
                        )

                    # 立即保存云端返回，给他整到硬盘里面
                    _atomic_write_json(
                        free_ocr_result_path,
                        free_ocr_result,
                    )

                free_ocr_markdown = (
                    free_ocr_result.get("markdown")
                )

                if (
                    not isinstance(
                        free_ocr_markdown,
                        str,
                    )
                    or not free_ocr_markdown.strip()
                ):
                    raise SiliconFlowOCRError(
                        f"第 {page_number} 页"
                        "的 Free OCR 文字为空。"
                    )

                original_visual_markdown = str(
                    processed_page.get(
                        "markdown"
                    )
                    or ""
                ).strip()

                processed_page[
                    "layout_markdown"
                ] = original_visual_markdown # 经过本地图片处理、包含图片引用的那版 Markdown。

                processed_page["free_ocr"] = {
                    # 标明这份记录采用的识别模式。
                    "mode": "free_ocr",

                    # 补充 OCR 得到的候选文字。
                    "markdown": free_ocr_markdown,

                    # 补充 OCR 原始返回记录的相对路径。
                    "raw_result_path": free_ocr_result_path.relative_to(output_dir).as_posix(),

                    # 接口返回的用量信息；没有就使用空字典。
                    "usage": free_ocr_result.get("usage") or {},

                    # 这份候选文字尚待审核。
                    "review_status": "needs_review",

                    # 为什么需要审核。
                    "review_reasons": [
                        "large_visual_region",
                        "possible_table_structure_error",
                    ],
                }

                # Free OCR 文字用于检索，
                # 完整页面图片用于最终核对。
                processed_page["markdown"] = (
                    free_ocr_markdown.strip()
                    + "\n\n"
                    + (
                        "> 自动转写提示：本页包含复杂表格"
                        "或工程图，数字、公式和图示应结合"
                        "下方原始页面核对。"
                    )
                    + "\n\n"
                    + original_visual_markdown
                ).strip()
            processed_page["provider"] = (
                "siliconflow"
            )

            processed_page["raw_result_path"] = (
                raw_result_path
                .relative_to(output_dir)
                .as_posix()
            )

            # 完整接口响应已保存在 ocr_raw 中，
            # 合并页面结果不再重复保存，避免文件过大。
            processed_page.pop(
                "raw_response",
                None,
            )

            _atomic_write_json(
                completed_page_path,
                processed_page,
            )

            print(
                f"[整本 OCR] 第 {page_number} 页完成，"
                f"图片数量："
                f"{len(processed_page['image_assets'])}"
            )

        # 最终决定这一页使用哪份 Markdown。
        # 这段位于缓存处理之后，所以旧缓存也会应用新规则。
        page_override_path = (
            output_dir
            / "page_overrides"
            / f"page_{page_number:04d}.md"
        )

        if page_override_path.is_file():
            override_markdown = (
                page_override_path.read_text(
                    encoding="utf-8"
                ).strip()
            )

            if not override_markdown:
                raise ValueError(
                    f"页面覆盖文件为空：{page_override_path}"
                )

            # 优先保留最初版面识别生成的图片链接，
            # 避免把未经审核的 Free OCR 混入正式正文。
            layout_markdown = str(
                processed_page.get("layout_markdown")
                or ""
            ).strip()

            processed_page["markdown"] = (
                "\n\n".join(
                    part
                    for part in (
                        override_markdown,
                        layout_markdown,
                    )
                    if part
                )
            )

            processed_page["markdown_source"] = (
                "page_override"
            )
            processed_page["page_override_path"] = (
                page_override_path
                .relative_to(output_dir)
                .as_posix()
            )

            free_ocr_info = processed_page.get(
                "free_ocr"
            )

            if isinstance(free_ocr_info, dict):
                free_ocr_info["review_status"] = (
                    "superseded_by_override"
                )

            print(
                f"[整本 OCR] 第 {page_number} 页"
                "使用人工覆盖 Markdown。"
            )

        elif has_page_visual_asset(processed_page):
            # 没有人工覆盖时，Free OCR 只作为候选记录，
            # 不允许直接进入 canonical.md 和 chunks。
            layout_markdown = str(
                processed_page.get("layout_markdown")
                or processed_page.get("markdown")
                or ""
            ).strip()

            processed_page["markdown"] = (
                (
                    "> 自动处理提示：本页包含复杂表格或"
                    "工程图，Free OCR 结果尚未经过审核，"
                    "当前只保留原始页面图片。"
                )
                + "\n\n"
                + layout_markdown
            ).strip()

            processed_page["markdown_source"] = (
                "page_visual_pending_review"
            )

        collected_pages.append(
            processed_page
        )

        usage = processed_page.get("usage")

        if isinstance(usage, dict) and usage:
            usage_records.append(
                {
                    "source_page": page_number,
                    **usage,
                }
            )

        page_assets = processed_page.get(
            "image_assets"
        )

        if isinstance(page_assets, list):
            all_image_assets.extend(
                page_assets
            )

    result = {
        "pipeline_version": (
            "siliconflow-ocr-assets-v1"
        ),
        "provider": "siliconflow",
        "source_file": str(pdf_path),
        "model": model,
        "total_pages": total_pages,
        "pages": collected_pages,
        "usage_records": usage_records,
    }

    assets_result = {
        "schema_version": "1.0",
        "source_file": str(pdf_path),
        "coordinate_system": {
            "format": "xyxy",
            "unit": "normalized_1000",
            "origin": "top_left",
            "maximum": 999,
        },
        "assets": all_image_assets,
    }

    _atomic_write_json(
        output_dir / "assets.json",
        assets_result,
    )

    markdown_parts = []

    for page in collected_pages:
        markdown_parts.append(
            f"<!-- PDF_PAGE:"
            f"{page['source_page']} -->\n\n"
            f"{page.get('markdown', '').strip()}"
        )

    canonical_text = (
        "\n\n---\n\n".join(
            markdown_parts
        ).strip()
        + "\n"
    )

    canonical_path = (
        output_dir / "canonical.md"
    )

    temporary_canonical_path = (
        canonical_path.with_suffix(
            canonical_path.suffix + ".tmp"
        )
    )

    temporary_canonical_path.write_text(
        canonical_text,
        encoding="utf-8",
    )

    temporary_canonical_path.replace(
        canonical_path
    )

    # 最终结果最后保存。
    # 它存在时，表示整本页面合并已经完成。
    _atomic_write_json(
        output_dir / "ocr_result.json",
        result,
    )

    return result


def load_ocr_result(
    output_dir: str | Path,
) -> dict[str, Any]:
    """读取已经完成的整本 OCR 结果。"""

    output_dir = Path(
        output_dir
    ).expanduser().resolve()

    result_path = (
        output_dir / "ocr_result.json"
    )

    if not result_path.is_file():
        raise FileNotFoundError(
            f"找不到 OCR 结果：{result_path}"
        )

    result = json.loads(
        result_path.read_text(
            encoding="utf-8"
        )
    )

    if result.get("provider") != "siliconflow":
        raise SiliconFlowOCRError(
            "现有 ocr_result.json 不是 "
            "SiliconFlow 流水线生成的，"
            "不能直接混用。"
        )

    return result