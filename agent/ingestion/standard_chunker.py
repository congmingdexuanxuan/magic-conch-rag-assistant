"""面向工程标准/规范的保真切块和基础质量检查。
把“逐页OCR文本”转换成“适合RAG检索的条款级 chunks”，同时生成质量检查报告
ocr_result.json中的逐页文本
  ↓
清理多余空格和换行
  ↓
通过正则识别2.1.3之类的条款号
  ↓
每个条款暂时变成一个_Unit
  ↓
处理跨页续文和章节标题
  ↓
过长条款继续拆分
  ↓
添加标准号、文件名、页码、条款号
  ↓
生成正式Chunk
  ↓
质量检查
  ↓
保存chunks.json和quality_report.json
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from ingestion.visual_catalog import (
    load_searchable_catalog_entries,
)

CLAUSE_PATTERN = re.compile(
    r"(?m)^(?:#{1,6}\s*)?(?:\*\*)?"
    r"(?P<clause>"
    r"(?:"
    r"[A-Z]\s*\.\s*\d+"
    r"(?:\s*\.\s*\d+){0,3}"
    r"|"
    r"\d+(?:\s*\.\s*\d+){1,3}"
    r")"
    r")"
    r"(?:[ \t]*[.．])?"
    r"(?:\*\*)?"
    r"(?=\s|[^\d.])"
)
HEADING_PATTERN = re.compile(
    r"(?m)^#{1,6}\s+.+$"
)
TABLE_HEADING_PATTERN = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]*)?"
    r"表[ \t]*"
    r"(?P<table_id>"
    r"(?:"
    r"[A-Z][ \t]*"
    r"(?:[.．\-—－][ \t]*)?"
    r")?"
    r"\d+"
    r"(?:"
    r"[ \t]*[.．\-—－][ \t]*\d+"
    r")*"
    r")",
    flags=(
        re.IGNORECASE
        | re.MULTILINE
    ),
)

# 完整规范的技术正文通常从“1 范围”或“1 总则”开始。
# 必须匹配完整的一行，避免把目录中的“1 范围 …… 1”当成正文。
MAIN_BODY_START_PATTERN = re.compile(
    r"(?m)^[ \t]*(?:#{1,6}[ \t]*)?"
    r"1(?![\d.])[ \t]*"
    r"(?:"
    r"范[ \t]*围"
    r"|总[ \t]*则"
    r"|一般规定"
    r"|基本规定"
    r")"
    r"[ \t]*$"
)

# 识别顶层章节标题，例如：
# “## 1 范围”“## 4型式与规格”“9 移动式启闭机”。
#
# OCR 不一定总会保留 Markdown 标题符号，因此“#”是可选的。
# 同时排除带冒号、句号、分号或逗号的普通编号句，
# 降低把条款中的编号列表误认为主章节的概率。
TOP_LEVEL_HEADING_PATTERN = re.compile(
    r"(?m)^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*)?"
    r"(?P<chapter>\d{1,2})"
    r"(?![\d.])"
    r"[ \t]*"
    r"(?P<title>[^\r\n:：。；;，,]+?)"
    r"(?:\*\*)?[ \t]*$"
)


# 这些标题表示文档进入了一个新的重大结构区域，
# 不能继续继承上一条款或上一张表的编号。
STRUCTURE_HEADING_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?"
    r"(?:"
    r"附录[ \t]*(?P<appendix>[A-Z])"
    r"(?=$|[ \t（(])"
    r"[^\r\n]*"
    r"|(?P<references>参考文献)[ \t]*"
    r"|(?P<wording>标准用词说明)[ \t]*"
    r"|(?P<commentary>条文说明)[ \t]*"
    r"|(?P<version>标准历次版本编写者信息)[ \t]*"
    r")"
    r"$"
)


# 出版社宣传页必须使用严格特征识别。
# 不能只搜索“出版社”，否则会误删前言或条文说明中的正常文字。
PUBLISHER_BACK_TITLE_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?"
    r"[^\r\n]*"
    r"(?:"
    r"水[利解]水电技术标准咨询服务中心简介"
    r"|中国水利水电出版社标准化出版事业部"
    r")"
    r"[^\r\n]*$"
)


def _structure_heading_label(
    match: re.Match[str],
) -> str:
    """把重大结构标题转换成稳定的内部标签。"""

    appendix = match.group("appendix")

    if appendix:
        return f"附录{appendix.upper()}"

    if match.group("references"):
        return "参考文献"

    if match.group("wording"):
        return "标准用词说明"

    if match.group("commentary"):
        return "条文说明"

    if match.group("version"):
        return "版本信息"

    raise ValueError(
        "无法识别重大结构标题。"
    )



def _normalize_clause_id(
    clause_id: str,
) -> str:
    """删除条款号内部的 OCR 空格，统一条款标识。"""

    return re.sub(
        r"\s+",
        "",
        clause_id,
    )



def _document_scoped_clause_id(
    clause_id: str,
    document_part: str,
) -> str:
    """为条文说明中的条款添加命名空间，避免与正文条款重名。"""
    normalized_clause_id = _normalize_clause_id(clause_id)

    if document_part != "commentary":
        return normalized_clause_id

    if (
        normalized_clause_id == "条文说明"
        or normalized_clause_id.startswith("条文说明/")
    ):
        return normalized_clause_id

    return f"条文说明/{normalized_clause_id}"



@dataclass
class Chunk:
    id: str
    content: str
    content_sha256: str
    source_file: str
    standard_no: str
    page_start: int
    page_end: int
    clause_ids: list[str]
    char_count: int


@dataclass
class _Unit:
    text: str
    pages: list[int]
    clause_ids: list[str]

#
def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)

def _relative_output_file_exists(
    output_dir: Path,
    relative_path: Any,
) -> bool:
    """检查相对路径是否安全地位于 output_dir 内，并且文件真实存在。"""

    if not isinstance(relative_path, str):
        return False

    output_dir = output_dir.resolve()

    file_path = (
        output_dir
        / relative_path
    ).resolve()

    try:
        file_path.relative_to(output_dir)
    except ValueError:
        return False

    return file_path.is_file()


def _inspect_ocr_assets(
    ocr_result: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """检查 SiliconFlow 页面图、裁剪图片、公式及残留定位标签。"""

    report = {
        "image_region_count": 0,
        "image_asset_count": 0,
        "table_fallback_asset_count": 0,
        "image_pages": [],
        "equation_region_count": 0,
        "equation_pages": [],
        "residual_grounding_pages": [],
        "missing_page_images": [],
        "missing_asset_files": [],
    }

    # 保留对旧 OCR 结果的兼容。
    if (
        ocr_result.get("provider")
        != "siliconflow"
    ):
        return report

    image_pages: set[int] = set()
    equation_pages: set[int] = set()
    residual_pages: set[int] = set()

    for page in ocr_result.get("pages") or []:
        if not isinstance(page, dict):
            continue

        page_number = int(
            page.get("source_page") or 0
        )

        markdown = str(
            page.get("markdown") or ""
        )

        raw_markdown = str(
            page.get("raw_markdown") or ""
        )

        # 最终 Markdown 中不应再存在模型定位标签。
        if (
            "<|ref|>" in markdown
            or "<|det|>" in markdown
        ):
            residual_pages.add(page_number)

        image_region_count = raw_markdown.count(
            "<|ref|>image<|/ref|>"
        )

        equation_region_count = raw_markdown.count(
            "<|ref|>equation<|/ref|>"
        )

        report["image_region_count"] += (
            image_region_count
        )

        report["equation_region_count"] += (
            equation_region_count
        )

        if image_region_count:
            image_pages.add(page_number)

        if equation_region_count:
            equation_pages.add(page_number)

        page_image_path = page.get(
            "page_image_path"
        )

        if not _relative_output_file_exists(
            output_dir,
            page_image_path,
        ):
            report["missing_page_images"].append(
                page_number
            )

        image_assets = page.get(
            "image_assets"
        )

        if not isinstance(image_assets, list):
            image_assets = []

        report["image_asset_count"] += len(
            image_assets
        )

        report[
            "table_fallback_asset_count"
        ] += sum(
            1
            for asset in image_assets
            if (
                    isinstance(asset, dict)
                    and asset.get("type")
                    == "table_fallback"
            )
        )

        if image_assets:
            image_pages.add(page_number)

        for asset in image_assets:
            if not isinstance(asset, dict):
                report["missing_asset_files"].append(
                    {
                        "page_number": page_number,
                        "asset_id": None,
                        "relative_path": None,
                    }
                )
                continue

            relative_path = asset.get(
                "relative_path"
            )

            if not _relative_output_file_exists(
                output_dir,
                relative_path,
            ):
                report["missing_asset_files"].append(
                    {
                        "page_number": page_number,
                        "asset_id": asset.get(
                            "asset_id"
                        ),
                        "relative_path": (
                            relative_path
                        ),
                    }
                )

    report["image_pages"] = sorted(
        image_pages
    )

    report["equation_pages"] = sorted(
        equation_pages
    )

    report["residual_grounding_pages"] = sorted(
        residual_pages
    )

    return report

# 清理多余空格、换行。
def _normalize_text(text: str) -> str:
    # 把不同形式的换行符统一成 \n。
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 删除每行换行符之前多余的空格和 Tab，保留换行。
    text = re.sub(r"[ \t]+\n", "\n", text)

    # 连续出现至少 4 个换行符时，压缩成 3 个。
    text = re.sub(r"\n{4,}", "\n\n\n", text)

    # 去掉整段文字开头和结尾的空白。
    return text.strip()

def _select_chunk_pages(
    ocr_result: dict[str, Any],
) -> tuple[list[dict[str, Any]],dict[str, Any],]:
    """
    选择真正参与知识库切块的页面。
    canonical.md 和 ocr_result.json 仍保留完整文档；
    这里只控制哪些页面进入 chunks。
    """
    # 获取整本的页面记录。
    raw_pages = ocr_result.get("pages") or []
    pages = []

    # 只保留字典类型的页面记录。
    for page in raw_pages:
        if isinstance(page, dict):
            pages.append(page)

    # 按 PDF 页码从小到大排序。
    pages.sort(key=lambda page: int(page.get("source_page") or 0))
    if not pages:
        return [], {
            "page_selection_mode": (
                "empty_document"
            ),
            "main_body_start_page": None,
            "indexed_pages": [],
            "excluded_front_matter_pages": [],
            "excluded_publisher_back_pages": [],
        }

    # 在完整规范中寻找真正的正文起点。
    #
    # 正则要求“1 范围”或“1 总则”独占一行，
    # 因而不会把“1 范围……1”这样的目录项当成正文。
    main_body_start_index: int | None = None

    # 下面这个循环主要是尽可能找到可靠的正文起点并且让前面的封面目录等内容不参与切分chunk
    for index, page in enumerate(pages):
        # 这里取出一页当中的文字并且吧换行空白啥的处理一下
        markdown = _normalize_text(str(page.get("markdown") or ""))

        if MAIN_BODY_START_PATTERN.search(
            markdown
        ):
            main_body_start_index = index
            break

    if main_body_start_index is None:
        # 没找到正文起点，先保留全部页面。
        # 兼容从附录或文档中间开始的截取 PDF。
        selected_pages = list(pages)
        excluded_front_pages: list[dict[str, Any]] = []
        # 表示没有排除任何前置页
        selection_mode = "keep_all_no_anchor"
        main_body_start_page = None

    else:
        # 正文起点之前的页面，不参与后续切块。
        excluded_front_pages = pages[:main_body_start_index]

        # 从正文起点开始，一直保留到最后。
        selected_pages = pages[main_body_start_index:]

        selection_mode = "main_body_anchor"
        main_body_start_page = int(pages[main_body_start_index].get("source_page") or 0)

    # 出版宣传和封底通常只会出现在文档末尾。
    # 只检查最后 5 页，并且要求命中严格的宣传标题，
    # 防止正文或前言里普通的“出版社”文字被误删。
    publisher_start_index: int | None = None
    tail_scan_start = max(
        0,
        len(selected_pages) - 5,
    )

    # 就是如果后面几页遇到一些没有用的信息就去掉
    for index in range(tail_scan_start, len(selected_pages)):
        markdown = _normalize_text(str(selected_pages[index].get("markdown") or ""))

        if PUBLISHER_BACK_TITLE_PATTERN.search(markdown):
            publisher_start_index = index
            break

    if publisher_start_index is None:
        excluded_publisher_pages: list[dict[str, Any]] = []
    else:
        excluded_publisher_pages = selected_pages[publisher_start_index:]
        selected_pages = selected_pages[:publisher_start_index]

    # 为选中的页面标记其所属文档部分。
    #
    # 条文说明通常有自己的封面、目录和“1 总则”。
    # 封面与目录不进入知识库，真正的说明正文才参与切块。
    indexed_pages: list[dict[str, Any]] = []
    excluded_commentary_front_pages: list[int] = []
    commentary_pages: list[int] = []

    current_part = "main_body"
    waiting_for_commentary_body = False

    for page in selected_pages:
        page_number = int(page.get("source_page") or 0)
        # 先把每一个page里面的文本整理干净去掉换行符空格哪些
        markdown = _normalize_text(str(page.get("markdown") or ""))
        # 找到标题和标题在当前页面的起止位置
        structure_matches = list(STRUCTURE_HEADING_PATTERN.finditer(markdown))

        # 先假设没有找到“条文说明”
        commentary_match = None
        # 给他专门找到这里
        for match in structure_matches:
            # 检查当前记录是否命中了“条文说明”这一类
            if match.group("commentary"):
                # 保存整份匹配记录
                commentary_match = match

                # 找到第一个就停止
                break

        if commentary_match is not None:
            # 少数文档可能在“条文说明”标题后，
            # 同一页立刻开始说明正文。
            body_match = MAIN_BODY_START_PATTERN.search(
                markdown,
                commentary_match.end(),
            )

            if body_match is None:
                waiting_for_commentary_body = True
                excluded_commentary_front_pages.append(page_number)
                continue

            current_part = "commentary"
            waiting_for_commentary_body = False

        elif waiting_for_commentary_body:
            # 条文说明封面之后的页面，只有再次出现真正的
            # “1 范围”或“1 总则”时，才视为说明正文开始。
            if MAIN_BODY_START_PATTERN.search(markdown) is None:
                excluded_commentary_front_pages.append(page_number)
                continue

            current_part = "commentary"
            waiting_for_commentary_body = False

        elif current_part != "commentary":
            # 按标题在页面中的先后顺序更新文档部分。
            for match in structure_matches:
                if match.group("appendix"):
                    current_part = "appendix"
                elif match.group("references"):
                    current_part = "references"
                elif match.group("wording"):
                    current_part = "wording_note"
                elif match.group("version"):
                    current_part = "version_info"

        # 使用浅复制，避免给原始 ocr_result.json 中的页面
        # 添加仅供切块器使用的内部字段。
        page_for_chunking = dict(page)
        page_for_chunking["_document_part"] = current_part
        indexed_pages.append(page_for_chunking)

        if current_part == "commentary":
            commentary_pages.append(page_number)

    document_part_pages: dict[str, list[int]] = {}


    # 按文档部分归类页码
    for page in indexed_pages:
        part = str(page.get("_document_part") or "main_body")
        page_number = int(page.get("source_page") or 0)

        document_part_pages.setdefault(part, []).append(page_number)

    # 整理页面筛选报告，记录保留、排除和分类结果。
    # 这里只整理信息，不修改页面文字，也不进行切块。
    selection_report = {
        # 本次使用的筛选方式。
        # 例如：找到正文起点后筛选，或未找到起点时不排除前置页。
        "page_selection_mode": selection_mode,

        # 规范正文从原 PDF 的第几页开始；未找到时为 None。
        "main_body_start_page": main_body_start_page,

        # 最终保留、供后续切块使用的 PDF 页码。
        # indexed_pages 原本存的是页面字典，这里只提取页码。
        "indexed_pages": [
            int(page.get("source_page") or 0)
            for page in indexed_pages
        ],
        # 被排除的正文前置页页码，例如封面、前言和目录。
        "excluded_front_matter_pages": [
            int(page.get("source_page") or 0)
            for page in excluded_front_pages
        ],
        # 从识别到的出版社宣传页开始，被排除的末尾页面页码。
        "excluded_publisher_back_pages": [
            int(page.get("source_page") or 0)
            for page in excluded_publisher_pages
        ],
        # 被排除的条文说明前置页页码，例如说明封面、目录。
        # 这个变量本身已经是页码列表，因此直接放入报告。
        "excluded_commentary_front_pages": excluded_commentary_front_pages,
        # 最终保留下来的条文说明部分的 PDF 页码。
        "commentary_pages": commentary_pages,
        # 按文档部分归类的页码字典。
        # 例如：{"main_body": [3, 4], "commentary": [7, 8]}
        "document_part_pages": document_part_pages,
    }

    return indexed_pages, selection_report


# 在单独一页中寻找2.1.1、2.1.2等条款号，按条款初步切开。
def _page_units(
    markdown: str,
    page_number: int,
    document_part: str = "main_body",
) -> list[_Unit]:
    """在单页内按顶层章节、条款号、表格标题和重大结构标题切分。"""

    markdown = _normalize_text(markdown)

    if not markdown:
        return []

    boundaries: list[
        tuple[int, str | None]
    ] = []

    # 记录哪些位置来自“附录、参考文献”等重大结构标题。
    # 后面需要用它判断标题前的简短引导语应该归到哪里。
    structure_positions: set[int] = set()

    # 第一类边界：2.1.1、A.2.3 等正式条款号。
    for match in CLAUSE_PATTERN.finditer(
        markdown
    ):
        clause_id = _normalize_clause_id(
            match.group("clause")
        )

        boundaries.append(
            (
                match.start(),
                clause_id,
            )
        )
    # 第二类边界：正文和条文说明中的顶层章节，
    # 例如“1 范围”“4 型式与规格”“12 标识、包装、运输与存放”。
    #
    # 附录中也可能出现“1 六点法”等编号，
    # 因此只在正文和条文说明中启用。
    if document_part in {
        "main_body",
        "commentary",
    }:
        for match in TOP_LEVEL_HEADING_PATTERN.finditer(
            markdown
        ):
            chapter_id = _normalize_clause_id(
                match.group("chapter")
            )

            boundaries.append(
                (
                    match.start(),
                    chapter_id,
                )
            )


    # 第三类边界：表13、表 C-1、表 B.2.2-2 等表格标题。
    # 表格暂时不直接设置 clause_id，
    # 后续由 _collect_units 统一生成“表C-1”等标识。
    for match in TABLE_HEADING_PATTERN.finditer(
        markdown
    ):
        boundaries.append(
            (
                match.start(),
                None,
            )
        )

    # 第四类边界：附录、参考文献、标准用词说明等重大结构标题。
    # 它们必须成为独立边界，不能继续继承上一条款。
    for match in STRUCTURE_HEADING_PATTERN.finditer(
        markdown
    ):
        start = match.start()
        label = _structure_heading_label(
            match
        )

        structure_positions.add(start)

        boundaries.append(
            (
                start,
                label,
            )
        )

    # 三类边界来自不同扫描过程，
    # 必须按照它们在页面中的真实位置重新排序。
    boundaries.sort(
        key=lambda item: item[0]
    )

    # 有些页面会先写一句引导语，然后才出现附录标题，例如：
    #
    # “轨道位置检测见图 G.1～图 G.4。”
    # “附录 G”
    #
    # 如果标题前只有少量无编号文字，就把这段文字一并归入新结构，
    # 防止它错误继承上一页的条款号。
    if (
        boundaries
        and boundaries[0][0] > 0
        and boundaries[0][0]
        in structure_positions
    ):
        first_boundary_start = (
            boundaries[0][0]
        )

        leading_text = markdown[
            :first_boundary_start
        ].strip()

        if (
            leading_text
            and len(leading_text) <= 500
            and CLAUSE_PATTERN.search(
                leading_text
            )
            is None
            and TABLE_HEADING_PATTERN.search(
                leading_text
            )
            is None
        ):
            boundaries[0] = (
                0,
                boundaries[0][1],
            )

    # 没有识别到任何结构边界时，
    # 整页保留，随后可能与上一条款合并。
    if not boundaries:
        return [
            _Unit(
                text=markdown,
                pages=[page_number],
                clause_ids=[],
            )
        ]

    units: list[_Unit] = []

    # 第一个边界之前可能存在章节标题或跨页续文。
    if boundaries[0][0] > 0:
        prefix = markdown[
            :boundaries[0][0]
        ].strip()

        if prefix:
            units.append(
                _Unit(
                    text=prefix,
                    pages=[page_number],
                    clause_ids=[],
                )
            )

    for index, (
        start,
        clause_id,
    ) in enumerate(boundaries):
        end = (
            boundaries[index + 1][0]
            if index + 1 < len(boundaries)
            else len(markdown)
        )

        content = markdown[
            start:end
        ].strip()

        if content:
            units.append(
                _Unit(
                    text=content,
                    pages=[page_number],
                    clause_ids=(
                        [clause_id]
                        if clause_id
                        else []
                    ),
                )
            )

    return units


def _leading_table_label(
    text: str,
) -> str | None:
    """识别开头的表格编号，例如表13、表 C-1、表 B.2.2-2。"""

    match = TABLE_HEADING_PATTERN.match(
        text
    )

    if match is None:
        return None

    table_id = re.sub(
        r"\s+",
        "",
        match.group("table_id"),
    )

    table_id = (
        table_id
        .replace("．", ".")
        .replace("—", "-")
        .replace("－", "-")
    )

    return f"表{table_id}"


# 把所有页面的初步结果再整理一遍。
def _collect_units(
    pages: list[dict[str, Any]],
) -> list[_Unit]:
    collected: list[_Unit] = []
    pending_heading = ""

    for page in pages:
        page_number = int(page["source_page"])
        document_part = str(
            page.get("_document_part")
            or "main_body"
        )
        page_units = _page_units(
            str(page.get("markdown") or ""),
            page_number,
            document_part,
        )

        for unit in page_units:
            # 正文和条文说明可能使用完全相同的条款号。
            # 给条文说明中的条款增加命名空间，避免两者混淆。
            unit.clause_ids = [
                _document_scoped_clause_id(
                    clause_id,
                    document_part,
                )
                for clause_id in unit.clause_ids
            ]

            # 页面以“表13”或“表 B.2.2-2”开头时，
            # 将它作为独立表格内容，不继承上一条款号。
            table_label = (
                _leading_table_label(unit.text)
                if not unit.clause_ids
                else None
            )

            if table_label is not None:
                table_label = _document_scoped_clause_id(
                    table_label,
                    document_part,
                )

                # “附录C”这样的标题应附到本附录
                # 第一张表，而不能遗留到后面的附录D。
                if pending_heading:
                    unit.text = _normalize_text(
                        f"{pending_heading}\n\n{unit.text}"
                    )
                    pending_heading = ""

                # 相邻页面如果是同一张表的“续表”，
                # 继续合并到同一个表格单元。
                if (
                    collected
                    and collected[-1].clause_ids == [table_label]
                ):
                    collected[-1].text = _normalize_text(
                        f"{collected[-1].text}\n\n{unit.text}"
                    )
                    collected[-1].pages = sorted(
                        set(
                            [
                                *collected[-1].pages,
                                *unit.pages,
                            ]
                        )
                    )
                else:
                    unit.clause_ids = [table_label]
                    collected.append(unit)

                continue

            # 页面开头没有条款号且不像标题，通常是上一页条款的续文。
            #
            # “1 总则”“1 范围”等正文起始标题不能向前合并，
            # 否则条文说明可能被拼接到前面的正文或附录中。
            if (
                not unit.clause_ids
                and collected
                and not HEADING_PATTERN.fullmatch(unit.text)
                and MAIN_BODY_START_PATTERN.search(unit.text) is None
            ):
                collected[-1].text = _normalize_text(
                    f"{collected[-1].text}\n\n{unit.text}"
                )
                collected[-1].pages = sorted(
                    set(
                        [
                            *collected[-1].pages,
                            *unit.pages,
                        ]
                    )
                )
                continue

            # 标题/章名附到下一条款，方便检索时保留上下文。
            if not unit.clause_ids:
                pending_heading = _normalize_text(
                    f"{pending_heading}\n\n{unit.text}"
                    if pending_heading
                    else unit.text
                )
                continue

            if pending_heading:
                unit.text = _normalize_text(
                    f"{pending_heading}\n\n{unit.text}"
                )
                pending_heading = ""

            collected.append(unit)

    if pending_heading:
        collected.append(
            _Unit(
                text=pending_heading,
                pages=[
                    int(pages[-1].get("source_page", 1))
                    if pages
                    else 1
                ],
                clause_ids=[],
            )
        )

    return collected
def _split_long_text(
    text: str,
    max_chars: int,
    overlap_chars: int,
) -> list[str]:
    """拆分过长条款，同时避免破坏完整 HTML 表格。"""

    if len(text) <= max_chars:
        return [text]

    paragraphs = [
        part.strip()
        for part in re.split(
            r"\n\s*\n",
            text,
        )
        if part.strip()
    ]

    parts: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if current:
                parts.append(current)
                current = ""

            # 完整 HTML 表格宁可暂时超过长度限制，
            # 也不从标签或表格行的中间切断。
            is_complete_html_table = (
                paragraph
                .lstrip()
                .lower()
                .startswith("<table")
                and paragraph
                .rstrip()
                .lower()
                .endswith("</table>")
            )

            if is_complete_html_table:
                parts.append(paragraph)
                continue

            # 普通超长文本仍使用字符级分段。
            step = max(
                1,
                max_chars - overlap_chars,
            )

            for start in range(
                0,
                len(paragraph),
                step,
            ):
                piece = paragraph[
                    start : start + max_chars
                ].strip()

                if piece:
                    parts.append(piece)

            continue

        candidate = (
            paragraph
            if not current
            else f"{current}\n\n{paragraph}"
        )

        if len(candidate) <= max_chars:
            current = candidate
        else:
            parts.append(current)

            # 表格结尾不能直接截取最后若干字符，
            # 否则新 chunk 可能从 HTML 标签中间开始。
            contains_html_table = (
                "<table"
                in current.lower()
            )

            overlap = (
                current[-overlap_chars:].strip()
                if (
                    overlap_chars
                    and not contains_html_table
                )
                else ""
            )

            current = (
                f"{overlap}\n\n{paragraph}"
                .strip()
            )

    if current:
        parts.append(current)

    return parts

# 如果一个条款太长，就继续拆成几段，并保留少量重叠内容。
def _has_unbalanced_html_table(
    text: str,
) -> bool:
    """检查 chunk 中常见表格标签是否前后成对。"""

    lowered = text.lower()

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


def _build_visual_catalog_chunks(
    *,
    output_dir: Path,
    standard_no: str,
    source_name: str,
    max_chars: int,
) -> list[Chunk]:
    """把视觉目录转换成可供 RAGFlow 检索的 chunks。"""

    catalog_entries = (
        load_searchable_catalog_entries(
            output_dir,
            standard_no=standard_no,
            source_name=source_name,
        )
    )

    visual_chunks: list[Chunk] = []

    for index, entry in enumerate(
        catalog_entries,
        start=1,
    ):
        page_number = int(
            entry.get(
                "page_number"
            )
            or 0
        )

        if page_number <= 0:
            raise ValueError(
                "视觉目录中的 PDF 页码不合法："
                f"{entry.get('asset_ref')}"
            )

        asset_ref = str(
            entry.get(
                "asset_ref"
            )
            or ""
        ).strip()

        title = str(
            entry.get(
                "title"
            )
            or "未命名视觉资料"
        ).strip()

        summary = str(
            entry.get(
                "summary"
            )
            or "无"
        ).strip()

        image_kind = str(
            entry.get(
                "image_kind"
            )
            or "other"
        ).strip()

        search_text = str(
            entry.get(
                "search_text"
            )
            or ""
        ).strip()

        table_label = (
            _leading_table_label(
                title
            )
            if title
            else None
        )

        clause_label = (
            table_label
            or "视觉资料"
        )

        clause_ids = (
            [table_label]
            if table_label
            else []
        )

        prefix = (
            f"【标准】{standard_no}\n"
            f"【来源文件】{source_name}\n"
            f"【PDF页码】{page_number}\n"
            f"【条款】{clause_label}\n\n"
        )

        fixed_content = (
            f"{prefix}"
            f"【视觉资产ID】{asset_ref}\n"
            f"【视觉类型】{image_kind}\n"
            f"【视觉标题】{title}\n"
            f"【目录摘要】{summary}\n"
            "【使用说明】本 chunk 只用于定位原图；"
            "具体技术关系、数值和结论必须读取原图核验。\n"
            "【视觉检索文字】"
        )

        fixed_content = _normalize_text(
            fixed_content
        )

        available_chars = (
            max_chars
            - len(fixed_content)
            - 1
        )

        if available_chars <= 0:
            raise ValueError(
                "视觉目录固定信息超过最大 chunk 长度："
                f"{asset_ref}"
            )

        trimmed_search_text = (
            search_text[
                :available_chars
            ].rstrip()
        )

        content = _normalize_text(
            f"{fixed_content}\n"
            f"{trimmed_search_text}"
        )

        if len(content) > max_chars:
            content = content[
                :max_chars
            ].rstrip()

        normalized_for_hash = re.sub(
            r"\s+",
            " ",
            content,
        ).strip()

        content_hash = hashlib.sha256(
            normalized_for_hash.encode(
                "utf-8"
            )
        ).hexdigest()

        visual_chunks.append(
            Chunk(
                id=(
                    f"visual-"
                    f"{index:04d}"
                ),
                content=content,
                content_sha256=(
                    content_hash
                ),
                source_file=source_name,
                standard_no=standard_no,
                page_start=page_number,
                page_end=page_number,
                clause_ids=clause_ids,
                char_count=len(content),
            )
        )

    return visual_chunks



def build_chunks(
    ocr_result: dict[str, Any],# 里面包含pdf来源路径、总页数还有每一页处理组成的列表包括md、图片登记信息等
    output_dir: Path,# 这份文档的输出目录
    *,
    standard_no: str,
    max_chars: int = 3200,
    overlap_chars: int = 180,# 一个条款太长，需要拆成多块时，可以在相邻块之间保留部分重复内容，帮助维持上下文。
) -> tuple[list[Chunk], dict[str, Any]]:
    """按条款切块，保存 chunks.json 和 quality_report.json。"""
    if max_chars < 500:
        raise ValueError("max_chars 过小，建议至少 500。")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars 必须在 0 到 max_chars 之间。")

    # 其实上游source_file已经是str这里只不过加个保险罢了
    source_file = str(ocr_result.get("source_file") or "unknown")
    # pdf文件名包括扩展名
    source_name = Path(source_file).name

    # canonical.md 仍保留整本内容；
    # chunks 只使用经过页面选择后的技术内容。
    # 从整本 OCR 结果中，选出哪些页面参与后面的切块，并取得一份筛选记录。
    chunk_pages, page_selection = _select_chunk_pages(ocr_result)
    # 输入：一页页的 OCR 文字。
    # 输出：整理好的内容单元列表，记录每个单元的文字、页码和条款号。
    units = _collect_units(chunk_pages)

    chunks: list[Chunk] = []
    seen_hashes: set[str] = set()

    for unit in units:
        # 把unit加工成chunk对象放进chunks列表
        page_start = min(unit.pages)
        page_end = max(unit.pages)
        clause_label = "、".join(unit.clause_ids) if unit.clause_ids else "未识别"
        page_label = str(page_start) if page_start == page_end else f"{page_start}-{page_end}"
        # 给内容加上来源前缀
        prefix = (
            f"【标准】{standard_no}\n"
            f"【来源文件】{source_name}\n"
            f"【PDF页码】{page_label}\n"
            f"【条款】{clause_label}\n\n"
        )
        # 为正文计算长度预算，再拆分
        available_chars = max(500, max_chars - len(prefix))
        # 一份 unit 可能太长，所以先把它拆成几段，下面再用 for 循环把每一段分别做成一个 Chunk。
        parts = _split_long_text(unit.text, available_chars, overlap_chars)
        # 逐渐拼成完整的chunk
        for part_index, part in enumerate(parts, start=1):
            part_suffix = "" if len(parts) == 1 else f"（第 {part_index}/{len(parts)} 段）"
            content = _normalize_text(f"{prefix}{part_suffix}\n{part}" if part_suffix else f"{prefix}{part}")
            normalized_for_hash = re.sub(r"\s+", " ", content).strip()
            # 把内容算成一个指纹
            content_hash = hashlib.sha256(
                normalized_for_hash.encode("utf-8")
            ).hexdigest()
            # seen_hashes记录这次构建过程中已经遇到的指纹
            if content_hash in seen_hashes:
                continue
            seen_hashes.add(content_hash)
            # 封装成 Chunk，加入列表
            chunks.append(
                Chunk(
                    id=f"chunk-{len(chunks) + 1:04d}",
                    content=content,
                    content_sha256=content_hash,
                    source_file=source_name,
                    standard_no=standard_no,
                    page_start=page_start,
                    page_end=page_end,
                    clause_ids=unit.clause_ids,
                    char_count=len(content),
                )
            )

    # 保存原有文字 chunks，后面的条款完整性检查
    # 仍然只针对 OCR 文字内容。
    # text_chunks：只保留当前的文字块
    # chunks：后面还会继续加入视觉目录块
    text_chunks = list(chunks)

    # OCR 正文 → units → 文字 chunks，这个是上面的那个
    # 已有视觉目录 → _build_visual_catalog_chunks → 视觉目录 chunks
    # 读取已有的视觉目录条目。
    # 把图片标题、摘要、检索词、视觉资产 ID 等信息拼成文字。
    # 加上来源、页码，计算哈希，再包装成 Chunk 对象。
    # 把视觉目录制作成chunks
    visual_chunks = (
        _build_visual_catalog_chunks(
            output_dir=output_dir,
            standard_no=standard_no,
            source_name=source_name,
            max_chars=max_chars,
        )
    )
    # 检查重复，再加入总列表
    for visual_chunk in visual_chunks:
        if visual_chunk.content_sha256 in seen_hashes:
            raise ValueError(
                "视觉 chunk 与已有 chunk 重复："
                f"{visual_chunk.id}"
            )

        seen_hashes.add(visual_chunk.content_sha256)
        chunks.append(visual_chunk)

    chunk_clause_ids = {
        clause_id
        for chunk in text_chunks
        for clause_id in chunk.clause_ids
    }
    ocr_clause_ids = {
        _document_scoped_clause_id(
            match.group("clause"),
            str(page.get("_document_part") or "main_body"),
        )
        for page in chunk_pages
        for match in CLAUSE_PATTERN.finditer(
            str(page.get("markdown") or "")
        )
    }

    # 顶层章节号同样属于质量检查范围。
    # 否则“1 范围”“4 型式与规格”等章节即使丢失，
    # 质量门禁也无法发现。
    top_level_ocr_clause_ids: set[str] = set()

    for page in chunk_pages:
        document_part = str(
            page.get("_document_part")
            or "main_body"
        )

        if document_part not in {
            "main_body",
            "commentary",
        }:
            continue

        markdown = str(
            page.get("markdown")
            or ""
        )

        for match in TOP_LEVEL_HEADING_PATTERN.finditer(
            markdown
        ):
            top_level_ocr_clause_ids.add(
                _document_scoped_clause_id(
                    match.group("chapter"),
                    document_part,
                )
            )

    ocr_clause_ids.update(
        top_level_ocr_clause_ids
    )



    empty_pages = [
        int(page["source_page"])
        for page in ocr_result.get("pages") or []
        if not str(page.get("markdown") or "").strip()
    ]
    suspicious_short_pages = [
        int(page["source_page"])
        for page in ocr_result.get("pages") or []
        if 0 < len(str(page.get("markdown") or "").strip()) < 30
    ]
    hash_counts = Counter(chunk.content_sha256 for chunk in chunks)
    duplicate_hashes = [
        value
        for value, count in hash_counts.items()
        if count > 1
    ]


    malformed_html_chunks = [
        chunk.id
        for chunk in text_chunks
        if _has_unbalanced_html_table(
            chunk.content
        )
    ]

    missing_after_chunking = sorted(
        ocr_clause_ids
        - chunk_clause_ids
    )
    asset_quality = _inspect_ocr_assets(
        ocr_result,
        output_dir,
    )
    quality_report = {
        "source_file": source_file,
        "standard_no": standard_no,
        "ocr_model": ocr_result.get("model"),
        "total_pages": int(ocr_result.get("total_pages") or 0),
        "pages_returned": len(ocr_result.get("pages") or []),
        "chunk_count": len(chunks),
        "text_chunk_count": len(
            text_chunks
        ),
        "visual_chunk_count": len(
            visual_chunks
        ),
        "clause_count_in_ocr": len(ocr_clause_ids),
        "clause_count_in_chunks": len(chunk_clause_ids),
        "missing_clause_ids_after_chunking": missing_after_chunking,
        "empty_pages": empty_pages,
        "suspicious_short_pages": suspicious_short_pages,
        "chunks_without_clause": sum(
            1
            for chunk in text_chunks
            if not chunk.clause_ids
        ),
        "duplicate_chunk_hashes": duplicate_hashes,
        "malformed_html_chunks": (
            malformed_html_chunks
        ),
        "table_count": sum(
            str(
                page.get("markdown")
                or ""
            ).lower().count(
                "<table"
            )
            + len(
                page.get("tables")
                or []
            )
            for page in chunk_pages
        ),
        "equation_block_count": sum(
            1
            for page in ocr_result.get("pages") or []
            for block in page.get("blocks") or []
            if (
                isinstance(block, dict)
                and block.get("type") == "equation"
            )
        ),
        # 记录哪些页面进入了文字切块，
        # 哪些前置页和出版页被排除。
        **page_selection,

        # SiliconFlow 图片、公式和文件巡检结果。
        **asset_quality,
    }
    quality_report["blocking_issues"] = [
        name
        for name, condition in (
            (
                "OCR 返回页数与 PDF 页数不一致",
                quality_report["pages_returned"]
                != quality_report["total_pages"],
            ),
            (
                "切块后丢失了 OCR 中已识别的条款号",
                bool(missing_after_chunking),
            ),
            (
                "没有生成任何 chunk",
                not chunks,
            ),
            (
                "存在重复 chunk",
                bool(duplicate_hashes),
            ),
            (
                "存在 HTML 表格标签不完整的 chunk",
                bool(
                    malformed_html_chunks
                ),
            ),
            (
                "最终 Markdown 仍有未处理的定位标签",
                bool(
                    asset_quality[
                        "residual_grounding_pages"
                    ]
                ),
            ),
            (
                "图片定位数量与裁剪图片数量不一致",
                asset_quality["image_region_count"]
                != (
                        asset_quality["image_asset_count"]
                        - asset_quality[
                            "table_fallback_asset_count"
                        ]
                ),
            ),
            (
                "存在缺失的完整页面图片",
                bool(
                    asset_quality[
                        "missing_page_images"
                    ]
                ),
            ),
            (
                "存在缺失的裁剪图片文件",
                bool(
                    asset_quality[
                        "missing_asset_files"
                    ]
                ),
            ),
        )
        if condition
    ]
    quality_report["review_warnings"] = [
        *(
            [f"空白页：{empty_pages}"]
            if empty_pages
            else []
        ),
        *(
            [
                "正文极短页："
                f"{suspicious_short_pages}"
            ]
            if suspicious_short_pages
            else []
        ),
        *(
            [
                "包含图片资产，建议人工复核图义："
                f"{asset_quality['image_pages']}"
            ]
            if asset_quality["image_pages"]
            else []
        ),
        *(
            [
                "包含公式，必须复核数字、符号和上下标："
                f"{asset_quality['equation_pages']}"
            ]
            if asset_quality["equation_pages"]
            else []
        ),
    ]
    quality_report["passed_automatic_gate"] = not quality_report["blocking_issues"]

    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(output_dir / "chunks.json", [asdict(chunk) for chunk in chunks])
    _atomic_write_json(output_dir / "quality_report.json", quality_report)
    return chunks, quality_report


def load_chunks(output_dir: Path) -> list[Chunk]:
    chunks_path = output_dir / "chunks.json"
    if not chunks_path.exists():
        raise FileNotFoundError(f"找不到切块结果：{chunks_path}")
    records = json.loads(chunks_path.read_text(encoding="utf-8"))
    return [Chunk(**record) for record in records]
