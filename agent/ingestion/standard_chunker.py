"""面向工程标准/规范的保真切块和基础质量检查。"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


CLAUSE_PATTERN = re.compile(
    r"(?m)^(?:#{1,6}\s*)?(?:\*\*)?"
    r"(?P<clause>\d+(?:\.\d+){1,3})"
    r"(?:\*\*)?(?=\s|[^\d.])"
)
HEADING_PATTERN = re.compile(r"(?m)^#{1,6}\s+.+$")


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


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def _page_units(markdown: str, page_number: int) -> list[_Unit]:
    """在一个页面内按条款号切分；不改写正文。"""
    markdown = _normalize_text(markdown)
    if not markdown:
        return []

    boundaries: list[tuple[int, str | None]] = []
    for match in CLAUSE_PATTERN.finditer(markdown):
        boundaries.append((match.start(), match.group("clause")))

    # 没识别到条款号时，整页保留，随后可与上一条款合并。
    if not boundaries:
        return [_Unit(text=markdown, pages=[page_number], clause_ids=[])]

    units: list[_Unit] = []
    if boundaries[0][0] > 0:
        prefix = markdown[: boundaries[0][0]].strip()
        if prefix:
            units.append(_Unit(text=prefix, pages=[page_number], clause_ids=[]))

    for index, (start, clause_id) in enumerate(boundaries):
        end = boundaries[index + 1][0] if index + 1 < len(boundaries) else len(markdown)
        content = markdown[start:end].strip()
        if content:
            units.append(
                _Unit(
                    text=content,
                    pages=[page_number],
                    clause_ids=[clause_id] if clause_id else [],
                )
            )
    return units


def _collect_units(ocr_result: dict[str, Any]) -> list[_Unit]:
    collected: list[_Unit] = []
    pending_heading = ""

    for page in ocr_result.get("pages") or []:
        page_number = int(page["source_page"])
        page_units = _page_units(str(page.get("markdown") or ""), page_number)

        for unit in page_units:
            # 页面开头没有条款号且不像标题，通常是上一页条款的续文。
            if not unit.clause_ids and collected and not HEADING_PATTERN.match(unit.text):
                collected[-1].text = _normalize_text(
                    f"{collected[-1].text}\n\n{unit.text}"
                )
                collected[-1].pages = sorted(set([*collected[-1].pages, *unit.pages]))
                continue

            # 标题/章名附到下一条款，方便检索时保留上下文。
            if not unit.clause_ids:
                pending_heading = _normalize_text(
                    f"{pending_heading}\n\n{unit.text}" if pending_heading else unit.text
                )
                continue

            if pending_heading:
                unit.text = _normalize_text(f"{pending_heading}\n\n{unit.text}")
                pending_heading = ""
            collected.append(unit)

    if pending_heading:
        collected.append(
            _Unit(
                text=pending_heading,
                pages=[int((ocr_result.get("pages") or [{}])[-1].get("source_page", 1))],
                clause_ids=[],
            )
        )
    return collected


def _split_long_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    parts: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if current:
                parts.append(current)
                current = ""
            step = max(1, max_chars - overlap_chars)
            for start in range(0, len(paragraph), step):
                piece = paragraph[start : start + max_chars].strip()
                if piece:
                    parts.append(piece)
            continue

        candidate = paragraph if not current else f"{current}\n\n{paragraph}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            parts.append(current)
            overlap = current[-overlap_chars:].strip() if overlap_chars else ""
            current = f"{overlap}\n\n{paragraph}".strip()

    if current:
        parts.append(current)
    return parts


def build_chunks(
    ocr_result: dict[str, Any],
    output_dir: Path,
    *,
    standard_no: str,
    max_chars: int = 3200,
    overlap_chars: int = 180,
) -> tuple[list[Chunk], dict[str, Any]]:
    """按条款切块，保存 chunks.json 和 quality_report.json。"""
    if max_chars < 500:
        raise ValueError("max_chars 过小，建议至少 500。")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars 必须在 0 到 max_chars 之间。")

    source_file = str(ocr_result.get("source_file") or "unknown")
    source_name = Path(source_file).name
    units = _collect_units(ocr_result)
    chunks: list[Chunk] = []
    seen_hashes: set[str] = set()

    for unit in units:
        page_start = min(unit.pages)
        page_end = max(unit.pages)
        clause_label = "、".join(unit.clause_ids) if unit.clause_ids else "未识别"
        page_label = str(page_start) if page_start == page_end else f"{page_start}-{page_end}"
        prefix = (
            f"【标准】{standard_no}\n"
            f"【来源文件】{source_name}\n"
            f"【PDF页码】{page_label}\n"
            f"【条款】{clause_label}\n\n"
        )

        available_chars = max(500, max_chars - len(prefix))
        parts = _split_long_text(unit.text, available_chars, overlap_chars)
        for part_index, part in enumerate(parts, start=1):
            part_suffix = "" if len(parts) == 1 else f"（第 {part_index}/{len(parts)} 段）"
            content = _normalize_text(f"{prefix}{part_suffix}\n{part}" if part_suffix else f"{prefix}{part}")
            normalized_for_hash = re.sub(r"\s+", " ", content).strip()
            content_hash = hashlib.sha256(
                normalized_for_hash.encode("utf-8")
            ).hexdigest()
            if content_hash in seen_hashes:
                continue
            seen_hashes.add(content_hash)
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

    chunk_clause_ids = {
        clause_id
        for chunk in chunks
        for clause_id in chunk.clause_ids
    }
    ocr_clause_ids = {
        match.group("clause")
        for page in ocr_result.get("pages") or []
        for match in CLAUSE_PATTERN.finditer(str(page.get("markdown") or ""))
    }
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
    duplicate_hashes = [value for value, count in hash_counts.items() if count > 1]
    missing_after_chunking = sorted(ocr_clause_ids - chunk_clause_ids)

    quality_report = {
        "source_file": source_file,
        "standard_no": standard_no,
        "ocr_model": ocr_result.get("model"),
        "total_pages": int(ocr_result.get("total_pages") or 0),
        "pages_returned": len(ocr_result.get("pages") or []),
        "chunk_count": len(chunks),
        "clause_count_in_ocr": len(ocr_clause_ids),
        "clause_count_in_chunks": len(chunk_clause_ids),
        "missing_clause_ids_after_chunking": missing_after_chunking,
        "empty_pages": empty_pages,
        "suspicious_short_pages": suspicious_short_pages,
        "chunks_without_clause": sum(1 for chunk in chunks if not chunk.clause_ids),
        "duplicate_chunk_hashes": duplicate_hashes,
        "table_count": sum(
            str(page.get("markdown") or "").lower().count("<table")
            + len(page.get("tables") or [])
            for page in ocr_result.get("pages") or []
        ),
        "equation_block_count": sum(
            1
            for page in ocr_result.get("pages") or []
            for block in page.get("blocks") or []
            if isinstance(block, dict) and block.get("type") == "equation"
        ),
    }
    quality_report["blocking_issues"] = [
        name
        for name, condition in (
            ("OCR 返回页数与 PDF 页数不一致", quality_report["pages_returned"] != quality_report["total_pages"]),
            ("切块后丢失了 OCR 中已识别的条款号", bool(missing_after_chunking)),
            ("没有生成任何 chunk", not chunks),
            ("存在重复 chunk", bool(duplicate_hashes)),
        )
        if condition
    ]
    quality_report["review_warnings"] = [
        *([f"空白页：{empty_pages}"] if empty_pages else []),
        *(
            [f"正文极短页：{suspicious_short_pages}"]
            if suspicious_short_pages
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
