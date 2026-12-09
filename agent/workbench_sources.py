"""Small, display-only projection of the Agent's actual retrieval state."""

from hashlib import sha256
from itertools import chain
import re


WORKBENCH_ASSET_REF = "slt548-2025-siliconflow-v1::page-0058-visual-01"
MAX_SOURCES = 3
_HEADER = re.compile(r"【(标准|来源文件|PDF页码|条款)】([^\r\n]*)\s*")
_PAGE = re.compile(r"[1-9][0-9]*(?:-[1-9][0-9]*)?")
_VISUAL_TITLE = re.compile(r"^【视觉标题】([^\r\n]*)", re.MULTILINE)
_MATH_END = {"$": "$", "$$": "$$", r"\(": r"\)", r"\[": r"\]"}
# Consume backslash escapes as a unit so an escaped dollar is not a delimiter.
_MATH_TOKEN = re.compile(r"\\[()\[\]]|\\.|(?<!\$)\${1,2}(?!\$)")


def _compact(value, limit):
    clean = " ".join(str(value or "").split())
    return clean if len(clean) <= limit else clean[:limit - 1] + "…"


def _text_excerpt(value, limit=360):
    clean = " ".join(value.split())
    if len(clean) <= limit:
        return clean

    cut = limit - 1
    opening = None
    for token in _MATH_TOKEN.finditer(clean):
        delimiter = token.group()
        if opening is not None:
            if delimiter == _MATH_END[opening.group()]:
                if token.end() > cut:
                    return clean[:opening.start()].rstrip() + "…"
                opening = None
        elif token.start() >= cut:
            break
        elif delimiter in _MATH_END:
            opening = token

    return clean[:cut] + "…"


def _page(value):
    value = str(value or "").strip()
    return value if len(value) <= 19 and _PAGE.fullmatch(value) else ""


def _text_source(chunk):
    fields = {}
    pos = 0
    if chunk.startswith("【标准】"):
        for _ in range(4):
            match = _HEADER.match(chunk, pos)
            if not match:
                break
            key, value = match.groups()
            fields[key] = value.strip()
            pos = match.end()

    clause = fields.get("条款", "")
    return {
        "id": "text-" + sha256("".join(chunk.split()).casefold().encode("utf-8")).hexdigest()[:16],
        "standardCode": _compact(fields.get("标准"), 80),
        "pdfPage": _page(fields.get("PDF页码")),
        "clause": "" if clause == "未识别" else _compact(clause, 80),
        "excerpt": _text_excerpt(chunk[pos:]),
    }


def build_sources(state):
    """Prefer a verified displayable image, then keep retrieval order."""
    sources = []
    for evidence in state.get("visual_evidences") or []:
        if evidence.get("accepted") is not True or evidence.get("asset_ref") != WORKBENCH_ASSET_REF:
            continue
        source = evidence.get("source") or {}
        catalog = next((request.get("source_chunk") or "" for request in state.get("visual_requests") or []
                        if request.get("asset_ref") == WORKBENCH_ASSET_REF), "")
        catalog_labels = _text_source(catalog.strip())
        title = _VISUAL_TITLE.search(catalog)
        sources.append({
            "id": "visual-" + WORKBENCH_ASSET_REF,
            "assetRef": WORKBENCH_ASSET_REF,
            "standardCode": catalog_labels["standardCode"] or _compact(source.get("standard_no"), 80),
            "pdfPage": _page(source.get("page_number")),
            "clause": catalog_labels["clause"],
            "excerpt": _compact(title.group(1) if title else source.get("caption") or source.get("figure_or_table_no"), 360),
        })
        break

    sub_evidences = state.get("sub_evidences") or []
    chunks = (
        chain.from_iterable(evidence.get("chunks") or [] for evidence in sub_evidences)
        if sub_evidences else state.get("retrieved_chunks") or []
    )
    seen = set()
    for chunk in chunks:
        if not isinstance(chunk, str) or not chunk.strip() or "视觉资产ID" in chunk or "【视觉资产】" in chunk:
            continue
        source = _text_source(chunk.strip())
        if not source["excerpt"] or source["id"] in seen:
            continue
        seen.add(source["id"])
        sources.append(source)
        if len(sources) == MAX_SOURCES:
            break
    return sources
