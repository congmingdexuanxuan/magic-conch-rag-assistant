"""把外部生成的 chunks 逐条交给 RAGFlow 做 Embedding 和向量入库。"""

from __future__ import annotations

import hashlib
import html
import json
import mimetypes
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests

from ingestion.standard_chunker import Chunk
'''
.env中的RAGFlow地址和API Key
      ↓
创建RAGFlowClient
      ↓
读取chunks.json得到list[Chunk]
      ↓
import_chunks()
      ↓
查找或创建知识库
      ↓
上传原始PDF，得到document_id
      ↓
给文档添加标准号等元数据
      ↓
逐条上传自定义chunk
      ↓
RAGFlow为chunk生成Embedding并建立索引
      ↓
每成功一条就更新manifest
'''

class RAGFlowImportError(RuntimeError):
    """RAGFlow 导入失败。"""

# 不管你 .env 里写的是完整聊天接口 URL，还是只写了 RAGFlow 的基础地址，
# 都把它统一整理成 /api/v1 结尾的 API base URL。
def derive_api_base_url(configured_url: str) -> str:
    """兼容现有 RAGFLOW_URL（chat completions URL）和新的 API base URL。"""
    '''
    比如可能配置的是：
        http://localhost:9380
        也可能是：
        http://localhost:9380/api/v1/chats_openai/xxx/chat/completions
        这个函数最后都希望变成：
        http://localhost:9380/api/v1
    '''
    configured_url = configured_url.strip().rstrip("/")
    if not configured_url:
        raise RAGFlowImportError("没有配置 RAGFLOW_BASE_URL 或 RAGFLOW_URL。")

    parsed = urlsplit(configured_url)# 把URL拆成几个部分
    if not parsed.scheme or not parsed.netloc:# 如果是这种情况说明URL不够完整
        raise RAGFlowImportError(f"RAGFlow URL 不合法：{configured_url}")
    path = parsed.path
    api_marker = "/api/v1"
    if api_marker in path:# 把后面的聊天接口部分删掉
        path = path[: path.index(api_marker) + len(api_marker)]
    else:
        path = api_marker
    return f"{parsed.scheme}://{parsed.netloc}{path}"# 最终返回一个这样的格式


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _dataset_manifest_path(
    output_dir: Path,
    dataset_name: str,
) -> Path:
    """为每个 RAGFlow 知识库生成独立的上传进度文件名。"""

    safe_dataset_name = re.sub(
        r'[<>:"/\\|?*\x00-\x1f]',
        "_",
        dataset_name,
    ).strip(" .")

    if not safe_dataset_name:
        safe_dataset_name = "dataset"

    return output_dir / (
        f"ragflow_import_manifest."
        f"{safe_dataset_name}.json"
    )


def _chunk_set_fingerprint(
    chunks: list[Chunk],
) -> str:
    """为整组 chunks 生成稳定指纹，用于发现切块结果变化。"""

    hash_text = "\n".join(
        sorted(
            chunk.content_sha256
            for chunk in chunks
        )
    )

    return hashlib.sha256(
        hash_text.encode("utf-8")
    ).hexdigest()


EMBEDDING_FALLBACK_MAX_CHARS = 1500

EMBEDDING_CONTEXT_ERROR_TEXT = (
    "input length exceeds the context length"
)


def _is_embedding_context_error(
    error: Exception,
) -> bool:
    """判断失败是否由 Embedding 输入超过上下文导致。"""

    return (
        EMBEDDING_CONTEXT_ERROR_TEXT
        in str(error).lower()
    )


def _extract_chunk_prefix(
    content: str,
) -> tuple[str, str]:
    """拆出标准号、文件、页码和条款等来源信息。"""

    metadata_prefixes = (
        "【标准】",
        "【来源文件】",
        "【PDF页码】",
        "【条款】",
    )

    lines = content.splitlines()
    prefix_lines: list[str] = []
    index = 0

    while (
        index < len(lines)
        and lines[index].startswith(
            metadata_prefixes
        )
    ):
        prefix_lines.append(
            lines[index].strip()
        )
        index += 1

    while (
        index < len(lines)
        and not lines[index].strip()
    ):
        index += 1

    prefix = "\n".join(prefix_lines)
    body = "\n".join(lines[index:]).strip()

    return prefix, body


def _html_to_embedding_text(
    text: str,
) -> str:
    """
    把超长 HTML 表格转换为适合 Embedding 的逐行文字。

    只在原始 HTML 超过模型限制时使用。
    本地 chunks.json 中的原始 HTML 不会被修改。
    """

    if "<" not in text:
        return text

    converted = re.sub(
        r"<br\s*/?>",
        "\n",
        text,
        flags=re.IGNORECASE,
    )

    converted = re.sub(
        r"</(?:td|th)>",
        " | ",
        converted,
        flags=re.IGNORECASE,
    )

    converted = re.sub(
        r"</tr>",
        "\n",
        converted,
        flags=re.IGNORECASE,
    )

    converted = re.sub(
        r"</(?:table|thead|tbody|tfoot)>",
        "\n\n",
        converted,
        flags=re.IGNORECASE,
    )

    converted = re.sub(
        r"<[^>]+>",
        "",
        converted,
        flags=re.IGNORECASE,
    )

    converted = html.unescape(
        converted
    )

    converted = re.sub(
        r"[ \t]*\|[ \t]*",
        " | ",
        converted,
    )

    converted = re.sub(
        r"[ \t]+\n",
        "\n",
        converted,
    )

    converted = re.sub(
        r"\n{3,}",
        "\n\n",
        converted,
    )

    return converted.strip()


def _hard_split_embedding_unit(
    text: str,
    max_chars: int,
) -> list[str]:
    """在标点附近拆分单个仍然过长的文本单元。"""

    remaining = text.strip()
    parts: list[str] = []

    while len(remaining) > max_chars:
        window = remaining[
            : max_chars + 1
        ]

        split_positions = [
            window.rfind(mark)
            for mark in (
                "。",
                "；",
                ";",
                "，",
                ",",
                " ",
            )
        ]

        split_at = max(
            split_positions
        )

        if split_at < max_chars // 2:
            split_at = max_chars
        else:
            split_at += 1

        piece = remaining[
            :split_at
        ].strip()

        if piece:
            parts.append(piece)

        remaining = remaining[
            split_at:
        ].strip()

    if remaining:
        parts.append(remaining)

    return parts


def _split_embedding_text(
    text: str,
    max_chars: int,
) -> list[str]:
    """
    优先按行和参考文献编号拆分，再把小段组合起来。

    这样参考文献不会在编号中间断开，
    表格转换后的各行也尽量保持完整。
    """

    units: list[str] = []

    for line in re.split(
        r"\n+",
        text,
    ):
        line = line.strip()

        if not line:
            continue

        reference_parts = re.split(
            r"(?=\[\d{1,3}\]\s*)",
            line,
        )

        for reference_part in reference_parts:
            reference_part = (
                reference_part.strip()
            )

            if reference_part:
                units.append(
                    reference_part
                )

    atomic_parts: list[str] = []

    for unit in units:
        atomic_parts.extend(
            _hard_split_embedding_unit(
                unit,
                max_chars,
            )
        )

    parts: list[str] = []
    current = ""

    for atomic_part in atomic_parts:
        candidate = (
            atomic_part
            if not current
            else (
                f"{current}\n"
                f"{atomic_part}"
            )
        )

        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            parts.append(current)

        current = atomic_part

    if current:
        parts.append(current)

    return parts


def _build_embedding_fallback_chunks(
    chunk: Chunk,
) -> list[Chunk]:
    """
    为超过 Embedding 上下文的 chunk 生成安全子段。

    原始 chunk 不改变；所有子段继续携带相同的
    标准号、页码、条款号等来源信息。
    """

    prefix, body = _extract_chunk_prefix(
        chunk.content
    )

    embedding_body = (
        _html_to_embedding_text(
            body
        )
    )

    label_reserve = 40

    available_chars = max(
        400,
        (
            EMBEDDING_FALLBACK_MAX_CHARS
            - len(prefix)
            - label_reserve
        ),
    )

    body_parts = _split_embedding_text(
        embedding_body,
        available_chars,
    )

    if not body_parts:
        raise RAGFlowImportError(
            "Embedding 输入超过上下文，"
            "但没有生成可上传的安全内容。"
        )

    fallback_chunks: list[Chunk] = []
    total_parts = len(body_parts)

    for part_index, part in enumerate(
        body_parts,
        start=1,
    ):
        split_label = (
            "【上传安全分段】"
            f"{part_index}/{total_parts}"
        )

        content_sections = [
            value
            for value in (
                prefix,
                split_label,
                part,
            )
            if value
        ]

        content = "\n\n".join(
            content_sections
        )

        normalized_content = re.sub(
            r"\s+",
            " ",
            content,
        ).strip()

        content_hash = hashlib.sha256(
            normalized_content.encode(
                "utf-8"
            )
        ).hexdigest()

        fallback_chunks.append(
            Chunk(
                id=(
                    f"{chunk.id}"
                    f"-part-{part_index:02d}"
                ),
                content=content,
                content_sha256=(
                    content_hash
                ),
                source_file=(
                    chunk.source_file
                ),
                standard_no=(
                    chunk.standard_no
                ),
                page_start=(
                    chunk.page_start
                ),
                page_end=(
                    chunk.page_end
                ),
                clause_ids=list(
                    chunk.clause_ids
                ),
                char_count=len(content),
            )
        )

    return fallback_chunks


# 把多次重复的HTTP请求操作封装起来，后面直接调用 client.add_chunk()，
# 不用每次重新写URL、Authorization和错误检查。
class RAGFlowClient:
    def __init__(self, *, api_key: str, base_url: str, timeout_seconds: int = 300):
        if not api_key:
            raise RAGFlowImportError("没有读取到 RAGFLOW_API_KEY。")
        self.base_url = derive_api_base_url(base_url) # 整理好的url
        self.timeout_seconds = timeout_seconds
        self.session = requests.Session()# 创建一个“长期复用的 HTTP 会话”。
        self.session.headers.update({"Authorization": f"Bearer {api_key}"})
    # 这里老是忘记_开头的就是内部实现函数
    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        response = self.session.request(
            method,
            f"{self.base_url}{path}",
            json=json_body,
            files=files,
            params=params,
            timeout=(10, self.timeout_seconds),
        )
        try:
            response.raise_for_status()
        except requests.HTTPError as error:
            raise RAGFlowImportError(
                f"RAGFlow HTTP {response.status_code}: {response.text[:500]}"
            ) from error

        try:
            payload = response.json()
        except ValueError as error:
            raise RAGFlowImportError(
                f"RAGFlow 返回的不是 JSON：{response.text[:500]}"
            ) from error
        if payload.get("code") != 0:
            raise RAGFlowImportError(
                f"RAGFlow API 失败：{payload.get('message') or payload}"
            )
        return payload.get("data")

    def get_or_create_dataset(
        self,
        *,
        name: str,
        embedding_model: str | None = None,
    ) -> dict[str, Any]:
        data = self._request(
            "GET",
            "/datasets",
            params={"name": name, "page": 1, "page_size": 100},
        )
        datasets = data if isinstance(data, list) else (data or {}).get("datasets", [])
        for dataset in datasets:
            if isinstance(dataset, dict) and dataset.get("name") == name:
                print(f"[RAGFlow] 使用已有知识库：{name} ({dataset['id']})")
                return dataset

        payload: dict[str, Any] = {
            "name": name,
            "description": "由外部 OCR 与结构化切块流水线自动导入",
            "chunk_method": "naive",
        }
        if embedding_model:
            payload["embedding_model"] = embedding_model
        dataset = self._request("POST", "/datasets", json_body=payload)
        if not isinstance(dataset, dict) or not dataset.get("id"):
            raise RAGFlowImportError("创建知识库成功，但返回中没有 dataset id。")
        print(f"[RAGFlow] 已创建知识库：{name} ({dataset['id']})")
        return dataset

    def upload_source_document(self, dataset_id: str, source_path: Path) -> dict[str, Any]:
        mime_type = mimetypes.guess_type(source_path.name)[0] or "application/octet-stream"
        with source_path.open("rb") as file_handle:
            data = self._request(
                "POST",
                f"/datasets/{dataset_id}/documents",
                files={"file": (source_path.name, file_handle, mime_type)},
            )
        if not isinstance(data, list) or not data or not data[0].get("id"):
            raise RAGFlowImportError("上传原始文档成功，但返回中没有 document id。")
        document = data[0]
        print(
            f"[RAGFlow] 已上传原 PDF（不会触发内置解析）："
            f"{document.get('name')} ({document['id']})"
        )
        return document

    def update_document_metadata(
        self,
        dataset_id: str,
        document_id: str,
        metadata: dict[str, Any],
    ) -> None:
        self._request(
            "PUT",
            f"/datasets/{dataset_id}/documents/{document_id}",
            json_body={"meta_fields": metadata},
        )

    def add_chunk(
        self,
        dataset_id: str,
        document_id: str,
        chunk: Chunk,
    ) -> dict[str, Any]:
        keywords = [chunk.standard_no, *chunk.clause_ids]
        data = self._request(
            "POST",
            f"/datasets/{dataset_id}/documents/{document_id}/chunks",
            json_body={
                "content": chunk.content,
                "important_keywords": [value for value in keywords if value],
            },
        )
        result = (data or {}).get("chunk") if isinstance(data, dict) else None
        if not isinstance(result, dict) or not result.get("id"):
            raise RAGFlowImportError("添加 chunk 成功，但返回中没有 chunk id。")
        return result

def _upload_chunk_with_context_fallback(
    *,
    client: RAGFlowClient,
    chunk: Chunk,
    manifest: dict[str, Any],
    manifest_path: Path,
) -> str | dict[str, Any]:
    """
    正常上传一个 chunk。

    只有遇到 Embedding 上下文超限时，
    才自动使用安全子段重新上传。
    """

    original_hash = (
        chunk.content_sha256
    )

    existing_split_progress = (
        manifest
        .get("split_progress", {})
        .get(original_hash)
    )

    if existing_split_progress is None:
        try:
            remote_chunk = (
                client.add_chunk(
                    manifest["dataset_id"],
                    manifest["document_id"],
                    chunk,
                )
            )

            return remote_chunk["id"]

        except RAGFlowImportError as error:
            if not _is_embedding_context_error(
                error
            ):
                raise

            print(
                "[RAGFlow] 当前 chunk 超过 "
                "Embedding 上下文，"
                "开始安全拆分："
                f"{chunk.id}"
            )

    else:
        print(
            "[RAGFlow] 检测到未完成的"
            "安全拆分进度，将继续："
            f"{chunk.id}"
        )

    fallback_chunks = (
        _build_embedding_fallback_chunks(
            chunk
        )
    )

    split_progress = manifest.setdefault(
        "split_progress",
        {},
    )

    if not isinstance(
        split_progress,
        dict,
    ):
        raise RAGFlowImportError(
            "manifest 中的 split_progress "
            "不是合法对象，无法安全续传。"
        )

    chunk_progress = split_progress.setdefault(
        original_hash,
        {},
    )

    if not isinstance(
        chunk_progress,
        dict,
    ):
        raise RAGFlowImportError(
            "manifest 中当前 chunk 的"
            "拆分进度不是合法对象。"
        )

    expected_part_hashes = {
        fallback_chunk.content_sha256
        for fallback_chunk
        in fallback_chunks
    }

    stale_part_hashes = (
        set(chunk_progress)
        - expected_part_hashes
    )

    if stale_part_hashes:
        raise RAGFlowImportError(
            "当前安全拆分结果已经变化，"
            "但 manifest 中存在旧的子段进度。"
            "为防止重复上传，已停止。"
        )

    print(
        "[RAGFlow] 安全拆分完成："
        f"{chunk.id} -> "
        f"{len(fallback_chunks)} 个子段"
    )

    remote_chunk_ids: list[str] = []
    part_total = len(fallback_chunks)

    for part_index, fallback_chunk in enumerate(
        fallback_chunks,
        start=1,
    ):
        part_hash = (
            fallback_chunk
            .content_sha256
        )

        if part_hash in chunk_progress:
            print(
                "[RAGFlow] 跳过已导入子段："
                f"{part_index}/{part_total} "
                f"{fallback_chunk.id}"
            )

            remote_chunk_ids.append(
                str(
                    chunk_progress[
                        part_hash
                    ]
                )
            )
            continue

        print(
            "[RAGFlow] 正在写入安全子段："
            f"{part_index}/{part_total} "
            f"{fallback_chunk.id}"
        )

        remote_chunk = client.add_chunk(
            manifest["dataset_id"],
            manifest["document_id"],
            fallback_chunk,
        )

        remote_chunk_id = str(
            remote_chunk["id"]
        )

        chunk_progress[
            part_hash
        ] = remote_chunk_id

        remote_chunk_ids.append(
            remote_chunk_id
        )

        _atomic_write_json(
            manifest_path,
            manifest,
        )

        time.sleep(0.05)

    # 所有子段上传成功后，
    # 才删除临时进度。
    split_progress.pop(
        original_hash,
        None,
    )

    if not split_progress:
        manifest.pop(
            "split_progress",
            None,
        )

    return {
        "mode": (
            "embedding_context_fallback"
        ),
        "part_count": part_total,
        "remote_chunk_ids": (
            remote_chunk_ids
        ),
    }


def import_chunks(
    *,
    client: RAGFlowClient,
    source_pdf: Path,
    chunks: list[Chunk],
    output_dir: Path,
    dataset_name: str,
    embedding_model: str | None,
    standard_no: str,
) -> dict[str, Any]:
    """可断点续传地导入 chunks，并防止传错知识库。"""

    total = len(chunks)
    current_hashes = {
        chunk.content_sha256
        for chunk in chunks
    }
    current_fingerprint = (
        _chunk_set_fingerprint(chunks)
    )

    # 每个知识库使用独立的进度账本。
    manifest_path = _dataset_manifest_path(
        output_dir,
        dataset_name,
    )

    # 兼容此前已经生成的旧版 manifest。
    legacy_manifest_path = (
        output_dir
        / "ragflow_import_manifest.json"
    )

    if (
        not manifest_path.exists()
        and legacy_manifest_path.exists()
    ):
        legacy_manifest = json.loads(
            legacy_manifest_path.read_text(
                encoding="utf-8"
            )
        )

        if (
            legacy_manifest.get("dataset_name")
            == dataset_name
        ):
            manifest_path = (
                legacy_manifest_path
            )

    if manifest_path.exists():
        manifest = json.loads(
            manifest_path.read_text(
                encoding="utf-8"
            )
        )

        recorded_dataset_name = (
            manifest.get("dataset_name")
        )

        if recorded_dataset_name != dataset_name:
            raise RAGFlowImportError(
                "已有 manifest 绑定的知识库为 "
                f"{recorded_dataset_name!r}，"
                "但本次请求上传到 "
                f"{dataset_name!r}。"
                "为防止传错知识库，已停止上传。"
            )

        recorded_source_file = str(
            manifest.get("source_file")
            or manifest.get("document_name")
            or ""
        )

        if (
            recorded_source_file
            and Path(recorded_source_file).name
            != source_pdf.name
        ):
            raise RAGFlowImportError(
                "已有 manifest 对应的源文件为 "
                f"{recorded_source_file!r}，"
                "但本次源文件为 "
                f"{source_pdf.name!r}。"
                "请为不同 PDF 使用不同的 "
                "output-dir。"
            )

        imported = manifest.get("imported")

        if not isinstance(imported, dict):
            raise RAGFlowImportError(
                "manifest 中的 imported 字段"
                "不是合法对象，无法安全续传。"
            )

        imported_hashes = set(imported)
        stale_hashes = (
            imported_hashes
            - current_hashes
        )

        if stale_hashes:
            raise RAGFlowImportError(
                "当前 chunks 已经发生变化，"
                f"manifest 中有 {len(stale_hashes)} "
                "条旧内容不存在于当前结果中。"
                "为防止新旧 chunks 混合，"
                "已停止上传。"
            )

        recorded_fingerprint = (
            manifest.get(
                "chunk_set_fingerprint"
            )
        )

        if (
            recorded_fingerprint
            and recorded_fingerprint
            != current_fingerprint
        ):
            raise RAGFlowImportError(
                "当前 chunks 的整体指纹"
                "与 manifest 不一致。"
                "为防止重复或混合上传，"
                "已停止上传。"
            )

        recorded_expected_count = (
            manifest.get("expected_count")
        )

        if (
            recorded_expected_count is not None
            and int(recorded_expected_count)
            != total
        ):
            raise RAGFlowImportError(
                "当前 chunk 数量为 "
                f"{total}，但 manifest 记录为 "
                f"{recorded_expected_count}。"
                "已停止上传。"
            )

        # 给旧版 manifest 补充新字段。
        if not recorded_fingerprint:
            if (
                manifest.get("completed")
                and imported_hashes
                != current_hashes
            ):
                raise RAGFlowImportError(
                    "旧版 manifest 显示上传已完成，"
                    "但其内容集合与当前 chunks "
                    "不一致，已停止上传。"
                )

            manifest[
                "chunk_set_fingerprint"
            ] = current_fingerprint
            manifest["expected_count"] = total

            _atomic_write_json(
                manifest_path,
                manifest,
            )

        print(
            "[RAGFlow] 检测到已有导入进度，"
            "将从断点继续。"
        )

    else:
        dataset = (
            client.get_or_create_dataset(
                name=dataset_name,
                embedding_model=(
                    embedding_model
                ),
            )
        )

        document = (
            client.upload_source_document(
                dataset["id"],
                source_pdf,
            )
        )

        manifest = {
            "dataset_id": dataset["id"],
            "dataset_name": dataset_name,
            "document_id": document["id"],
            "document_name": document.get(
                "name",
                source_pdf.name,
            ),
            "source_file": source_pdf.name,
            "chunk_set_fingerprint": (
                current_fingerprint
            ),
            "expected_count": total,
            "imported": {},
            "warning": (
                "不要在 RAGFlow 中点击该文档的"
                "解析/重新解析按钮，否则手工 "
                "chunks 会被删除。"
            ),
        }

        _atomic_write_json(
            manifest_path,
            manifest,
        )

        client.update_document_metadata(
            dataset["id"],
            document["id"],
            {
                "standard_no": standard_no,
                "source_file": source_pdf.name,
                "ingestion_method": (
                    "external_siliconflow_ocr"
                ),
            },
        )

        imported = manifest["imported"]

    for index, chunk in enumerate(
        chunks,
        start=1,
    ):
        if chunk.content_sha256 in imported:
            print(
                "[RAGFlow] 跳过已导入："
                f"{index}/{total} "
                f"{chunk.id}"
            )
            continue

        print(
            "[RAGFlow] 正在 Embedding 并写入："
            f"{index}/{total} "
            f"{chunk.id}"
        )

        imported_value = (
            _upload_chunk_with_context_fallback(
                client=client,
                chunk=chunk,
                manifest=manifest,
                manifest_path=manifest_path,
            )
        )

        imported[
            chunk.content_sha256
        ] = imported_value

        _atomic_write_json(
            manifest_path,
            manifest,
        )

        time.sleep(0.05)

    current_imported_count = sum(
        1
        for content_hash in current_hashes
        if content_hash in imported
    )

    manifest["completed"] = (
        current_imported_count == total
    )
    manifest["imported_count"] = (
        current_imported_count
    )
    manifest["expected_count"] = total
    manifest[
        "chunk_set_fingerprint"
    ] = current_fingerprint

    _atomic_write_json(
        manifest_path,
        manifest,
    )

    return manifest