"""把外部生成的 chunks 逐条交给 RAGFlow 做 Embedding 和向量入库。"""

from __future__ import annotations

import json
import mimetypes
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests

from ingestion.standard_chunker import Chunk


class RAGFlowImportError(RuntimeError):
    """RAGFlow 导入失败。"""


def derive_api_base_url(configured_url: str) -> str:
    """兼容现有 RAGFLOW_URL（chat completions URL）和新的 API base URL。"""
    configured_url = configured_url.strip().rstrip("/")
    if not configured_url:
        raise RAGFlowImportError("没有配置 RAGFLOW_BASE_URL 或 RAGFLOW_URL。")

    parsed = urlsplit(configured_url)
    if not parsed.scheme or not parsed.netloc:
        raise RAGFlowImportError(f"RAGFlow URL 不合法：{configured_url}")
    path = parsed.path
    api_marker = "/api/v1"
    if api_marker in path:
        path = path[: path.index(api_marker) + len(api_marker)]
    else:
        path = api_marker
    return f"{parsed.scheme}://{parsed.netloc}{path}"


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)


class RAGFlowClient:
    def __init__(self, *, api_key: str, base_url: str, timeout_seconds: int = 300):
        if not api_key:
            raise RAGFlowImportError("没有读取到 RAGFLOW_API_KEY。")
        self.base_url = derive_api_base_url(base_url)
        self.timeout_seconds = timeout_seconds
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {api_key}"})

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
    """可断点续传地导入 chunks；成功一条就立即保存一次进度。"""
    manifest_path = output_dir / "ragflow_import_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print("[RAGFlow] 检测到已有导入进度，将从断点继续。")
    else:
        dataset = client.get_or_create_dataset(
            name=dataset_name,
            embedding_model=embedding_model,
        )
        document = client.upload_source_document(dataset["id"], source_pdf)
        manifest = {
            "dataset_id": dataset["id"],
            "dataset_name": dataset_name,
            "document_id": document["id"],
            "document_name": document.get("name", source_pdf.name),
            "imported": {},
            "warning": "不要在 RAGFlow 中点击该文档的解析/重新解析按钮，否则手工 chunks 会被删除。",
        }
        _atomic_write_json(manifest_path, manifest)
        client.update_document_metadata(
            dataset["id"],
            document["id"],
            {
                "standard_no": standard_no,
                "source_file": source_pdf.name,
                "ingestion_method": "external_mistral_ocr",
            },
        )

    imported: dict[str, str] = manifest.setdefault("imported", {})
    total = len(chunks)
    for index, chunk in enumerate(chunks, start=1):
        if chunk.content_sha256 in imported:
            print(f"[RAGFlow] 跳过已导入：{index}/{total} {chunk.id}")
            continue
        print(f"[RAGFlow] 正在 Embedding 并写入：{index}/{total} {chunk.id}")
        remote_chunk = client.add_chunk(
            manifest["dataset_id"],
            manifest["document_id"],
            chunk,
        )
        imported[chunk.content_sha256] = remote_chunk["id"]
        _atomic_write_json(manifest_path, manifest)
        time.sleep(0.05)

    manifest["completed"] = len(imported) == total
    manifest["imported_count"] = len(imported)
    manifest["expected_count"] = total
    _atomic_write_json(manifest_path, manifest)
    return manifest
