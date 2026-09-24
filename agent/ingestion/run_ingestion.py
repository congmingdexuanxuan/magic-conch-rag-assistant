"""一条命令完成：扫描 PDF OCR → 保真切块 → 质量门禁 → 写入 RAGFlow。

模块分工：
- mistral_ocr.py：负责识别 PDF
- standard_chunker.py：负责切块
- ragflow_importer.py：负责上传
- run_ingestion.py：负责指挥它们依次运行
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# 既支持 `python -m ingestion.run_ingestion`，也支持在 PyCharm 直接运行本文件。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.mistral_ocr import load_ocr_result, ocr_pdf
from ingestion.ragflow_importer import RAGFlowClient, import_chunks
from ingestion.standard_chunker import build_chunks, load_chunks


def _short_file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for block in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:10]


def _default_output_dir(pdf_path: Path) -> Path:
    safe_name = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in pdf_path.stem
    ).strip("_")
    return PROJECT_ROOT / "ingestion" / "output" / f"{safe_name}-{_short_file_hash(pdf_path)}"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="将扫描 PDF 自动解析、按条款切块并导入 RAGFlow。"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common_arguments(command_parser: argparse.ArgumentParser) -> None:
        command_parser.add_argument("--pdf", required=True, type=Path, help="原始 PDF 路径")
        command_parser.add_argument("--standard-no", required=True, help="标准号，如 SLT 548-2025")
        command_parser.add_argument("--output-dir", type=Path, help="中间结果目录；默认按 PDF 哈希生成")

    prepare = subparsers.add_parser("prepare", help="只做 OCR、切块和质量检查")
    add_common_arguments(prepare)
    prepare.add_argument("--batch-pages", type=int, default=20)
    prepare.add_argument("--max-chars", type=int, default=3200)
    prepare.add_argument("--restart-ocr", action="store_true", help="忽略已经保存的 OCR 批次")

    upload = subparsers.add_parser("upload", help="把已经准备好的 chunks 导入 RAGFlow")
    add_common_arguments(upload)
    upload.add_argument("--dataset", required=True, help="RAGFlow 知识库名称")
    upload.add_argument("--force", action="store_true", help="质量门禁失败时仍强制上传")

    all_command = subparsers.add_parser("all", help="从 PDF 到 RAGFlow 一次完成")
    add_common_arguments(all_command)
    all_command.add_argument("--dataset", required=True, help="RAGFlow 知识库名称")
    all_command.add_argument("--batch-pages", type=int, default=20)
    all_command.add_argument("--max-chars", type=int, default=3200)
    all_command.add_argument("--restart-ocr", action="store_true")
    all_command.add_argument("--force", action="store_true")
    return parser


def _prepare(args: argparse.Namespace, output_dir: Path) -> dict:
    api_key = os.getenv("MISTRAL_API_KEY", "").strip()
    model = os.getenv("MISTRAL_OCR_MODEL", "mistral-ocr-4-1").strip()
    result_path = output_dir / "ocr_result.json"

    if result_path.exists() and not args.restart_ocr:
        print(f"[OCR] 使用已有结果：{result_path}")
        ocr_result = load_ocr_result(output_dir)
    else:
        ocr_result = ocr_pdf(
            args.pdf,
            output_dir,
            api_key=api_key,
            model=model,
            batch_pages=args.batch_pages,
            resume=not args.restart_ocr,
        )

    chunks, quality_report = build_chunks(
        ocr_result,
        output_dir,
        standard_no=args.standard_no,
        max_chars=args.max_chars,
    )
    print(f"\n准备完成：{len(chunks)} 个 chunks")
    print(f"OCR 原文：{output_dir / 'canonical.md'}")
    print(f"切块结果：{output_dir / 'chunks.json'}")
    print(f"质量报告：{output_dir / 'quality_report.json'}")
    if quality_report["blocking_issues"]:
        print("质量门禁未通过：")
        for issue in quality_report["blocking_issues"]:
            print(f"  - {issue}")
    else:
        print("质量门禁通过。")
    return quality_report


def _upload(args: argparse.Namespace, output_dir: Path) -> None:
    report_path = output_dir / "quality_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"找不到质量报告：{report_path}，请先运行 prepare。")
    quality_report = json.loads(report_path.read_text(encoding="utf-8"))
    if quality_report.get("blocking_issues") and not args.force:
        raise RuntimeError(
            "质量门禁未通过，已停止上传。先查看 quality_report.json；"
            "确认可接受后才使用 --force。"
        )

    ragflow_api_key = os.getenv("RAGFLOW_API_KEY", "").strip()
    ragflow_url = (
        os.getenv("RAGFLOW_BASE_URL", "").strip()
        or os.getenv("RAGFLOW_URL", "").strip()
    )
    embedding_model = os.getenv("RAGFLOW_EMBEDDING_MODEL", "").strip() or None
    client = RAGFlowClient(
        api_key=ragflow_api_key,
        base_url=ragflow_url,
    )
    manifest = import_chunks(
        client=client,
        source_pdf=args.pdf,
        chunks=load_chunks(output_dir),
        output_dir=output_dir,
        dataset_name=args.dataset,
        embedding_model=embedding_model,
        standard_no=args.standard_no,
    )
    print("\nRAGFlow 导入完成。")
    print(f"知识库 ID：{manifest['dataset_id']}")
    print(f"文档 ID：{manifest['document_id']}")
    print(f"成功导入：{manifest['imported_count']}/{manifest['expected_count']}")
    print("注意：不要在 RAGFlow 中点击这个文档的解析/重新解析按钮。")


def main() -> None:
    # 读取项目根目录里的 .env 文件，把里面写的环境变量加载到当前 Python 程序里。
    load_dotenv(PROJECT_ROOT / ".env")
    parser = _build_parser()
    args = parser.parse_args() # 解析用户输入的命令
    args.pdf = args.pdf.expanduser().resolve()
    if not args.pdf.exists():
        parser.error(f"PDF 不存在：{args.pdf}")
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else _default_output_dir(args.pdf)
    )

    if args.command in {"prepare", "all"}:
        report = _prepare(args, output_dir)
        if report.get("blocking_issues") and not getattr(args, "force", False):
            print("已在上传前停下；修复问题后重跑，或人工确认后使用 --force。")
            return
    if args.command in {"upload", "all"}:
        _upload(args, output_dir)


if __name__ == "__main__":
    main()
