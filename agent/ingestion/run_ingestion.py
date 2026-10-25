r"""一条命令完成：扫描 PDF OCR → 保真切块 → 质量门禁 → 写入 RAGFlow。

模块分工：
- mistral_ocr.py：负责识别 PDF
- standard_chunker.py：负责切块
- ragflow_importer.py：负责上传
- run_ingestion.py：负责指挥它们依次运行
在terminal里面运行类似下面的代码来使用
python -m ingestion.run_ingestion prepare --pdf "PDF的完整路径" --standard-no "标准号"

python -m ingestion/run_ingestion.py prepare `
  --pdf "D:\documents\slt548.pdf" `
  --standard-no "SLT 548-2025" `
  --batch-pages 10 `
  --max-chars 2500 `
  --restart-ocr
经过args = parser.parse_args()的解析大致得到
Namespace(
    command="prepare",
    pdf=Path("D:/documents/slt548.pdf"),
    standard_no="SLT 548-2025",
    output_dir=None,
    batch_pages=10,
    max_chars=2500,
    restart_ocr=True
)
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
# __file__表示当前这个 Python 文件自己的路径，Path(__file__)就把这个字符串路径转成path对象
#Path(__file__)根据不同的运行环境可能是绝对路径也可能是相对路径Path(__file__).resolve()这样就能保证是绝对路径所以一般都这样写
# [
#     /Users/alice/project/scripts,
#     /Users/alice/project,
#     /Users/alice,
#     /Users,
#     /
# ]这里Path(__file__).resolve().parents大概会类似与上面的那个list一样但是他不是list只是类似list/truple一样的数据
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 先根据当前文件的位置找到项目根目录；如果 Python 还不知道这个目录，就把它加入 import 搜索路径并且放到第一个
# 告诉 Python：
# 当前脚本虽然放在 ingestion 子目录中，但是整个项目的起点是 magic_conch_agent。
# 以后执行 import 时，请从项目根目录寻找模块。
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.siliconflow_ocr import (

    ocr_pdf,
)
from ingestion.ragflow_importer import RAGFlowClient, import_chunks
from ingestion.standard_chunker import build_chunks, load_chunks


# 传入一个文件路径返回一个类似"a1b2c3d4e5"这样的字符串
# 把整个文件分块读入然后哈希
def _short_file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    # 以二进制读取模式打开文件
    with path.open("rb") as file_handle:
        for block in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:10]

# 对文件名进行处理
def _default_output_dir(pdf_path: Path) -> Path:
    # 取得不带扩展名的文件名
    file_name = pdf_path.stem

    # 逐个处理文件名中的字符
    safe_name = ""

    for character in file_name:
        # character.isalnum()这里用来判断字符是否全是字母或者数字，
        # 如果是字或者字母数字就会返回true 如果不是就会返回false遇到空格会用下划线连接
        if character.isalnum() or character in "-_":
            safe_name += character
        else:
            safe_name += "_"

    # 去掉处理后文件名两端的下划线
    safe_name = safe_name.strip("_")
    # 根据 PDF 内容计算短指纹
    file_hash = _short_file_hash(pdf_path)
    # 将文件名和短指纹组合成目录名
    directory_name = f"{safe_name}-{file_hash}"
    # 拼出完整输出路径，这里还没有创建文件夹
    output_dir = PROJECT_ROOT / "ingestion" / "output" / directory_name
    return output_dir



'''
最终希望支持三种用法：
prepare：PDF → OCR → 切块 → 质量检查
upload：已有 chunks → 上传到 RAGFlow
all：PDF → OCR → 切块 → 检查 → 上传
'''
def _build_parser() -> argparse.ArgumentParser:
    # 先创建出一个处理命令行的解析器。如果运行：
    # python ingestion/run_ingestion.py --help
    # 就会看到类似：
    # 将扫描 PDF 自动解析、按条款切块并导入 RAGFlow。
    # description 只是帮助信息，不参与业务逻辑。
    parser = argparse.ArgumentParser(description="将扫描 PDF 自动解析、按条款切块并导入 RAGFlow。")
    # 这个程序下面还有多个子命令，用户必须从中选择一个。required=true就是说明这个参数必须要有
    # dest可以理解为把用户选择的子命令保存到aegs.command
    subparsers = parser.add_subparsers(dest="command", required=True)
    # 定义三条路线都有的公共参数
    def add_common_arguments(command_parser: argparse.ArgumentParser) -> None:
        command_parser.add_argument("--pdf", required=True, type=Path, help="原始 PDF 路径")
        command_parser.add_argument("--standard-no", required=True, help="标准号，如 SLT 548-2025")
        command_parser.add_argument("--output-dir", type=Path, help="中间结果目录；默认按 PDF 哈希生成")

    prepare = subparsers.add_parser("prepare", help="只做 OCR、切块和质量检查")
    add_common_arguments(prepare)

    prepare.add_argument("--max-chars", type=int, default=3200)
    prepare.add_argument("--restart-ocr", action="store_true", help="忽略已经保存的逐页 OCR 结果")

    upload = subparsers.add_parser("upload", help="把已经准备好的 chunks 导入 RAGFlow")
    add_common_arguments(upload)
    upload.add_argument("--dataset", required=True, help="RAGFlow 知识库名称")
    upload.add_argument("--force", action="store_true", help="质量门禁失败时仍强制上传")

    all_command = subparsers.add_parser("all", help="从 PDF 到 RAGFlow 一次完成")
    add_common_arguments(all_command)
    all_command.add_argument("--dataset", required=True, help="RAGFlow 知识库名称")
    all_command.add_argument("--max-chars", type=int, default=3200)
    all_command.add_argument("--restart-ocr", action="store_true")
    all_command.add_argument("--force", action="store_true")
    return parser


'''
第一步：PDF → OCR 结构化结果
第二步：OCR 结果 → 按条款切成 chunks + 质量检查
'''
def _prepare(args: argparse.Namespace, output_dir: Path) -> dict:
    api_key = os.getenv("OCR_API_KEY","",).strip()

    base_url = os.getenv(
        "OCR_BASE_URL",
        "https://api.siliconflow.cn/v1",
    ).strip()

    model = os.getenv(
        "OCR_MODEL",
        "deepseek-ai/DeepSeek-OCR",
    ).strip()

    max_tokens = int(
        os.getenv(
            "OCR_MAX_TOKENS",
            "4096",
        )
    )

    result_path = (
        output_dir / "ocr_result.json"
    )

    # 已有完整的 SiliconFlow OCR 结果，
    # 并且没有要求重新识别时，直接复用。
    # 始终进入整本 OCR 调度函数。
    # 该函数会逐页检查缓存：
    # 完整页面直接跳过，需要重新清洗的页面复用云端原始返回。
    ocr_result = ocr_pdf(
        args.pdf,
        output_dir,
        api_key=api_key,
        base_url=base_url,
        model=model,
        max_tokens=max_tokens,
        resume=not args.restart_ocr,
    )

    # 切块与质量检查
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
    args = parser.parse_args() # 解析用户输入的命令，这里解析完大概长什么样子上面有就是namespace
    # args.pdf：获取用户输入的 PDF 路径.expanduser()：展开用户主目录.resolve()：转换成绝对路径
    # 这里就是去除arg.pdf 当中保存的pdf路径转换成绝对路径
    args.pdf = args.pdf.expanduser().resolve()
    if not args.pdf.exists():
        parser.error(f"PDF 不存在：{args.pdf}")
    # 决定ocr处理结果保存到哪个文件夹
    if args.output_dir:
        # 指定了输出目录，使用指定路径
        output_dir = args.output_dir.expanduser().resolve()
    else:
        # 没有指定输出目录，自动生成默认路径
        output_dir = _default_output_dir(args.pdf)

    if args.command in {"prepare", "all"}:
        report = _prepare(args, output_dir)
        if report.get("blocking_issues") and not getattr(args, "force", False):
            print("已在上传前停下；修复问题后重跑，或人工确认后使用 --force。")
            return
    if args.command in {"upload", "all"}:
        _upload(args, output_dir)


if __name__ == "__main__":
    main()
