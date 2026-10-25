"""调用 Mistral OCR，将扫描 PDF 转成保留页码和版面结构的 Markdown。

这里刻意不让通用大模型“润色”正文。OCR 原文会作为 canonical text 保存，
后续若要修复低置信度内容，只处理被质量报告标记的页面或块。这里就大概是把原本的pdf文件转换成base64
"""

from __future__ import annotations

import base64 # 把pdf二进制转成可放进JSON的字符串
import io # 用来在内存当中临时存放小pdf
import json
import time
from pathlib import Path
from typing import Any

import requests # 向Mistral发送HTTP请求
from pypdf import PdfReader, PdfWriter # 读取pdf以及把指定页面组成小pdf


MISTRAL_OCR_ENDPOINT = "https://api.mistral.ai/v1/ocr"


class MistralOCRError(RuntimeError):
    """Mistral OCR 请求或返回内容不合法。"""


def _save_json(path: Path, data: Any) -> None:
    '''
    Python数据
      ↓ json.dumps()
    JSON字符串
      ↓
    先写入临时文件xxx.json.tmp
      ↓ 写入完成
    替换正式文件xxx.json
    这样先写入临时文件再生成文件能保证不会出错
    '''
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")# 创建临时文件
    temporary_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )# 这里主要就是把data转成json字符串然后写入临时文件
    temporary_path.replace(path) # 用临时文件替换正式文件


def _make_pdf_batch_data_uri(
    reader: PdfReader,
    start_page: int,
    end_page: int,
) -> str:
    """把指定的零基页码范围做成较小的内存 PDF，避免单次请求过大。"""
    writer = PdfWriter()
    for page_index in range(start_page, end_page):
        writer.add_page(reader.pages[page_index])

    buffer = io.BytesIO()
    writer.write(buffer)
    # PDF文件本质是一串二进制数据这里把原本的二进制数据转换成了base64数据然后在转成普通的字符串
    # json文件里面是不能放二进制代码的所以需要转换成base64
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:application/pdf;base64,{encoded}"

# 请求Mistral OCR
def _request_ocr_batch(
    *,
    data_uri: str,
    api_key: str,
    model: str,
    timeout_seconds: int,
    max_retries: int,
) -> dict[str, Any]:
    # 构造请求体
    payload = {
        "model": model, # 当前使用哪一个ocr模型
        "document": { # 这里主要描述需要OCR的文件
            "type": "document_url", # 表示用url的方式来给数据
            "document_url": data_uri,# 这个就是上面生成的那个base64的
        },
        "table_format": "html",
        "extract_header": True,
        "extract_footer": True,
        "include_blocks": True,
        "include_image_base64": False,
        "confidence_scores_granularity": "block",
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    # 设置最多可以重试三次
    for attempt in range(max_retries + 1):
        try:
            '''
            payload字典
              ↓ requests自动序列化也就是前面的base64
            JSON请求体
              ↓ 网络
            Mistral OCR服务器
              ↓
            HTTP Response
            '''
            response = requests.post( # 发送请求
                MISTRAL_OCR_ENDPOINT,
                headers=headers,
                json=payload,
                timeout=(20, timeout_seconds),
            )
            # 检查响应，500以上一般是服务器有问题如果是429是请求太频繁被限流了
            if response.status_code == 429 or response.status_code >= 500:
                raise requests.HTTPError(
                    f"Mistral OCR 暂时不可用（HTTP {response.status_code}）",
                    response=response,
                )
            response.raise_for_status()# 检查请求是否失败
            result = response.json() # 把服务器返回的 JSON 内容解析成 Python 对象，dict
            if not isinstance(result.get("pages"), list): # 因为后面的部分依赖page数组
                raise MistralOCRError("Mistral OCR 返回中没有 pages 数组。")
            return result
        except (requests.RequestException, ValueError) as error:
            if attempt >= max_retries:
                raise MistralOCRError(
                    f"Mistral OCR 连续失败 {max_retries + 1} 次：{error}"
                ) from error
            wait_seconds = min(30, 2 ** attempt * 3)
            print(f"OCR 请求失败，{wait_seconds} 秒后重试：{error}")
            time.sleep(wait_seconds)

    raise AssertionError("重试循环不应执行到这里。")

# 表格处理
def _table_content(table: dict[str, Any]) -> str:
    for key in ("content", "html", "markdown"):
        value = table.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""

# Mistral OCR 有时会把“正文 Markdown”和“表格内容”分开返回。这个函数负责把表格重新塞回正文对应的位置。
# 能找到原位置
# → 放回原位置
#
# 找不到原位置
# → 至少放到页尾
#
# 总之尽量不要把表格内容丢掉
def _inline_tables(page: dict[str, Any]) -> str:
    """把 Mistral 单独返回的表格重新放回 Markdown，避免表格只剩链接。"""
    markdown = str(page.get("markdown") or "").strip() # 先取得页面正文和表格
    tables = page.get("tables") or []
    appended_tables: list[str] = []

    for table in tables:
        if not isinstance(table, dict):
            continue
        table_id = str(table.get("id") or table.get("table_id") or "").strip()
        content = _table_content(table)
        if not content:
            continue

        replaced = False
        if table_id:
            placeholders = (
                f"[{table_id}]({table_id})",
                f"![{table_id}]({table_id})",
            )
            for placeholder in placeholders:
                if placeholder in markdown:
                    markdown = markdown.replace(placeholder, content)
                    replaced = True
        if not replaced and content not in markdown:
            appended_tables.append(content)

    if appended_tables:
        markdown = "\n\n".join([markdown, *appended_tables]).strip()
    return markdown

'''
ocr_pdf()
 ├─ 读取PDF
 ├─ 按20页分批
 ├─ _make_pdf_batch_data_uri()
 │    把当前批次做成小PDF并编码
 ├─ _request_ocr_batch()
 │    调用Mistral OCR接口
 ├─ _save_json()
 │    立刻保存当前批次结果
 ├─ _inline_tables()
 │    把单独返回的表格放回Markdown
 ├─ 汇总全部页面
 ├─ 保存ocr_result.json
 └─ 保存canonical.md
'''
# 核心函数
def ocr_pdf(
    pdf_path: Path,# 原始PDF文件路径
    output_dir: Path,# 处理结果保存在哪里
    *, # 从这里之后的参数，调用时必须写参数名称。
    api_key: str,
    model: str = "mistral-ocr-4-1",
    batch_pages: int = 20,
    timeout_seconds: int = 900, # 单次OCR请求最长等待900秒，也就是15分钟。
    max_retries: int = 3, # 接口临时出错时最多重试3次。
    resume: bool = True,# 是否复用已经完成的批次。
        # 例如85页PDF运行到第60页时程序中断了，目录里已经存在就会从61页开始
 
) -> dict[str, Any]:
    """OCR 整本 PDF，并返回可复现的逐页 JSON。

    每批结果立即落盘。中断后用同一输出目录重跑，会跳过已经完成的批次。
    """
    pdf_path = pdf_path.resolve()
    output_dir = output_dir.resolve()
    raw_dir = output_dir / "ocr_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if not api_key:
        raise MistralOCRError(
            "没有读取到 MISTRAL_API_KEY。请先把 Mistral API Key 写入 .env。"
        )
    if batch_pages < 1:
        raise ValueError("batch_pages 必须大于 0。")

    reader = PdfReader(str(pdf_path))# 打开这个 PDF，创建一个可以读取 PDF 内容和页面的对象
    total_pages = len(reader.pages)
    collected_pages: list[dict[str, Any]] = [] # 用来收集每一页 OCR 处理后的结果
    usage_records: list[dict[str, Any]] = [] # 收集每次 OCR 请求返回的使用量信息的

    for start_page in range(0, total_pages, batch_pages):
        end_page = min(total_pages, start_page + batch_pages)# 这一批处理到哪里结束。
        batch_number = start_page // batch_pages + 1
        raw_path = raw_dir / (
            f"batch_{batch_number:04d}_pages_"
            f"{start_page + 1:04d}-{end_page:04d}.json"
        )# 给这一批 OCR 结果生成文件名。batch_0001_pages_0001-0020.json类似这样

        # 断点续跑
        if resume and raw_path.exists():
            print(
                f"[OCR] 跳过已完成批次：PDF 第 {start_page + 1}-{end_page} 页"
            )
            response_data = json.loads(raw_path.read_text(encoding="utf-8"))
        else:
            print(f"[OCR] 正在处理 PDF 第 {start_page + 1}-{end_page} 页...")
            data_uri = _make_pdf_batch_data_uri(reader, start_page, end_page)
            response_data = _request_ocr_batch(
                data_uri=data_uri,
                api_key=api_key,
                model=model,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
            )
            _save_json(raw_path, response_data)

        batch_result_pages = response_data.get("pages") or []
        expected_count = end_page - start_page
        if len(batch_result_pages) != expected_count:
            raise MistralOCRError(
                "OCR 返回页数不一致："
                f"PDF 第 {start_page + 1}-{end_page} 页应有 {expected_count} 页，"
                f"实际返回 {len(batch_result_pages)} 页。"
            )

        for local_offset, page in enumerate(batch_result_pages):
            if not isinstance(page, dict):
                raise MistralOCRError("OCR pages 中出现了非对象数据。")
            normalized_page = dict(page)
            normalized_page["api_page_index"] = page.get("index", local_offset)
            normalized_page["source_page"] = start_page + local_offset + 1
            normalized_page["markdown"] = _inline_tables(page)
            collected_pages.append(normalized_page)

        usage_info = response_data.get("usage_info")
        if isinstance(usage_info, dict):
            usage_records.append(usage_info)

    result = {
        "source_file": str(pdf_path),
        "model": model,
        "total_pages": total_pages,
        "pages": collected_pages,
        "usage_records": usage_records,
    }
    _save_json(output_dir / "ocr_result.json", result)

    markdown_parts = []
    for page in collected_pages:
        markdown_parts.append(
            f"<!-- PDF_PAGE:{page['source_page']} -->\n\n"
            f"{page.get('markdown', '').strip()}"
        )
    (output_dir / "canonical.md").write_text(
        "\n\n---\n\n".join(markdown_parts).strip() + "\n",
        encoding="utf-8",
    )
    return result


def load_ocr_result(output_dir: Path) -> dict[str, Any]:
    result_path = output_dir / "ocr_result.json"
    if not result_path.exists():
        raise FileNotFoundError(f"找不到 OCR 结果：{result_path}")
    return json.loads(result_path.read_text(encoding="utf-8"))
