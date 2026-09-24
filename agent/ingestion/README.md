# 自动化文档导入流水线

这条流水线和现有 Agent、LangGraph、RAG 实验互不影响。它只负责：

```text
扫描 PDF
  → Mistral OCR（保留逐页 Markdown、表格、公式、版面块和置信度）
  → 按工程标准条款切块
  → 自动质量门禁
  → 上传原 PDF 到 RAGFlow（只创建文档记录，不触发内置解析）
  → 逐条写入外部 chunks
  → RAGFlow 使用知识库配置的 Embedding 模型生成向量并入库
```

## 为什么不直接在本机跑 MinerU

当前电脑是 8GB 显存。它可能勉强启动量化版文档视觉模型，但没有足够余量同时稳定运行 OCR、Ollama 和 RAGFlow。本流程把重型 OCR 放到云端，本机只做轻量的 PDF 拆批、规则切块和 API 调用。

## 第一次准备

1. 在 Mistral 控制台创建 API Key。
2. 在项目的 `.env` 中加入：

```dotenv
MISTRAL_API_KEY=你的真实密钥
MISTRAL_OCR_MODEL=mistral-ocr-4-1

# 可以省略，程序也能从现有 RAGFLOW_URL 自动推导
RAGFLOW_BASE_URL=http://localhost/api/v1

# 留空表示使用 RAGFlow 当前默认 Embedding 模型。
# 如果填写，必须使用 RAGFlow 模型列表中显示的完整名称。
RAGFLOW_EMBEDDING_MODEL=
```

3. 安装新增依赖：

```powershell
python -m pip install -r requirements.txt
```

## 在 PyCharm 中运行

先只准备文件、查看质量报告：

```powershell
python -m ingestion.run_ingestion prepare `
  --pdf "D:\path\to\document.pdf" `
  --standard-no "SLT 548-2025"
```

确认 `quality_report.json` 没有阻断问题后，一次完成 OCR 和导入：

```powershell
python -m ingestion.run_ingestion all `
  --pdf "D:\path\to\document.pdf" `
  --standard-no "SLT 548-2025" `
  --dataset "water-standards-v1"
```

中途断网或关机后，原命令重新运行即可。OCR 批次和 RAGFlow chunk 都会从断点继续，不会从头付费、从头导入。

## 输出文件

每本 PDF 会按文件哈希拥有独立输出目录：

- `ocr_raw/`：每批 OCR 原始返回，便于复现和排错；
- `ocr_result.json`：合并后的逐页结构化结果；
- `canonical.md`：不经 LLM 润色的保真 Markdown；
- `chunks.json`：待写入 RAGFlow 的条款级 chunks；
- `quality_report.json`：页数、条款、空白页、表格和公式等检查；
- `ragflow_import_manifest.json`：知识库 ID、文档 ID 和断点进度。

## 非常重要

外部 chunks 写入后，不要再对这个 RAGFlow 文档点击“解析”或“重新解析”。RAGFlow 启动内置解析时会先删除这个文档已有的手工 chunks。
