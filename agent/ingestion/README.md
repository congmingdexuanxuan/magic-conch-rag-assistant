# 扫描 PDF 入库与视觉目录

本模块将扫描 PDF 转换成可供 RAGFlow 检索的条款 chunks，并保留问答时需要读取的本地图片资产。

当前 `run_ingestion.py` 使用 SiliconFlow OCR。`mistral_ocr.py` 保留为早期实现，不是当前主入口。

## 流程与分工

```text
原始 PDF
→ 逐页渲染与云端 OCR
→ Markdown 清理、图片处理与资产登记
→ 条款组织、切块与质量检查
→ 为选定资产生成视觉目录
→ 再次 prepare，将目录合入 chunks
→ 上传到 RAGFlow
```

| 文件 | 作用 |
| --- | --- |
| `run_ingestion.py` | 命令行入口，调度准备与上传 |
| `siliconflow_ocr.py` | 页面渲染、OCR、缓存复用、清理和资产处理 |
| `standard_chunker.py` | 页面筛选、条款组织、切块与质量检查 |
| `visual_catalog.py` | 调用 VLM，为选定资产生成可检索文字目录 |
| `ragflow_importer.py` | 创建文档记录并写入外部 chunks |

视觉目录用于定位原图，不代替原图中的技术关系和数值。问答阶段仍需通过本地图片与 VLM 进行核验。

## 运行条件

所有命令均在仓库的 `agent` 目录执行，并使用该目录下的虚拟环境。

需要准备：

- 本地原始 PDF。
- 已安装的 Python 依赖。
- OCR 服务配置。
- 生成视觉目录时使用的 VLM 配置。
- 上传时使用的 RAGFlow 地址、API Key 和目标知识库权限。

真实配置填写在 `agent/.env`，不要填写到准备公开的 `.env.example` 中。

主要配置项：

```dotenv
# 当前 OCR 主流程
OCR_API_KEY=
OCR_BASE_URL=https://api.siliconflow.cn/v1
OCR_MODEL=deepseek-ai/DeepSeek-OCR
OCR_MAX_TOKENS=4096

# 视觉目录生成与问答核验
VLM_API_KEY=
VLM_BASE_URL=
VLM_MODEL=

# RAGFlow 导入
RAGFLOW_API_KEY=
RAGFLOW_BASE_URL=http://localhost/api/v1
RAGFLOW_EMBEDDING_MODEL=
```

说明：

- `OCR_API_KEY` 不会自动复用 `LLM_API_KEY`。
- `VLM_API_KEY` 和 `VLM_BASE_URL` 留空时，可复用 `.env` 中的文本模型配置。
- `VLM_MODEL` 必须指定支持图片输入的模型。
- `RAGFLOW_EMBEDDING_MODEL` 留空时，按导入端及知识库配置处理。
- 模型名称与调用权限需要按实际服务确认。
- OCR、视觉目录生成及 Embedding 可能产生费用。

## 第一步：prepare

下面以 SL 105-2007 为例。执行前替换 PDF 路径，确认文件实际存在：

```powershell
& ".\.venv\Scripts\python.exe" -m ingestion.run_ingestion prepare `
    --pdf "D:\documents\SL105-2007.pdf" `
    --standard-no "SL 105-2007" `
    --output-dir "ingestion\output\sl105-2007-siliconflow-v1"
```

`prepare` 负责 OCR、本地处理、切块和质量检查，不上传 RAGFlow。

如果不指定 `--output-dir`，程序会根据文件名和 PDF 内容短哈希生成默认目录。

不同 PDF 应使用不同输出目录，不要把新文档直接写入另一份文档的缓存目录。

### 缓存如何复用

重新运行相同命令时，程序会逐页检查缓存：

- 完整的处理结果可以直接复用。
- 已保存云端 OCR 返回的页面，可以在满足条件时重新做本地处理。
- 缓存缺失或不能满足要求时，可能重新请求服务。

因此，再次运行 `prepare` 不等于必然重新 OCR 整本 PDF，但也不能保证完全没有服务调用。

`--restart-ocr` 会要求重新识别，使用前应考虑调用成本。

部分复杂页面可能触发额外的 Free OCR 转写。这里的 Free OCR 指自由转写方式，不表示服务免费。

## 第二步：生成选定资产的视觉目录

第一次 `prepare` 后，查看输出目录中的 `assets.json` 和本地图片，确定需要建立目录的资产。

资产引用格式为：

```text
输出目录名::asset_id
```

例如：

```text
sl105-2007-siliconflow-v1::page-0029-table-01
```

下面的资产 ID 来自已处理数据，仅用于示例。必须先确认自己的 `assets.json` 中存在对应资产：

```powershell
& ".\.venv\Scripts\python.exe" -m ingestion.visual_catalog `
    --output-dir "ingestion\output\sl105-2007-siliconflow-v1" `
    --standard-no "SL 105-2007" `
    --asset-ref "sl105-2007-siliconflow-v1::page-0029-table-01"
```

多个资产可以重复传入 `--asset-ref`。

也可以使用 `--all-assets` 明确处理全部资产，但可能产生较多 VLM 调用，不建议未经确认就全量执行。

生成结果保存在 `visual_catalog.json`，包含标题、摘要、检索文字和资产引用等信息。

本步骤不会把图片上传成 RAGFlow 的图片问答能力，也不会直接完成 chunks 的重新生成。

## 第三步：再次 prepare

生成视觉目录或修改人工覆盖 Markdown 后，再执行第一步的 `prepare` 命令。

这一步用于把新增目录和修订内容合入最终 chunks。已有完整页面通常会复用缓存，不是要求重新 OCR 整本。

之后检查：

- `canonical.md`：页面文字与图片引用是否合理。
- `chunks.json`：最终准备导入的文字块与视觉目录块。
- `quality_report.json`：是否存在 `blocking_issues`。

不要只根据“命令正常结束”判断质量通过，应明确检查质量报告。

## 第四步：upload

确认质量门禁通过、chunks 已包含需要的修订和视觉目录后，再上传：

```powershell
& ".\.venv\Scripts\python.exe" -m ingestion.run_ingestion upload `
    --pdf "D:\documents\SL105-2007.pdf" `
    --standard-no "SL 105-2007" `
    --output-dir "ingestion\output\sl105-2007-siliconflow-v1" `
    --dataset "water-standards-demo"
```

其中：

- `--dataset` 是知识库名称，不是知识库 ID。
- API Key 必须有目标知识库的访问权限。
- `upload` 仍需要原 PDF，用于对应的文档导入操作。
- 默认会检查质量报告，有阻断问题时停止上传。
- 导入进度记录在 `ragflow_import_manifest.json` 中。

成功后，将实际知识库 ID 填入 Agent 的 `RAGFLOW_DATASET_ID`，供直接检索使用。

## 关于 all 命令

`all` 会依次执行准备和上传，适用于不需要中途生成目录，或者目录已经准备好的情况。

它不会自动替代“选择资产并生成视觉目录”这个步骤。需要视觉目录时，建议采用：

```text
prepare
→ visual_catalog
→ prepare
→ 检查质量报告
→ upload
```

## 主要输出文件

每份文档使用独立输出目录：

```text
ingestion/output/某份文档/
├── pages/                       # 渲染后的整页图片
├── ocr_raw/                     # 云端 OCR 原始返回
├── ocr_pages/                   # 本地处理后的逐页结果
├── assets/                      # 裁图等视觉资产
├── page_overrides/              # 可选的人工修订 Markdown
├── assets.json                  # 图片资产登记信息
├── visual_catalog.json          # 选定资产的视觉检索目录
├── ocr_result.json              # 整本处理结果
├── canonical.md                 # 合并后的文字与图片引用
├── chunks.json                  # 最终准备导入的 chunks
├── quality_report.json          # 质量检查结果
└── ragflow_import_manifest.json # 导入进度与文档信息
```

部分整页图片也可能直接作为视觉资产，不是所有资产都位于 `assets/` 中；实际路径以 `assets.json` 为准。

人工覆盖文件使用如下命名：

```text
page_overrides/page_0029.md
```

表示修订 PDF 第 29 页。修订前应核对原 PDF，并注意保留必要的图片引用。

## 质量检查的边界

质量门禁可以发现部分结构、文件和内容完整性问题，但不能保证：

- OCR 没有漏掉原 PDF 中的内容。
- 数字、单位、公式全部正确。
- 表格行列关系全部正确。
- 所有工程结论都能仅凭 OCR 文字判断。

例如，某条规定如果在 OCR 阶段就完全遗漏，比较 OCR 条款号与切块条款号也可能发现不了。

已记录的语料覆盖问题见：

[覆盖审计记录](../evaluation/coverage_audit_full_kb_v2.json)

对于重要的表格关系、数值或图示，应结合原图和原 PDF 核对。

## 注意事项

- 外部 chunks 导入后，不要在 RAGFlow 中点击该文档的“解析”或“重新解析”，以免已有 chunks 被清空或重建。
- `upload` 和 `all` 的 `--force` 会绕过质量阻断，不应作为默认操作。
- `visual_catalog` 的 `--force` 表示强制重新生成目录，与上述质量门禁开关含义不同。
- 已有视觉资产被知识库引用后，不要随意修改输出目录名或资产 ID。
- 更换本地项目位置时，可按原结构复用已有输出，不必仅因路径变化重新付费处理。
- 原 PDF、OCR 缓存、图片资产和真实密钥不随源码公开。

[返回项目首页](../../README.md)