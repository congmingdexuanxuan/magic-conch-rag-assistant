# Magic Conch RAG Assistant

面向水利工程标准问答的全栈 RAG 原型项目，使用 Vue、Spring Boot、FastAPI、LangGraph 和 RAGFlow。

项目重点是将扫描 PDF 转换为可检索的条款与视觉目录，并比较直接检索和问题拆解检索在证据覆盖、回答质量及响应时间上的差异。

当前已基于六份标准构建知识库，完成 48 道题、两种策略的对照运行，以及 96 条结果的 RAGAS 评分。Python 侧已验证视觉问答链路；新版视觉能力与前端图片展示尚未完成端到端联调。

## 核心功能

- 使用 LangGraph 编排问题分类、检索、拆解审查、证据合并、资料判断及回答生成。
- 通过 RAGFlow 直接检索接口取得原始 chunks，由本项目调用 LLM 生成答案，不依赖 RAGFlow 的答案生成。
- 对复杂问题生成候选子问题，审查后分别检索，合并并去重证据。
- 支持扫描 PDF 的逐页 OCR、缓存复用、条款级切块、质量检查和外部 chunks 导入。
- 为选定图片生成视觉检索目录，通过 `asset_ref` 将召回内容关联到本地原图。
- 使用 VLM 核验表格或图示，将结构化视觉证据提供给最终回答节点。
- 提供 Baseline 与 Decomposition v2 对照实验、断点续跑和 RAGAS 五项指标评分。
- 保留 Vue 聊天界面、Spring Boot 用户与会话管理，以及 FastAPI 聊天接口。

## 系统分工

```text
Vue 前端
    ↓
Spring Boot 后端
    ├── MySQL：用户、会话与消息记录
    └── FastAPI /api/chat
            ↓
        LangGraph 工作流
            ├── RAGFlow：检索知识库 chunks
            ├── 本地视觉资产：图片与 assets.json
            ├── VLM：按需核验图片
            └── LLM：根据证据生成答案
```

文档准备流程：

```text
扫描 PDF
→ 页面渲染与 OCR
→ Markdown 清理、图片处理和资产登记
→ 条款组织与切块
→ 补充视觉检索目录
→ 质量门禁
→ 外部 chunks 导入 RAGFlow
```

视觉目录 chunk 是用于检索定位图片的文字，不是图片本身。具体表格关系、数值和图示结论仍需读取原图核验。

## 目录结构

```text
.
├── frontend/                 # Vue 聊天界面
├── backend/                  # Spring Boot 业务后端
├── agent/
│   ├── agent_loop_test.py    # 当前 LangGraph 与 FastAPI 入口
│   ├── requirements.txt     # Python 依赖
│   ├── .env.example         # 安全配置模板
│   ├── ingestion/           # OCR、切块、视觉目录和 RAGFlow 导入
│   ├── vision/              # 本地资产定位、VLM 调用和证据核验
│   └── evaluation/          # 题库、对照实验、评分与局部测试
└── docs/
    └── experiments/         # 实验说明与历史报告
```

当前实验脚本位于 `agent/evaluation/`。`agent_test.py` 是早期版本，不是当前主要入口。

## 最新实验结果

本轮实验名称为 `full_kb_v2_run_01`，使用 `question_full_kb_v2.json`：

- 共 48 道题：atomic、compositional、multi_evidence 各 16 道。
- 单文档问题 42 道，跨文档问题 6 道。
- 同一份题库分别运行 Baseline 和 Decomposition v2。
- 两种策略均完成 48/48 道题，共有 96 条成功评分记录。

对照实验使用独立的节点调用链路，不等同于完整线上工作流的 A/B 测试。两种策略都可以在需要时调用视觉核验。

| 指标 | Baseline | Decomposition v2 |
| --- | ---: | ---: |
| Faithfulness | 0.9083 | 0.8960 |
| Factual Correctness | 0.4829 | 0.5365 |
| Answer Relevancy | 0.6804 | 0.6759 |
| Context Precision | 0.7646 | 0.7135 |
| Context Recall | 0.8044 | 0.9049 |
| 平均评分上下文数量 | 7.79 | 13.58 |
| 问答流程耗时中位数 | 31.305 s | 49.875 s |

除耗时与上下文数量外，表中为各策略 48 条成功评分记录的指标均值。

### 结果解释

本轮样本中，问题拆解提高了 Context Recall 和 Factual Correctness，但也增加了上下文数量和响应时间；Faithfulness、Answer Relevancy 和 Context Precision 没有同步提高。

因此，当前结果支持“拆解可能改善证据覆盖，但存在噪声与成本权衡”，不能证明拆解普遍优于直接检索。

需要注意：

- 运行状态 `success` 表示流程完成，不表示答案一定正确。
- RAGAS 分数不是经过人工确认的答案准确率。
- Context Recall 衡量参考答案信息被上下文支持的程度，不是按正确 chunk ID 计算的 Recall@K。
- 视觉题的评分上下文包含 VLM 核验证据，因此不是仅评价 RAGFlow 原始检索结果。
- 部分题目曾用于调试，不能视为完全独立的保留测试集。
- 自动评分存在波动，延迟也受网络和模型服务状态影响。

## 本地运行 Agent

以下以 Windows PowerShell 为例。本次本地环境使用 Python 3.13.3；其他 Python 版本尚未完成相同验证。

### 1. 创建环境并安装依赖

从仓库根目录进入 `agent`：

```powershell
cd agent

py -3.13 -m venv .venv

& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt

& ".\.venv\Scripts\python.exe" -m pip check
```

如果没有 `py` 启动器，可使用本机 Python 3.13 解释器的完整路径代替 `py -3.13`。

### 2. 配置本地环境变量

首次配置时复制模板；已有 `.env` 时不要覆盖：

```powershell
if (-not (Test-Path -LiteralPath ".env")) {
    Copy-Item -LiteralPath ".env.example" -Destination ".env"
}
```

根据需要填写：

| 用途 | 配置项 |
| --- | --- |
| 文本模型 | `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL` |
| 直接检索 | `RAGFLOW_API_KEY`、`RAGFLOW_URL`、`RAGFLOW_DATASET_ID` |
| 文档导入 | `RAGFLOW_BASE_URL`、可选的 `RAGFLOW_EMBEDDING_MODEL` |
| OCR | `OCR_API_KEY`、`OCR_BASE_URL`、`OCR_MODEL`、`OCR_MAX_TOKENS` |
| 视觉模型 | `VLM_MODEL`，以及可选的 `VLM_API_KEY`、`VLM_BASE_URL` |
| RAGAS | 上述文本模型配置，以及 `RAGAS_EMBED_MODEL` |

`RAGFLOW_DATASET_ID` 是知识库 ID，不是名称。当前 Agent 从 `RAGFLOW_URL` 推导直接检索地址；例如本地部署可以配置为 `http://localhost/api/v1`，实际地址以部署情况为准。

`VLM_API_KEY` 和 `VLM_BASE_URL` 留空时可复用文本模型的配置，但 `VLM_MODEL` 必须指定支持图片输入的模型。

`OCR_API_KEY` 不会自动复用 `LLM_API_KEY`。

模板中的模型名称及代码默认值不代表服务账号一定拥有调用权限，需要根据实际服务配置。

### 3. 准备知识库和本地资产

文字问答需要可访问、已配置 Embedding 的 RAGFlow 知识库。

视觉问答还需要本地 `agent/ingestion/output/` 中对应的图片和 `assets.json`。目录名称及资产 ID 应与知识库里的 `asset_ref` 保持一致。

这些运行资料不会随源码上传。已有资料可以在本地按原目录结构复用，不需要仅因更换项目位置而重新 OCR。

入库操作见 [文档导入说明](agent/ingestion/README.md)。

### 4. 启动服务

在 `agent` 目录运行：

```powershell
& ".\.venv\Scripts\python.exe" agent_loop_test.py
```

默认地址：

- 服务：`http://localhost:8000`
- 接口文档：`http://localhost:8000/docs`
- 聊天接口：`POST /api/chat`

请求结构示例：

```json
{
  "question": "需要查询的问题",
  "session_id": "",
  "is_mock": false
}
```

当前接口主要返回 `answer` 和兼容用的 `session_id`，尚未提供完整的前端视觉资产展示接口。

## 运行对照实验与评分

以下命令均在 `agent` 目录执行，并使用该目录下的虚拟环境。

先检查题库及参数：

```powershell
& ".\.venv\Scripts\python.exe" -m evaluation.run_experiment `
    --questions-file "evaluation/question_full_kb_v2.json" `
    --run-name "full_kb_demo" `
    --limit 3 `
    --strategy both `
    --dry-run
```

确认配置与资料准备完成后，去掉 `--dry-run` 可运行小样本实验；去掉 `--limit 3` 可运行全量题库。

实际实验会调用检索和模型服务，可能产生费用。更换模型或配置时，应使用新的 `--run-name`，避免与旧结果混用。

生成实验答卷后，可以先检查评分样本：

```powershell
& ".\.venv\Scripts\python.exe" -m evaluation.evaluate_ragas `
    --run-dir "evaluation/results/full_kb_demo" `
    --dry-run
```

确认后去掉 `--dry-run` 才会真正评分。评分会调用 Judge 模型和 Embedding 服务，不会重新运行 Agent 或重新检索 RAGFlow。

`analyze_results.py` 和 `pick_cases.py` 是历史实验的辅助分析脚本，目前默认路径仍指向旧结果。分析新版实验前需要先核对路径，不能直接混用新旧统计。

## 前后端运行说明

### Windows 一键启动（IntelliJ IDEA）

1. 在 IDEA 打开本仓库根目录，启用 Shell Script 插件，在运行配置中选 **启动前后端**，点击绿色 Run。若系统不在 `C:\Windows`，在该配置里将解释器路径改为本机的 Windows PowerShell 路径。
2. 首次运行前安装 JDK 17+ 和 Node.js/npm，必要时在运行配置的环境变量中设置 `JAVA_HOME`，并在 `frontend` 手动执行 `npm ci`。手动配置并启动 MySQL，再为当前数据库执行下文的一次性迁移。Python Agent 和它所需的 RAGFlow/Docker 仍分别手动启动；Agent 未监听 8000 时，启动器只提示，不替你启动。
3. IDEA 的 Run 窗口会显示服务日志，前端地址为 `http://127.0.0.1:5173`，后端地址为 `http://127.0.0.1:8080`。点击 Stop 会停止这次启动的两个进程树，不会关闭已有的 Agent、MySQL 或 Docker。

也可以在仓库根目录运行 `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\run.ps1`，用 Ctrl+C 停止；加 `-CheckOnly` 只检查启动条件。启动器不安装前端依赖或修改 `.env`；首次使用 Maven Wrapper 时 Maven 可能需要下载其发行包及构建依赖。

也可分别使用新的终端手动运行：

### Spring Boot 后端

需要 Java 17、MySQL 和对应数据库表结构。当前仓库尚未提供一键数据库初始化流程。

进入 `backend`，首次配置时复制模板：

```powershell
cd backend

if (-not (Test-Path -LiteralPath ".env")) {
    Copy-Item -LiteralPath ".env.example" -Destination ".env"
}
```

填写数据库配置，并对已有项目表结构手工执行一次 [聊天资料迁移 SQL](backend/db/manual/001_chat_message_sources.sql)。它只增加可空的 `sources_json` 列，旧消息保留；启动脚本不会执行迁移。完成后启动：

```powershell
.\mvnw.cmd spring-boot:run
```

一键启动时后端绑定到 `http://127.0.0.1:8080`。当前聊天服务调用的 Agent 地址为 `http://127.0.0.1:8000/api/chat`。

### Vue 前端

```powershell
cd frontend
npm ci
npm run dev
```

访问 Vite 在终端显示的地址。当前前端请求的业务后端地址为 `http://127.0.0.1:8080`。

### 工作台验收

- 登录后选 **查条款**，发送组合焊接工艺问题；右侧最多显示三项真实检索片段。旧会话没有保存过资料时，显示空态。右栏资料不是对答案的逐句核验。
- 选 **读图表**，发送图 B.4.1 的问题；只有 Agent 实际召回且接受核验的指定原图才出现，可点击放大。若视觉资产不在当前 `agent/ingestion/output`，可在 **Agent** 的 `.env` 中将 `WORKBENCH_VISUAL_OUTPUT_DIR` 指向现有 OCR 的 `output` 目录（该目录下应能找到文档目录及对应的 `assets.json`）。不用复制原 PDF，此版只开放该测试图，不提供整个目录浏览。
- 刷新页面并重新打开会话，确认回答和资料仍在；停止 Agent 后，发送新问题应提示失败，可在恢复后重试。不要将当前本机工作台直接暴露到公网。

## 数据与安全

仓库不公开以下本地内容：

- 真实 `.env`、API Key 和数据库密码。
- Python 虚拟环境、依赖安装目录和 IDE 配置。
- 原始标准 PDF、OCR 缓存和本地图片资产。
- 包含完整检索上下文的大型实验原始答卷。

源码中的配置示例用于说明填写方式，不能代替真实运行配置。

实验中的标准名称与版本用于描述测试资料范围，不代表这些资料是当前最新有效版本，也不构成工程应用结论。

## 当前局限

- 这是学习和实验性质的原型，不是经过生产环境验证的企业系统。
- 新版视觉能力主要在 Python 侧验证，前端图片展示仍需补充接口与联调。
- FastAPI 虽使用异步入口，但内部仍有同步工作流调用，尚未进行多用户并发能力验证。
- 会话兼容字段不代表已经实现完整的多轮上下文记忆。
- OCR 与规则检查不能保证发现全部遗漏、数字错误或表格关系错误。
- VLM 核验和 RAGAS 评分均可能出错，需要结合原图、原文和人工案例复核。
- 当前实验规模有限，尚不足以支持跨场景泛化或稳定统计优势的强结论。

## 历史资料

以下文档保留旧阶段的实验设计和结果，不应与本页的最新 48 题实验混为一谈：

- [历史 24 题阶段报告](docs/experiments/question_decomposition_rag_evaluation.md)
- [GEPA 拆解优化复盘](docs/experiments/gepa_decomposition_retrospective.md)（独立实验，不替换正式问答的提示词）
