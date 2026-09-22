# Question Decomposition RAG 实验设计与阶段性结果

> 版本：v0.1  
> 状态：Decomposition v2 已完成 24 道题的运行，RAGAS 全量评分仍在进行  
> 更新日期：2026-09-22

## 摘要

本实验比较普通 Single-query RAG 与 Question Decomposition RAG 在水利工程标准知识问答中的表现，重点研究问题拆解在什么类型的问题上有效、为什么有效、何时会产生负作用，以及这种收益需要付出多少检索和响应时间成本。

当前阶段已经完成 24 道题的三轮运行：Baseline、Decomposition v1 和 Decomposition v2。Baseline 成功 24/24，v1 成功 23/24，v2 成功 24/24。v2 通过新增拆解审查节点、保留原问题背景并修复不合格子问题，解决了 q14 的流程失败，也改善了 q19 等问题的检索上下文完整性。

但这些结果目前只能说明 **v2 的流程鲁棒性高于 v1**，还不能直接证明它的最终答案质量优于 Baseline。RAGAS 全量评分、配对统计和人工案例复核完成后，才能回答“问题拆解是否真正提高答案质量”。

## 1. 研究问题

本实验的主研究问题为：

> 在复杂的企业知识库问答中，Question Decomposition 在什么类型的问题上能够改善 RAG？改善来自哪里？它会在什么情况下伤害检索与回答？这种收益需要付出多少检索、延迟和 Token 成本？

相比单独询问“问题拆解能不能提升 RAG”，这个问题同时关注：

- **When**：哪些问题适合拆解；
- **Why**：收益是否来自证据覆盖率的提高；
- **Failure**：拆解何时造成实体丢失、查询漂移和噪声；
- **Cost**：额外检索、LLM 调用和响应时间是否值得。

## 2. 实验假设

### H1：组合问题

对于包含多个相对独立信息目标的组合问题，Question Decomposition 更可能提高证据覆盖率和答案完整性。

### H2：简单事实问题

对于只有一个核心信息目标的简单事实问题，Question Decomposition 的收益很小，并可能因过度拆解引入无关证据和额外成本。

### H3：多证据问题

对于需要结合多个条款或多个知识点才能完整回答的问题，Question Decomposition 更容易检索到所需的多份证据。其主要收益应来自 evidence coverage / retrieval recall 的提高，而不是让大模型单纯“思考更久”。

### H4：失败模式与成本

Question Decomposition 的主要风险包括：

- 原问题中的关键实体、方法名或约束条件在子问题中丢失；
- 子问题数量过多或内容重复；
- 子问题发生 query drift，检索到看似相关但并非回答目标的资料；
- 合并后上下文过长，降低 Context Precision；
- LLM 调用、检索次数、Token 和响应延迟上升。

## 3. 实验对象与数据集

### 3.1 知识库范围

当前知识库主要来自同一份水利行业标准，经 MinerU 转换为 Markdown 后切分并导入 RAGFlow。虽然文件层面存在多个 Markdown 分片，但语义上仍属于单一标准文档，因此本轮实验主要验证单文档域内的复杂问答能力，尚不能代表真实企业多文档知识库的表现。

### 3.2 测试集

本轮测试集共 24 道题，保存在 `evaluation/question.json` 中。每道题包含：

- `id`：题号；
- `type`：问题类型；
- `question`：用户问题；
- `reference_answer`：参考答案；
- `required_evidence`：回答所需的关键证据；
- `source_file` / `source_section`：来源定位。

| 问题类型 | 数量 | 主要特征 |
| --- | ---: | --- |
| atomic | 8 | 单一事实或单一条款即可回答 |
| compositional | 8 | 一个问题中包含多个并列信息目标 |
| multi_evidence | 8 | 需要结合多项证据才能完整回答 |
| 合计 | 24 | — |

这些问题经过人工整理，但其表达仍较规整，部分题目具有“带着答案设计问题”的倾向。后续正式测试集需要加入更自然的企业用户提问，例如术语记错、条件不完整、口语化表达和跨文档问题。

## 4. 对比方法

### 4.1 Baseline：Single-query RAG

```text
原始问题
  → retrieve_node
  → generate_node
```

Baseline 只使用原始问题检索一次。当没有返回有效 chunk 时，实验脚本不会允许 LLM 脱离知识库继续生成答案，而是记录为 `retrieval_failed`。

### 4.2 Decomposition v1

```text
原始问题
  → decompose_question_node
  → retrieve_subquestions_node
  → merge_evidence_node
  → generate_node
```

v1 首先生成 2～5 个子问题，然后逐个检索、合并并去重证据，最后仍回答最初的原问题。它暴露出以下问题：

- 模型可能生成超过数量上限的子问题，导致整题拆解失败；
- 某些子问题只保留局部问法，丢失“流速仪法”等必要上下文；
- 模型可能为了补全含义而加入原题没有明确表达的假设；
- 子问题数量越多，重复和无关证据越容易累积。

### 4.3 Decomposition v2

```text
原始问题
  → decompose_question_node
  → review_decomposition_node
  → retrieve_subquestions_node
  → merge_evidence_node
  → generate_node
```

v2 的关键变化包括：

1. **候选拆解与最终拆解分离**：先保存 `draft_sub_questions`，再审查并形成最终 `sub_questions`；
2. **新增 review_decomposition_node**：检查数量、覆盖范围、关键实体和约束条件，必要时修复一次；
3. **保留原问题背景**：子问题检索时同时携带原问题主题、方法和适用对象，减少语义丢失；
4. **记录审查状态**：保存 `accepted` 或 `repaired`，便于分析拆解器的稳定性；
5. **失败显式化**：拆解失败时不偷偷退回 Baseline，以免污染实验比较。

### 4.4 第一阶段暂不纳入的节点

为了单独观察 Question Decomposition 带来的变化，独立评估流程暂不调用：

- `classify_question_node`；
- `grade_node`；
- `rewrite_node`；
- 语义重试与完整 Agent 路由。

这些节点仍保留在正式 Agent 中。实验脚本只选择性调用一部分节点，这样可以把“是否拆解”作为主要自变量，避免分类、重写和重试同时改变结果。

## 5. 实验控制与输出

三种策略使用相同的 24 道问题、相同知识库和相同参考答案结构。每条结果至少记录：

- 策略与运行状态；
- 原问题、候选子问题和最终子问题；
- 每个子问题对应的检索证据；
- 合并后的上下文；
- 最终答案；
- 检索到的 chunk 数量；
- 运行耗时。

需要注意，三轮实验并非在完全相同的时间窗口运行，API 服务状态、模型服务速度和随机性都可能发生变化。因此延迟只能视为工程参考，不能被当作严格的模型能力结论。

## 6. 阶段性运行结果

### 6.1 总体结果

| 策略 | 成功数 | 失败数 | 平均耗时 | 平均原始 chunk 数 |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 24/24 | 0 | 108.22 s | 5.88 |
| Decomposition v1 | 23/24 | 1（q14） | 256.93 s | 18.87 |
| Decomposition v2 | 24/24 | 0 | 228.17 s | 22.62 |

注：Decomposition v1 的平均耗时和平均 chunk 数按 23 条成功记录计算；失败的 q14 不计入均值。

阶段性解释：

- v2 将流程成功率从 23/24 提高到 24/24，说明审查和修复机制有效提高了鲁棒性；
- v2 的平均耗时约为 Baseline 的 2.1 倍，问题拆解有明显工程成本；
- Decomposition 检索到的 chunk 显著更多，但“更多”不等于“更好”。更多证据可能提高召回，也可能降低上下文精确率并增加生成噪声；
- 目前不能根据成功率或 chunk 数直接断言 v2 的答案优于 Baseline。

### 6.2 v2 按题型统计

| 问题类型 | 数量 | 平均耗时 | 平均最终子问题数 | 平均原始 chunk 数 |
| --- | ---: | ---: | ---: | ---: |
| atomic | 8 | 129.03 s | 3.25 | 15.25 |
| compositional | 8 | 251.83 s | 3.38 | 24.50 |
| multi_evidence | 8 | 303.65 s | 3.62 | 28.12 |

复杂题整体耗时更长，且最终子问题略多。值得关注的是 atomic 题也被强制拆解为多个子问题，这正是下一阶段需要通过 Adaptive Routing 避免的额外成本。

### 6.3 拆解审查状态

v2 的 24 道题中：

- `accepted`：16 道；
- `repaired`：8 道。

这说明候选拆解并不总是可直接使用。约三分之一的问题需要审查节点修复，也说明“只依赖一次 zero-shot 拆解”还不够稳定。

此外，v2 虽然 24 道题的整体状态均为 `success`，但 q07 只有 2/3 个子问题检索到 chunk。这里的 success 只表示流程最终完成，不等于全部子问题都有证据，也不等于答案正确。

## 7. 代表性案例

### 7.1 q14：从流程失败到可运行

q14 询问水泵轴功率测定方法，以及应变片法、扭矩测功法对轴段条件、测量装置和测试准备的要求。

- v1 生成的子问题超过 2～5 个的限制，因此记录为 `decomposition_failed`；
- v2 先生成 7 个候选子问题，再由审查节点合并为 3 个最终子问题；
- 修复后完成检索与回答，流程状态为 `success`。

这个案例证明审查节点能够修复过度拆分，但最终答案是否优于 Baseline 仍需结合证据覆盖率和答案正确性判断。

### 7.2 q17：修复成功，但可能合并过度

q17 同时询问流量测量方法选择，以及盐水配制、喷射、取样和流量计算。

- 候选拆解为 6 个子问题；
- 审查后合并为 2 个子问题；
- 最终流程成功，并生成了较完整的答案。

这一结果避免了数量超限，但也暴露出另一个风险：为满足 2～5 个限制而把多个操作步骤合并到同一子问题，可能使检索目标再次变宽。后续需要比较“流程合法”与“检索目标足够原子化”之间的平衡。

### 7.3 q19：上下文保留改善了关键证据检索

q19 询问使用流速仪法测量宽度和水深均大于 0.8 m 的明渠流量时，如何选择断面、布点、等待稳定并处理异常数据。

早期拆解曾出现两个典型问题：

- 子问题只剩“如何等待稳定”，丢失流速仪法和明渠测量背景；
- 模型将“等待稳定”擅自改写为“需要等待多长时间”，带入了额外假设。

v2 通过在检索时保留原问题背景，最终找到了包含“30 min”要求的资料。但当前结果还发现两个数据质量问题：

- 参考答案所需的 30 min 证据来自 3.1.7，而 `source_section` 标注未完整包含该条款；
- 最终答案中出现过将该证据写成 3.2.7 的错误引用。

因此 q19 同时说明：检索成功不等于整条答案完全正确，测试集标注和引用生成也需要独立检查。

## 8. 评价方案

### 8.1 RAGAS 指标

当前自动评价使用以下指标：

| 指标 | 主要检查内容 |
| --- | --- |
| Faithfulness | 答案中的陈述是否能由检索上下文支持 |
| Factual Correctness | 答案与参考答案中的事实是否一致 |
| Answer Relevancy | 回答是否真正回应了用户问题 |
| Context Precision | 检索到的上下文是否聚焦、无过多噪声 |
| Context Recall | 所需参考证据是否被上下文覆盖 |

### 8.2 初步评分中的异常

v2 的部分简单题出现 Factual Correctness 很低甚至为 0，但人工检查发现其核心答案可能仍然正确。一个重要原因是：参考答案非常短，而生成答案包含较多额外说明；`FactualCorrectness(mode="f1")` 同时考察 precision 与 recall，额外拆出的事实声明可能降低 precision。

此外，当前 RAGAS 0.4.3 的 claim decomposition 默认设置和中文 Judge 模型也可能带来波动。因此：

- 不应只看单个 RAGAS 分数；
- 需要保留 Faithfulness 来识别无依据扩写；
- 需要增加基于 `required_evidence` 的任务特定覆盖率；
- 对代表性 bad case 进行人工复核；
- 最终生成提示词应减少不必要扩写，尽量直接回答标准条款。

人工复核也发现，低分不完全是评价器误差。例如 q01 虽然准确回答了“30%～95%”，但又补充了“量程两端误差更大”“保护设备”等原文没有直接支持的解释，这会真实降低 Faithfulness。正确做法不是忽略低分，而是把低分拆成“核心事实正确、存在无依据扩写、评价器可能额外失真”三个层次分析。

当前 v2 评分文件还在增长，不能使用中途均值形成结论。另外，现有 Baseline 的 24 条评分来自此前保存的评分文件，并非与 v2 在同一轮重新计算。只有在 Judge 模型、Embedding、RAGAS 版本和参数完全相同时，二者才适合直接配对比较；正式报告前需要核对配置，并对代表性样本抽样复核。

### 8.3 最终需要同时报告的三类指标

1. **Retrieval**：Evidence Recall@K、Evidence Coverage、Context Precision；
2. **Answer**：正确性、Faithfulness、Answer Relevancy；
3. **System**：Latency、LLM calls、retrieval calls、Token 与估算成本。

## 9. 当前结论边界

截至 v0.1，可以确定：

1. v1 的拆解流程确实存在可复现的过度拆分和上下文丢失问题；
2. v2 的审查节点能够修复部分不合法拆解，使 24 道题全部跑通；
3. 问题拆解显著增加检索量和响应时间；
4. v2 能否在答案质量上稳定优于 Baseline，当前尚不能下结论。

不能确定的内容包括：

- v2 是否在 compositional / multi_evidence 两类题上具有统计稳定的优势；
- 更高 Context Recall 是否会被更低 Context Precision 抵消；
- 当前改进是否能泛化到未见过的问题和多文档知识库；
- RAGAS 分数变化中有多少来自系统差异，有多少来自 Judge 的随机性。

## 10. 实验局限

- 当前只有 24 道题，样本量不足以支持强统计结论；
- 知识库主要来自同一份标准，尚未验证跨文件、跨标准和版本冲突；
- 问题表达较规整，不完全符合企业用户真实提问方式；
- q14、q17、q19 等案例曾用于调试提示词，应视为 development set，不能再作为无偏的最终证明；
- Baseline、v1、v2 并非完全在同一时间窗口运行，延迟受网络和模型服务影响；
- 当前尚未完整记录 Token、调用次数和货币成本；
- 自动评分可能受参考答案长度、中文 claim 拆分和 Judge 模型影响。

## 11. 下一步

### Stage A：完成本轮闭环

1. 等待 `ragas_scores_v2.json` 全量评分完成；
2. 按题号把 Baseline 与 v2 结果配对；
3. 统计总体和分题型差值；
4. 检查提升最大、下降最大和评分异常的案例；
5. 补充人工 evidence coverage 与失败类型标签；
6. 把最终表格和结论更新到本文档。

### Stage B：冻结 v2，建立真正的保留测试集

1. 不再针对当前 24 道题继续反复调 Prompt；
2. 将已用于调试的题标记为 development set；
3. 新增 60～100 道经过人工检查的问题；
4. 至少覆盖 simple、multi-hop、comparison、aggregation、constraint-heavy；
5. 加入口语化、术语记错、条件缺失和自然企业提问；
6. 使用未参与调参的 held-out set 检验泛化能力。

### Stage C：扩展知识库与系统能力

1. 引入多份水利标准、项目资料和版本不同的文档；
2. 自动化 PDF / Word → 解析 → 清洗 → 分块 → 入库流程，减少对手工 MinerU 整理的依赖；
3. 根据真实 retrieval failure 再引入 Query Rewrite 或 Rerank；
4. 增加 Adaptive Routing，让简单题走 Baseline，复杂题才执行 Decomposition；
5. 当一次性拆解无法解决真正 multi-hop 时，再研究 Reasoning ↔ Retrieval 的迭代检索。

## 12. 复现实验

实验相关脚本位于 Agent 工程的 `evaluation/` 目录：

```text
evaluation/
├── question.json
├── run_experiment.py
├── evaluate_ragas.py
├── analyze_results.py
└── results/
```

典型执行顺序：

```powershell
python evaluation/run_experiment.py
python evaluation/evaluate_ragas.py
python evaluation/analyze_results.py
```

原始结果文件可能很大。提交 GitHub 时应优先保留问题集、实验代码、汇总表和少量代表性案例；包含完整 chunk 的大型原始 JSON 可以放在 Release、外部存储或通过脚本重新生成，避免仓库被运行产物淹没。

## 13. 待补充内容

- [ ] Decomposition v2 全量 RAGAS 结果；
- [ ] Baseline vs v2 的总体配对统计；
- [ ] 按题型的配对统计；
- [ ] 延迟、调用次数、Token 和成本表；
- [ ] 提升与退化案例各 3～5 个；
- [ ] 最终结论与下一轮实验决策。
