"""
从已有分析结果中筛选需要人工复核的典型案例。

主要功能：
1. 读取 paired_comparison.csv 和 analysis_summary.json；
2. 排除 atomic 题，只关注 compositional / multi_evidence 等复杂题；
3. 找出事实正确性明显上升的案例；
4. 找出事实正确性和 Context Recall 同时下降的案例；
5. 打印流程失败的题目，供后续人工检查。

本脚本只读取分析结果，不修改原始实验数据。
"""
import csv
import json
from pathlib import Path

folder = Path(__file__).resolve().parent / "results" / "analysis"
# 用 UTF-8 读取，但如果文件开头带了 BOM，就自动把 BOM 吃掉。
# 有些 CSV，尤其是 Excel 导出来的 UTF-8 CSV，开头可能会藏一个特殊标记 BOM。
# newline = ""是用来处理换行符的不同系统的不一样
with (folder / "paired_comparison.csv").open(
    encoding="utf-8-sig", newline=""
) as file:
    rows = [r for r in csv.DictReader(file) if r["type"] != "atomic"]

with (folder / "analysis_summary.json").open(encoding="utf-8") as file:
    summary = json.load(file)
# 从 CSV 的某一行中，取出指定指标的差值，并转换成数字，不然的话csv读出来默认是字符串
def delta(row, metric):
    return float(row[f"delta_{metric}"])

# title：这一组结果的标题。
# selected：筛选出来的若干行实验数据。
def show(title, selected):
    print(f"\n{title}")
    for row in selected:
        print(
            f'{row["id"]}：事实分变化 {delta(row, "factual_correctness"):+.2f}，'
            f'证据召回变化 {delta(row, "context_recall"):+.2f}'
        )
        print(f'  {row["question"]}')

improved = sorted(
    [r for r in rows if delta(r, "factual_correctness") > 0.05],
    key=lambda r: delta(r, "factual_correctness"),
    reverse=True,
)[:2]

worse = sorted(
    [r for r in rows
     if delta(r, "factual_correctness") < -0.05
     and delta(r, "context_recall") < -0.01],
    key=lambda r: delta(r, "factual_correctness"),
)[:3]

show("评分上升候选（仍需核对答案）", improved)
show("事实分与证据召回同时下降", worse)

print("\n流程失败")
for item in summary["flow_failures"]:
    print(f'{item["id"]}：{item["status"]}，{item["reason"]}')