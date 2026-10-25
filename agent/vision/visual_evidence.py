"""把 RAGFlow 召回的视觉目录转换成可靠的视觉证据。

数据流：

RAGFlow chunk
→ 提取 asset_ref
→ 查找本地图片
→ 调用 VLM 核验
→ 返回结构化视觉证据

本模块不负责：
- 从 RAGFlow 检索；
- 修改 LangGraph State；
- 生成最终回答；
- 把图片返回给前端。
"""

from __future__ import annotations

import re
from typing import Any, Sequence, TypedDict

from vision.asset_store import (
    VisualAssetError,
    VisualAssetStore,
)
from vision.siliconflow_vlm import (
    SiliconFlowVLMError,
    call_vlm_json,
)

# text = """
# 【视觉资产ID】image_001
# 【视觉标题】水轮机结构图
# 【目录摘要】展示混流式水轮机的主要结构。
# """假如是上面那个样子的chunk呢就提取出来image_001
VISUAL_ASSET_REF_PATTERN = re.compile(
    # ([^\s【】]+)这里连续收集字符，直到遇到空白、【 或 】，并把收集到的内容记下来。
    r"【视觉资产ID】\s*([^\s【】]+)"
)

ALLOWED_VLM_STATUSES = {
    "answered",
    "ambiguous",
    "not_answerable",
    "unreadable",
    "not_relevant",
}

DEFAULT_MAX_VISUAL_REQUESTS = 2


class VisualEvidenceError(RuntimeError):
    """视觉证据提取或校验失败。"""


class VisualRequest(TypedDict):
    """一次等待视觉核验的请求。"""

    asset_ref: str
    question: str
    source_chunk: str


class VisualEvidence(TypedDict):
    """一次视觉核验的结构化结果。"""

    asset_ref: str
    question: str
    status: str
    image_relevant: bool
    answer: str
    observations: list[str]
    reason: str
    needs_human_review: bool
    accepted: bool
    source: dict[str, Any]
    model: str
    usage: dict[str, Any]
    trace_id: str
    error: str

# value：要整理的内容。Any 表示类型标注允许它是各种类型，可以像下面那样用
# _clean_text("一些文字")                 # 默认最多 2000 个字符
# _clean_text("一些文字", max_chars=100)  # 自己指定上限
def _clean_text(value: Any,*,max_chars: int = 2000,) -> str:
    """把任意值清理成长度受限的单行文字。"""

    if value is None:
        return ""

    # 这个是正则表达式模块提供的替换函数，大概是re.sub(匹配规则, 替换内容, 原始字符串)这样用
    # r"\s+"：匹配一个或多个连续的空白字符。
    cleaned = re.sub(r"\s+"," ",str(value),).strip()


    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip()

    return cleaned


def _clean_text_list(
    value: Any,
    *,
    max_items: int = 12,
    max_item_chars: int = 500,
) -> list[str]:
    """清理并去重模型返回的文字列表。"""

    if value is None:
        raw_items: list[Any] = []
    elif isinstance(
        value,
        list,
    ):
        raw_items = value
    else:
        raw_items = [value]

    cleaned_items: list[str] = []
    seen: set[str] = set()

    for raw_item in raw_items:
        cleaned = _clean_text(
            raw_item,
            max_chars=max_item_chars,
        )

        if not cleaned:
            continue

        comparison_key = (
            cleaned.casefold()
        )

        if comparison_key in seen:
            continue

        seen.add(
            comparison_key
        )

        cleaned_items.append(
            cleaned
        )

        if (
            len(cleaned_items)
            >= max_items
        ):
            break

    return cleaned_items


def _to_bool(
    value: Any,
    *,
    default: bool,
) -> bool:
    """把模型返回值安全转换成布尔值。"""

    if isinstance(
        value,
        bool,
    ):
        return value

    if isinstance(
        value,
        int,
    ):
        if value == 1:
            return True

        if value == 0:
            return False

    cleaned = str(
        value
        or ""
    ).strip().lower()

    if cleaned in {
        "true",
        "yes",
        "1",
    }:
        return True

    if cleaned in {
        "false",
        "no",
        "0",
    }:
        return False

    return default


def extract_visual_requests(
    chunk_texts: Sequence[str] | str,
    *,
    question: str,
) -> list[VisualRequest]:
    """从实际召回的 chunks 中提取视觉资产请求。

    这里只处理 RAGFlow 真正召回并带有
    【视觉资产ID】标记的 chunk。
    """

    # 这里主要是去掉两端空白同时将长度限制在4000个字符以内，这里主要也是防御性编程
    # 比如磷化底漆作为下层涂料时，\n氯化橡胶能否作为上层涂料？
    # 变成下面"磷化底漆作为下层涂料时， 氯化橡胶能否作为上层涂料？"
    cleaned_question = _clean_text(question,max_chars=4000,)

    if not cleaned_question:
        raise VisualEvidenceError("视觉核验问题不能为空。")

    # 经过rag返回的取回多个chunk通常就是一个字符串列表，或者单独一个字符串
    # 然后呢这里处理一下不管是字符串也好字符串列表也好全给弄成字符串列表的样子这样就能保证下面的驶入是list[str]
    if isinstance(chunk_texts,str,):# 判断这个text是不是字符串
        source_chunks = [chunk_texts]# 把输入统一成文字列表，这里不能list不然就变成一个个字符了
    else:
        source_chunks = list(chunk_texts)

    # 保存最后要返回的视觉请求记录。这里是普通列表，不是发送 HTTP 的那个 requests 库。
    requests: list[VisualRequest] = []

    # 记录已经登记过的任务，用来去重。
    seen: set[tuple[str, str]] = set()

    """
    {
    "asset_ref": "某张图片的编号",
    "question": "需要用这张图核验的问题",
    "source_chunk": "发现这个编号的那段资料",
    },这是最终希望得到的样子下面所有的循环清理处理上面的都是为了得到类似这样的记录
    """
    # 逐个检查上面清理过后得到的rag返回的chunk
    for raw_chunk in source_chunks:
        source_chunk = str(raw_chunk or "").strip()

        if not source_chunk:
            continue
        # 外层循环：一段一段地检查 chunks。
        # 内层循环：一段 chunk 里面也可能出现多个图片编号，所以你这里是对每个chunk再处理
        for match in (VISUAL_ASSET_REF_PATTERN.finditer(source_chunk)):
            # group() 是 Python 正则表达式 Match 对象的方法，用于获取正则匹配到的内容。
            # group(0)：获取正则匹配到的完整内容。
            # group(1)：获取正则表达式中第一个捕获括号 () 匹配到的内容。如果有多个捕获组就接着往下序号
            asset_ref = (match.group(1).strip().rstrip("，。；;,.、"))
            # asset_ref保存图片编号用来找到对应的本地图片
            if not asset_ref:
                continue
            # (图片编号, 核验问题)把这两个内容放到一个元组
            # 因为一个读图任务可以理解为：用哪张图片，回答哪个问题。casefold是大小写统一
            comparison_key = (asset_ref,cleaned_question.casefold(),)

            if comparison_key in seen:
                continue

            seen.add(comparison_key)

            requests.append({
                "asset_ref": asset_ref,
                "question": (cleaned_question),
                "source_chunk": (source_chunk[:12000]),
            })

    return requests

# 为本次读图任务生成提示词的函数：告诉 VLM“核验什么问题、按什么规则看图、用什么格式回答”。
def _build_visual_prompt(
    request: VisualRequest,
    source: dict[str, Any],
) -> str:
    """生成一次严格的视觉核验提示词。"""

    source_chunk = (
        request["source_chunk"][
            :6000
        ]
    )

    return f"""
你是一名工程规范视觉证据核验员。

请只依据当前提供的图片，
核验它是否能够回答用户问题。

用户问题：
{request["question"]}

图片元数据：
- 视觉资产编号：{request["asset_ref"]}
- 来源文件：{source.get("source_file") or "未知"}
- PDF页码：{source.get("page_number") or "未知"}
- 资产类型：{source.get("asset_type") or "未知"}

下面是 RAGFlow 用于找到图片的检索目录。
它不是技术结论，也不能代替原图。
不要直接照抄目录中的描述来回答：

--- 检索目录开始 ---
{source_chunk}
--- 检索目录结束 ---

严格要求：

1. 只能使用图片中真实可见的信息；
2. 不得使用外部知识补充缺失内容；
3. 不得根据检索目录猜测单元格答案；
4. 表格问题必须确认行、列、交叉位置和图例；
5. 如果问题方向不明确，应返回 ambiguous；
6. 如果图片不能回答问题，应返回 not_answerable；
7. 如果图片模糊或无法可靠辨认，应返回 unreadable；
8. 如果图片与问题无关，应返回 not_relevant；
9. 只有能够可靠回答时，才返回 answered；
10. 不要返回置信度分数；
11. 只返回 JSON，不要使用 Markdown 代码块。

JSON 格式必须为：

{{
  "status": "answered | ambiguous | not_answerable | unreadable | not_relevant",
  "image_relevant": true,
  "answer": "仅在 status 为 answered 时填写简短结论，否则为 null",
  "observations": [
    "从图片中直接观察到的证据"
  ],
  "reason": "说明为什么能够回答或为什么不能回答",
  "needs_human_review": false
}}
""".strip()

# 把 VLM 返回的结果字典整理好，并检查这份结果是否允许采用。
def _normalize_vlm_result(
    raw_result: dict[str, Any],
) -> dict[str, Any]:
    """校验并清理 VLM 返回结果。"""

    status = _clean_text(
        raw_result.get(
            "status"
        ),
        max_chars=50,
    ).lower()

    status_aliases = {
        "answerable": "answered",
        "not-answerable": (
            "not_answerable"
        ),
        "not answerable": (
            "not_answerable"
        ),
        "irrelevant": (
            "not_relevant"
        ),
        "not-relevant": (
            "not_relevant"
        ),
    }

    status = status_aliases.get(
        status,
        status,
    )

    if (
        status
        not in ALLOWED_VLM_STATUSES
    ):
        raise VisualEvidenceError(
            "VLM 返回了不合法的 status："
            f"{status or '空'}"
        )

    image_relevant = _to_bool(
        raw_result.get(
            "image_relevant"
        ),
        default=False,
    )

    answer = _clean_text(
        raw_result.get(
            "answer"
        ),
        max_chars=2000,
    )

    observations = (
        _clean_text_list(
            raw_result.get(
                "observations"
            )
        )
    )

    reason = _clean_text(
        raw_result.get(
            "reason"
        ),
        max_chars=2000,
    )

    needs_human_review = _to_bool(
        raw_result.get(
            "needs_human_review"
        ),
        default=True,
    )

    if (
        status == "answered"
        and not answer
    ):
        status = "ambiguous"
        needs_human_review = True

        if not reason:
            reason = (
                "模型将状态标记为 answered，"
                "但没有返回可用结论。"
            )

    if status != "answered":
        # 非确定状态下不把模型的猜测传给最终生成节点。
        answer = ""

    accepted = (
        status == "answered"
        and image_relevant
        and bool(answer)
        and not needs_human_review
    )

    return {
        "status": status,
        "image_relevant": (
            image_relevant
        ),
        "answer": answer,
        "observations": observations,
        "reason": reason,
        "needs_human_review": (
            needs_human_review
        ),
        "accepted": accepted,
    }


def _build_unaccepted_evidence(
    *,
    request: VisualRequest,
    status: str,
    reason: str,
    error: str = "",
    source: dict[str, Any] | None = None,
) -> VisualEvidence:
    """构造未通过视觉核验的安全结果。"""

    return {
        "asset_ref": (
            request["asset_ref"]
        ),
        "question": (
            request["question"]
        ),
        "status": status,
        "image_relevant": False,
        "answer": "",
        "observations": [],
        "reason": _clean_text(
            reason,
            max_chars=2000,
        ),
        "needs_human_review": True,
        "accepted": False,
        "source": (
            dict(source)
            if source
            else {}
        ),
        "model": "",
        "usage": {},
        "trace_id": "",
        "error": _clean_text(
            error,
            max_chars=2000,
        ),
    }

# 负责执行读图任务找到本地图片调用VLM，再把结果整理撑结构化的视觉证据
# 任务 → 找图 → 调 VLM → 整理结果 → 返回证据。
def verify_visual_requests(
    # # extract_visual_requests返回的请求集合
    visual_requests: Sequence[VisualRequest],
    *,
    # 本轮最多核验几个任务，作用是控制处理数量，避免一次召回很多图片，就全部送去核验。
    max_requests: int = (DEFAULT_MAX_VISUAL_REQUESTS),
    # 负责查找本地图片的对象，根据图片编号查找本地资产的工具对象。
    asset_store: (VisualAssetStore | None) = None,
) -> list[VisualEvidence]:
    """解析本地图片并调用 VLM 生成视觉证据。"""

    if max_requests < 1:
        raise ValueError(
            "max_requests 必须大于等于 1。"
        )

    # 决定用哪个图片查找工具，就当作一份已经配置好的“查图工具”，它记住了要去哪个目录找图片
    store = (asset_store or VisualAssetStore())

    # 保存去重后的完整任务
    unique_requests: list[VisualRequest] = []

    # 只记录哪些任务已经出现过
    seen: set[tuple[str, str]] = set()
    """
    visual_requests = [
    {
        "asset_ref": "sl105-2007-siliconflow-v1::page-0029-table-01",
        "question": "磷化底漆作为下层涂料时，氯化橡胶类涂料能否作为上层涂料？",
        "source_chunk": "这里保存召回的表C-1目录chunk原文，包括标题、资产ID、摘要等。",
    }
]大概长这样，下面这一段其实和上面extra的那个是一个东西但是考虑到可能这些方法被其他的地方调用不一定
连在一起所以就弄了两次
    """
    for request in visual_requests:
        asset_ref = _clean_text(request.get("asset_ref"),max_chars=500,)

        question = _clean_text(request.get("question"),max_chars=4000,)

        source_chunk = str(request.get("source_chunk") or "").strip()

        if (not asset_ref or not question):
            continue

        comparison_key = (asset_ref,question.casefold(),)

        if comparison_key in seen:
            continue

        seen.add(comparison_key)


        unique_requests.append({
            "asset_ref": asset_ref,
            "question": question,
            "source_chunk": (
                source_chunk[
                    :12000
                ]
            ),
        })

    # 用来保存后面的视觉核验结果。
    evidences: list[VisualEvidence] = []

    for index, request in enumerate(unique_requests,start=1,):
        # 读图任务超过本轮数量上限了，就不再核验，但要留下一条“尚未核验”的记录。
        """
        {
        "asset_ref": "doc-a::image-03",
        "question": "这两种涂料能否配套？",
        "status": "skipped_limit",
        "accepted": False,
        "reason": "本轮视觉资产数量超过限制 2，该图片尚未核验。",
        } 大概长这样
        """
        if index > max_requests:
            evidences.append(
                # 负责生成一份未被采用的结果记录
                _build_unaccepted_evidence(
                    request=request,
                    status="skipped_limit",
                    reason=(
                        "本轮视觉资产数量超过"
                        f"限制 {max_requests}，"
                        "该图片尚未核验。"
                    ),
                )
            )

            continue
        # 用来保存当前图片的来源信息。
        source: dict[str, Any] = {}

        try:
            """
            返回的 asset 是一个 VisualAsset 对象，里面有：
            asset.file_path    # 本地图片路径
            asset.page_number  # PDF 页码
            asset.asset_ref    # 图片编号
            """
            asset = store.resolve(# 根据编号找到图片资产
                request["asset_ref"]
            )
            # 把来源信息整理成字典
            source = (
                asset.to_public_dict()
            )
            # 用任务和来源信息，生成提示词
            prompt = (
                _build_visual_prompt(
                    request,
                    source,
                )
            )
            """
            读取本地图片
            → 把图片和提示词组成请求
            → 请求视觉模型
            → 取得模型返回的文字
            → 把文字中的 JSON 解析成 Python 字典
            → 连同模型名、用量等信息一起返回，
            得到的结果是一个结果对象，可以像下面那样调用来得到一些相关信息
            vlm_result.data       # 模型回答解析成的字典
            vlm_result.raw_text   # 模型原始回答文字
            vlm_result.model      # 模型名称
            vlm_result.usage      # token 用量
            vlm_result.trace_id   # 请求追踪编号
            """
            vlm_result = (
                call_vlm_json(
                    image_paths=(
                        asset.file_path# 让模型看哪张图。
                    ),
                    prompt=prompt,
                    system_prompt=(# 调用的规则
                        "你只能根据提供的图片"
                        "提取工程规范视觉证据。"
                        "看不清或无法确认时，"
                        "必须拒绝猜测。"
                    ),
                    detail="high",# 指定较高的图片处理细节。
                    temperature=0.0,
                    max_tokens=1200,
                    max_attempts=3,
                )
            )

            # 把模型返回的字典整理成统一格式，再按照代码规则判断这份结果能不能采用。
            normalized = _normalize_vlm_result(vlm_result.data)

            evidences.append({
                "asset_ref": (
                    request["asset_ref"]
                ),
                "question": (
                    request["question"]
                ),
                "status": (
                    normalized["status"]
                ),
                "image_relevant": (
                    normalized[
                        "image_relevant"
                    ]
                ),
                "answer": (
                    normalized["answer"]
                ),
                "observations": (
                    normalized[
                        "observations"
                    ]
                ),
                "reason": (
                    normalized["reason"]
                ),
                "needs_human_review": (
                    normalized[
                        "needs_human_review"
                    ]
                ),
                "accepted": (
                    normalized["accepted"]
                ),
                "source": source,
                "model": (
                    vlm_result.model
                ),
                "usage": (
                    vlm_result.usage
                ),
                "trace_id": (
                    vlm_result.trace_id
                ),
                "error": "",
            })

        except (
            VisualAssetError,
            SiliconFlowVLMError,
            VisualEvidenceError,
            OSError,
        ) as error:
            evidences.append(
                _build_unaccepted_evidence(
                    request=request,
                    status="error",
                    reason=(
                        "视觉资产未能完成可靠核验。"
                    ),
                    error=(
                        f"{type(error).__name__}: "
                        f"{error}"
                    ),
                    source=source,
                )
            )

    return evidences

# 把结构化结果转换成最终生成模型能使用的文字材料。
"""
大概整理成这样
【视觉核验证据】
视觉结论：可以
直接观察：目标单元格为○，图例说明○表示可。
来源文件：……
PDF页码：29
"""
# evidences里面有图片编号、核验问题。VLM 的结论、观察、理由。是否采用这份结果。
# 来源文件、PDF 页码、图片相对路径等信息。
# 模型名称、用量、错误信息等。
def format_visual_evidence_text(evidences: Sequence[VisualEvidence],) -> str:
    """把结构化视觉结果转换成最终模型可读的证据文字。"""

    # 把读图结果整理成文字材料
    sections: list[str] = []

    for evidence in evidences:
        asset_ref = str(evidence.get("asset_ref") or "")

        question = str(evidence.get("question") or "")

        source = (evidence.get("source") or {})

        source_file = str(source.get("source_file") or "")

        page_number = (source.get("page_number"))

        if evidence.get("accepted"):
            observations = (evidence.get("observations") or [])

            texts = []

            for item in observations:
                if str(item).strip():  # 不是空字符串、不是纯空白
                    texts.append(str(item))  # 保留这条文字

            observation_text = "；".join(texts)

            if not observation_text:
                observation_text = "无补充观察"

            section = (
                "【视觉核验证据】\n"
                f"视觉资产ID：{asset_ref}\n"
                f"核验问题：{question}\n"
                f"视觉结论："
                f"{evidence.get('answer') or ''}\n"
                f"直接观察：{observation_text}\n"
                f"核验理由："
                f"{evidence.get('reason') or ''}\n"
                f"来源文件：{source_file}\n"
                f"PDF页码：{page_number or '未知'}"
            )

        else:
            failure_reason = str(evidence.get("error")
                or evidence.get(
                    "reason"
                )
                or "未能完成视觉核验"
            )

            section = (
                "【视觉核验未完成】\n"
                f"视觉资产ID：{asset_ref}\n"
                f"核验问题：{question}\n"
                f"状态："
                f"{evidence.get('status') or '未知'}\n"
                f"原因：{failure_reason}\n"
                "限制：不得根据视觉目录或模型常识"
                "猜测图片中的技术结论。"
            )

        sections.append(
            section
        )

    return "\n\n".join(
        sections
    ).strip()

# 把提取图片请求、读取图片核验、整理证据文字打包成一次函数调用。
def run_visual_evidence(
    # 这里不是传 RAGFlow 那些带分数、文档 ID 的原始字典，而是已提取出来的文字。
    chunk_texts: Sequence[str] | str,# ["第一块资料", "第二块资料"]，也可以是一块资料
    *,
    # 本次要核验的用户问题。没有默认值，所以必须提供。
    question: str,
    # 最多核验多少个视觉请求。它有默认值，所以可以不填；当前常量值是 2。
    max_requests: int = (
        DEFAULT_MAX_VISUAL_REQUESTS
    ),
) -> tuple[list[VisualRequest],list[VisualEvidence],str,]:
    """完成提取、图片核验和证据格式化。"""

    visual_requests = (
        extract_visual_requests(
            chunk_texts,
            question=question,
        )
    )

    if not visual_requests:
        return [], [], ""

    visual_evidences = (
        verify_visual_requests(
            visual_requests,
            max_requests=max_requests,
        )
    )

    visual_evidence_text = (
        format_visual_evidence_text(
            visual_evidences
        )
    )

    return (
        visual_requests,
        visual_evidences,
        visual_evidence_text,
    )