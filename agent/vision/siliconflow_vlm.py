"""SiliconFlow 多模态模型的通用调用模块。

这个模块负责：

1. 读取本地图片；
2. 将图片转换为 Base64 Data URI；
3. 调用 SiliconFlow 的 chat/completions 接口；
4. 支持单图或少量多图输入；
5. 返回普通文本结果或结构化 JSON 结果；
6. 对临时网络错误和服务错误进行有限重试；
7. 保留模型、Token 用量和 trace_id，方便排查问题。

这个模块不负责：

- 决定应该使用哪张图片；
- 从 RAGFlow 检索 chunk；
- 生成视觉目录；
- 修改 LangGraph State；
- 将图片返回给前端。
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import requests
from dotenv import load_dotenv


# 当前项目根目录：
# D:\magic_conch\magic_conch_agent
PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

# 加载项目根目录中的 .env。
load_dotenv(
    PROJECT_ROOT / ".env"
)

# 当前允许传给 VLM 的图片格式。
SUPPORTED_IMAGE_MIME_TYPES = {
    "image/png",
    "image/jpeg",
    "image/webp",
}

# 防止误把特别大的图片直接转成 Base64。
MAX_IMAGE_BYTES = (
    15
    * 1024
    * 1024
)

# 第一版最多允许一次发送的图片数量。
MAX_IMAGES_PER_REQUEST = 4

# 这些状态通常属于临时错误，可以有限重试。
RETRYABLE_HTTP_STATUS_CODES = {
    429,
    500,
    502,
    503,
    504,
}


class SiliconFlowVLMError(RuntimeError):
    """SiliconFlow VLM 调用或结果解析失败。"""

# 保存尚未解析的回答文字
@dataclass(frozen=True)
class VLMTextResult:
    """一次普通 VLM 文本返回。"""

    text: str
    model: str
    usage: dict[str, Any]
    trace_id: str
    finish_reason: str

# 保存解析后的字典，同时保留原文
@dataclass(frozen=True)
class VLMJSONResult:
    """一次已经解析为 JSON 对象的 VLM 返回。"""

    data: dict[str, Any]
    raw_text: str
    model: str
    usage: dict[str, Any]
    trace_id: str
    finish_reason: str

# Key 表明“以谁的身份调用”，Base URL 决定“去哪里调用”，Model 决定“调用哪个模型”。返回的就是这哥仨
def _read_config() -> tuple[str, str, str]:
    """读取 VLM 所需的 Key、地址和模型名称。

    第一版允许复用现有 LLM 配置：

    VLM_API_KEY -> LLM_API_KEY
    VLM_BASE_URL -> LLM_BASE_URL

    模型必须单独通过 VLM_MODEL 指定。
    """

    # 优先使用 VLM 的 Key，未配置时复用 LLM 的 Key，从env读取
    api_key = (
        os.getenv("VLM_API_KEY", "").strip()
        or os.getenv("LLM_API_KEY", "").strip()
    )

    # 地址优先级：VLM 配置 → LLM 配置 → 默认地址
    # 最后去掉地址末尾的斜杠，方便后续拼接接口路径
    base_url = (
        os.getenv("VLM_BASE_URL", "").strip()
        or os.getenv("LLM_BASE_URL", "").strip()
        or "https://api.siliconflow.cn/v1"
    ).rstrip("/")

    # 模型名称必须单独配置
    model = os.getenv("VLM_MODEL", "").strip()

    # 检查必要配置
    if not api_key:
        raise SiliconFlowVLMError(
            "没有读取到 VLM_API_KEY 或 LLM_API_KEY，请检查项目根目录中的 .env。"
        )

    if not model:
        raise SiliconFlowVLMError(
            "没有读取到 VLM_MODEL，请检查项目根目录中的 .env。"
        )

    return api_key, base_url, model


def image_to_data_uri(
    image_path: str | Path,
) -> str:
    """把本地图片转换成 Base64 Data URI。"""

    resolved_path = Path(
        image_path
    ).expanduser().resolve()

    if not resolved_path.is_file():
        raise SiliconFlowVLMError(
            "没有找到需要发送给 VLM 的图片："
            f"{resolved_path}"
        )

    file_size = (
        resolved_path.stat().st_size
    )

    if file_size <= 0:
        raise SiliconFlowVLMError(
            "图片文件为空："
            f"{resolved_path}"
        )

    if file_size > MAX_IMAGE_BYTES:
        raise SiliconFlowVLMError(
            "图片文件过大："
            f"{resolved_path}\n"
            f"当前大小：{file_size} 字节；"
            f"允许的最大大小：{MAX_IMAGE_BYTES} 字节。"
        )

    mime_type = (
        mimetypes.guess_type(
            resolved_path.name
        )[0]
        or ""
    )

    if (
        mime_type
        not in SUPPORTED_IMAGE_MIME_TYPES
    ):
        raise SiliconFlowVLMError(
            "暂不支持该图片格式："
            f"{mime_type or resolved_path.suffix}"
        )

    try:
        image_bytes = (
            resolved_path.read_bytes()
        )
    except OSError as error:
        raise SiliconFlowVLMError(
            "读取图片失败："
            f"{resolved_path}\n"
            f"{error}"
        ) from error

    encoded_image = base64.b64encode(
        image_bytes
    ).decode("ascii")

    return (
        f"data:{mime_type};base64,"
        f"{encoded_image}"
    )


def _normalize_image_paths(
    image_paths: (
        Sequence[str | Path]
        | str
        | Path
    ),
) -> list[Path]:
    """统一处理单张或多张图片参数。"""

    if isinstance(
        image_paths,
        (str, Path),
    ):
        normalized_paths = [
            Path(image_paths)
        ]
    else:
        normalized_paths = [
            Path(path)
            for path in image_paths
        ]

    if not normalized_paths:
        raise SiliconFlowVLMError(
            "至少需要提供一张图片。"
        )

    if (
        len(normalized_paths)
        > MAX_IMAGES_PER_REQUEST
    ):
        raise SiliconFlowVLMError(
            "一次发送的图片过多："
            f"{len(normalized_paths)} 张；"
            f"当前最多允许 "
            f"{MAX_IMAGES_PER_REQUEST} 张。"
        )

    return normalized_paths


def _extract_trace_id(
    response: requests.Response,
) -> str:
    """从响应头中提取 SiliconFlow 请求追踪编号。"""

    return (
        response.headers.get(
            "x-siliconcloud-trace-id",
            "",
        )
        or response.headers.get(
            "x-trace-id",
            "",
        )
        or response.headers.get(
            "X-Trace-Id",
            "",
        )
    ).strip()


def _truncate_text(
    text: str,
    max_chars: int = 3000,
) -> str:
    """限制错误信息长度，避免控制台被超长响应刷屏。"""

    if len(text) <= max_chars:
        return text

    return (
        text[:max_chars]
        + "\n……响应内容已截断……"
    )


def _send_request_with_retry(
    *,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    max_attempts: int,
    connect_timeout_seconds: int,
    read_timeout_seconds: int,
) -> requests.Response:
    """发送请求，并对临时错误进行有限重试。"""

    if max_attempts < 1:
        raise ValueError(
            "max_attempts 必须至少为 1。"
        )

    last_network_error: (
        requests.RequestException
        | None
    ) = None

    for attempt in range(
        1,
        max_attempts + 1,
    ):
        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=(
                    connect_timeout_seconds,
                    read_timeout_seconds,
                ),
            )
        except requests.RequestException as error:
            last_network_error = error

            if attempt >= max_attempts:
                raise SiliconFlowVLMError(
                    "VLM 网络请求失败，"
                    f"已经尝试 {attempt} 次："
                    f"{error}"
                ) from error

            wait_seconds = min(
                2 ** (attempt - 1),
                4,
            )

            print(
                "[VLM] 网络请求失败，"
                f"{wait_seconds} 秒后进行"
                f"第 {attempt + 1} 次尝试："
                f"{error}"
            )

            time.sleep(
                wait_seconds
            )

            continue

        if response.ok:
            return response

        trace_id = _extract_trace_id(
            response
        )

        should_retry = (
            response.status_code
            in RETRYABLE_HTTP_STATUS_CODES
            and attempt < max_attempts
        )

        if should_retry:
            wait_seconds = min(
                2 ** (attempt - 1),
                4,
            )

            print(
                "[VLM] 接口暂时失败："
                f"HTTP {response.status_code}，"
                f"{wait_seconds} 秒后进行"
                f"第 {attempt + 1} 次尝试。"
            )

            if trace_id:
                print(
                    "[VLM] Trace ID："
                    f"{trace_id}"
                )

            time.sleep(
                wait_seconds
            )

            continue

        error_body = _truncate_text(
            response.text
        )

        trace_message = (
            f"\nTrace ID：{trace_id}"
            if trace_id
            else ""
        )

        raise SiliconFlowVLMError(
            "VLM 接口返回错误："
            f"HTTP {response.status_code}"
            f"{trace_message}\n"
            f"{error_body}"
        )

    if last_network_error is not None:
        raise SiliconFlowVLMError(
            "VLM 网络请求失败："
            f"{last_network_error}"
        ) from last_network_error

    raise SiliconFlowVLMError(
        "VLM 请求失败，但没有取得具体错误信息。"
    )


def _content_to_text(
    content: Any,
) -> str:
    """兼容字符串或内容块数组形式的模型回答。"""

    if isinstance(
        content,
        str,
    ):
        return content.strip()

    if isinstance(
        content,
        list,
    ):
        text_parts: list[str] = []

        for block in content:
            if isinstance(
                block,
                str,
            ):
                if block.strip():
                    text_parts.append(
                        block.strip()
                    )

                continue

            if not isinstance(
                block,
                dict,
            ):
                continue

            block_text = block.get(
                "text"
            )

            if isinstance(
                block_text,
                str,
            ) and block_text.strip():
                text_parts.append(
                    block_text.strip()
                )

        return "\n".join(
            text_parts
        ).strip()

    return str(
        content or ""
    ).strip()


def call_vlm_text(
        # 后面的参数都必须通过“参数名=值”的方式传入
        *,
        # 必填：本地图片路径。
        # 可以传单个字符串或 Path，也可以传多个路径组成的列表、元组。
        # 函数内部会读取图片内容，并不是仅把本地地址发给模型。
        image_paths: Sequence[str | Path] | str | Path,
        # 必填：用户任务指令，通常包含问题、核验要求和 JSON 输出格式要求
        prompt: str,
        # 可选：系统级指令，例如“只能根据图片回答，看不清时不要猜测”。
        # 为空时，不添加 system 消息。
        system_prompt: str = "",
        # 图片处理细节选项，当前代码支持 "high" 和 "low"。
        # 具体处理效果取决于接口和模型，不保证 high 一定回答正确。
        detail: str = "high",
        # 控制生成随机性的参数；0 用于减少随机变化，不代表绝对确定或正确
        temperature: float = 0.0,
        # 模型最多生成的输出 token 数，不是汉字数，也不是输入长度限制
        max_tokens: int = 1200,
        # 最大请求尝试次数，包含首次请求。
        # 默认 2 表示首次失败且符合重试条件时，最多再试一次。
        max_attempts: int = 2,
        # 建立网络连接的超时时间，单位为秒
        connect_timeout_seconds: int = 10,
        # 读取响应时等待数据的超时时间，单位为秒。
        # 不是整个函数的总运行时间上限。
        read_timeout_seconds: int = 180,
) -> VLMTextResult:
    """发送图片和文字，并返回普通文本结果。
    参数说明：
    image_paths:
        一张图片路径，或少量图片路径列表。
    prompt:
        和图片一起发送给模型的用户指令。
    system_prompt:
        可选的系统指令。
    detail:
        high 适合密集表格和公式；
        low 适合普通场景和低成本预览。
    temperature:
        规范核验建议使用 0。
    max_tokens:
        模型最多生成多少文本 Token。
    max_attempts:
        包含首次请求在内的最大尝试次数。
    """

    # 1. 检查输入参数
    cleaned_prompt = str(prompt or "").strip()

    if not cleaned_prompt:
        raise SiliconFlowVLMError("VLM prompt 不能为空。")

    if detail not in {"low", "high"}:
        raise SiliconFlowVLMError("detail 只能是 low 或 high。")

    if max_tokens <= 0:
        raise SiliconFlowVLMError("max_tokens 必须大于 0。")

    # 2. 读取配置，将单张或多张图片路径统一整理
    api_key, base_url, model = _read_config()
    # 这里把单张或多张图片路径统一整理成list
    normalized_paths = _normalize_image_paths(image_paths)

    # 3. 组装用户消息中的图片和文字
    user_content: list[dict[str, Any]] = []

    for image_path in normalized_paths:
        user_content.append({
            "type": "image_url",
            "image_url": {
                "url": image_to_data_uri(image_path),# 这里是把他弄成base64
                "detail": detail,
            },
        })

    user_content.append({
        "type": "text",
        "text": cleaned_prompt,
    })

    # 4. 组合消息：可选的系统指令，以及用户图文消息
    messages: list[dict[str, Any]] = []

    cleaned_system_prompt = str(system_prompt or "").strip()

    if cleaned_system_prompt:
        messages.append({
            "role": "system",
            "content": cleaned_system_prompt,
        })

    messages.append({
        "role": "user",
        "content": user_content,
    })

    # 5. 组装请求体，发送请求
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    # _send_request_with_retry发送post请求
    # 这里记住是返回一个response对象里面是由很多下面这些东西组成的
    # response.status_code  # 200，HTTP 请求成功
    # response.headers      # 响应头，可能包含请求追踪编号
    # response.text         # 响应正文，字符串
    # response.json()       # 把响应正文解析成 Python 字典
    response = _send_request_with_retry(
        url=f"{base_url}/chat/completions",# 请求发到哪里
        headers={ # 账号鉴权、说明请求内容采用 JSON。
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        payload=payload,# 调用哪个模型、发送哪些消息、使用哪些生成参数。
        max_attempts=max_attempts,
        connect_timeout_seconds=connect_timeout_seconds,
        read_timeout_seconds=read_timeout_seconds,
    )

    # 6. 获取请求追踪编号，解析接口返回的 JSON，这个可以方便找到比如一些错误或者什么问题
    trace_id = _extract_trace_id(response)

    try:
        """
        整个json大概长这样{
            "model": "Qwen/Qwen3-VL-32B-Instruct",
        
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": '{"status": "answered", "answer": "模型给出的结论"}',
                    },
                    "finish_reason": "stop",
                }
            ],
        
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 200,
                "total_tokens": 1200,
            },
        }
        """
        response_data = response.json()
    except ValueError as error:
        raise SiliconFlowVLMError(
            f"VLM 接口返回的不是合法 JSON：\n{_truncate_text(response.text)}"
        ) from error

    # 7. 从接口响应中提取模型回答
    try:
        first_choice = response_data["choices"][0]
        message = first_choice["message"]
        raw_content = message["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise SiliconFlowVLMError(
            "VLM 返回结构中没有找到回答内容：\n"
            f"{_truncate_text(json.dumps(response_data, ensure_ascii=False))}"
        ) from error

    result_text = _content_to_text(raw_content)

    if not result_text:
        raise SiliconFlowVLMError("VLM 返回了空回答。")

    # 8. 整理附加信息，供后面的 VLMTextResult 使用
    usage = response_data.get("usage")

    if not isinstance(usage, dict):
        usage = {}

    response_model = str(response_data.get("model") or model)
    finish_reason = str(first_choice.get("finish_reason") or "")

    return VLMTextResult(
        text=result_text,
        model=response_model,
        usage=usage,
        trace_id=trace_id,
        finish_reason=finish_reason,
    )


def clean_json_text(
    raw_text: str,
) -> str:
    """清理模型可能附加的 Markdown JSON 代码块。"""

    cleaned = str(
        raw_text or ""
    ).strip()

    cleaned = re.sub(
        r"^```(?:json)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )

    cleaned = re.sub(
        r"\s*```$",
        "",
        cleaned,
    )

    json_start = cleaned.find(
        "{"
    )

    json_end = cleaned.rfind(
        "}"
    )

    if (
        json_start >= 0
        and json_end > json_start
    ):
        cleaned = cleaned[
            json_start : json_end + 1
        ]

    return cleaned.strip()


def parse_json_object(
    raw_text: str,
) -> dict[str, Any]:
    """把模型文字回答解析成 JSON 对象。"""

    cleaned = clean_json_text(
        raw_text
    )

    try:
        parsed = json.loads(
            cleaned
        )
    except json.JSONDecodeError as error:
        raise SiliconFlowVLMError(
            "VLM 回答无法解析为 JSON 对象："
            f"\n{_truncate_text(raw_text)}"
        ) from error

    if not isinstance(
        parsed,
        dict,
    ):
        raise SiliconFlowVLMError(
            "VLM 回答虽然是合法 JSON，"
            "但顶层不是 JSON 对象。"
        )

    return parsed


def call_vlm_json(
        # 后面的参数都必须通过“参数名=值”的方式传入
        *,
        # 必填：本地图片路径。
        # 可以传单个字符串或 Path，也可以传多个路径组成的列表、元组。
        # 函数内部会读取图片内容，并不是仅把本地地址发给模型。
        image_paths: Sequence[str | Path] | str | Path,
        # 必填：用户任务指令，通常包含问题、核验要求和 JSON 输出格式要求
        prompt: str,
        # 可选：系统级指令，例如“只能根据图片回答，看不清时不要猜测”。
        # 为空时，不添加 system 消息。
        system_prompt: str = "",
        # 图片处理细节选项，当前代码支持 "high" 和 "low"。
        # 具体处理效果取决于接口和模型，不保证 high 一定回答正确。
        detail: str = "high",
        # 控制生成随机性的参数；0 用于减少随机变化，不代表绝对确定或正确
        temperature: float = 0.0,
        # 模型最多生成的输出 token 数，不是汉字数，也不是输入长度限制
        max_tokens: int = 1200,
        # 最大请求尝试次数，包含首次请求。
        # 默认 2 表示首次失败且符合重试条件时，最多再试一次。
        max_attempts: int = 2,
        # 建立网络连接的超时时间，单位为秒
        connect_timeout_seconds: int = 10,
        # 读取响应时等待数据的超时时间，单位为秒。
        # 不是整个函数的总运行时间上限。
        read_timeout_seconds: int = 180,

) -> VLMJSONResult:  # 返回包含回答字典、原始文字、模型名、用量等信息的结果对象
    """发送图文请求，并把模型回答解析为 JSON 对象。

    这里故意不向 SiliconFlow 请求体传 response_format，
    因为当前测试模型在视觉输入与 response_format
    同时使用时出现过 HTTP 500 / 50507。
    """
    # 读取图片、发送请求、取得模型回答文字。
    text_result = call_vlm_text(
        image_paths=image_paths,
        prompt=prompt,
        system_prompt=system_prompt,
        detail=detail,
        temperature=temperature,
        max_tokens=max_tokens,
        max_attempts=max_attempts,
        connect_timeout_seconds=(
            connect_timeout_seconds
        ),
        read_timeout_seconds=(
            read_timeout_seconds
        ),
    )

    # 将json格式字符串解析成python字典
    parsed_data = parse_json_object(
        text_result.text
    )

    return VLMJSONResult(
        data=parsed_data,
        raw_text=text_result.text,
        model=text_result.model,
        usage=text_result.usage,
        trace_id=text_result.trace_id,
        finish_reason=(
            text_result.finish_reason
        ),
    )