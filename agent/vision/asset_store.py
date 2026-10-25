"""本地视觉资产的安全查找与读取。

这个模块负责：

1. 扫描 ingestion/output 下各文档的 assets.json；
2. 使用 document_key::asset_id 形式标识图片；
3. 根据 asset_ref 找到真实图片；
4. 防止相对路径逃出对应的文档输出目录；
5. 返回适合 LangGraph 使用的图片元数据。

这个模块不负责：
- 调用 VLM；
- 修改图片；
- 上传 RAGFlow；
- 返回 HTTP 图片响应。
"""

from __future__ import annotations

import json
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any


# 当前项目根目录：
# D:\magic_conch\magic_conch_agent
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 所有 OCR 文档输出目录所在的位置。
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "ingestion"
    / "output"
)

# asset_ref 中用于分隔文档和图片编号的符号。
ASSET_REF_SEPARATOR = "::"

# 第一版允许使用的图片格式。
SUPPORTED_IMAGE_MIME_TYPES = {
    "image/png",
    "image/jpeg",
    "image/webp",
}


class VisualAssetError(RuntimeError):
    """视觉资产读取或校验失败。"""

# 自动生成保存字段的代码给下面的类添加自动处理。
# 一般定义类时，需要自己写 __init__()，把传进来的参数存起来，例如：
# self.page_number = page_number
# self.file_path = file_path这样加一个装饰器就可以不用然后frozen的作用是不允许普通复制修改字段
@dataclass(frozen=True)
class VisualAsset:
    # class VisualAsset：规定图片信息怎么装
    """一张已经确认存在的本地视觉资产。"""

    asset_ref: str       # 全局资产编号，格式为“文档标识::图片编号”
    document_key: str    # 文档标识，对应 ingestion/output 下的文档目录名
    asset_id: str        # 当前文档内的图片编号，如 page-0029-table-01
    asset_type: str      # 资产类型，如 table_fallback 表示表格识别异常后保留的图片

    page_number: int    # 图片所在的 PDF 页码，从 1 开始，不一定等于页面印刷页码
    relative_path: str  # 相对于当前文档输出目录的图片路径
    file_path: Path     # 图片在本机上的绝对路径，供后续读取并发送给 VLM
    mime_type: str      # 图片的媒体类型，如 image/png、image/jpeg
    source_file: str    # 原始来源 PDF 的路径或名称，来自 assets.json

    review_status: str               # 入库阶段记录的资产复核状态，如 needs_review
    review_reasons: tuple[str, ...]   # 复核原因列表，使用元组保存，如表格结构异常、图片兜底
    bbox: tuple[int, ...]      # 页面中的区域边界框，通常为 (x1, y1, x2, y2)，可为空知道从页面的哪个区域裁图。

    def to_public_dict(
        self,
    ) -> dict[str, Any]:
        """返回可以放入 LangGraph State 或 API 的安全信息。

        这里故意不返回 file_path，
        防止把服务器本地绝对路径暴露给前端。
        """

        return {
            "asset_ref": self.asset_ref,
            "document_key": self.document_key,
            "asset_id": self.asset_id,
            "asset_type": self.asset_type,
            "page_number": self.page_number,
            "relative_path": self.relative_path,
            "mime_type": self.mime_type,
            # 统一路径分隔符
            # → C:/资料/规范/SL105-2007.pdf
            # 从右边按最后一个 / 分成两部分
            # → ["C:/资料/规范", "SL105-2007.pdf"]
            # 取最后一项
            # → SL105-2007.pdf
            "source_file": (
                str(
                    self.source_file
                    or ""
                )
                .replace(
                    "\\",
                    "/",
                )
                .rsplit(
                    "/",
                    1,
                )[-1]
            ),
            "review_status": self.review_status,
            "review_reasons": list(# 列表等便于传递的数据结构，所以下面两个返回都给他list化
                self.review_reasons
            ),
            "bbox": list(
                self.bbox
            ),
        }


# 检查标识是否合法的小工具
def _validate_key(value: str, *, field_name: str) -> str:
    """检查 document_key 和 asset_id 是否安全。"""

    cleaned = str(value or "").strip()

    if not cleaned:
        raise VisualAssetError(
            f"{field_name} 不能为空。"
        )

    if cleaned in {".", ".."}:
        raise VisualAssetError(
            f"{field_name} 不能是 {cleaned!r}。"
        )

    if ASSET_REF_SEPARATOR in cleaned:
        raise VisualAssetError(
            f"{field_name} 不能包含 "
            f"{ASSET_REF_SEPARATOR!r}。"
        )

    if "/" in cleaned or "\\" in cleaned:
        raise VisualAssetError(
            f"{field_name} 不能包含路径分隔符。"
        )

    return cleaned

# 把“文档标识”和“图片编号”拼成完整的视觉资产编号。
# asset_ref = build_asset_ref(
#     document_key="sl105-2007-siliconflow-v1",
#     asset_id="page-0029-table-01",
# )
# 得到sl105-2007-siliconflow-v1::page-0029-table-01
def build_asset_ref(
    document_key: str,
    asset_id: str,
) -> str:
    """生成全局唯一的视觉资产编号。"""

    safe_document_key = _validate_key(
        document_key,
        field_name="document_key",
    )

    safe_asset_id = _validate_key(
        asset_id,
        field_name="asset_id",
    )

    return (
        f"{safe_document_key}"
        f"{ASSET_REF_SEPARATOR}"
        f"{safe_asset_id}"
    )


def parse_asset_ref(
    asset_ref: str,
) -> tuple[str, str]:
    """把 asset_ref 拆成 document_key 和 asset_id。"""

    raw_asset_ref = str(asset_ref or "").strip()

    parts = raw_asset_ref.split(ASSET_REF_SEPARATOR)

    if len(parts) != 2:
        raise VisualAssetError(
            "asset_ref 格式不正确，"
            "应该是 document_key::asset_id，"
            f"实际收到：{raw_asset_ref!r}"
        )

    document_key = _validate_key(
        parts[0],
        field_name="document_key",
    )

    asset_id = _validate_key(
        parts[1],
        field_name="asset_id",
    )

    return document_key, asset_id

# 创建查图工具
class VisualAssetStore:
    """管理 ingestion/output 中的本地视觉资产。"""

    def __init__(self,output_root: Path = DEFAULT_OUTPUT_ROOT,) -> None:
        self.output_root = Path(output_root).resolve()
    # 安全解析某个文档对应的输出目录。
    # 得到document_dir = Path("D:/data/output/sl105")类似这样的东西
    def _resolve_document_dir(self,document_key: str,) -> Path:
        """安全解析某个文档对应的输出目录。"""

        safe_document_key = _validate_key(
            document_key,
            field_name="document_key",
        )

        document_dir = (
            self.output_root
            / safe_document_key
        ).resolve()

        try:
            # output_root = Path("D:/data/output")
            # document_dir = Path("D:/data/output/sl105")
            # relative_path = document_dir.relative_to(output_root)
            # relative_path=Path("sl105")，不是字符串。
            # 检查目录没有越界的安全代码，看不懂不知道为什么要这样先跳过
            document_dir.relative_to(
                self.output_root
            )
        except ValueError as error:
            raise VisualAssetError(
                "文档目录逃出了 ingestion/output。"
            ) from error

        if not document_dir.is_dir():
            raise VisualAssetError(
                "没有找到文档输出目录："
                f"{document_dir}"
            )

        return document_dir


    # 找到文档的 assets.json，把图片登记册读进程序。
    # 这里的manifest指的是对应的资产的那个文件json读完以后的dict
    def _load_manifest(self,document_key: str,) -> tuple[Path, dict[str, Any]]:
        """读取指定文档的 assets.json。"""

        # document_dir = Path("D:/data/output/sl105")类似这样的东西
        document_dir = (
            self._resolve_document_dir(
                document_key
            )
        )

        # 会去寻找当前的文档里面的视觉资产的总的json文件
        manifest_path = (
            document_dir
            / "assets.json"
        )

        if not manifest_path.is_file():
            raise VisualAssetError(
                "没有找到视觉资产清单："
                f"{manifest_path}"
            )

        try:
            # 根据文件路径读取 JSON 文件的内容，再把 JSON 字符串解析成 Python 对象。
            manifest = json.loads(
                manifest_path.read_text(
                    encoding="utf-8"
                )
            )
        except json.JSONDecodeError as error:
            raise VisualAssetError(
                "assets.json 不是合法 JSON："
                f"{manifest_path}"
            ) from error

        if not isinstance(manifest,dict,):
            raise VisualAssetError(
                "assets.json 顶层必须是 JSON 对象："
                f"{manifest_path}"
            )
        # assets就是一个具体存放png路径还有信息的list大概里面是这样
        # "assets": [
        #     {
        #       "asset_id": "page-0029-table-01",
        #       "type": "table_fallback",
        #       "page_number": 29,
        #       "bbox": [138, 231, 867, 666],
        #       "relative_path": "assets/tables/page_0029_table_01.png"
        #     },
        #     {
        #       "asset_id": "page-0038-visual-02",
        #       "type": "figure",
        #       "page_number": 38,
        #       "bbox": [162, 440, 475, 658],
        #       "relative_path": "assets/figures/page_0038_figure_02.png"
        #     }
        #   ]
        assets = manifest.get(
            "assets"
        )

        if not isinstance(
            assets,
            list,
        ):
            raise VisualAssetError(
                "assets.json 中缺少合法的 assets 列表："
                f"{manifest_path}"
            )

        return document_dir, manifest

    # 传入完整图片编号，查到对应图片，并返回一个 VisualAsset 对象。
    def resolve(self,asset_ref: str,) -> VisualAsset:
        """根据 asset_ref 找到并校验一张图片。"""

        # 拆撑这两个东西，文档编号 :: 图片编号就是前面传过的那个
        document_key, asset_id = parse_asset_ref(asset_ref)
        #
        document_dir, manifest = self._load_manifest(document_key)

        matches = []

        # 从 manifest["assets"] 里，挑出图片编号等于目标 asset_id 的记录，放进 matches 列表。
        for asset in manifest["assets"]:
            # 跳过不是字典的异常记录
            if not isinstance(asset, dict):
                continue

            # 取出当前记录的编号，处理缺失值和两端空白
            current_asset_id = str(asset.get("asset_id") or "").strip()

            # 如果编号等于我们想找的编号，保存整条记录
            if current_asset_id == asset_id:
                matches.append(asset)

        if not matches:
            raise VisualAssetError(
                "assets.json 中没有找到视觉资产："
                f"{asset_ref}"
            )

        if len(matches) > 1:
            raise VisualAssetError(
                "assets.json 中存在重复的 asset_id："
                f"{asset_ref}"
            )

        raw_asset = matches[0]

        # 后面这部分从图片登记记录中取出相对路径，检查后，把它拼成完整的本地图片路径。
        relative_path = str(
            raw_asset.get(
                "relative_path"
            )
            or ""
        ).strip()

        if not relative_path:
            raise VisualAssetError(
                "视觉资产缺少 relative_path："
                f"{asset_ref}"
            )

        relative_file = Path(
            relative_path
        )

        if relative_file.is_absolute():
            raise VisualAssetError(
                "relative_path 不应是绝对路径："
                f"{relative_path}"
            )

        # 拼出来具体的图片路径
        file_path = (
            document_dir
            / relative_file
        ).resolve()

        try:
            file_path.relative_to(
                document_dir
            )
        except ValueError as error:
            raise VisualAssetError(
                "图片路径逃出了当前文档输出目录："
                f"{relative_path}"
            ) from error

        if not file_path.is_file():
            raise VisualAssetError(
                "视觉资产文件不存在："
                f"{file_path}"
            )
        # 图片已经找到了，现在整理它的格式、页码、审核信息、坐标和编号，
        # 为最后创建 VisualAsset 对象做准备。

        # 1. 检查图片格式
        # guess_type返回的是一个tuple
        # 第一项：类型，例如 "image/png"。
        # 第二项：编码信息，例如是否经过 gzip 压缩，这里没有，所以是 None。
        mime_type = mimetypes.guess_type(file_path.name)[0] or ""

        if mime_type not in SUPPORTED_IMAGE_MIME_TYPES:
            raise VisualAssetError(f"暂不支持该图片格式：{mime_type or file_path.suffix}")

        # 2. 读取页码，转换成整数，并要求大于 0
        try:
            page_number = int(raw_asset.get("page_number") or 0)
        except (TypeError, ValueError) as error:
            raise VisualAssetError(f"视觉资产的 page_number 不合法：{asset_ref}") from error

        if page_number <= 0:
            raise VisualAssetError(f"视觉资产缺少有效页码：{asset_ref}")

        # 3. 读取复核原因；缺失或不是列表时，使用空列表
        raw_review_reasons = raw_asset.get("review_reasons") or []

        if not isinstance(raw_review_reasons, list):
            raw_review_reasons = []

        # 4. 读取坐标列表，并将可转换的值整理成整数
        raw_bbox = raw_asset.get("bbox") or []

        if not isinstance(raw_bbox, list):
            raw_bbox = []

        bbox: list[int] = []

        for value in raw_bbox:
            try:
                bbox.append(int(value))
            except (TypeError, ValueError):
                continue

        # 5. 将文档编号和图片编号拼成规范的完整编号
        canonical_asset_ref = build_asset_ref(document_key, asset_id)



        return VisualAsset(
            asset_ref=canonical_asset_ref,
            document_key=document_key,
            asset_id=asset_id,
            asset_type=str(
                raw_asset.get("type")
                or "unknown"
            ),
            page_number=page_number,
            relative_path=relative_path,
            file_path=file_path,
            mime_type=mime_type,
            source_file=str(
                manifest.get("source_file")
                or ""
            ),
            review_status=str(
                raw_asset.get(
                    "review_status"
                )
                or "unknown"
            ),
            review_reasons=tuple(
                str(reason)
                for reason
                in raw_review_reasons
            ),
            bbox=tuple(
                bbox
            ),
        )

    def list_assets(
        self,
    ) -> list[VisualAsset]:
        """列出当前所有文档中可正常解析的视觉资产。"""

        if not self.output_root.is_dir():
            raise VisualAssetError(
                "没有找到 ingestion/output："
                f"{self.output_root}"
            )

        result: list[VisualAsset] = []

        manifest_paths = sorted(
            self.output_root.glob(
                "*/assets.json"
            )
        )

        for manifest_path in manifest_paths:
            document_key = (
                manifest_path.parent.name
            )

            (
                _,
                manifest,
            ) = self._load_manifest(
                document_key
            )

            for raw_asset in (
                manifest.get("assets")
                or []
            ):
                if not isinstance(
                    raw_asset,
                    dict,
                ):
                    continue

                asset_id = str(
                    raw_asset.get(
                        "asset_id"
                    )
                    or ""
                ).strip()

                if not asset_id:
                    continue

                asset_ref = build_asset_ref(
                    document_key,
                    asset_id,
                )

                result.append(
                    self.resolve(
                        asset_ref
                    )
                )

        return result