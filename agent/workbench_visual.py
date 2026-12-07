"""Serve one explicitly reviewed local workbench asset, not the catalog."""

import ipaddress
import os
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from vision.asset_store import VisualAssetError, VisualAssetStore
from workbench_sources import WORKBENCH_ASSET_REF


router = APIRouter()
_MAX_BYTES = 5 * 1024 * 1024
_MAGIC = {"image/png": b"\x89PNG\r\n\x1a\n", "image/jpeg": b"\xff\xd8\xff"}


def get_visual_store():
    output_root = os.getenv("WORKBENCH_VISUAL_OUTPUT_DIR", "").strip()
    return VisualAssetStore(Path(output_root)) if output_root else VisualAssetStore()


@router.get("/api/workbench/visual", include_in_schema=False)
def workbench_visual(request: Request, assetRef: str = "", store=Depends(get_visual_store)):
    try:
        is_local = bool(request.client and ipaddress.ip_address(request.client.host).is_loopback)
    except ValueError:
        is_local = False
    if not is_local or request.url.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise HTTPException(404)
    if assetRef != WORKBENCH_ASSET_REF:
        raise HTTPException(404)

    try:
        asset = store.resolve(assetRef)
        signature = _MAGIC.get(asset.mime_type)
        if signature is None:
            raise HTTPException(404)
        with asset.file_path.open("rb") as file:
            data = file.read(_MAX_BYTES + 1)
    except (OSError, ValueError, VisualAssetError):
        raise HTTPException(404) from None
    if len(data) > _MAX_BYTES or not data.startswith(signature):
        raise HTTPException(404)
    return Response(data, media_type=asset.mime_type, headers={
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
    })
