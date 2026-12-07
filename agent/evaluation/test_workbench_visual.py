from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from fastapi import HTTPException, Request

from vision.asset_store import VisualAssetStore
from workbench_sources import WORKBENCH_ASSET_REF
from workbench_visual import workbench_visual


class WorkbenchVisualTest(unittest.TestCase):
    def test_serves_only_the_allowlisted_local_image(self):
        document, asset_id = WORKBENCH_ASSET_REF.split("::")
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / document
            folder.mkdir()
            png = b"\x89PNG\r\n\x1a\nfixture"
            (folder / "image.png").write_bytes(png)
            (folder / "assets.json").write_text(json.dumps({"assets": [
                {"asset_id": asset_id, "relative_path": "image.png", "page_number": 58}
            ]}), encoding="utf-8")
            store = VisualAssetStore(root)

            def request(peer, host=b"127.0.0.1:8000"):
                return Request({"type": "http", "path": "/api/workbench/visual", "headers": [(b"host", host)],
                                "client": (peer, 50500), "scheme": "http"})

            local = request("127.0.0.1")
            result = workbench_visual(local, WORKBENCH_ASSET_REF, store)
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.body, png)
            self.assertEqual(result.headers["content-type"], "image/png")
            for origin, ref in ((local, "../image.png"), (request("192.0.2.1"), WORKBENCH_ASSET_REF),
                                (request("127.0.0.1", b"external.example"), WORKBENCH_ASSET_REF)):
                with self.assertRaises(HTTPException) as rejected:
                    workbench_visual(origin, ref, store)
                self.assertEqual(rejected.exception.status_code, 404)
            (folder / "image.png").write_bytes(b"not a PNG")
            with self.assertRaises(HTTPException) as invalid:
                workbench_visual(local, WORKBENCH_ASSET_REF, store)
            self.assertEqual(invalid.exception.status_code, 404)
