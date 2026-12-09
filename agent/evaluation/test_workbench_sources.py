import unittest

from workbench_sources import build_sources


class WorkbenchSourcesTest(unittest.TestCase):
    def test_complex_uses_retrieval_order_without_duplicates_or_stale_simple_results(self):
        chunk = "【标准】SL/T 381-2021\n【来源文件】standard.pdf\n【PDF页码】12-13\n【条款】4.2\n\n第一段实际文字。"
        state = {
            "sub_evidences": [{"chunks": [chunk]}, {"chunks": [chunk, "第二段\n  实际文字。"]}],
            "retrieved_chunks": ["不该出现在当前回答的片段"],
        }
        sources = build_sources(state)
        self.assertEqual([source["excerpt"] for source in sources], ["第一段实际文字。", "第二段 实际文字。"])
        self.assertEqual(sources[0]["pdfPage"], "12-13")
        self.assertEqual(sources[0]["standardCode"], "SL/T 381-2021")
        self.assertEqual(sources[0]["clause"], "4.2")
        self.assertEqual(sources[1]["pdfPage"], "")
        self.assertNotIn("standard.pdf", str(sources))

    def test_no_fake_sources_and_output_is_bounded(self):
        self.assertEqual(build_sources({"documents": "未能连接到知识库。"}), [])
        sources = build_sources({"retrieved_chunks": [str(i) + "证" * 600 for i in range(10)]})
        self.assertEqual(len(sources), 3)
        self.assertTrue(all(len(s["excerpt"]) <= 360 for s in sources))

    def test_excerpt_cut_inside_a_formula_rolls_back_to_its_opening_delimiter(self):
        for formula in ("$x+y$", "$$\nx+y\n$$", r"\(x+y\)", r"\[x+y\]"):
            with self.subTest(formula=formula):
                prefix = "证" * 355
                source = build_sources({"retrieved_chunks": [f"{prefix} {formula} 后文"]})[0]
                self.assertEqual(source["excerpt"], prefix + "…")

    def test_excerpt_retains_formula_that_closes_just_before_the_cut(self):
        prefix = "证" * 353
        source = build_sources({"retrieved_chunks": [f"{prefix} $$x$$剩余正文"]})[0]
        self.assertEqual(source["excerpt"], f"{prefix} $$x$$…")

    def test_excerpt_does_not_trim_prose_with_an_unmatched_or_escaped_dollar(self):
        prefix = r"The fee is $5 and \$10 is an escaped literal. "
        source = build_sources({"retrieved_chunks": [prefix + "证" * 600]})[0]
        self.assertEqual(source["excerpt"], prefix + "证" * (359 - len(prefix)) + "…")

    def test_only_accepted_allowlisted_visual_is_linked(self):
        asset = "slt548-2025-siliconflow-v1::page-0058-visual-01"
        visual = {"asset_ref": asset, "accepted": True, "source": {"standard_no": "SL/T 548-2025", "page_number": 58, "figure_or_table_no": "B.4.1"}}
        self.assertEqual(build_sources({"visual_evidences": [{**visual, "accepted": False}]}), [])
        self.assertEqual(build_sources({"visual_evidences": [{**visual, "asset_ref": "unrelated::other-image"}]}), [])
        sources = build_sources({"visual_evidences": [visual]})
        self.assertEqual(len(sources), 1)
        self.assertEqual((sources[0]["assetRef"], sources[0]["pdfPage"]), (asset, "58"))

    def test_visual_catalog_supplies_display_labels_not_catalog_conclusions(self):
        asset = "slt548-2025-siliconflow-v1::page-0058-visual-01"
        source = build_sources({
            "visual_evidences": [{"asset_ref": asset, "accepted": True, "source": {"page_number": 58}}],
            "visual_requests": [{"asset_ref": asset, "source_chunk": (
                f"【标准】SL/T 548-2025\n【来源文件】standard.pdf\n【PDF页码】58\n【条款】B.4.1\n\n"
                f"【视觉资产ID】{asset}\n【视觉标题】图 B.4.1 测线布置\n【目录摘要】不应显示的目录推测"
            )}],
        })[0]
        self.assertEqual((source["standardCode"], source["clause"], source["excerpt"]),
                         ("SL/T 548-2025", "B.4.1", "图 B.4.1 测线布置"))
