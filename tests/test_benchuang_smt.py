"""用两个窗口的同一颗器件验证 CSV 回写和去重，不需要现场模型。"""
import csv
import logging
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from openpyxl import Workbook

from benchuang_review import ReviewModels, SMT_COLUMNS, Stage, match_rules


class SMTReviewTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(temp.name)
        with patch.object(logging.root, "handlers", [logging.NullHandler()]), patch("onnxruntime.InferenceSession"):
            import benchuangSMT as smt
        self.smt = smt
        self.rules = Path("benchuangV4.xlsx")
        self.models = ReviewModels(self.rules, None, smt=True)
        self.rc, self.ic = "benchuang_cls_RC.onnx", "benchuang_cls_ic.onnx"

    def configure(self, *rows):
        book = Workbook()
        book.active.title = "规则"
        book.active.append(SMT_COLUMNS)
        for row in rows:
            book.active.append((*row, .8) if len(row) == 5 else row)
        book.save(self.rules)
        book.close()

    def process(self, board="board", arrays=("1", "1"), limit=0):
        folder = Path(board)
        folder.mkdir()
        with (folder / "sample.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["ARRAY", "PARTID", "PARTCODE", "REFID", "WINDID", "NG_NAME", "ALGO_TYPE", "FLAG"])
            writer.writerow([arrays[0], "374", "08730004-002", "C19_1", "2", "L_LIFT", "", "AING"])
            writer.writerow([arrays[1], "374", "08730004-002", "C19_1", "3", "S_NO_SOLDER", "", "AING"])
        with patch.object(ReviewModels, "_load", side_effect=lambda path: path.name), \
                patch.object(self.smt, "_read_image", return_value=(Path("1@374.jpg"), object())), \
                patch.object(self.smt, "publish"), \
                patch.object(self.smt, "cls_score", side_effect=lambda img, model: (.88 if model == self.rc else .2, "test")) as infer:
            self.smt._process_folder(folder, Path("xml"), self.models, (.8, 0, 0, limit),
                                     Path("history"), Path("AI"), Stage("测试"))
        with Path("AI/sample.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["WINDID"] for r in rows], ["2", "3"])
        self.assertTrue(all(r["PARTCODE"] == "08730004-002" and not r["ALGO_TYPE"] for r in rows))
        return [r["FLAG"] for r in rows], infer.call_count

    def test_obb_reference_keeps_raw_cad_for_cached_windows(self):
        smt = self.smt
        self.configure(("*", None, None, r"L_LIFT\S_NO_SOLDER", "benchuang_obb.onnx"))
        board = smt._BoardReview(Path("board"), Path("xml"), self.models, (.8, 2, 0, 0),
                                 Path("history"), Stage("test"))
        def read(folder, stem, raw):
            raw.append(b"img")
            return Path(stem + ".jpg"), object()
        rows = [dict(ARRAY="1", PARTID="374", WINDID=str(i), NG_NAME=name)
                for i, name in enumerate(("L_LIFT", "S_NO_SOLDER"))]
        with patch.object(smt, "_read_image", read), patch.object(smt, "_xml_folder", return_value=Path(".")), \
                patch.object(smt, "_part_xml", return_value=("SOP", 270)), \
                patch.object(smt, "_letterbox_predict_obb", return_value=(None, "low_conf(max=0.713)")) as infer, \
                patch.object(smt, "collect_sample", return_value="digest") as collect, \
                patch.object(smt, "copy_image_with_suffix"), patch.object(smt, "publish") as publish:
            board.review(rows)
        self.assertEqual(publish.call_count, 2)
        self.assertIsNotNone(publish.call_args_list[0].args[2])
        self.assertIs(publish.call_args_list[0].args[2], publish.call_args_list[1].args[2])
        self.assertEqual(infer.call_count, 1)
        self.assertEqual(collect.call_count, 2)
        for call in collect.call_args_list:
            self.assertEqual(call.kwargs["package"], "SOP")
            self.assertIn("cad=270", call.kwargs["note"])
            self.assertIn(f"exp={smt._map_cad_to_image_angle(270)}", call.kwargs["note"])

    def test_packages_separate_identical_ref_and_code(self):
        folder = Path("xml/job/board")
        folder.mkdir(parents=True)
        for array, package in (("1", "HSC0201"), ("2", "SOP")):
            (folder / f"{array}@374.xml").write_text(
                f"<RawDataContainer><PartData><PackageName>{package}</PackageName>"
                "<Roi><a>270</a></Roi></PartData></RawDataContainer>")
        self.configure((None, None, "sc02", r"L_LIFT\S_NO_SOLDER", self.rc, .8))
        self.assertEqual(self.process(arrays=("1", "2")), (["AIOK", "AING"], 1))
        self.assertEqual(self.smt._part_xml(folder, "1@374", True), ("HSC0201", 270))
        self.assertEqual(self.process("missing"), (["AING", "AING"], 0))

    def test_loading_logged_once_across_boards(self):
        self.configure(("*", None, None, "L_LIFT", self.rc, .86))
        with patch("benchuang_review.ort.InferenceSession") as session, self.assertLogs(level="DEBUG") as logs:
            output = session.return_value.get_outputs.return_value.__getitem__.return_value
            output.shape = [1, 2]
            self.models.refresh(startup=True)
            self.models.refresh()
            self.models.refresh()
        session.assert_called_once()
        info = [r.getMessage() for r in logs.records if r.levelno == logging.INFO]
        for prefix in ("[复判规则] 已加载", "[复判模型] 已加载", "[启动] 二分类模型已加载"):
            self.assertEqual(sum(line.startswith(prefix) for line in info), 1)

    def test_shared_score_separate_thresholds(self):
        self.configure(("*", None, None, "L_LIFT", self.rc, .85),
                       ("*", None, None, "S_NO_SOLDER", self.rc, .95))
        with self.assertLogs(level="INFO") as logs:
            self.assertEqual(self.process(), (["AIOK", "AING"], 1))
        results = [r.getMessage() for r in logs.records if r.levelno == logging.INFO and r.getMessage().startswith("[V4]")]
        self.assertEqual(len(results), 2)
        self.assertIn("1@374.jpg  OK", results[0])
        self.assertIn("1@374.jpg  NG", results[1])
        self.configure(("*", None, None, "L_LIFT", self.rc, .99),
                       ("*", None, None, "S_NO_SOLDER", self.rc, .88))
        self.assertEqual(self.process("next"), (["AING", "AIOK"], 1))

    def test_missing_threshold_blocks_only_matching_defect(self):
        self.configure(("*", None, None, "L_LIFT", self.rc, None),
                       ("*", None, None, r"L_LIFT\S_NO_SOLDER", self.rc, .8))
        with self.assertLogs(level="WARNING") as logs:
            self.assertEqual(self.process(), (["AING", "AIOK"], 1))
        self.assertIn("第 2 行 Threshold", str(logs.output))

    def test_settings_are_refreshed_between_boards(self):
        smt = self.smt
        board1, board2 = Path("one"), Path("two")
        seen = []
        config = Path("config.txt")
        config.write_text("okRange=0.8\ncollect=0\nlag=0\nmax=0\n")

        def process(folder, xml_root, models, settings, *args):
            seen.append((folder, settings))
            config.write_text("okRange=0.99\ncollect=1\nlag=0\nmax=0\n")
            return True

        class Done(Exception):
            pass

        with patch.object(ReviewModels, "refresh"), \
                patch.object(smt, "_scan_folders", side_effect=[[(0, board1), (0, board2)], Done]), \
                patch.object(smt, "_process_folder", side_effect=process), \
                patch.object(smt, "POLL_SECONDS", 0):
            with self.assertRaises(Done):
                smt.process_all_files(1, "input", "xml")
        self.assertEqual(seen, [(board1, (.5, 0, 0., 0)), (board2, (.5, 1, 0., 0))])

    def test_share_only_within_the_same_board_array_part_and_model(self):
        self.configure((r"^C\d+_", "^0873", None, r"l_lift\s_no_solder", self.rc))
        self.assertEqual(self.process(), (["AIOK", "AIOK"], 1))
        self.assertEqual(self.process("next"), (["AIOK", "AIOK"], 1))
        self.assertEqual(self.process("panel", ("1", "2")), (["AIOK", "AIOK"], 2))

    def test_independent_models_and_hot_edit(self):
        self.configure(("^C19_1$", None, None, "L_LIFT", self.rc),
                       (None, "0873", None, "S_NO_SOLDER", self.ic))
        self.assertEqual(self.process(), (["AIOK", "AING"], 2))
        self.configure(("^C19_1$", "999", None, r"L_LIFT\S_NO_SOLDER", self.rc))
        self.assertEqual(self.process("next"), (["AING", "AING"], 0))

    def test_wildcard_allows_two_names_and_respects_blacklists(self):
        allow = ("*", None, None, r"L_LIFT\S_NO_SOLDER", self.rc)
        self.configure(allow)
        self.assertEqual(self.process(), (["AIOK", "AIOK"], 1))
        with patch.object(ReviewModels, '_load', return_value=self.rc):
            rules, _ = self.models.refresh()
        for fields in (("", ""), ("U5", "0001"), ("D1", "ABC")):
            self.assertEqual(match_rules(rules, *fields, ""), {"l_lift": (self.rc, .8), "s_no_solder": (self.rc, .8)})
        self.configure(allow, (None, "^0873", None, "S_NO_SOLDER", None))
        self.assertEqual(self.process("one_blocked"), (["AIOK", "AING"], 1))
        self.configure(("C19", "*", None, None, self.ic), allow)
        self.assertEqual(self.process("both_blocked"), (["AING", "AING"], 0))

    def test_unconfigured_template_rows_are_inactive(self):
        self.configure((None, None, None, "L_LIFT", self.ic),
                       (None, None, None, "S_NO_SOLDER", None),
                       ("*", None, None, r"L_LIFT\S_NO_SOLDER", self.rc))
        self.assertEqual(self.process(), (["AIOK", "AIOK"], 1))
        self.assertEqual(list(self.models.cache), [Path("model") / self.rc])

    def test_wildcard_does_not_disable_other_regex_filters(self):
        self.configure(("*", "^999", None, r"L_LIFT\S_NO_SOLDER", self.rc))
        self.assertEqual(self.process(), (["AING", "AING"], 0))

    def test_missing_package_matches_only_explicit_empty_regex(self):
        allow = ("*", None, None, r"L_LIFT\S_NO_SOLDER", self.rc)
        self.configure(allow, ("C19", None, "BGA", "S_NO_SOLDER", None),
                       (None, None, "SCN", None, None))
        self.assertEqual(self.process(), (["AIOK", "AIOK"], 1))
        self.configure(allow, (None, None, "^$", None, None))
        self.assertEqual(self.process("next"), (["AING", "AING"], 0))

    def test_max_skips_only_above_csv_row_limit(self):
        self.configure(("*", None, None, r"L_LIFT\S_NO_SOLDER", self.rc))
        self.assertEqual(self.process(limit=1), (["AING", "AING"], 0))
        with self.assertLogs(self.smt.logger, 'DEBUG') as logs:
            self.assertEqual(self.process("next", limit=2), (["AIOK", "AIOK"], 1))
        self.assertIn("采用第2行", "\n".join(logs.output))

    def test_blacklist_precedes_cached_ok(self):
        allow = ("C19", None, None, r"L_LIFT\S_NO_SOLDER", self.rc)
        self.configure(allow, (None, "0873", None, "S_NO_SOLDER", None))
        self.assertEqual(self.process(), (["AIOK", "AING"], 1))
        self.configure(allow, (None, "0873", None, None, self.ic))
        self.assertEqual(self.process("next"), (["AING", "AING"], 0))


if __name__ == "__main__":
    unittest.main()
