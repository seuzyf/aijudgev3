"""智能收集的独立回归用例，不接触现场数据。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import sample_store as store


class SampleStoreTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "samples.sqlite3"
        self.db = store.connect(self.path)
        self.addCleanup(self.db.close)

    def add(self, gray, score, model="rc.onnx", threshold=0.8, **overrides):
        image = np.full((24, 28, 3), gray, dtype=np.uint8)
        raw = cv2.imencode(".png", image)[1]
        fields = dict(
            device="V2",
            job="a",
            board="b",
            folder="f",
            part="1@3",
            ref="C1",
            code="000123",
            package="SC",
            defect="Type1",
            window="2",
            image=image,
            raw=raw,
            ext=".png",
        )
        fields.update(overrides)
        return store.record(self.db, model=model, score=score, threshold=threshold, **fields)

    def rows(self):
        return [dict(r) for r in self.db.execute("SELECT * FROM samples ORDER BY id")]

    def test_duplicate_and_conflicting_thresholds(self):
        digest = self.add(32, 0.85)
        self.add(32, 0.85, threshold=0.9, digest=digest, raw=None, image=None, window="3")
        self.add(32, 0.2, model="other.onnx")
        first, second = self.rows()
        self.assertEqual((first["hits"], first["reason"]), (2, "冲突"))
        self.assertEqual(second["hits"], 1)
        self.assertEqual(self.db.execute("SELECT count(*) FROM images").fetchone()[0], 1)

    def test_priority_and_annotation(self):
        self.add(30, 0.78)
        self.add(60, 0.5)
        self.add(90, 0.99)
        self.add(91, 0.99)
        self.add(92, 0.02)
        self.assertEqual([r["reason"] for r in self.rows()], ["临界", "不确定", "代表", "相似", "相似异判"])
        store.annotate(self.db, [3], "NG")
        self.add(93, 0.99)
        self.add(94, 0.99, code="other")
        self.assertEqual([r["reason"] for r in self.rows()][3:], ["疑似误判", "相似异判", "疑似误判", "代表"])
        self.assertTrue(all(not r["label"] for r in self.rows()[3:]))

    def test_export_only_confirmed_errors(self):
        digest = self.add(10, 0.95)
        self.add(40, 0.1)
        self.add(60, 0.1)
        self.add(80, 0.99)
        store.annotate(self.db, [1, 2], "NG")
        store.annotate(self.db, [3], "跳过")
        with patch.object(store, "connect", return_value=store.connect(self.path)):
            target, count = store.export_confirmed(self.root, "rc.onnx", True)
        self.assertEqual(count, 1)
        self.assertTrue((target / "NG" / (digest + ".png")).is_file())
        manifest = json.loads((target / "manifest.jsonl").read_text(encoding="utf8"))
        self.assertEqual(manifest["observations"][0]["code"], "000123")
        store.annotate(self.db, [1], "")
        self.assertFalse(self.rows()[0]["label"])
