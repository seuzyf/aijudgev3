"""本地目录模拟 SMB 的增量、失败恢复、并发写入与定时设置。"""
import csv
import json
import os
from pathlib import Path
import threading
import time
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from history_store import write_to_history
import sample_store as store
import station_sync as transfer
from workbench_tasks import new_job, save_boxes


class TransferTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)
        self.root = Path(tmp.name)
        self.dest = self.root / "服务器"
        self.cfg = dict(transfer.settings(), enabled=True, path=str(self.dest))
        self.cancel = threading.Event()
        self.db = store.connect()
        self.addCleanup(self.db.close)
        self.raw = cv2.imencode(".png", np.zeros((8,8,3), np.uint8))[1].tobytes()

    def add(self):
        return store.record(self.db, model="rc.onnx", score=.86, threshold=.8,
                            device="V4", job="P", board="00023", folder="run", part="1@2",
                            ref="C1", code="003", package="SC", defect="lift", window="3",
                            raw=self.raw, ext=".png")

    def rows(self, folder):
        return [json.loads(line) for p in sorted(self.dest.rglob(folder+"/*.jsonl"))
                for line in p.read_text(encoding="utf8").splitlines()]

    def sync(self):
        return transfer.transfer(self.cfg, self.cancel)

    def test_incremental(self):
        h = self.add()
        self.add()
        store.annotate(self.db, [1], "NG")
        save_boxes(self.db, h, "草稿", {"boxes":[]})
        job = new_job(self.db, [1], {"name":"对照"})
        self.sync()
        self.assertEqual(len(self.rows("observations")), 2)
        self.assertEqual(self.rows("observations")[0]["package"], "SC")
        self.assertEqual(self.rows("labels")[0]["after"], "NG")
        self.assertFalse(self.rows("retests/1"))
        self.assertEqual([p.read_bytes() for p in self.dest.rglob("*.png")], [self.raw])
        self.assertIn("原图 0", self.sync())
        with self.db:
            self.db.execute("UPDATE results SET result='NG' WHERE job=? AND source=1", (job,))
        store.annotate(self.db, [1], "OK")
        save_boxes(self.db, h, "背景", {"boxes":[]})
        self.sync()
        self.assertEqual([r["status"] for r in self.rows("boxes")], ["草稿","背景"])
        self.assertEqual([r["after"] for r in self.rows("labels")], ["NG","OK"])
        self.assertEqual(len(self.rows("retests/1")), 1)
        with self.db:
            self.db.execute("UPDATE results SET result='OK' WHERE source=2")
        self.sync()
        self.assertEqual([r["result"] for r in self.rows("retests/1")], ["NG","OK"])
        self.cfg["path"] = str(self.root / "new")
        self.assertIn("原图 1", self.sync())

    def test_history_partial_and_rotation(self):
        def write(code):
            write_to_history("任务","程序",code,"1.jpg","N","NG","a,b\n第二行")
        write("A")
        self.sync()
        write("B")
        path = Path("history.csv")
        with path.open("ab") as f:
            f.write(b"C,")
        self.sync()
        with path.open("ab") as f:
            f.write(b"D,C,1.jpg,N,OK,,2026\r\n")
        self.sync()
        path.rename("previous.csv")
        write("D")
        self.sync()
        codes = []
        for batch in sorted(self.dest.rglob("*.csv")):
            with batch.open(encoding="utf-8-sig", newline="") as f:
                codes.extend(r["单板条码"] for r in csv.DictReader(f))
        self.assertEqual(codes, list("ABCD"))

    def test_failure_and_retry(self):
        digest = self.add()
        atomic = store.atomic
        def fail(path, data):
            if path.suffix == ".png":
                raise OSError("断网")
            atomic(path, data)
        with patch.object(store, "atomic", fail), self.assertRaisesRegex(OSError, "断网"):
            self.sync()
        self.assertIn("原图 1", self.sync())
        self.assertEqual(len(self.rows("observations")), 1)
        self.assertEqual(store.location(self.db, digest).read_bytes(), self.raw)

    def test_missing_image(self):
        h = self.add()
        path = store.location(self.db, h)
        path.rename("hidden")
        with self.assertRaisesRegex(OSError, "缺失"):
            self.sync()
        Path("hidden").rename(path)
        self.assertIn("原图 1", self.sync())

    def test_invalid_path_and_disabled(self):
        self.cfg["enabled"] = False
        self.sync()
        self.assertFalse(self.dest.exists())
        self.cfg.update(enabled=True,path="relative")
        with self.assertRaises(ValueError):
            self.sync()
        self.cfg.update(path=str(store.database().parent / "dest"))
        with self.assertRaises(ValueError):
            self.sync()

    def test_scheduler(self):
        service = transfer.SyncService()
        self.assertIsNone(service.worker)
        calls = []
        def send(cfg, stop):
            calls.append(cfg["unit"])
            return "ok"
        def wait(n):
            until = time.monotonic()+2
            while len(calls)<n and time.monotonic()<until:
                time.sleep(.01)
            self.assertEqual(len(calls),n)
        with patch.object(transfer, "transfer", send), patch.dict(transfer.UNITS, {"分钟": .1}):
            try:
                service.apply(dict(self.cfg,unit="分钟"))
                wait(2)
                service.apply(dict(self.cfg,unit="天"))
                wait(3)
                service.wake.set()
                wait(4)
                service.apply(dict(self.cfg,enabled=False))
                self.assertEqual(calls, ["分钟","分钟","天","天"])
            finally:
                service.stop()
                service.worker.join(2)
