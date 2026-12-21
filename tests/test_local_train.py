import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5.QtWidgets import QApplication
from build import copy_resources
from local_train import cls_data, obb_data
from training_view import TrainingDialog


class TrainingTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for split in ("train", "val"):
            for folder in ("OK", "NG", "images", "labels"):
                (self.root / split / folder).mkdir(parents=True)

    def test_cls_fixed_split_and_corrected_labels(self):
        for split in ("train", "val", "test"):
            for label in ("NG", "OK"):
                folder = self.root / split / label
                folder.mkdir(exist_ok=True, parents=True)
                (folder / (split+label+".jpg")).touch()
        item = dict(hash="trainNG", label="NG", observations=[dict(result="OK")])
        (self.root / "manifest.jsonl").write_text(json.dumps(item))
        train, val = cls_data(self.root)
        self.assertEqual([r[0].stem for r in train], ["trainNG", "trainOK"])
        self.assertEqual([r[-1] for r in train], [True, False])
        self.assertEqual([r[0].stem for r in val], ["valNG", "valOK"])

    def test_obb_keeps_class_order_and_rejects_bad_id(self):
        (self.root / "data.yaml").write_text("names: [Z-90, A-90]")
        for split in ("train", "val"):
            (self.root / split / "images/b.png").touch()
            label = self.root / split / "labels/b.txt"
            label.write_text("1 0 0 1 0 1 1 0 1")
        self.assertEqual(obb_data(self.root), ["Z-90", "A-90"])
        label.write_text("2 0 0 1 0 1 1 0 1")
        with self.assertRaises(ValueError):
            obb_data(self.root)

    def test_no_onnx_as_checkpoint(self):
        import sys
        weight = self.root / "model.onnx"
        weight.touch()
        (self.root / "data.yaml").touch()
        for mode in ("CLS", "OBB"):
            dialog = TrainingDialog(None, mode, str(self.root))
            dialog.fields["python"].setText(sys.executable)
            self.assertFalse(dialog.weight.isEnabled())
            dialog.method.setCurrentIndex(1)
            dialog.weight.setText(str(weight))
            dialog.start()
            self.assertIn("ONNX", dialog.state.text())
            self.assertFalse(dialog.running)
            dialog.reject()

    def test_package_has_local_worker_only(self):
        dest = self.root / "app"
        copy_resources(self.root, dest)
        self.assertFalse((dest / "local_train.py").exists())
        self.assertFalse((dest / "aoi_train_studio").exists())
        copy_resources(self.root, dest, training=True)
        self.assertTrue((dest / "local_train.py").is_file())
        self.assertTrue((dest / "aoi_train_studio/core/cls_trainer.py").is_file())
        self.assertTrue((dest / "aoi_train_studio/core/obb_trainer.py").is_file())
        self.assertFalse((dest / "aoi_train_studio/app.py").exists())
