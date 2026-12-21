"""V3 本机训练子进程。只接受工作台数据目录，不启动远程服务。"""
import json
import math
import os
from pathlib import Path
import sys

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def pictures(folder):
    if not folder.is_dir():
        raise ValueError(f"缺少目录 {folder}")
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXT)


def cls_data(root):
    # 用导出时保留的窗口记录识别已经人工纠正的错例。
    hard = set()
    manifest = root / "manifest.jsonl"
    if manifest.exists():
        with manifest.open(encoding="utf8") as stream:
            for line in stream:
                item = json.loads(line)
                if any(o.get("result") in ("NG", "OK") and o["result"] != item["label"]
                       for o in item["observations"]):
                    hard.add(item["hash"])
    splits = []
    for split in ("train", "val"):
        rows = []
        for idx, name in enumerate(("NG", "OK")):
            files = pictures(root / split / name)
            if not files:
                raise ValueError(f"{split}/{name} 缺少样本，请补充并重新导出")
            rows.extend((p, idx, 0, 0, p.stem in hard) for p in files)
            print(f"{split}/{name}  {len(files)} 张")
        splits.append(rows)
    return splits


def progress(epoch, text):
    print(f"@epoch {epoch} {text}", flush=True)


def train_cls(c, root, out):
    import torch
    from aoi_train_studio.core import cls_trainer as cls

    train, val = cls_data(root)
    cls.seed_everything()
    arch = "vit_tiny_patch16_224"
    names = []
    checkpoint = None
    if c["weight"]:
        checkpoint = torch.load(c["weight"], map_location="cpu", weights_only=False)
        if checkpoint.get("class_to_idx") != {"NG": 0, "OK": 1}:
            raise ValueError("需要训练工作台完整 PTH，类别顺序须为 NG=0、OK=1")
        names = checkpoint["comp_names"]
    model = cls.MultiTaskSolderModel(arch, max(1, len(names)))
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        print("已严格加载完整 CLS 权重")
    # 工作台二分类标签不提供辅助器件类别，保留原辅助头。
    model.head_comp.requires_grad_(False)
    device = c["device"]
    model.to(device)
    train_tf, val_tf = cls.get_transforms(224)
    sampler = cls.build_stratified_sampler(train)
    loader = torch.utils.data.DataLoader
    batches = loader(cls.SolderDataset(train, train_tf), batch_size=c["batch"], sampler=sampler)
    validation = loader(cls.SolderDataset(val, val_tf), batch_size=c["batch"])
    loss_fn = cls.FocalLoss(alpha=torch.tensor([2.5, 1.], device=device), gamma=2.)
    optim = torch.optim.AdamW([dict(params=model.backbone.parameters(), lr=c["lr"]*.2),
                               dict(params=model.head_defect.parameters(), lr=c["lr"])], weight_decay=.03)
    best = None
    path = out / "best.pth"
    for epoch in range(1, c["epochs"]+1):
        model.train()
        total = 0.
        for images, labels, *_ in batches:
            optim.zero_grad(set_to_none=True)
            loss = loss_fn(model(images.to(device))[0], labels.to(device))
            if not torch.isfinite(loss):
                raise ValueError("训练损失异常，请检查学习率和数据")
            loss.backward()
            optim.step()
            total += loss.item()
        model.eval()
        targets, scores = [], []
        with torch.no_grad():
            for images, labels, *_ in validation:
                targets.extend(labels.tolist())
                scores.extend(model(images.to(device))[0].softmax(1)[:, 1].tolist())
        th, fp, acc, f2 = cls.print_confidence_metrics(targets, scores)
        rank = (fp, -acc, -f2)
        if best is None or rank < best:
            best = rank
            torch.save(dict(epoch=epoch, model_state_dict=model.state_dict(), comp_names=names,
                            class_to_idx={"NG": 0, "OK": 1}, best_min_fp=fp, best_acc=acc,
                            best_f2=f2, best_threshold=float(th), report_names=names), path)
            print("更新最佳权重", path.name)
        progress(epoch, f"损失 {total/len(batches):.5f}   准确率 {acc:.2%}   漏放 {fp}   阈值 {th:.2f}")
    return cls.export_cls_onnx(str(path), str(out), "benchuang_cls_candidate.onnx", arch)


def obb_data(root):
    import yaml
    doc = yaml.safe_load((root / "data.yaml").read_text(encoding="utf8"))
    names = doc["names"]
    if isinstance(names, dict):
        names = [names[i] for i in range(len(names))]
    if not names or len(set(names)) != len(names) or not all(isinstance(n, str) and n for n in names):
        raise ValueError("类别表为空、重名或格式错误")
    for split in ("train", "val"):
        files = pictures(root / split / "images")
        count = 0
        for image in files:
            label = root / split / "labels" / (image.stem + ".txt")
            for row in label.read_text(encoding="utf8").splitlines():
                if not row.strip():
                    continue
                values = row.split()
                if (len(values) != 9 or not 0 <= int(values[0]) < len(names)
                        or not all(0 <= float(v) <= 1 for v in values[1:])):
                    raise ValueError(f"无效 OBB 标签 {label}")
                count += 1
        if not count:
            raise ValueError(f"{split} 中没有有效旋转框")
        print(f"{split}   {len(files)} 张   {count} 个框")
    return names


def train_obb(c, root, out):
    import yaml
    from ultralytics import YOLO
    from aoi_train_studio.core.obb_trainer import DEFAULT_OBB_CONFIG as defaults
    from workbench_classes import OBB_CLASS_NAMES

    names = obb_data(root)
    model = YOLO(c["weight"] or "yolo11n-obb.yaml")
    if model.task != "obb":
        raise ValueError("请选择 OBB 权重")
    if c["finetune"] and [model.names[i] for i in range(len(model.names))] != names:
        raise ValueError("增训要求类别名称、数量、编号与原 PT 完全一致")
    if names != OBB_CLASS_NAMES:
        print("注意：类别表与奔创在线模型不同，产物仅供离线验证")
    data = out / "data.yaml"
    data.write_text(yaml.safe_dump(dict(path=root.as_posix(), train="train/images",
                                       val="val/images", names=names), allow_unicode=True), encoding="utf8")

    def report(trainer):
        if trainer.epoch >= c["epochs"]:
            return  # Ultralytics 最后的独立验证不计为新一轮
        fields = "  ".join(f"{k} {float(v):.4f}" for k, v in trainer.metrics.items() if "mAP" in k)
        progress(trainer.epoch+1, fields or "验证完成")

    model.add_callback("on_fit_epoch_end", report)
    model.train(data=str(data), epochs=c["epochs"], batch=c["batch"], imgsz=c["size"],
                device=c["device"], workers=0, project=str(out), name="obb", exist_ok=False,
                optimizer=defaults["optimizer"], lr0=c["lr"], cos_lr=True, amp=False,
                fliplr=0., flipud=0., degrees=defaults["aug_degrees"], scale=defaults["aug_scale"],
                mosaic=defaults["aug_mosaic"], close_mosaic=min(10, c["epochs"]-1),
                cls=defaults["cls_loss_weight"], box=defaults["box_loss_weight"],
                dfl=defaults["dfl_loss_weight"], plots=False)
    best = Path(model.trainer.best)
    if not best.is_file():
        raise ValueError("未生成最佳 OBB 权重")
    exporter = YOLO(str(best))
    if getattr(exporter.model, "end2end", False):
        exporter.model.end2end = False
    return exporter.export(format="onnx", imgsz=c["size"], dynamic=True, simplify=False,
                           opset=defaults["onnx_opset"], device="cpu")


def run(config):
    c = json.loads(config.read_text(encoding="utf8"))
    root, out = Path(c["data"]), config.parent
    if not root.is_dir() or c["kind"] not in ("CLS", "OBB"):
        raise ValueError("无效数据集或任务类型")
    if not math.isfinite(c["lr"]) or c["lr"] <= 0:
        raise ValueError("学习率必须大于 0")
    if c["weight"] and not Path(c["weight"]).is_file():
        raise FileNotFoundError(c["weight"])
    if not c["weight"] and c["finetune"]:
        raise ValueError("缺少初始权重")
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", HF_HUB_OFFLINE="1",
                      YOLO_CONFIG_DIR=str(out / "config"), OMP_NUM_THREADS="2")
    import torch
    if c["device"].startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请检查训练环境或选择 CPU")
    train = train_cls if c["kind"] == "CLS" else train_obb
    artifact = Path(train(c, root, out))
    import onnxruntime as ort
    session = ort.InferenceSession(str(artifact), providers=["CPUExecutionProvider"])
    import numpy as np
    size = c["size"]
    sample = np.zeros((1, 3, size, size), dtype=np.float32)
    output = session.run(None, {session.get_inputs()[0].name: sample})[0]
    if not np.isfinite(output).all():
        raise ValueError("候选模型输出包含无效数值")
    shape = output.shape
    if c["kind"] == "CLS" and shape != (1, 2):
        raise ValueError(f"分类输出异常 {shape}")
    print("ONNX 输出", shape)
    if c["kind"] == "OBB" and 231 not in shape:
        print("注意：输出不符合当前奔创在线 231 维要求，请仅用于离线验证")
    print("候选模型", artifact)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
