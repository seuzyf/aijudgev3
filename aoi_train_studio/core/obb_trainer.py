"""
YOLO-OBB 旋转框与 4 方向极性检测训练 + 断点续训 + ONNX 导出 + 360° 角度融合验证模块
"""
import argparse
import json
import math
import os
import random
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path

import torch
import yaml

IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
BG_FOLDER_KEYWORDS = {"bg", "labels-bg", "background", "labels-background"}
FOLDER_PATTERN = re.compile(r"^labels-(.+)-(\d+)$", re.IGNORECASE)
ROT_FILE_PATTERN = re.compile(r"^(.*?)(?:_(?:ccw|cw|rot)_?(?:90|180|270|0))?$", re.IGNORECASE)

DEFAULT_OBB_CONFIG = {
    "auto_resume": True,
    "force_restart": False,
    "root_dir": r"D:\obb\input",
    "extra_bg_search_roots": [r"D:\obb\angle", r"D:\obb", "./"],
    "project_name": "obb_detection",
    "output_dir": "obb_dataset",
    "model_name": "yolo26l-obb.pt",
    "epochs": 500,
    "patience": 30,
    "img_size": 1024,
    "batch_size": 16,
    "train_ratio": 0.8,
    "onnx_opset": 12,
    "onnx_out_dir": "./model",
    "onnx_out_name": "benchuang.onnx",
    "onnx_dynamic": True,
    "onnx_simplify": True,
    "optimizer": "SGD",
    "lr0": 0.01,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "cls_loss_weight": 1.2,
    "box_loss_weight": 7.5,
    "dfl_loss_weight": 1.5,
    "workers": 8,
    "max_bg_ratio": None,
    "aug_fliplr": 0.0,
    "aug_flipud": 0.0,
    "aug_degrees": 30.0,
    "aug_scale": 0.2,
    "aug_mosaic": 0.5,
    "close_mosaic": 30,
}


def emit_event(event_type: str, payload: dict):
    line = json.dumps({"type": event_type, "payload": payload}, ensure_ascii=False)
    print(f"@@EVENT@@{line}", flush=True)


def parse_subdir_info(subdir_name: str):
    match = FOLDER_PATTERN.match(subdir_name)
    if match:
        comp_name = match.group(1)
        angle_deg = int(match.group(2))
        class_name = f"{comp_name}-{angle_deg}"
        return class_name, comp_name, angle_deg
    raw_name = subdir_name.replace("labels-", "", 1)
    return raw_name, raw_name, 0


def extract_stem_group_id(filename: str):
    stem = os.path.splitext(filename)[0]
    match = ROT_FILE_PATTERN.match(stem)
    return match.group(1) if match else stem


def convert_labels(src_lbl_path: str, dst_lbl_path: str, new_class_id: int):
    with open(src_lbl_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    new_lines = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 9:
            print(f"警告: 标签格式错误 (期望9个值): {line} in {src_lbl_path}")
            continue
        try:
            coords = list(map(float, parts[1:]))
            if not all(0.0 <= c <= 1.0 for c in coords):
                coords = [max(0.0, min(1.0, c)) for c in coords]
        except ValueError:
            print(f"警告: 坐标非数值: {line} in {src_lbl_path}")
            continue
        coord_str = " ".join(f"{c:.6f}" for c in coords)
        new_lines.append(f"{new_class_id} {coord_str}\n")

    with open(dst_lbl_path, "w", encoding="utf-8") as f:
        f.writelines(new_lines)


def collect_bg_folders(search_roots):
    found_dirs = []
    seen_paths = set()
    for root in search_roots:
        if not root or not os.path.exists(root):
            continue
        for d in os.listdir(root):
            full_path = os.path.abspath(os.path.join(root, d))
            if os.path.isdir(full_path) and d.lower() in BG_FOLDER_KEYWORDS:
                if full_path not in seen_paths:
                    seen_paths.add(full_path)
                    found_dirs.append(full_path)
    return found_dirs


def fuse_obb_and_folder_angle(xywhr, pred_cls_id, class_meta):
    cx, cy, w, h, angle_rad = xywhr
    meta = class_meta[int(pred_cls_id)]
    comp_name = meta["comp_name"]
    dir_branch_deg = meta["angle_deg"]

    obb_deg = math.degrees(angle_rad)
    if w < h:
        obb_deg += 90.0
    obb_axis_180 = obb_deg % 180.0

    cand_1 = obb_axis_180
    cand_2 = (obb_axis_180 + 180.0) % 360.0

    def angular_diff(a, b):
        diff = abs(a - b) % 360.0
        return min(diff, 360.0 - diff)

    final_angle_360 = (
        cand_1 if angular_diff(cand_1, dir_branch_deg) <= angular_diff(cand_2, dir_branch_deg) else cand_2
    )
    if angular_diff(final_angle_360, dir_branch_deg) > 45.0:
        offset = ((obb_deg - dir_branch_deg + 45.0) % 90.0) - 45.0
        final_angle_360 = (dir_branch_deg + offset) % 360.0

    return {
        "class_name": meta["class_name"],
        "component": comp_name,
        "dir_deg": dir_branch_deg,
        "final_angle_360": round(final_angle_360, 2),
    }


def inspect_resume_checkpoint(project_name: str, output_dir: str):
    last_pt_path = Path(project_name) / "train" / "weights" / "last.pt"
    data_yaml_path = Path(output_dir) / "data.yaml"
    info = {
        "can_resume": False,
        "last_pt_path": str(last_pt_path.resolve()),
        "last_epoch": None,
        "data_yaml_exists": data_yaml_path.exists(),
    }
    if not last_pt_path.exists():
        return info
    try:
        ckpt = torch.load(str(last_pt_path), map_location="cpu", weights_only=False)
        epoch = ckpt.get("epoch", -1)
        info["last_epoch"] = int(epoch) + 1 if epoch >= 0 else -1
        info["can_resume"] = bool(epoch >= 0 and data_yaml_path.exists())
    except Exception:
        pass
    return info


def scan_obb_dataset(cfg: dict) -> dict:
    root_dir = cfg.get("root_dir", r"D:\obb\input")
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(f"OBB 数据根目录不存在: {root_dir}")

    all_subdirs = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
    raw_obj_subdirs = [
        d for d in all_subdirs if d.startswith("labels-") and d.lower() not in BG_FOLDER_KEYWORDS
    ]
    if not raw_obj_subdirs:
        raise FileNotFoundError(f"未找到有效的目标类别子文件夹 (labels-*)，请检查目录: {root_dir}")

    parsed_subdirs = []
    for d in raw_obj_subdirs:
        cls_name, comp_name, angle_deg = parse_subdir_info(d)
        src_dir = os.path.join(root_dir, d)
        files = os.listdir(src_dir)
        file_set = set(files)
        img_files = [f for f in files if f.lower().endswith(IMG_EXTENSIONS)]
        valid_pairs = 0
        missing_lbl = 0
        stems = set()
        for img_file in img_files:
            if (os.path.splitext(img_file)[0] + ".txt") in file_set:
                valid_pairs += 1
                stems.add(extract_stem_group_id(img_file))
            else:
                missing_lbl += 1
        parsed_subdirs.append(
            {
                "subdir": d,
                "class_name": cls_name,
                "comp_name": comp_name,
                "angle_deg": angle_deg,
                "valid_images": valid_pairs,
                "missing_labels": missing_lbl,
                "unique_stems": len(stems),
            }
        )
    parsed_subdirs.sort(key=lambda x: (x["comp_name"], x["angle_deg"]))
    for idx, item in enumerate(parsed_subdirs):
        item["class_id"] = idx

    extra_roots = [root_dir] + list(cfg.get("extra_bg_search_roots", []))
    bg_dirs = collect_bg_folders(extra_roots)
    bg_count = 0
    seen_bg = set()
    for bg_dir in bg_dirs:
        for r_p, _, files in os.walk(bg_dir):
            for f in files:
                if f.lower().endswith(IMG_EXTENSIONS):
                    fp = os.path.abspath(os.path.join(r_p, f))
                    if fp not in seen_bg:
                        seen_bg.add(fp)
                        bg_count += 1

    resume_info = inspect_resume_checkpoint(
        cfg.get("project_name", "obb_detection"),
        cfg.get("output_dir", "obb_dataset"),
    )

    return {
        "root_dir": os.path.abspath(root_dir),
        "nc": len(parsed_subdirs),
        "classes": parsed_subdirs,
        "total_pos_images": sum(x["valid_images"] for x in parsed_subdirs),
        "total_missing_labels": sum(x["missing_labels"] for x in parsed_subdirs),
        "bg_dirs": bg_dirs,
        "bg_images": bg_count,
        "resume_info": resume_info,
    }


def run_obb_training(cfg: dict):
    from ultralytics import YOLO

    t0 = time.time()
    c = {**DEFAULT_OBB_CONFIG, **cfg}
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    root_dir = c["root_dir"]
    project_name = c["project_name"]
    output_dir = c["output_dir"]
    epochs = int(c["epochs"])

    emit_event(
        "init",
        {
            "mode": "yolo_obb",
            "workers": 1,
            "groups": [project_name],
            "total_epochs": epochs,
        },
    )
    emit_event("group_status", {"group": project_name, "status": "扫描与准备数据集...", "total_epochs": epochs})

    print(f"使用设备: {device} | 模型: {c['model_name']}", flush=True)
    if not os.path.exists(root_dir):
        raise FileNotFoundError(f"数据根目录不存在: {root_dir}")

    all_subdirs = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
    raw_obj_subdirs = [
        d for d in all_subdirs if d.startswith("labels-") and d.lower() not in BG_FOLDER_KEYWORDS
    ]
    if not raw_obj_subdirs:
        raise FileNotFoundError(f"未找到有效的目标类别子文件夹 (labels-*)，请检查 ROOT_DIR: {root_dir}")

    parsed_subdirs = []
    for d in raw_obj_subdirs:
        cls_name, comp_name, angle_deg = parse_subdir_info(d)
        parsed_subdirs.append(
            {
                "subdir": d,
                "class_name": cls_name,
                "comp_name": comp_name,
                "angle_deg": angle_deg,
            }
        )
    parsed_subdirs.sort(key=lambda x: (x["comp_name"], x["angle_deg"]))

    class_names = [item["class_name"] for item in parsed_subdirs]
    nc = len(class_names)
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    class_meta = {i: item for i, item in enumerate(parsed_subdirs)}

    train_img_dir = os.path.join(output_dir, "train", "images")
    train_lbl_dir = os.path.join(output_dir, "train", "labels")
    val_img_dir = os.path.join(output_dir, "val", "images")
    val_lbl_dir = os.path.join(output_dir, "val", "labels")
    data_yaml_path = os.path.join(output_dir, "data.yaml")

    resume_info = inspect_resume_checkpoint(project_name, output_dir)
    last_pt_path = Path(project_name) / "train" / "weights" / "last.pt"
    resuming = bool(c.get("auto_resume", True)) and not bool(c.get("force_restart", False)) and resume_info["can_resume"]

    def _on_fit_epoch_end(trainer):
        ep = int(getattr(trainer, "epoch", 0)) + 1
        total_ep = int(getattr(trainer, "epochs", epochs))
        metrics = getattr(trainer, "metrics", {}) or {}
        loss_items = getattr(trainer, "tloss", None)
        loss_val = float(loss_items.sum().item()) if loss_items is not None else 0.0
        map50 = float(metrics.get("metrics/mAP50(B)", 0.0))
        map50_95 = float(metrics.get("metrics/mAP50-95(B)", 0.0))
        emit_event(
            "group_epoch",
            {
                "group": project_name,
                "epoch": ep,
                "total_epochs": total_ep,
                "loss": round(loss_val, 4),
                "acc": round(map50, 4),
                "f2": round(map50_95, 4),
                "fp": 0,
                "best_fp": 0,
                "patience": 0,
                "max_patience": int(c.get("patience", 30)),
            },
        )

    if resuming:
        print("=" * 68)
        print(f"🔄 检测到未完成的训练断点: {last_pt_path} (上次已到 Epoch {resume_info['last_epoch']})")
        print("🚀 已开启无缝续训模式：保留原数据集，继续训练！")
        print("=" * 68, flush=True)
        emit_event("group_status", {"group": project_name, "status": "断点续训中...", "total_epochs": epochs})

        model = YOLO(str(last_pt_path))
        model.add_callback("on_fit_epoch_end", _on_fit_epoch_end)
        results = model.train(resume=True)
    else:
        if c.get("force_restart", False) and last_pt_path.exists():
            print("🧹 FORCE_RESTART=True，清理旧训练断点...", flush=True)
            shutil.rmtree(Path(project_name) / "train", ignore_errors=True)

        search_roots = [root_dir] + list(c.get("extra_bg_search_roots", []))
        bg_dir_paths = collect_bg_folders(search_roots)

        print(f"检测到 {nc} 个方向类别:")
        for idx, name in enumerate(class_names):
            print(f"  Class ID {idx} -> {name} ({class_meta[idx]['comp_name']}, {class_meta[idx]['angle_deg']}°)")

        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        for d in [train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir]:
            os.makedirs(d, exist_ok=True)

        obj_pairs = []
        for item in parsed_subdirs:
            subdir = item["subdir"]
            cls_name = item["class_name"]
            comp_name = item["comp_name"]
            src_dir = os.path.join(root_dir, subdir)
            files = os.listdir(src_dir)
            file_set = set(files)
            img_files = sorted([f for f in files if f.lower().endswith(IMG_EXTENSIONS)])
            for img_file in img_files:
                base = os.path.splitext(img_file)[0]
                txt_file = base + ".txt"
                if txt_file in file_set:
                    stem_group = extract_stem_group_id(img_file)
                    obj_pairs.append(
                        {
                            "img": os.path.join(src_dir, img_file),
                            "lbl": os.path.join(src_dir, txt_file),
                            "class_name": cls_name,
                            "comp_name": comp_name,
                            "orig_filename": img_file,
                            "group_id": f"{comp_name}::{stem_group}",
                            "is_bg": False,
                        }
                    )

        bg_pairs = []
        seen_bg_files = set()
        for bg_idx, bg_dir_path in enumerate(bg_dir_paths):
            for root_p, _, files in os.walk(bg_dir_path):
                img_files = sorted([f for f in files if f.lower().endswith(IMG_EXTENSIONS)])
                for img_file in img_files:
                    full_img_path = os.path.abspath(os.path.join(root_p, img_file))
                    if full_img_path in seen_bg_files:
                        continue
                    seen_bg_files.add(full_img_path)
                    stem_group = extract_stem_group_id(img_file)
                    rel_sub = os.path.relpath(root_p, bg_dir_path).replace("\\", "_").replace("/", "_").strip(".")
                    unique_orig_name = f"{rel_sub}_{img_file}" if rel_sub else img_file
                    bg_pairs.append(
                        {
                            "img": full_img_path,
                            "lbl": None,
                            "class_name": "bg",
                            "comp_name": "bg",
                            "orig_filename": unique_orig_name,
                            "group_id": f"bg::{bg_idx}::{rel_sub}::{stem_group}",
                            "is_bg": True,
                        }
                    )

        if not obj_pairs:
            raise RuntimeError("未收集到任何有效的目标正样本！")

        max_bg_ratio = c.get("max_bg_ratio")
        if max_bg_ratio is not None and float(max_bg_ratio) > 0:
            max_bg = max(1, int(len(obj_pairs) * float(max_bg_ratio)))
            if len(bg_pairs) > max_bg:
                random.seed(42)
                bg_pairs = random.sample(bg_pairs, max_bg)

        random.seed(42)
        train_ratio = float(c.get("train_ratio", 0.8))
        train_pairs, val_pairs = [], []
        unique_comp_names = sorted(list({item["comp_name"] for item in parsed_subdirs}))

        for comp in unique_comp_names:
            comp_items = [p for p in obj_pairs if p["comp_name"] == comp]
            groups = defaultdict(list)
            for p in comp_items:
                groups[p["group_id"]].append(p)
            group_keys = list(groups.keys())
            random.shuffle(group_keys)
            split_idx = int(len(group_keys) * train_ratio)
            if len(group_keys) > 1:
                split_idx = max(1, min(len(group_keys) - 1, split_idx))
            else:
                split_idx = len(group_keys)
            for gk in group_keys[:split_idx]:
                train_pairs.extend(groups[gk])
            for gk in group_keys[split_idx:]:
                val_pairs.extend(groups[gk])

        if bg_pairs:
            bg_groups = defaultdict(list)
            for p in bg_pairs:
                bg_groups[p["group_id"]].append(p)
            bg_keys = list(bg_groups.keys())
            random.shuffle(bg_keys)
            split_bg_idx = (
                max(1, min(len(bg_keys) - 1, int(len(bg_keys) * train_ratio)))
                if len(bg_keys) > 1
                else 1
            )
            for gk in bg_keys[:split_bg_idx]:
                train_pairs.extend(bg_groups[gk])
            for gk in bg_keys[split_bg_idx:]:
                val_pairs.extend(bg_groups[gk])

        print(
            f"数据集划分完成 -> 训练集: {len(train_pairs)} 张 | 验证集: {len(val_pairs)} 张 | 背景负样本: {len(bg_pairs)} 张",
            flush=True,
        )

        def process_and_copy(pairs, target_img_dir, target_lbl_dir):
            for pair in pairs:
                base_name, ext = os.path.splitext(pair["orig_filename"])
                unique_name = f"{pair['class_name']}_{base_name}{ext}"
                lbl_name = f"{pair['class_name']}_{base_name}.txt"
                shutil.copy2(pair["img"], os.path.join(target_img_dir, unique_name))
                dst_lbl = os.path.join(target_lbl_dir, lbl_name)
                if pair["is_bg"]:
                    with open(dst_lbl, "w", encoding="utf-8"):
                        pass
                else:
                    convert_labels(pair["lbl"], dst_lbl, class_to_idx[pair["class_name"]])

        process_and_copy(train_pairs, train_img_dir, train_lbl_dir)
        process_and_copy(val_pairs, val_img_dir, val_lbl_dir)

        data = {
            "path": os.path.abspath(output_dir).replace("\\", "/"),
            "train": "train/images",
            "val": "val/images",
            "nc": nc,
            "names": {i: name for i, name in enumerate(class_names)},
        }
        with open(data_yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

        emit_event("group_status", {"group": project_name, "status": "YOLO-OBB 训练中...", "total_epochs": epochs})

        model = YOLO(c["model_name"])
        model.add_callback("on_fit_epoch_end", _on_fit_epoch_end)
        results = model.train(
            data=data_yaml_path,
            task="obb",
            epochs=epochs,
            imgsz=int(c["img_size"]),
            batch=int(c["batch_size"]),
            project=project_name,
            name="train",
            exist_ok=True,
            device=device,
            patience=int(c["patience"]),
            cos_lr=True,
            warmup_epochs=3,
            verbose=True,
            workers=int(c["workers"]),
            optimizer=c["optimizer"],
            lr0=float(c["lr0"]),
            lrf=float(c["lrf"]),
            momentum=float(c["momentum"]),
            weight_decay=float(c["weight_decay"]),
            cls=float(c["cls_loss_weight"]),
            box=float(c["box_loss_weight"]),
            dfl=float(c["dfl_loss_weight"]),
            degrees=float(c["aug_degrees"]),
            fliplr=float(c["aug_fliplr"]),
            flipud=float(c["aug_flipud"]),
            scale=float(c["aug_scale"]),
            mosaic=float(c["aug_mosaic"]),
            close_mosaic=int(c["close_mosaic"]),
        )

    emit_event("group_status", {"group": project_name, "status": "导出 ONNX 并执行角度融合抽检...", "total_epochs": epochs})

    save_dir = (
        Path(results.save_dir)
        if (hasattr(results, "save_dir") and results.save_dir)
        else (Path(project_name) / "train")
    )
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"未找到最佳权重: {best_pt}")

    export_model = YOLO(str(best_pt))
    export_model.export(
        format="onnx",
        opset=int(c["onnx_opset"]),
        simplify=bool(c.get("onnx_simplify", True)),
        imgsz=int(c["img_size"]),
        half=False,
        dynamic=bool(c.get("onnx_dynamic", True)),
        device="cpu",
    )

    onnx_src = best_pt.with_suffix(".onnx")
    dest_dir = c.get("onnx_out_dir", "./model")
    os.makedirs(dest_dir, exist_ok=True)
    out_name = c.get("onnx_out_name", "benchuang.onnx")
    if not out_name.lower().endswith(".onnx"):
        out_name += ".onnx"
    dest_path = os.path.abspath(os.path.join(dest_dir, out_name))
    if os.path.exists(dest_path):
        os.remove(dest_path)
    shutil.move(str(onnx_src), dest_path)
    print(f"✅ ONNX 模型已保存至: {dest_path}", flush=True)

    sample_results = []
    if os.path.exists(val_img_dir):
        val_pos_samples = [
            os.path.join(val_img_dir, f)
            for f in os.listdir(val_img_dir)
            if f.lower().endswith(IMG_EXTENSIONS) and not f.startswith("bg_")
        ]
        if val_pos_samples:
            sample_img = val_pos_samples[0]
            onnx_infer = YOLO(dest_path, task="obb")
            preds = onnx_infer.predict(sample_img, imgsz=int(c["img_size"]), conf=0.25, verbose=False)
            for r in preds:
                if r.obb is not None and len(r.obb) > 0:
                    for xywhr, cls_id, conf in zip(
                        r.obb.xywhr.cpu().numpy(),
                        r.obb.cls.cpu().numpy(),
                        r.obb.conf.cpu().numpy(),
                    ):
                        res = fuse_obb_and_folder_angle(xywhr, cls_id, class_meta)
                        res["conf"] = round(float(conf), 3)
                        res["sample_image"] = os.path.basename(sample_img)
                        sample_results.append(res)
                        print(
                            f"[抽检] {res['class_name']} | 置信度={res['conf']:.3f} | "
                            f"基准={res['dir_deg']}° -> 融合精确角度={res['final_angle_360']}°",
                            flush=True,
                        )

    elapsed = round(time.time() - t0, 1)
    summary = {
        "group": project_name,
        "best_epoch": epochs,
        "best_min_fp": 0,
        "best_acc": 0.0,
        "best_threshold": 0.25,
        "elapsed_sec": elapsed,
        "ckpt_path": str(best_pt.resolve()),
        "onnx_path": dest_path,
        "sample_detections": sample_results,
    }
    emit_event("group_done", summary)
    emit_event("summary", {"elapsed_sec": elapsed, "summaries": [summary], "failed": []})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO-OBB Polarity Trainer")
    parser.add_argument("--config", required=True, help="JSON 配置文件路径")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg_data = json.load(f)
    run_obb_training(cfg_data)
