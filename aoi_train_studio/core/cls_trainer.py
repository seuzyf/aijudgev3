import inspect
"""
统一 ViT 多任务二分类训练 + ONNX/PTH 导出引擎
支持 3 种训练/导出粒度 (export_mode):
  - "merged":        将所有大类/元器件合并为 1 个统一模型导出
  - "per_group":     按大类分别训练并导出 (如 CHIP类、Diode、Others；自动跳过空目录如 IC类)
  - "per_component": 按元器件分别训练并导出 (如 焊前电容、焊前电感、焊前LED 等)
支持 3 种产出格式 (output_format):
  - "both": 同时保留最优 .pth 权重并导出 .onnx
  - "pth":  仅保存最优 .pth 权重
  - "onnx": 训练并导出 .onnx（导出后清理临时 .pth）
"""
import argparse
import gc
import json
import multiprocessing as mp
import os
import queue
import random
import sys
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    fbeta_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
import timm

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

DEFAULT_CLS_CONFIG = {
    "data_dir": r"D:\efl\焊前-二分类样本",
    "export_mode": "per_group",      # "merged" | "per_group" | "per_component"
    "output_format": "both",         # "both" | "pth" | "onnx"
    "selected_tasks": None,          # None=全部有效任务，或指定 display_name 列表
    "val_ratio": 0.2,
    "seed": 42,
    "max_parallel_workers": 4,
    "log_dir": "./logs",
    "model_name": "vit_tiny_patch16_224",
    "img_size": 224,
    "batch_size": 32,
    "epochs": 100,
    "lr": 1.5e-4,
    "num_workers": 0,
    "weight_path": "./vit.pth",
    "save_dir": "./checkpoints",
    "onnx_out_dir": "./model",
    "onnx_out_prefix": "benchuang_cls",
    "onnx_opset": 14,
    "onnx_dynamic_batch": True,
    "enable_hard_example_mode": True,
    "hard_ok_keywords": ["过杀", "判定为良品"],
    "hard_ng_keywords": ["漏杀", "判定为不良", "着重注意"],
    "hard_ng_sample_boost": 3.0,
    "hard_ok_sample_boost": 2.0,
    "target_ng_batch_ratio": 0.35,
    "ng_loss_weight": 2.5,
    "focal_gamma": 2.0,
    "aux_comp_loss_weight": 0.3,
    "min_ok_recall": 0.85,
    "early_stop_patience": 12,
}


def emit_event(event_type: str, payload: dict):
    line = json.dumps({"type": event_type, "payload": payload}, ensure_ascii=False)
    print(f"@@EVENT@@{line}", flush=True)


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def infer_folder_label_and_hard(
    folder_name: str,
    enable_hard: bool = True,
    hard_ok_keywords=("过杀", "判定为良品"),
    hard_ng_keywords=("漏杀", "判定为不良", "着重注意"),
):
    if enable_hard:
        if any(kw and kw in folder_name for kw in hard_ok_keywords):
            return 1, True
        if any(kw and kw in folder_name for kw in hard_ng_keywords):
            return 0, True

    uname = folder_name.strip().upper()
    if uname.endswith(("-NG", "_NG")):
        return 0, False
    if uname.endswith(("-OK", "_OK")):
        return 1, False
    return None, False


def strip_ng_ok_suffix(folder_name: str) -> str:
    """保留 焊前/焊后 前缀，仅去除末尾 -NG/-OK/_NG/_OK，用于按元器件级别命名"""
    name = folder_name.strip()
    upper = name.upper()
    for suf in ("-NG", "_NG", "-OK", "_OK"):
        idx = upper.rfind(suf)
        if idx != -1 and idx + len(suf) == len(name):
            name = name[:idx].strip(" -_")
            break
    return name if name else folder_name


def parse_component_name(folder_name: str) -> str:
    """用于辅助头与统计报告的规范化名称"""
    name = strip_ng_ok_suffix(folder_name)
    for pref in ("焊后", "焊前"):
        if name.startswith(pref):
            name = name[len(pref) :]
            break
    name = name.strip(" -_")
    return name if name else folder_name


def _has_direct_dataset_layout(
    folder: Path,
    enable_hard: bool = True,
    hard_ok_keywords=("过杀", "判定为良品"),
    hard_ng_keywords=("漏杀", "判定为不良", "着重注意"),
) -> bool:
    if (folder / "ng").is_dir() and (folder / "ok").is_dir():
        return True
    for sub in folder.iterdir():
        if sub.is_dir():
            label, _ = infer_folder_label_and_hard(
                sub.name, enable_hard, hard_ok_keywords, hard_ng_keywords
            )
            if label is not None:
                return True
    return False


def discover_raw_groups(
    root_dir: Path,
    enable_hard: bool = True,
    hard_ok_keywords=("过杀", "判定为良品"),
    hard_ng_keywords=("漏杀", "判定为不良", "着重注意"),
):
    if not root_dir.is_dir():
        raise FileNotFoundError(f"数据根目录不存在: {root_dir}")

    if _has_direct_dataset_layout(root_dir, enable_hard, hard_ok_keywords, hard_ng_keywords):
        return [(None, root_dir)]

    groups = []
    for sub in sorted(root_dir.iterdir(), key=lambda p: p.name):
        if sub.is_dir() and _has_direct_dataset_layout(
            sub, enable_hard, hard_ok_keywords, hard_ng_keywords
        ):
            groups.append((sub.name, sub))

    if not groups:
        raise FileNotFoundError(
            f"在 {root_dir.resolve()} 下未检测到有效的数据集布局。\n"
            f"支持：1) ng/ok  2) <元件>-NG/-OK  3) <大类名>/<元件>-NG/-OK"
        )
    return groups


def _scan_single_folder(
    folder: Path,
    group_prefix: str = "",
    enable_hard: bool = True,
    hard_ok_keywords=("过杀", "判定为良品"),
    hard_ng_keywords=("漏杀", "判定为不良", "着重注意"),
):
    items = []
    prefix = f"{group_prefix}/" if group_prefix else ""

    if (folder / "ng").is_dir() and (folder / "ok").is_dir():
        for label, sub_name in [(0, "ng"), (1, "ok")]:
            top = folder / sub_name
            for p in top.rglob("*"):
                if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS:
                    raw_name = p.parent.name if p.parent != top else "其他"
                    _, hard = infer_folder_label_and_hard(
                        raw_name, enable_hard, hard_ok_keywords, hard_ng_keywords
                    )
                    base = parse_component_name(raw_name)
                    name = f"[难例]{prefix}{base}" if hard else f"{prefix}{base}"
                    items.append((p, label, name, hard))

    for sub in sorted(folder.iterdir(), key=lambda p: p.name):
        if not sub.is_dir() or sub.name.lower() in ("ng", "ok"):
            continue
        label, hard = infer_folder_label_and_hard(
            sub.name, enable_hard, hard_ok_keywords, hard_ng_keywords
        )
        if label is None:
            continue
        base_name = parse_component_name(sub.name)
        report_name = f"[难例]{prefix}{base_name}" if hard else f"{prefix}{base_name}"
        for p in sub.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS:
                items.append((p, label, report_name, hard))

    return items


def _scan_component_buckets(
    raw_groups,
    enable_hard: bool = True,
    hard_ok_keywords=("过杀", "判定为良品"),
    hard_ng_keywords=("漏杀", "判定为不良", "着重注意"),
):
    """
    为 per_component 模式按元器件粒度归集文件夹/图片。
    例如 CHIP类/焊前电容-NG + CHIP类/焊前电容-OK -> bucket (CHIP类, 焊前电容)
    """
    buckets = defaultdict(list)  # (group_name, comp_stem) -> list of (Path, label, report_name, is_hard)

    for g_name, g_path in raw_groups:
        g_label = g_name or ""
        if (g_path / "ng").is_dir() and (g_path / "ok").is_dir():
            for label, sub_name in [(0, "ng"), (1, "ok")]:
                top = g_path / sub_name
                for p in top.rglob("*"):
                    if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS:
                        raw_name = p.parent.name if p.parent != top else "其他"
                        _, hard = infer_folder_label_and_hard(
                            raw_name, enable_hard, hard_ok_keywords, hard_ng_keywords
                        )
                        comp_stem = strip_ng_ok_suffix(raw_name)
                        r_name = f"[难例]{comp_stem}" if hard else comp_stem
                        buckets[(g_label, comp_stem)].append((p, label, r_name, hard))

        for sub in sorted(g_path.iterdir(), key=lambda p: p.name):
            if not sub.is_dir() or sub.name.lower() in ("ng", "ok"):
                continue
            label, hard = infer_folder_label_and_hard(
                sub.name, enable_hard, hard_ok_keywords, hard_ng_keywords
            )
            if label is None:
                continue
            comp_stem = strip_ng_ok_suffix(sub.name)
            r_name = f"[难例]{comp_stem}" if hard else comp_stem
            for p in sub.rglob("*"):
                if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS:
                    buckets[(g_label, comp_stem)].append((p, label, r_name, hard))

    return buckets


def build_task_plan(cfg: dict, include_invalid_in_scan: bool = False):
    """
    根据 export_mode ('merged' | 'per_group' | 'per_component') 生成任务计划。
    """
    root_dir = Path(cfg["data_dir"])
    enable_hard = bool(cfg.get("enable_hard_example_mode", True))
    hard_ok = tuple(cfg.get("hard_ok_keywords", []))
    hard_ng = tuple(cfg.get("hard_ng_keywords", []))
    export_mode = cfg.get("export_mode", "per_group")
    prefix = cfg.get("onnx_out_prefix", "benchuang_cls")

    raw_groups = discover_raw_groups(root_dir, enable_hard, hard_ok, hard_ng)

    if export_mode == "merged":
        dirs = [(g_name or "", g_path) for g_name, g_path in raw_groups]
        tasks = [
            {
                "group_name": None,
                "display_name": "ALL(整合单模型)",
                "dirs": dirs,
                "pre_items": None,
                "onnx_name": f"{prefix}.onnx",
                "ckpt_name": "best_min_fp.pth",
                "source_groups": [g[0] or "ROOT" for g in raw_groups],
            }
        ]
    elif export_mode == "per_component":
        buckets = _scan_component_buckets(raw_groups, enable_hard, hard_ok, hard_ng)
        comp_name_counts = Counter(comp_stem for (_, comp_stem) in buckets.keys())
        tasks = []
        for (g_label, comp_stem) in sorted(buckets.keys()):
            items = buckets[(g_label, comp_stem)]
            n_ng = sum(1 for _, l, _, _ in items if l == 0)
            n_ok = sum(1 for _, l, _, _ in items if l == 1)
            if not include_invalid_in_scan and (n_ng == 0 or n_ok == 0):
                continue
            has_dup = comp_name_counts[comp_stem] > 1 and bool(g_label)
            display = f"{g_label}/{comp_stem}" if g_label else comp_stem
            file_tag = f"{g_label}_{comp_stem}" if has_dup else comp_stem
            tasks.append(
                {
                    "group_name": file_tag,
                    "display_name": display,
                    "dirs": [],
                    "pre_items": items,
                    "onnx_name": f"{prefix}_{file_tag}.onnx",
                    "ckpt_name": f"{file_tag}_best_min_fp.pth",
                    "source_groups": [g_label or "ROOT"],
                }
            )
    else:
        # per_group 模式：
        # - 若存在多级大类目录（如 CHIP类/焊前电容-NG），按大类分别训练；
        # - 若为单层平铺目录（如 1类器件样本-NG/OK, 2类器件样本-NG/OK ...）且包含 >=2 个类别，自动按这些类别分别训练！
        is_flat_single_root = (len(raw_groups) == 1 and raw_groups[0][0] is None)
        flat_buckets = (
            _scan_component_buckets(raw_groups, enable_hard, hard_ok, hard_ng)
            if is_flat_single_root
            else {}
        )
        if is_flat_single_root and len(flat_buckets) >= 2:
            tasks = []
            for (_, comp_stem) in sorted(flat_buckets.keys()):
                items = flat_buckets[("", comp_stem)]
                n_ng = sum(1 for _, l, _, _ in items if l == 0)
                n_ok = sum(1 for _, l, _, _ in items if l == 1)
                if not include_invalid_in_scan and (n_ng == 0 or n_ok == 0):
                    continue
                tasks.append(
                    {
                        "group_name": comp_stem,
                        "display_name": comp_stem,
                        "dirs": [],
                        "pre_items": items,
                        "onnx_name": f"{prefix}_{comp_stem}.onnx",
                        "ckpt_name": f"{comp_stem}_best_min_fp.pth",
                        "source_groups": [comp_stem],
                    }
                )
        else:
            tasks = []
            for g_name, g_path in raw_groups:
                display = g_name if g_name else "ALL"
                onnx_name = f"{prefix}_{g_name}.onnx" if g_name else f"{prefix}.onnx"
                ckpt_name = f"{g_name}_best_min_fp.pth" if g_name else "best_min_fp.pth"
                tasks.append(
                    {
                        "group_name": g_name,
                        "display_name": display,
                        "dirs": [("", g_path)],
                        "pre_items": None,
                        "onnx_name": onnx_name,
                        "ckpt_name": ckpt_name,
                        "source_groups": [display],
                    }
                )

    selected = cfg.get("selected_tasks")
    if selected and not include_invalid_in_scan:
        selected_set = set(selected)
        filtered = [t for t in tasks if t["display_name"] in selected_set]
        if filtered:
            tasks = filtered

    return tasks


def scan_cls_dataset(cfg: dict) -> dict:
    root_dir = Path(cfg["data_dir"])
    if not root_dir.is_dir():
        raise FileNotFoundError(f"数据根目录不存在: {root_dir}")

    enable_hard = bool(cfg.get("enable_hard_example_mode", True))
    hard_ok = tuple(cfg.get("hard_ok_keywords", []))
    hard_ng = tuple(cfg.get("hard_ng_keywords", []))

    raw_groups = discover_raw_groups(root_dir, enable_hard, hard_ok, hard_ng)
    tasks = build_task_plan(cfg, include_invalid_in_scan=True)

    # 检测顶层空目录（例如 IC类）
    empty_top_dirs = []
    raw_names_set = {g[0] for g in raw_groups if g[0]}
    if raw_names_set:
        for sub in sorted(root_dir.iterdir(), key=lambda p: p.name):
            if sub.is_dir() and sub.name not in raw_names_set:
                empty_top_dirs.append(sub.name)

    task_previews = []
    total_ng = 0
    total_ok = 0
    total_hard_ng = 0
    total_hard_ok = 0

    for t in tasks:
        if t.get("pre_items") is not None:
            items = t["pre_items"]
        else:
            items = []
            for g_prefix, g_path in t["dirs"]:
                items.extend(
                    _scan_single_folder(g_path, g_prefix, enable_hard, hard_ok, hard_ng)
                )

        n_ng = sum(1 for _, l, _, _ in items if l == 0)
        n_ok = sum(1 for _, l, _, _ in items if l == 1)
        h_ng = sum(1 for _, l, _, h in items if l == 0 and h)
        h_ok = sum(1 for _, l, _, h in items if l == 1 and h)
        real_comps = sorted({name for _, _, name, h in items if not h})
        hard_dirs = sorted({name for _, _, name, h in items if h})

        total_ng += n_ng
        total_ok += n_ok
        total_hard_ng += h_ng
        total_hard_ok += h_ok

        task_previews.append(
            {
                "display_name": t["display_name"],
                "onnx_name": t["onnx_name"],
                "ckpt_name": t["ckpt_name"],
                "source_groups": t["source_groups"],
                "total_images": len(items),
                "ng_count": n_ng,
                "ok_count": n_ok,
                "hard_ng_count": h_ng,
                "hard_ok_count": h_ok,
                "real_comp_count": len(real_comps),
                "real_comps": real_comps,
                "hard_dirs": hard_dirs,
                "valid": n_ng > 0 and n_ok > 0,
            }
        )

    valid_count = sum(1 for tp in task_previews if tp["valid"])
    return {
        "root_dir": str(root_dir.resolve()),
        "detected_raw_groups": [g[0] or "ROOT" for g in raw_groups],
        "empty_top_dirs": empty_top_dirs,
        "export_mode": cfg.get("export_mode", "per_group"),
        "output_format": cfg.get("output_format", "both"),
        "enable_hard_example_mode": enable_hard,
        "planned_model_count": valid_count,
        "total_images": total_ng + total_ok,
        "total_ng": total_ng,
        "total_ok": total_ok,
        "total_hard_ng": total_hard_ng,
        "total_hard_ok": total_hard_ok,
        "tasks": task_previews,
    }


class SolderDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label, comp_idx, report_idx, _ = self.samples[idx]
        with Image.open(img_path) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label, comp_idx, report_idx


def build_datasets_from_task(task: dict, cfg: dict, train_transform, val_transform):
    enable_hard = bool(cfg.get("enable_hard_example_mode", True))
    hard_ok = tuple(cfg.get("hard_ok_keywords", []))
    hard_ng = tuple(cfg.get("hard_ng_keywords", []))
    val_ratio = float(cfg.get("val_ratio", 0.2))
    seed = int(cfg.get("seed", 42))

    if task.get("pre_items") is not None:
        raw_items = task["pre_items"]
    else:
        raw_items = []
        for g_prefix, g_path in task["dirs"]:
            raw_items.extend(
                _scan_single_folder(Path(g_path), g_prefix, enable_hard, hard_ok, hard_ng)
            )

    if not raw_items:
        raise ValueError("未扫描到任何有效图片。")

    n_ng = sum(1 for _, l, _, _ in raw_items if l == 0)
    n_ok = sum(1 for _, l, _, _ in raw_items if l == 1)
    if n_ng == 0 or n_ok == 0:
        raise ValueError(f"类别不完整 (NG={n_ng}, OK={n_ok})，无法进行二分类训练。")

    real_comp_names = sorted({name for _, _, name, hard in raw_items if not hard})
    comp_to_idx = {name: i for i, name in enumerate(real_comp_names)}

    hard_report_names = sorted({name for _, _, name, hard in raw_items if hard})
    report_names = real_comp_names + hard_report_names
    report_to_idx = {name: i for i, name in enumerate(report_names)}

    all_samples = []
    stratify_keys = []
    for p, label, r_name, hard in raw_items:
        comp_idx = -100 if hard else comp_to_idx[r_name]
        report_idx = report_to_idx[r_name]
        all_samples.append((p, label, comp_idx, report_idx, hard))
        stratify_keys.append(f"{label}_{r_name}")

    print(
        f"[build_datasets] 有效图片: {len(raw_items)} (NG={n_ng}, OK={n_ok}) | "
        f"辅助头器件数: {len(real_comp_names)}",
        flush=True,
    )

    key_counter = Counter(stratify_keys)
    splittable_samples, splittable_keys = [], []
    train_only_samples = []
    for s, k in zip(all_samples, stratify_keys):
        if key_counter[k] >= 2:
            splittable_samples.append(s)
            splittable_keys.append(k)
        else:
            train_only_samples.append(s)

    n_unique_keys = len(set(splittable_keys))
    n_val_est = int(round(len(splittable_samples) * val_ratio))
    if n_unique_keys >= 2 and n_val_est >= n_unique_keys:
        stratify_arg = splittable_keys
    elif min(n_ng, n_ok) >= 2 and len(set(s[1] for s in splittable_samples)) >= 2:
        stratify_arg = [s[1] for s in splittable_samples]
    else:
        stratify_arg = None

    train_samples, val_samples = train_test_split(
        splittable_samples, test_size=val_ratio, random_state=seed, stratify=stratify_arg
    )
    train_samples.extend(train_only_samples)

    return (
        SolderDataset(train_samples, transform=train_transform),
        SolderDataset(val_samples, transform=val_transform),
        ["NG", "OK"],
        real_comp_names,
        report_names,
    )


def build_stratified_sampler(
    train_samples,
    target_ng_ratio=0.35,
    hard_ng_boost=3.0,
    hard_ok_boost=2.0,
):
    n_total = len(train_samples)

    normal_counts = {}
    for _, label, comp_idx, _, is_hard in train_samples:
        if not is_hard:
            key = (label, comp_idx)
            normal_counts[key] = normal_counts.get(key, 0) + 1

    normal_ng_ws, normal_ok_ws = [], []
    for _, label, comp_idx, _, is_hard in train_samples:
        if not is_hard:
            w = 1.0 / (normal_counts[(label, comp_idx)] ** 0.7)
            if label == 0:
                normal_ng_ws.append(w)
            else:
                normal_ok_ws.append(w)

    base_ng_w = float(np.mean(normal_ng_ws)) if normal_ng_ws else 1.0
    base_ok_w = float(np.mean(normal_ok_ws)) if normal_ok_ws else 1.0

    raw_weights = []
    ng_weight_sum, ok_weight_sum = 0.0, 0.0
    for _, label, comp_idx, _, is_hard in train_samples:
        if is_hard:
            w = base_ng_w * hard_ng_boost if label == 0 else base_ok_w * hard_ok_boost
        else:
            w = 1.0 / (normal_counts[(label, comp_idx)] ** 0.7)
        raw_weights.append(w)
        if label == 0:
            ng_weight_sum += w
        else:
            ok_weight_sum += w

    final_weights = []
    for (_, label, _, _, _), w in zip(train_samples, raw_weights):
        if label == 0:
            final_weights.append(w / max(ng_weight_sum, 1e-8) * target_ng_ratio)
        else:
            final_weights.append(w / max(ok_weight_sum, 1e-8) * (1.0 - target_ng_ratio))

    return WeightedRandomSampler(final_weights, num_samples=n_total, replacement=True)


def get_transforms(img_size: int):
    train_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomChoice(
                [
                    transforms.RandomRotation((0, 0)),
                    transforms.RandomRotation((90, 90)),
                    transforms.RandomRotation((180, 180)),
                    transforms.RandomRotation((270, 270)),
                    transforms.RandomRotation(15),
                ]
            ),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15, hue=0.02),
            transforms.RandomAffine(degrees=0, translate=(0.06, 0.06), scale=(0.92, 1.08)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_transform, val_transform


class MultiTaskSolderModel(nn.Module):
    def __init__(self, model_name, num_comps, weight_path=None, pretrained=False):
        super().__init__()
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            drop_rate=0.2,
            drop_path_rate=0.1,
        )
        in_features = self.backbone.num_features

        if weight_path and os.path.exists(weight_path):
            try:
                from safetensors.torch import load_file

                state_dict = load_file(weight_path)
            except Exception:
                state_dict = torch.load(weight_path, map_location="cpu", weights_only=False)
            if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
                state_dict = state_dict["model_state_dict"]
            filtered = {k: v for k, v in state_dict.items() if not k.startswith("head.")}
            missing, unexpected = self.backbone.load_state_dict(filtered, strict=False)
            print(
                f"主干权重加载完成 | 缺失键: {len(missing)} | 意外键: {len(unexpected)}",
                flush=True,
            )
        elif weight_path:
            print(f"⚠️ 未检测到本地权重 {weight_path}，使用随机初始化。", flush=True)

        self.head_defect = nn.Sequential(
            nn.LayerNorm(in_features), nn.Dropout(0.2), nn.Linear(in_features, 2)
        )
        self.head_comp = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(0.2),
            nn.Linear(in_features, max(1, num_comps)),
        )

    def forward(self, x):
        feat = self.backbone(x)
        return self.head_defect(feat), self.head_comp(feat)


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_term = (1.0 - pt) ** self.gamma
        loss = focal_term * ce_loss
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            loss = alpha_t * loss
        return loss.mean()


def print_confidence_metrics(all_labels, all_probs, min_ok_recall=0.85):
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    thresholds = np.arange(0.10, 0.91, 0.05)

    valid_candidates = []
    fallback_candidates = []

    for th in thresholds:
        preds = (all_probs >= th).astype(int)
        acc = accuracy_score(all_labels, preds)
        fp = int(((preds == 1) & (all_labels == 0)).sum())
        _, recall, _, _ = precision_recall_fscore_support(
            all_labels, preds, labels=[0, 1], zero_division=0
        )
        ok_rec = recall[1]
        ng_f2 = fbeta_score(all_labels, preds, beta=2.0, pos_label=0, zero_division=0)
        if ok_rec >= min_ok_recall:
            valid_candidates.append((fp, -acc, float(th), float(ng_f2), float(acc)))
        fallback_candidates.append((float(ng_f2), -fp, float(th), fp, float(acc)))

    if valid_candidates:
        valid_candidates.sort(key=lambda x: (x[0], x[1]))
        min_fp, _, best_th, best_f2, best_acc = valid_candidates[0]
    else:
        fallback_candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        best_f2, _, best_th, min_fp, best_acc = fallback_candidates[0]

    return best_th, int(min_fp), float(best_acc), float(best_f2)


def export_cls_onnx(
    ckpt_path,
    out_dir,
    out_name,
    model_name="vit_tiny_patch16_224",
    img_size=224,
    opset_version=14,
    dynamic_batch=True,
):
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, out_name)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"未找到分类权重: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    comp_names = checkpoint.get("comp_names", [])
    num_comps = max(1, len(comp_names))

    model = MultiTaskSolderModel(
        model_name, num_comps=num_comps, weight_path=None, pretrained=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dummy = torch.randn(1, 3, img_size, img_size)
    dynamic_axes = (
        {
            "input": {0: "batch"},
            "logits_defect": {0: "batch"},
            "logits_comp": {0: "batch"},
        }
        if dynamic_batch
        else None
    )
    export_kwargs = dict(
        input_names=["input"],
        output_names=["logits_defect", "logits_comp"],
        opset_version=int(opset_version),
        do_constant_folding=True,
        dynamic_axes=dynamic_axes,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(model, dummy, out_path, **export_kwargs)
    # 兜底：若生成了外部权重文件 .onnx.data，自动合并回单个 .onnx 文件（约 21MB）
    ext_data_path = out_path + ".data"
    if os.path.exists(ext_data_path):
        try:
            import onnx
            m_proto = onnx.load(out_path, load_external_data=True)
            onnx.save_model(m_proto, out_path, save_as_external_data=False)
            os.remove(ext_data_path)
        except Exception:
            pass
    abs_path = os.path.abspath(out_path)
    print(f"✅ 已导出 ONNX: {abs_path}", flush=True)
    return abs_path


def _put_progress(progress_queue, ev_type, display_name, payload):
    if progress_queue is not None:
        progress_queue.put((ev_type, display_name, payload))
    else:
        emit_event(f"group_{ev_type}", {"group": display_name, **payload})


def train_single_task(task: dict, cfg: dict, run_device: str, progress_queue=None):
    t0 = time.time()
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)

    display_name = task["display_name"]
    save_dir = Path(cfg.get("save_dir", "./checkpoints"))
    save_dir.mkdir(parents=True, exist_ok=True)
    safe_ckpt = task["ckpt_name"].replace("/", "_").replace("\\", "_")
    safe_onnx = task["onnx_name"].replace("/", "_").replace("\\", "_")
    ckpt_path = save_dir / safe_ckpt

    output_format = cfg.get("output_format", "both")  # "both" | "pth" | "onnx"
    img_size = int(cfg.get("img_size", 224))
    batch_size = int(cfg.get("batch_size", 32))
    epochs = int(cfg.get("epochs", 100))
    lr = float(cfg.get("lr", 1.5e-4))
    num_workers = int(cfg.get("num_workers", 0))
    model_name = cfg.get("model_name", "vit_tiny_patch16_224")
    weight_path = cfg.get("weight_path") or None
    target_ng_ratio = float(cfg.get("target_ng_batch_ratio", 0.35))
    hard_ng_boost = float(cfg.get("hard_ng_sample_boost", 3.0))
    hard_ok_boost = float(cfg.get("hard_ok_sample_boost", 2.0))
    ng_loss_weight = float(cfg.get("ng_loss_weight", 2.5))
    focal_gamma = float(cfg.get("focal_gamma", 2.0))
    aux_comp_weight = float(cfg.get("aux_comp_loss_weight", 0.3))
    min_ok_recall = float(cfg.get("min_ok_recall", 0.85))
    patience = int(cfg.get("early_stop_patience", 12))

    _put_progress(progress_queue, "status", display_name, {"status": "扫描数据中...", "total_epochs": epochs})

    print("=" * 64)
    print(f"开始任务: [{display_name}] | 粒度: {cfg.get('export_mode')} | 产出: {output_format}")
    print(f"设备: {run_device} | 模型: {model_name} | 权重: {ckpt_path}")
    print("=" * 64, flush=True)

    train_transform, val_transform = get_transforms(img_size)
    train_dataset, val_dataset, class_names, comp_names, report_names = build_datasets_from_task(
        task, cfg, train_transform, val_transform
    )

    sampler = build_stratified_sampler(
        train_dataset.samples,
        target_ng_ratio=target_ng_ratio,
        hard_ng_boost=hard_ng_boost,
        hard_ok_boost=hard_ok_boost,
    )

    use_pin = str(run_device).startswith("cuda")
    train_loader = DataLoader(
        train_dataset,
        batch_size=min(batch_size, len(train_dataset)),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=use_pin,
        drop_last=(len(train_dataset) >= batch_size),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin,
    )

    _put_progress(progress_queue, "status", display_name, {"status": "加载模型中...", "total_epochs": epochs})
    num_real_comps = max(1, len(comp_names))
    use_aux_comp = len(comp_names) > 1
    model = MultiTaskSolderModel(
        model_name, num_comps=num_real_comps, weight_path=weight_path, pretrained=False
    ).to(run_device)

    backbone_params = list(model.backbone.parameters())
    head_params = list(model.head_defect.parameters()) + list(model.head_comp.parameters())

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr * 0.2},
            {"params": head_params, "lr": lr},
        ],
        weight_decay=0.03,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    alpha_weights = torch.tensor([ng_loss_weight, 1.0], device=run_device)
    criterion_defect = FocalLoss(alpha=alpha_weights, gamma=focal_gamma)
    criterion_comp = nn.CrossEntropyLoss(ignore_index=-100)

    best_min_fp = float("inf")
    best_acc = 0.0
    best_f2 = 0.0
    best_epoch = 0
    best_threshold = 0.5
    no_improve_cnt = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for images, labels, comp_idxs, _ in train_loader:
            images = images.to(run_device)
            labels = labels.to(run_device)
            comp_idxs = comp_idxs.to(run_device)

            optimizer.zero_grad()
            logits_defect, logits_comp = model(images)

            loss_d = criterion_defect(logits_defect, labels)
            valid_comp_mask = comp_idxs != -100
            if use_aux_comp and valid_comp_mask.any():
                loss_c = criterion_comp(logits_comp[valid_comp_mask], comp_idxs[valid_comp_mask])
                loss = loss_d + aux_comp_weight * loss_c
            else:
                loss = loss_d

            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()
        avg_loss = train_loss / max(len(train_loader), 1)

        model.eval()
        all_labels, all_probs = [], []
        with torch.no_grad():
            for images, labels, _, _ in val_loader:
                images = images.to(run_device)
                logits_defect, _ = model(images)
                ok_probs = torch.softmax(logits_defect, dim=1)[:, 1]
                all_labels.extend(labels.numpy())
                all_probs.extend(ok_probs.cpu().numpy())

        best_th, min_fp, th_acc, th_f2 = print_confidence_metrics(
            all_labels, all_probs, min_ok_recall=min_ok_recall
        )

        is_better = (min_fp < best_min_fp) or (min_fp == best_min_fp and th_acc > best_acc)
        if is_better:
            best_min_fp = min_fp
            best_acc = th_acc
            best_f2 = th_f2
            best_epoch = epoch + 1
            best_threshold = best_th
            no_improve_cnt = 0

            torch.save(
                {
                    "group_name": display_name,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_min_fp": best_min_fp,
                    "best_acc": best_acc,
                    "best_f2": best_f2,
                    "best_threshold": best_threshold,
                    "class_to_idx": {"NG": 0, "OK": 1},
                    "comp_names": comp_names,
                    "report_names": report_names,
                },
                ckpt_path,
            )
            tag = "★ 保存最优"
        else:
            no_improve_cnt += 1
            tag = f"连续未提升 {no_improve_cnt}/{patience}"

        print(
            f"[{display_name}] Ep {epoch+1:03d}/{epochs} | Loss={avg_loss:.4f} | "
            f"漏判NG={min_fp} (最优={best_min_fp}) | Acc={th_acc*100:.2f}% | "
            f"Th={best_th:.2f} | {tag}",
            flush=True,
        )

        _put_progress(
            progress_queue,
            "epoch",
            display_name,
            {
                "epoch": epoch + 1,
                "total_epochs": epochs,
                "loss": round(float(avg_loss), 4),
                "fp": int(min_fp),
                "best_fp": int(best_min_fp),
                "acc": round(float(th_acc), 4),
                "f2": round(float(th_f2), 4),
                "threshold": round(float(best_th), 2),
                "patience": no_improve_cnt,
                "max_patience": patience,
            },
        )

        if no_improve_cnt >= patience:
            print(f"[{display_name}] 早停触发（连续 {patience} 轮无改善）。", flush=True)
            break

    _put_progress(progress_queue, "status", display_name, {"status": "整理产出文件中...", "total_epochs": epochs})

    onnx_path = None
    if output_format in ("both", "onnx"):
        onnx_path = export_cls_onnx(
            ckpt_path=str(ckpt_path),
            out_dir=cfg.get("onnx_out_dir", "./model"),
            out_name=safe_onnx,
            model_name=model_name,
            img_size=img_size,
            opset_version=int(cfg.get("onnx_opset", 14)),
            dynamic_batch=bool(cfg.get("onnx_dynamic_batch", True)),
        )

    final_ckpt_path = str(ckpt_path.resolve())
    if output_format == "onnx" and ckpt_path.exists():
        try:
            ckpt_path.unlink()
            final_ckpt_path = None
        except Exception:
            pass

    elapsed = round(time.time() - t0, 1)

    del model, optimizer, scheduler, train_loader, val_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    result = {
        "group": display_name,
        "comp_names": comp_names,
        "report_names": report_names,
        "best_epoch": best_epoch,
        "best_min_fp": int(best_min_fp),
        "best_acc": round(float(best_acc), 4),
        "best_f2": round(float(best_f2), 4),
        "best_threshold": round(float(best_threshold), 2),
        "elapsed_sec": elapsed,
        "output_format": output_format,
        "ckpt_path": final_ckpt_path,
        "onnx_path": onnx_path,
    }
    _put_progress(progress_queue, "done", display_name, result)
    return result


def _worker_entry(args):
    task, cfg, worker_device, log_file_str, progress_queue = args
    display_name = task["display_name"]
    os.makedirs(os.path.dirname(log_file_str), exist_ok=True)
    with open(log_file_str, "w", encoding="utf-8", buffering=1) as log_f:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = log_f
        sys.stderr = log_f
        try:
            res = train_single_task(task, cfg, worker_device, progress_queue)
            res["log_path"] = os.path.abspath(log_file_str)
            return ("ok", display_name, res)
        except Exception as e:
            print(traceback.format_exc(), flush=True)
            _put_progress(progress_queue, "err", display_name, {"error": str(e)})
            return ("err", display_name, f"{e} (详见日志 {log_file_str})")
        finally:
            sys.stdout = old_out
            sys.stderr = old_err


def run_cls_training(cfg: dict):
    t_total = time.time()
    merged_cfg = {**DEFAULT_CLS_CONFIG, **cfg}
    tasks = build_task_plan(merged_cfg, include_invalid_in_scan=False)
    if not tasks:
        raise RuntimeError("未规划出任何有效训练任务（请确认所选目录/器件均同时包含 NG 和 OK 样本）。")

    n_tasks = len(tasks)
    workers = min(max(1, int(merged_cfg.get("max_parallel_workers", 4))), n_tasks)
    default_device = "cuda:0" if torch.cuda.is_available() else "cpu"

    emit_event(
        "init",
        {
            "mode": merged_cfg.get("export_mode", "per_group"),
            "output_format": merged_cfg.get("output_format", "both"),
            "workers": workers,
            "groups": [t["display_name"] for t in tasks],
            "total_epochs": int(merged_cfg.get("epochs", 100)),
        },
    )

    print(
        f"共规划 {n_tasks} 个分类模型任务 | 粒度: {merged_cfg.get('export_mode')} | "
        f"格式: {merged_cfg.get('output_format')} | 并行进程: {workers}",
        flush=True,
    )

    summaries = []
    failed_groups = []

    if workers == 1:
        for idx, task in enumerate(tasks, 1):
            print(f"\n>>> [{idx}/{n_tasks}] 开始训练: {task['display_name']}", flush=True)
            try:
                res = train_single_task(task, merged_cfg, default_device, progress_queue=None)
                summaries.append(res)
            except Exception as e:
                print(f"❌ [{task['display_name']}] 训练失败: {e}\n{traceback.format_exc()}", flush=True)
                emit_event("group_err", {"group": task["display_name"], "error": str(e)})
                failed_groups.append((task["display_name"], str(e)))
    else:
        log_dir = Path(merged_cfg.get("log_dir", "./logs"))
        log_dir.mkdir(parents=True, exist_ok=True)
        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0

        ctx = mp.get_context("spawn")
        manager = ctx.Manager()
        progress_queue = manager.Queue()

        job_args = []
        for idx, task in enumerate(tasks):
            worker_device = f"cuda:{idx % n_gpus}" if n_gpus > 0 else "cpu"
            safe_name = task["display_name"].replace("/", "_").replace("\\", "_")
            log_file = log_dir / f"{safe_name}.log"
            job_args.append((task, merged_cfg, worker_device, str(log_file), progress_queue))

        def drain():
            while True:
                try:
                    ev_type, name, payload = progress_queue.get_nowait()
                except queue.Empty:
                    break
                emit_event(f"group_{ev_type}", {"group": name, **payload})
                if ev_type == "epoch":
                    print(
                        f"[{name}] Ep {payload['epoch']}/{payload['total_epochs']} | "
                        f"Loss={payload['loss']:.4f} | FP={payload['fp']}(Best={payload['best_fp']}) | "
                        f"Acc={payload['acc']*100:.1f}% | Pat={payload['patience']}/{payload['max_patience']}",
                        flush=True,
                    )

        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as executor:
            futures = [executor.submit(_worker_entry, arg) for arg in job_args]
            while any(not f.done() for f in futures):
                drain()
                time.sleep(0.15)
            drain()

            for fut in futures:
                status, display_name, payload = fut.result()
                if status == "ok":
                    summaries.append(payload)
                else:
                    failed_groups.append((display_name, payload))

        manager.shutdown()

    order_map = {t["display_name"]: i for i, t in enumerate(tasks)}
    summaries.sort(key=lambda x: order_map.get(x["group"], 999))

    out_dir = merged_cfg.get("onnx_out_dir", "./model")
    os.makedirs(out_dir, exist_ok=True)
    summary_json = os.path.abspath(os.path.join(out_dir, "deploy_summary.json"))
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)

    total_elapsed = round(time.time() - t_total, 1)
    print(f"\n✅ 全部任务结束，总耗时 {total_elapsed}s，汇总已保存至: {summary_json}", flush=True)
    emit_event(
        "summary",
        {
            "elapsed_sec": total_elapsed,
            "summary_json": summary_json,
            "summaries": summaries,
            "failed": [{"group": g, "error": err} for g, err in failed_groups],
        },
    )


if __name__ == "__main__":
    mp.freeze_support()
    parser = argparse.ArgumentParser(description="Unified ViT Multi-Task Solder Classifier Trainer")
    parser.add_argument("--config", required=True, help="JSON 配置文件路径")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg_data = json.load(f)
    run_cls_training(cfg_data)
