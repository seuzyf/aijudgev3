import inspect
"""
独立分类权重 (.pth) 审查与 ONNX 导出模块（整合 export_cls.py）
支持静态 Batch=1（工控机推理引擎兼容）与动态 Batch 切换
"""
import os
from pathlib import Path
import torch

from core.cls_trainer import MultiTaskSolderModel


def list_checkpoints(search_dir: str = "./checkpoints"):
    p = Path(search_dir)
    if not p.is_dir():
        return []
    files = sorted(p.rglob("*.pth"), key=lambda x: x.stat().st_mtime, reverse=True)
    items = []
    for f in files:
        stat = f.stat()
        items.append(
            {
                "name": f.name,
                "path": str(f.resolve()),
                "size_mb": round(stat.st_size / (1024 * 1024), 2),
                "mtime": stat.st_mtime,
            }
        )
    return items


def inspect_checkpoint(ckpt_path: str) -> dict:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"未找到分类权重: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("该 .pth 文件不是标准的训练 checkpoint 字典格式。")

    comp_names = checkpoint.get("comp_names", [])
    report_names = checkpoint.get("report_names", comp_names)
    return {
        "ckpt_path": os.path.abspath(ckpt_path),
        "group_name": checkpoint.get("group_name", "UNKNOWN"),
        "epoch": int(checkpoint.get("epoch", -1)) + 1 if "epoch" in checkpoint else None,
        "best_min_fp": checkpoint.get("best_min_fp"),
        "best_acc": checkpoint.get("best_acc"),
        "best_f2": checkpoint.get("best_f2"),
        "best_threshold": float(checkpoint.get("best_threshold", 0.5)),
        "num_comps": max(1, len(comp_names)),
        "comp_names": comp_names,
        "report_names": report_names,
        "has_model_state": "model_state_dict" in checkpoint,
    }


def export_standalone_onnx(
    ckpt_path: str,
    out_dir: str = "./model",
    out_name: str = "benchuang_cls.onnx",
    model_name: str = "vit_tiny_patch16_224",
    img_size: int = 224,
    opset_version: int = 14,
    dynamic_batch: bool = False,
) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    if not out_name.lower().endswith(".onnx"):
        out_name += ".onnx"
    out_path = os.path.join(out_dir, out_name)

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"未找到分类权重: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    comp_names = checkpoint.get("comp_names", [])
    num_comps = max(1, len(comp_names))

    model = MultiTaskSolderModel(
        model_name=model_name,
        num_comps=num_comps,
        weight_path=None,
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dummy = torch.randn(1, 3, int(img_size), int(img_size))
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

    abs_out = os.path.abspath(out_path)
    shape_prefix = "N" if dynamic_batch else "1"
    return {
        "onnx_path": abs_out,
        "size_mb": round(os.path.getsize(abs_out) / (1024 * 1024), 2),
        "input_shape": f"[{shape_prefix}, 3, {img_size}, {img_size}]",
        "output_shapes": {
            "logits_defect": f"[{shape_prefix}, 2] (0=NG, 1=OK)",
            "logits_comp": f"[{shape_prefix}, {num_comps}]",
        },
        "opset_version": int(opset_version),
        "dynamic_batch": bool(dynamic_batch),
        "num_comps": num_comps,
        "comp_names": comp_names,
        "best_threshold": round(float(checkpoint.get("best_threshold", 0.5)), 2),
    }
