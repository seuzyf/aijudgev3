"""
AOI 视觉模型统一训练与配置控制台 (FastAPI Backend - data 目录安全沙箱版)
"""
import os
import sys
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

from core.cls_exporter import export_standalone_onnx, inspect_checkpoint
from core.cls_trainer import DEFAULT_CLS_CONFIG, scan_cls_dataset
from core.job_manager import JobManager
from core.obb_trainer import DEFAULT_OBB_CONFIG, scan_obb_dataset
from core.storage_manager import StorageManager, get_lan_ips

app = FastAPI(title="AOI Vision Training & Export Studio", version="2.1.0")
job_manager = JobManager(BASE_DIR)
storage_manager = StorageManager(BASE_DIR)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ConfigPayload(BaseModel):
    config: Dict[str, Any]
    title: Optional[str] = None


class InspectPayload(BaseModel):
    ckpt_path: str


class ExportPayload(BaseModel):
    ckpt_path: str
    out_dir: str = "./model"
    out_name: str = "benchuang_cls.onnx"
    model_name: str = "vit_tiny_patch16_224"
    img_size: int = 224
    opset_version: int = 14
    dynamic_batch: bool = False


class FsListPayload(BaseModel):
    path: Optional[str] = None
    only_dirs: bool = True
    extensions: Optional[List[str]] = None


class ZipDownloadPayload(BaseModel):
    paths: List[str]
    zip_name: str = "aoi_models.zip"


@app.get("/")
def index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="前端页面 static/index.html 不存在")
    return FileResponse(
        str(index_file),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate", "Pragma": "no-cache"},
    )


@app.get("/api/system/info")
def system_info():
    port = int(os.environ.get("AOI_PORT", "8000"))
    lan_ips = get_lan_ips()
    info = {
        "cwd": str(BASE_DIR),
        "data_root": str(storage_manager.data_root),
        "python": sys.version.split()[0],
        "port": port,
        "lan_ips": lan_ips,
        "lan_urls": [f"http://{ip}:{port}" for ip in lan_ips],
        "cuda_available": False,
        "gpu_count": 0,
        "gpus": [],
        "torch_version": None,
        "timm_available": False,
        "ultralytics_available": False,
        "default_cls_config": {**DEFAULT_CLS_CONFIG, "data_dir": "data"},
        "default_obb_config": {**DEFAULT_OBB_CONFIG, "root_dir": "data", "extra_bg_search_roots": ["data"]},
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            info["gpu_count"] = n
            for i in range(n):
                props = torch.cuda.get_device_properties(i)
                info["gpus"].append(
                    {
                        "id": i,
                        "name": props.name,
                        "vram_gb": round(props.total_memory / (1024**3), 1),
                    }
                )
    except Exception:
        pass

    try:
        import timm  # noqa: F401

        info["timm_available"] = True
    except Exception:
        pass

    try:
        import ultralytics  # noqa: F401

        info["ultralytics_available"] = True
    except Exception:
        pass

    return info


# ==================== 1. 数据集上传与管理 API (严格限定在 data/) ====================
@app.get("/api/datasets")
def api_list_datasets():
    return {"data_root": str(storage_manager.data_root), "datasets": storage_manager.list_datasets()}


@app.post("/api/datasets/upload_batch")
async def api_upload_dataset_batch(
    dataset_name: str = Form(...),
    strip_root: bool = Form(True),
    rel_paths: List[str] = Form(...),
    files: List[UploadFile] = File(...),
):
    if len(rel_paths) != len(files):
        raise HTTPException(status_code=400, detail="文件数量与相对路径数量不匹配")
    try:
        payload = []
        for rp, uf in zip(rel_paths, files):
            content = await uf.read()
            payload.append((rp, content))
        return storage_manager.save_uploaded_batch(dataset_name, payload, strip_root=strip_root)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/datasets/upload_zip")
async def api_upload_dataset_zip(
    dataset_name: str = Form(...),
    file: UploadFile = File(...),
):
    try:
        content = await file.read()
        return storage_manager.extract_uploaded_zip(dataset_name, content)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/api/datasets/{dataset_name}")
def api_delete_dataset(dataset_name: str):
    try:
        storage_manager.delete_dataset(dataset_name)
        return {"ok": True}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ==================== 2. 分类训练 API (data_dir 强制限制在 data/) ====================
@app.post("/api/cls/scan")
def api_cls_scan(payload: ConfigPayload):
    try:
        cfg = dict(payload.config)
        resolved_dir = storage_manager.resolve_data_path(cfg.get("data_dir", "data"))
        cfg["data_dir"] = str(resolved_dir)
        return scan_cls_dataset(cfg)
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/cls/start")
def api_cls_start(payload: ConfigPayload):
    cfg = {**DEFAULT_CLS_CONFIG, **payload.config}
    mode_map = {
        "merged": "整合单模型",
        "per_group": "按大类分模型",
        "per_component": "按元器件分模型",
    }
    fmt_map = {"both": "PTH+ONNX", "pth": "仅PTH", "onnx": "仅ONNX"}
    mode_label = mode_map.get(cfg.get("export_mode", "per_group"), "按大类")
    fmt_label = fmt_map.get(cfg.get("output_format", "both"), "PTH+ONNX")
    title = payload.title or f"ViT分类 · {mode_label} · {fmt_label}"
    try:
        resolved_dir = storage_manager.resolve_data_path(cfg.get("data_dir", "data"))
        if not resolved_dir.is_dir():
            raise FileNotFoundError(f"数据目录不存在: {resolved_dir}")
        cfg["data_dir"] = str(resolved_dir)
        if cfg.get("weight_path"):
            cfg["weight_path"] = str(storage_manager.resolve_project_path(cfg["weight_path"]))
        return job_manager.start_job("cls", title, cfg)
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ==================== 3. YOLO-OBB 训练 API (root_dir 强制限制在 data/) ====================
@app.post("/api/obb/scan")
def api_obb_scan(payload: ConfigPayload):
    try:
        cfg = dict(payload.config)
        cfg["root_dir"] = str(storage_manager.resolve_data_path(cfg.get("root_dir", "data")))
        safe_bg = []
        for r in cfg.get("extra_bg_search_roots", []):
            try:
                safe_bg.append(str(storage_manager.resolve_data_path(r)))
            except PermissionError:
                pass
        cfg["extra_bg_search_roots"] = safe_bg or [str(storage_manager.data_root)]
        return scan_obb_dataset(cfg)
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/obb/start")
def api_obb_start(payload: ConfigPayload):
    cfg = {**DEFAULT_OBB_CONFIG, **payload.config}
    title = payload.title or f"YOLO-OBB · {cfg.get('project_name', 'obb_detection')}"
    try:
        resolved_root = storage_manager.resolve_data_path(cfg.get("root_dir", "data"))
        if not resolved_root.is_dir():
            raise FileNotFoundError(f"OBB 数据根目录不存在: {resolved_root}")
        cfg["root_dir"] = str(resolved_root)
        safe_bg = []
        for r in cfg.get("extra_bg_search_roots", []):
            try:
                safe_bg.append(str(storage_manager.resolve_data_path(r)))
            except PermissionError:
                pass
        cfg["extra_bg_search_roots"] = safe_bg or [str(storage_manager.data_root)]
        return job_manager.start_job("obb", title, cfg)
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ==================== 4. 模型仓库、独立导出与文件下载 API ====================
@app.get("/api/models/list")
def api_list_models():
    return {"items": storage_manager.list_model_artifacts()}


@app.get("/api/export/checkpoints")
def api_list_checkpoints():
    items = [m for m in storage_manager.list_model_artifacts() if m["ext"] in ("pth", "pt")]
    return {"items": items}


@app.post("/api/export/inspect")
def api_inspect_checkpoint(payload: InspectPayload):
    try:
        safe_ckpt = storage_manager.resolve_project_path(payload.ckpt_path)
        return inspect_checkpoint(str(safe_ckpt))
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/export/run")
def api_export_run(payload: ExportPayload):
    try:
        safe_ckpt = storage_manager.resolve_project_path(payload.ckpt_path)
        safe_out = storage_manager.resolve_project_path(payload.out_dir)
        return export_standalone_onnx(
            ckpt_path=str(safe_ckpt),
            out_dir=str(safe_out),
            out_name=payload.out_name,
            model_name=payload.model_name,
            img_size=payload.img_size,
            opset_version=payload.opset_version,
            dynamic_batch=payload.dynamic_batch,
        )
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/files/download")
def api_download_file(path: str = Query(...)):
    try:
        p = storage_manager.is_allowed_download(path)
        return FileResponse(str(p), filename=p.name, media_type="application/octet-stream")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/files/download_zip")
def api_download_zip(payload: ZipDownloadPayload):
    try:
        data = storage_manager.build_zip_bytes(payload.paths)
        if not data:
            raise HTTPException(status_code=400, detail="未找到可打包的有效文件")
        name = payload.zip_name if payload.zip_name.endswith(".zip") else f"{payload.zip_name}.zip"
        return Response(
            content=data,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{name}"'},
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ==================== 5. 训练记录与任务管理 API ====================
@app.get("/api/jobs")
def api_list_jobs():
    return {"jobs": job_manager.list_jobs()}


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str, log_tail: int = 400):
    try:
        return job_manager.get_job(job_id, log_tail=log_tail)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/api/jobs/{job_id}/stop")
def api_stop_job(job_id: str):
    try:
        return job_manager.stop_job(job_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.delete("/api/jobs/{job_id}")
def api_delete_job(job_id: str, remove_files: bool = False):
    try:
        job_manager.delete_job(job_id, remove_files=remove_files)
        return {"ok": True}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ==================== 6. data/ 沙箱目录浏览 API（不可越级） ====================
@app.post("/api/fs/list")
def api_fs_list(payload: FsListPayload):
    """仅允许浏览 <项目根目录>/data 及其子目录，严禁越级查看宿主机其他盘符或目录"""
    data_root = storage_manager.data_root
    raw_path = (payload.path or "").strip()

    try:
        p = storage_manager.resolve_data_path(raw_path)
    except PermissionError:
        # 若前端传了旧的越权路径，直接拒绝并回退提示
        raise HTTPException(status_code=403, detail="安全限制：仅允许浏览项目 data 文件夹内的内容")

    if not p.exists():
        p = data_root
    if p.is_file():
        p = p.parent

    entries = []
    exts = {e.lower() for e in (payload.extensions or [])}
    try:
        for child in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
            rel = "data" if child == data_root else f"data/{child.relative_to(data_root).as_posix()}"
            if child.is_dir():
                entries.append({"name": child.name, "path": rel, "is_dir": True})
            elif not payload.only_dirs:
                if not exts or child.suffix.lower() in exts:
                    entries.append({"name": child.name, "path": rel, "is_dir": False})
    except PermissionError:
        raise HTTPException(status_code=403, detail="无权限访问该目录")

    if p == data_root:
        cur_rel = "data"
        parent_rel = None
    else:
        cur_rel = f"data/{p.relative_to(data_root).as_posix()}"
        parent_p = p.parent
        parent_rel = "data" if parent_p == data_root else f"data/{parent_p.relative_to(data_root).as_posix()}"

    return {"current": cur_rel, "parent": parent_rel, "entries": entries}


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("AOI_HOST", "0.0.0.0")
    port = int(os.environ.get("AOI_PORT", "8000"))
    lan_ips = get_lan_ips()
    print("=" * 64)
    print("🚀 AOI 视觉训练与配置控制台已启动（安全沙箱：仅限 data/ 目录）")
    print(f"   数据目录:   {storage_manager.data_root}")
    print(f"   本机访问:   http://127.0.0.1:{port}")
    for ip in lan_ips:
        print(f"   局域网访问: http://{ip}:{port}")
    print("=" * 64)

    if os.environ.get("AOI_NO_BROWSER") != "1":
        try:
            webbrowser.open(f"http://127.0.0.1:{port}")
        except Exception:
            pass
    uvicorn.run(app, host=host, port=port, log_level="warning")
