"""
本地持久化存储与上传下载管理模块：
- 所有可浏览/上传/训练的数据目录严格限定在 <项目根目录>/data/ 下
- 管理每次训练产出的模型权重与 ONNX (storage/runs/<job_id>/)
- 管理安全文件下载与多文件打包 ZIP 下载
"""
import io
import os
import re
import shutil
import socket
import time
import zipfile
from pathlib import Path
from typing import List

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def get_lan_ips() -> List[str]:
    ips = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127."):
            ips.append(ip)
    except Exception:
        pass
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127.") and ip not in ips:
                ips.append(ip)
    except Exception:
        pass
    return ips


def sanitize_name(name: str, fallback: str = "dataset") -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", (name or "").strip())
    cleaned = cleaned.strip(". ")
    return cleaned or fallback


def safe_rel_path(rel_path: str) -> Path:
    norm = (rel_path or "").replace("\\", "/").lstrip("/")
    parts = [p for p in norm.split("/") if p and p not in (".", "..")]
    if not parts:
        raise ValueError(f"非法的相对路径: {rel_path}")
    return Path(*parts)


def is_within(child: Path, root: Path) -> bool:
    try:
        child.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


class StorageManager:
    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir).resolve()
        # 所有数据严格限制在项目根目录下的 data 文件夹内
        self.data_root = (self.base_dir / "data").resolve()
        self.storage_dir = (self.base_dir / "storage").resolve()
        self.runs_dir = (self.storage_dir / "runs").resolve()
        self.legacy_model_dir = (self.base_dir / "model").resolve()
        self.legacy_ckpt_dir = (self.base_dir / "checkpoints").resolve()

        self.data_root.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def resolve_data_path(self, raw_path: str) -> Path:
        """
        将用户输入的数据路径安全解析并强制限制在 <项目根目录>/data/ 内。
        支持：留空(默认data根)、相对路径(如 焊前-二分类样本 或 ./data/xxx)、以及位于 data 内的绝对路径。
        """
        raw = (raw_path or "").strip()
        if not raw or raw in (".", "./", "data", "./data", ".\\data"):
            return self.data_root

        p = Path(raw)
        is_win_abs = bool(re.match(r"^[A-Za-z]:", raw))
        if not p.is_absolute() and not is_win_abs:
            # 优先尝试相对项目根（如 ./data/xxx），否则相对 data_root（如 焊前-二分类样本）
            cand_base = (self.base_dir / p).resolve()
            if is_within(cand_base, self.data_root):
                return cand_base
            cand_data = (self.data_root / p).resolve()
            if is_within(cand_data, self.data_root):
                return cand_data
            raise PermissionError(f"安全限制：仅允许访问项目 data 目录内的路径 ({self.data_root})")

        resolved = p.resolve()
        if not is_within(resolved, self.data_root):
            raise PermissionError(f"安全限制：禁止访问 data 目录之外的路径 ({raw})")
        return resolved

    def resolve_project_path(self, raw_path: str) -> Path:
        """限制权重/输出等路径在项目根目录内，防止跨盘符访问"""
        raw = (raw_path or "").strip()
        if not raw:
            return self.base_dir
        p = Path(raw)
        resolved = p.resolve() if p.is_absolute() else (self.base_dir / p).resolve()
        if not is_within(resolved, self.base_dir):
            raise PermissionError(f"安全限制：仅允许访问项目目录内的路径 ({self.base_dir})")
        return resolved

    def get_dataset_dir(self, dataset_name: str) -> Path:
        safe = sanitize_name(dataset_name, f"ds_{int(time.time())}")
        target = (self.data_root / safe).resolve()
        if not is_within(target, self.data_root):
            raise PermissionError("非法的数据集名称")
        target.mkdir(parents=True, exist_ok=True)
        return target

    def list_datasets(self) -> List[dict]:
        items = []
        if not self.data_root.is_dir():
            return items
        for d in sorted(self.data_root.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            if not d.is_dir():
                continue
            img_cnt = 0
            total_bytes = 0
            sub_groups = [c.name for c in sorted(d.iterdir(), key=lambda x: x.name) if c.is_dir()]
            for p in d.rglob("*"):
                if p.is_file():
                    total_bytes += p.stat().st_size
                    if p.suffix.lower() in IMG_EXTENSIONS:
                        img_cnt += 1
            items.append(
                {
                    "name": d.name,
                    "path": str(d.resolve()),
                    "rel_path": f"data/{d.name}",
                    "image_count": img_cnt,
                    "size_mb": round(total_bytes / (1024 * 1024), 2),
                    "sub_dirs": sub_groups[:12],
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(d.stat().st_mtime)),
                }
            )
        return items

    def delete_dataset(self, dataset_name: str):
        safe = sanitize_name(dataset_name)
        target = (self.data_root / safe).resolve()
        if not is_within(target, self.data_root) or target == self.data_root:
            raise ValueError("非法的数据集路径")
        if not target.exists():
            raise FileNotFoundError(f"数据集不存在: {dataset_name}")
        shutil.rmtree(target)

    def save_uploaded_batch(self, dataset_name: str, files_data: List[tuple], strip_root: bool = True) -> dict:
        ds_dir = self.get_dataset_dir(dataset_name)
        saved = 0
        for rel_str, content in files_data:
            rel_p = safe_rel_path(rel_str)
            parts = rel_p.parts
            if strip_root and len(parts) > 1:
                rel_p = Path(*parts[1:])
            dst = (ds_dir / rel_p).resolve()
            if not is_within(dst, ds_dir):
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            with open(dst, "wb") as f:
                f.write(content)
            saved += 1
        return {
            "dataset_name": ds_dir.name,
            "dataset_path": f"data/{ds_dir.name}",
            "abs_path": str(ds_dir),
            "saved_files": saved,
        }

    def extract_uploaded_zip(self, dataset_name: str, zip_bytes: bytes) -> dict:
        ds_dir = self.get_dataset_dir(dataset_name)
        extracted = 0
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            names = [n for n in zf.namelist() if not n.endswith("/") and "__MACOSX" not in n]
            top_dirs = {Path(n).parts[0] for n in names if len(Path(n).parts) > 1}
            strip_root = len(top_dirs) == 1
            for member in names:
                try:
                    rel_p = safe_rel_path(member)
                except ValueError:
                    continue
                if strip_root and len(rel_p.parts) > 1:
                    rel_p = Path(*rel_p.parts[1:])
                dst = (ds_dir / rel_p).resolve()
                if not is_within(dst, ds_dir):
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, open(dst, "wb") as out:
                    shutil.copyfileobj(src, out)
                extracted += 1
        return {
            "dataset_name": ds_dir.name,
            "dataset_path": f"data/{ds_dir.name}",
            "abs_path": str(ds_dir),
            "saved_files": extracted,
        }

    def list_model_artifacts(self) -> List[dict]:
        roots = [
            ("runs", self.runs_dir),
            ("model", self.legacy_model_dir),
            ("checkpoints", self.legacy_ckpt_dir),
        ]
        seen = set()
        items = []
        for source_tag, root in roots:
            if not root.is_dir():
                continue
            for f in root.rglob("*"):
                if not f.is_file():
                    continue
                ext = f.suffix.lower()
                if ext not in (".onnx", ".pth", ".pt"):
                    continue
                abs_p = str(f.resolve())
                if abs_p in seen:
                    continue
                seen.add(abs_p)
                stat = f.stat()
                rel = f.relative_to(root)
                job_id = rel.parts[0] if (source_tag == "runs" and len(rel.parts) > 1) else source_tag
                items.append(
                    {
                        "name": f.name,
                        "ext": ext.lstrip("."),
                        "job_id": job_id,
                        "source": source_tag,
                        "path": abs_p,
                        "size_mb": round(stat.st_size / (1024 * 1024), 2),
                        "mtime": stat.st_mtime,
                        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
                    }
                )
        items.sort(key=lambda x: x["mtime"], reverse=True)
        return items

    def is_allowed_download(self, file_path: str) -> Path:
        p = Path(file_path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"文件不存在: {file_path}")
        if not is_within(p, self.base_dir):
            raise PermissionError("仅允许下载项目目录内的模型文件")
        return p

    def build_zip_bytes(self, file_paths: List[str]) -> bytes:
        buf = io.BytesIO()
        used_names = set()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for fp in file_paths:
                try:
                    p = self.is_allowed_download(fp)
                except Exception:
                    continue
                arc = p.name
                idx = 1
                while arc in used_names:
                    arc = f"{p.stem}_{idx}{p.suffix}"
                    idx += 1
                used_names.add(arc)
                zf.write(p, arcname=arc)
                sidecar = Path(str(p) + ".data")
                if p.suffix.lower() == ".onnx" and sidecar.is_file():
                    zf.write(sidecar, arcname=arc + ".data")
        return buf.getvalue()
