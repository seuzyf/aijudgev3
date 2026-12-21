"""
子进程任务管理器（支持本地持久化存储）：
- 启动训练子进程、实时解析 @@EVENT@@ 指标与日志
- 为每次训练分配独立存储目录 storage/runs/<job_id>/（保存权重、ONNX、汇总、日志）
- 持久化训练记录到 storage/jobs_db.json，重启服务不丢失历史记录
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path


class JobManager:
    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir).resolve()
        self.storage_dir = self.base_dir / "storage"
        self.runs_dir = self.storage_dir / "runs"
        self.db_path = self.storage_dir / "jobs_db.json"

        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs = {}
        self._procs = {}
        self._load_db()

    def _load_db(self):
        if not self.db_path.is_file():
            return
        try:
            with open(self.db_path, "r", encoding="utf-8") as f:
                records = json.load(f)
            if isinstance(records, list):
                for rec in records:
                    jid = rec.get("job_id")
                    if not jid:
                        continue
                    if rec.get("status") == "running":
                        rec["status"] = "stopped"
                    rec["logs"] = deque(rec.get("logs", []), maxlen=1500)
                    self._jobs[jid] = rec
        except Exception:
            pass

    def _save_db_locked(self):
        try:
            records = []
            for j in self._jobs.values():
                copy_j = dict(j)
                copy_j["logs"] = list(j["logs"])[-300:]
                records.append(copy_j)
            records.sort(key=lambda x: x.get("started_ts", 0), reverse=True)
            tmp_path = self.db_path.with_suffix(".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(records[:100], f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self.db_path)
        except Exception:
            pass

    def start_job(self, job_type: str, title: str, config: dict) -> dict:
        job_id = f"{job_type}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
        run_dir = (self.runs_dir / job_id).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)

        cfg = dict(config)
        if job_type == "cls":
            if cfg.get("save_dir", "./checkpoints") in ("./checkpoints", "checkpoints", ""):
                cfg["save_dir"] = str(run_dir / "checkpoints")
            if cfg.get("onnx_out_dir", "./model") in ("./model", "model", ""):
                cfg["onnx_out_dir"] = str(run_dir / "models")
            if cfg.get("log_dir", "./logs") in ("./logs", "logs", ""):
                cfg["log_dir"] = str(run_dir / "logs")
        else:
            if cfg.get("onnx_out_dir", "./model") in ("./model", "model", ""):
                cfg["onnx_out_dir"] = str(run_dir / "models")

        cfg_path = run_dir / "config.json"
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)

        module_name = "core.cls_trainer" if job_type == "cls" else "core.obb_trainer"
        cmd = [sys.executable, "-u", "-m", module_name, "--config", str(cfg_path)]

        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"

        proc = subprocess.Popen(
            cmd,
            cwd=str(self.base_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            creationflags=creationflags,
        )

        job = {
            "job_id": job_id,
            "job_type": job_type,
            "title": title,
            "run_dir": str(run_dir),
            "status": "running",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "started_ts": time.time(),
            "finished_at": None,
            "returncode": None,
            "config": cfg,
            "groups": {},
            "summaries": [],
            "failed_groups": [],
            "logs": deque(maxlen=1500),
            "meta": {},
        }

        with self._lock:
            self._jobs[job_id] = job
            self._procs[job_id] = proc
            self._save_db_locked()

        t = threading.Thread(target=self._watch_process, args=(job_id, proc), daemon=True)
        t.start()
        return self._serialize_job(job, include_logs=False)

    def _watch_process(self, job_id: str, proc: subprocess.Popen):
        log_file = Path(self._jobs[job_id]["run_dir"]) / "console.log"
        try:
            assert proc.stdout is not None
            with open(log_file, "w", encoding="utf-8", buffering=1) as lf:
                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\r\n")
                    if line.startswith("@@EVENT@@"):
                        self._handle_event(job_id, line[len("@@EVENT@@") :])
                    else:
                        lf.write(line + "\n")
                        with self._lock:
                            job = self._jobs.get(job_id)
                            if job is not None:
                                job["logs"].append(line)
            proc.wait()
        except Exception as e:
            with self._lock:
                job = self._jobs.get(job_id)
                if job is not None:
                    job["logs"].append(f"[JobManager Error] {e}")
        finally:
            with self._lock:
                job = self._jobs.get(job_id)
                if job is not None:
                    job["returncode"] = proc.returncode
                    job["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                    if job["status"] == "running":
                        job["status"] = "completed" if proc.returncode == 0 else "failed"
                    self._save_db_locked()
                self._procs.pop(job_id, None)

    def _handle_event(self, job_id: str, raw_json: str):
        try:
            ev = json.loads(raw_json)
        except Exception:
            return
        ev_type = ev.get("type")
        payload = ev.get("payload", {})

        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return

            if ev_type == "init":
                job["meta"] = payload
                total_ep = payload.get("total_epochs", 100)
                for g in payload.get("groups", []):
                    job["groups"][g] = {
                        "group": g,
                        "status": "排队中...",
                        "epoch": 0,
                        "total_epochs": total_ep,
                        "loss": None,
                        "fp": None,
                        "best_fp": None,
                        "acc": None,
                        "f2": None,
                        "threshold": None,
                        "patience": 0,
                        "max_patience": 0,
                        "history": [],
                        "done": False,
                        "error": None,
                    }
            elif ev_type == "group_status":
                g = payload.get("group", "ALL")
                entry = job["groups"].setdefault(g, {"group": g, "history": []})
                entry["status"] = payload.get("status", "运行中")
                if "total_epochs" in payload:
                    entry["total_epochs"] = payload["total_epochs"]
            elif ev_type == "group_epoch":
                g = payload.get("group", "ALL")
                entry = job["groups"].setdefault(g, {"group": g, "history": []})
                entry["status"] = "训练中"
                entry.update(
                    {
                        "epoch": payload.get("epoch", 0),
                        "total_epochs": payload.get("total_epochs", entry.get("total_epochs", 100)),
                        "loss": payload.get("loss"),
                        "fp": payload.get("fp"),
                        "best_fp": payload.get("best_fp"),
                        "acc": payload.get("acc"),
                        "f2": payload.get("f2"),
                        "threshold": payload.get("threshold"),
                        "patience": payload.get("patience", 0),
                        "max_patience": payload.get("max_patience", 0),
                    }
                )
                entry["history"].append(
                    {
                        "epoch": payload.get("epoch", 0),
                        "loss": payload.get("loss"),
                        "acc": payload.get("acc"),
                        "fp": payload.get("fp"),
                    }
                )
                if len(entry["history"]) > 400:
                    entry["history"] = entry["history"][-400:]
            elif ev_type == "group_done":
                g = payload.get("group", "ALL")
                entry = job["groups"].setdefault(g, {"group": g, "history": []})
                entry["status"] = "已完成"
                entry["done"] = True
                entry["result"] = payload
                if entry.get("total_epochs"):
                    entry["epoch"] = entry["total_epochs"]
            elif ev_type == "group_err":
                g = payload.get("group", "ALL")
                entry = job["groups"].setdefault(g, {"group": g, "history": []})
                entry["status"] = "失败"
                entry["error"] = payload.get("error", "未知错误")
            elif ev_type == "summary":
                job["summaries"] = payload.get("summaries", [])
                job["failed_groups"] = payload.get("failed", [])
                job["meta"]["elapsed_sec"] = payload.get("elapsed_sec")
                if "summary_json" in payload:
                    job["meta"]["summary_json"] = payload["summary_json"]
                self._save_db_locked()

    def stop_job(self, job_id: str) -> dict:
        with self._lock:
            job = self._jobs.get(job_id)
            proc = self._procs.get(job_id)
            if job is None:
                raise KeyError(f"任务不存在: {job_id}")
            if proc is None or proc.poll() is not None:
                return self._serialize_job(job, include_logs=False)
            job["status"] = "stopped"
            job["logs"].append("[JobManager] 收到停止请求，正在终止进程并释放显存...")
            self._save_db_locked()

        try:
            if os.name == "nt":
                try:
                    proc.send_signal(signal.CTRL_BREAK_EVENT)
                    proc.wait(timeout=3)
                except Exception:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
            else:
                proc.terminate()
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    proc.kill()
        except Exception:
            pass

        with self._lock:
            return self._serialize_job(self._jobs[job_id], include_logs=False)

    def delete_job(self, job_id: str, remove_files: bool = False):
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"任务不存在: {job_id}")
            if job.get("status") == "running" and job_id in self._procs:
                raise RuntimeError("运行中的任务请先停止再删除")
            run_dir = job.get("run_dir")
            del self._jobs[job_id]
            self._save_db_locked()

        if remove_files and run_dir and os.path.isdir(run_dir):
            shutil.rmtree(run_dir, ignore_errors=True)

    def list_jobs(self):
        with self._lock:
            items = [self._serialize_job(j, include_logs=False) for j in self._jobs.values()]
        items.sort(key=lambda x: x.get("started_ts", 0), reverse=True)
        return items

    def get_job(self, job_id: str, log_tail: int = 300):
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"任务不存在: {job_id}")
            return self._serialize_job(job, include_logs=True, log_tail=log_tail)

    def _serialize_job(self, job: dict, include_logs: bool = False, log_tail: int = 300):
        groups_val = job.get("groups", {})
        groups_list = list(groups_val.values()) if isinstance(groups_val, dict) else list(groups_val)
        data = {
            "job_id": job["job_id"],
            "job_type": job["job_type"],
            "title": job["title"],
            "run_dir": job.get("run_dir"),
            "status": job["status"],
            "created_at": job["created_at"],
            "started_ts": job.get("started_ts", 0),
            "finished_at": job.get("finished_at"),
            "returncode": job.get("returncode"),
            "config": job["config"],
            "groups": groups_list,
            "summaries": job.get("summaries", []),
            "failed_groups": job.get("failed_groups", []),
            "meta": job.get("meta", {}),
        }
        if include_logs:
            logs_list = list(job.get("logs", []))
            data["logs"] = logs_list[-log_tail:] if log_tail > 0 else logs_list
            data["total_log_lines"] = len(logs_list)
        return data
