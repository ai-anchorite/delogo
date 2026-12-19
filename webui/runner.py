"""Cancellable, progress-reporting runner & batch queue for propainter-delogo.

Wraps the upstream `propainter_delogo` package without modifying files inside `app/`:
- Cross-platform chunk linking (hardlink -> symlink -> copy fallback) so Windows
  users without Developer Mode never hit WinError 1314 on `os.symlink`.
- Live stdout/stderr streaming and tqdm progress parsing from ProPainter.
- Optional clip trimming (for fast 2-5s preview tests or long-video slicing).
- Optional output video resizing at encode time (separate from ProPainter's
  window `proc_scale` which preserves native resolution outside the box).
- Serial GPU job queue so batch lists run safely one after another without VRAM
  collisions.
"""
from __future__ import annotations

import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from propainter_delogo import frames as pd_frames
from propainter_delogo import mask as pd_mask
from propainter_delogo import probe as pd_probe
from propainter_delogo import scenes as pd_scenes
from propainter_delogo.config import Box, PipelineConfig, Window, compute_window
from propainter_delogo.timing import Timer

VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ts", ".mts", ".m2ts", ".flv", ".wmv"
}

TQDM_PCT_RE = re.compile(r"(\d{1,3})%\|")


def _link_chunk_cross_platform(frames_dir: str, start: int, end: int, chunk_dir: str) -> None:
    """Populate a chunk directory with frames [start, end] using hardlinks first
    (works on Windows NTFS without admin/Developer Mode, zero extra disk space),
    falling back to symlinks and then file copy."""
    os.makedirs(chunk_dir, exist_ok=True)
    for n in range(start, end + 1):
        name = f"f_{n + 1:06d}.png"
        src = os.path.abspath(os.path.join(frames_dir, name))
        dst = os.path.join(chunk_dir, name)
        if os.path.lexists(dst):
            continue
        try:
            os.link(src, dst)
        except OSError:
            try:
                os.symlink(src, dst)
            except OSError:
                shutil.copy2(src, dst)


def _luma(bgr: np.ndarray) -> np.ndarray:
    return 0.114 * bgr[..., 0] + 0.587 * bgr[..., 1] + 0.299 * bgr[..., 2]


def _make_even(val: int) -> int:
    v = max(2, int(round(val)))
    return v if v % 2 == 0 else v - 1


def _compute_output_dims(
    src_w: int,
    src_h: int,
    resize_mode: str,
    resize_width: Optional[int],
    resize_height: Optional[int],
    resize_scale: Optional[float],
) -> tuple[int, int]:
    """Compute final encoded output dimensions (always even for yuv420p)."""
    mode = (resize_mode or "native").lower()
    if mode == "native":
        return src_w, src_h
    if mode == "1080p":
        if src_h <= 1080:
            return src_w, src_h
        scale = 1080.0 / src_h
        return _make_even(src_w * scale), 1080
    if mode == "720p":
        if src_h <= 720:
            return src_w, src_h
        scale = 720.0 / src_h
        return _make_even(src_w * scale), 720
    if mode == "480p":
        if src_h <= 480:
            return src_w, src_h
        scale = 480.0 / src_h
        return _make_even(src_w * scale), 480
    if mode == "scale":
        s = float(resize_scale or 1.0)
        s = max(0.1, min(2.0, s))
        return _make_even(src_w * s), _make_even(src_h * s)
    if mode == "custom":
        w = int(resize_width or 0)
        h = int(resize_height or 0)
        if w > 0 and h > 0:
            return _make_even(w), _make_even(h)
        if w > 0:
            return _make_even(w), _make_even(src_h * (w / src_w))
        if h > 0:
            return _make_even(src_w * (h / src_h)), _make_even(h)
    return src_w, src_h


def _unique_output_path(output_dir: str, input_path: str, suffix: str = ".delogo", is_preview: bool = False) -> str:
    os.makedirs(output_dir, exist_ok=True)
    stem = Path(input_path).stem
    tag = ".preview" if is_preview else (suffix or ".delogo")
    candidate = os.path.join(output_dir, f"{stem}{tag}.mp4")
    if os.path.abspath(candidate) == os.path.abspath(input_path):
        candidate = os.path.join(output_dir, f"{stem}{tag}_out.mp4")
    if not os.path.exists(candidate):
        return candidate
    idx = 2
    while True:
        candidate = os.path.join(output_dir, f"{stem}{tag}_{idx}.mp4")
        if not os.path.exists(candidate):
            return candidate
        idx += 1


def detect_hardware(propainter_dir: str) -> dict[str, Any]:
    """Inspect PyTorch device, GPU name, ffmpeg/ffprobe, and ProPainter weights."""
    info: dict[str, Any] = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "torch_version": None,
        "device": "cpu",
        "backend": "CPU",
        "gpu_name": None,
        "cudnn_available": False,
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "ffprobe": shutil.which("ffprobe") is not None,
        "propainter_ready": False,
        "missing_weights": [],
    }
    try:
        import torch
        info["torch_version"] = torch.__version__
        cuda_ok = bool(torch.cuda.is_available())
        cudnn_ok = bool(torch.backends.cudnn.is_available())
        info["cudnn_available"] = cudnn_ok
        if cuda_ok:
            info["device"] = "cuda"
            info["gpu_name"] = torch.cuda.get_device_name(0)
            if getattr(torch.version, "hip", None):
                info["backend"] = f"AMD ROCm (HIP {torch.version.hip})"
            else:
                info["backend"] = f"NVIDIA CUDA ({torch.version.cuda})"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            info["device"] = "mps"
            info["backend"] = "Apple Silicon MPS"
            info["gpu_name"] = "Apple Silicon GPU"
    except Exception as exc:
        info["torch_error"] = str(exc)

    weights_dir = os.path.join(propainter_dir, "weights")
    required = ["raft-things.pth", "recurrent_flow_completion.pth", "ProPainter.pth"]
    missing = [w for w in required if not os.path.isfile(os.path.join(weights_dir, w))]
    info["missing_weights"] = missing
    info["propainter_ready"] = (
        os.path.isfile(os.path.join(propainter_dir, "inference_propainter.py")) and len(missing) == 0
    )
    return info


@dataclass
class ChunkPlan:
    start: int
    end: int
    window: Window
    is_static: bool
    static_box: Optional[Box] = None


def _clamp_box(x: float, y: float, w: float, h: float, fw: int, fh: int) -> Optional[Box]:
    ix = max(0, min(int(round(x)), fw - 1))
    iy = max(0, min(int(round(y)), fh - 1))
    iw = max(0, min(int(round(w)), fw - ix))
    ih = max(0, min(int(round(h)), fh - iy))
    if iw <= 0 or ih <= 0:
        return None
    return Box(x=ix, y=iy, w=iw, h=ih)


def normalize_keyframes(raw_kfs: Optional[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Sort and normalize mask keyframes: [{time, x, y, w, h, mode}]."""
    if not raw_kfs:
        return []
    cleaned = []
    for kf in raw_kfs:
        mode = str(kf.get("mode", "step")).lower()
        if mode not in ("step", "linear", "off"):
            mode = "step"
        cleaned.append({
            "time": max(0.0, float(kf.get("time", 0.0))),
            "x": int(round(float(kf.get("x", 0)))),
            "y": int(round(float(kf.get("y", 0)))),
            "w": int(round(float(kf.get("w", 0)))),
            "h": int(round(float(kf.get("h", 0)))),
            "mode": mode,
        })
    cleaned.sort(key=lambda item: item["time"])
    return cleaned


def evaluate_keyframes_at_time(
    kfs: list[dict[str, Any]],
    t: float,
    fw: int,
    fh: int,
) -> Optional[Box]:
    """Evaluate keyframe list at timestamp `t` (seconds) -> Box or None ('off').

    Semantics of `mode` on keyframe i (controls outgoing segment [k[i], k[i+1]]):
    - "step":   hold k[i]'s box until k[i+1].time
    - "linear": smoothly interpolate box from k[i] to k[i+1] (if k[i+1] is not "off", else hold)
    - "off":    disable masking from k[i].time until k[i+1].time
    Before k[0].time, holds k[0] (or None if k[0] is "off").
    After k[-1].time, holds k[-1] (or None if k[-1] is "off").
    """
    if not kfs:
        return None
    if t < kfs[0]["time"] or len(kfs) == 1:
        k0 = kfs[0]
        if k0["mode"] == "off":
            return None
        return _clamp_box(k0["x"], k0["y"], k0["w"], k0["h"], fw, fh)

    if t >= kfs[-1]["time"]:
        kl = kfs[-1]
        if kl["mode"] == "off":
            return None
        return _clamp_box(kl["x"], kl["y"], kl["w"], kl["h"], fw, fh)

    # Find segment k[i].time <= t < k[i+1].time
    idx = 0
    for i in range(len(kfs) - 1):
        if kfs[i]["time"] <= t < kfs[i + 1]["time"]:
            idx = i
            break
    a = kfs[idx]
    b = kfs[idx + 1]
    if a["mode"] == "off":
        return None
    if a["mode"] == "linear" and b["mode"] != "off" and b["time"] > a["time"] and b["w"] > 0 and b["h"] > 0:
        alpha = max(0.0, min(1.0, (t - a["time"]) / (b["time"] - a["time"])))
        x = a["x"] + (b["x"] - a["x"]) * alpha
        y = a["y"] + (b["y"] - a["y"]) * alpha
        w = a["w"] + (b["w"] - a["w"]) * alpha
        h = a["h"] + (b["h"] - a["h"]) * alpha
        return _clamp_box(x, y, w, h, fw, fh)
    return _clamp_box(a["x"], a["y"], a["w"], a["h"], fw, fh)


def _union_box(boxes: list[Box]) -> Box:
    x0 = min(b.x for b in boxes)
    y0 = min(b.y for b in boxes)
    x2 = max(b.x2 for b in boxes)
    y2 = max(b.y2 for b in boxes)
    return Box(x=x0, y=y0, w=max(1, x2 - x0), h=max(1, y2 - y0))


def plan_keyframed_chunks(
    frame_boxes: list[Optional[Box]],
    cuts: list[int],
    max_size: int,
    fw: int,
    fh: int,
    pad: int,
    proc_scale: float,
    hard_breaks: set[int],
) -> list[ChunkPlan]:
    """Plan shot-aware, jump-aware, and glide-bounded chunks for keyframed masks."""
    nframes = len(frame_boxes)
    if nframes == 0:
        return []

    cut_set = {c for c in cuts if 0 < c < nframes} | {b for b in hard_breaks if 0 < b < nframes}
    plans: list[ChunkPlan] = []

    i = 0
    while i < nframes:
        if frame_boxes[i] is None:
            i += 1
            continue

        span_end = i + 1
        while span_end < nframes and frame_boxes[span_end] is not None:
            if span_end in hard_breaks:
                break
            span_end += 1

        cur = i
        while cur < span_end:
            hard_limit = min(span_end, cur + max_size)
            scene_candidates = [c for c in cut_set if cur < c <= hard_limit]
            first_b = frame_boxes[cur]
            assert first_b is not None
            max_span_w = max(int(first_b.w * 2.5), 480)
            max_span_h = max(int(first_b.h * 2.5), 480)
            ux0, uy0, ux2, uy2 = first_b.x, first_b.y, first_b.x2, first_b.y2
            glide_limit = hard_limit
            min_glide_frames = min(30, max_size)
            for k in range(cur + 1, hard_limit):
                bk = frame_boxes[k]
                assert bk is not None
                nx0 = min(ux0, bk.x)
                ny0 = min(uy0, bk.y)
                nx2 = max(ux2, bk.x2)
                ny2 = max(uy2, bk.y2)
                if (k - cur) >= min_glide_frames and ((nx2 - nx0) > max_span_w or (ny2 - ny0) > max_span_h):
                    glide_limit = k
                    break
                ux0, uy0, ux2, uy2 = nx0, ny0, nx2, ny2

            usable_cuts = [c for c in scene_candidates if c <= glide_limit]
            if usable_cuts:
                seg_end = max(usable_cuts)
            else:
                seg_end = glide_limit

            seg_boxes = [frame_boxes[k] for k in range(cur, seg_end)]
            typed_boxes: list[Box] = [b for b in seg_boxes if b is not None]
            is_static = all(b == typed_boxes[0] for b in typed_boxes)
            ubox = typed_boxes[0] if is_static else _union_box(typed_boxes)
            win = compute_window(ubox, fw, fh, pad, proc_scale)
            plans.append(ChunkPlan(
                start=cur,
                end=seg_end - 1,
                window=win,
                is_static=is_static,
                static_box=typed_boxes[0] if is_static else None,
            ))
            cur = seg_end

        i = span_end

    return plans


def _build_feathered_alpha_array(box: Box, window: Window, feather: int) -> np.ndarray:
    """Build float32 (window.h, window.w, 1) feathered alpha for a single frame box."""
    x0, y0, x1, y1 = pd_mask.box_in_window(box, window)
    m = np.zeros((window.proc_h, window.proc_w), np.uint8)
    m[y0:y1, x0:x1] = 255
    dilated = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    alpha = cv2.GaussianBlur(dilated, (0, 0), max(1, feather))
    alpha = cv2.resize(alpha, (window.w, window.h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    return alpha[..., None]


@dataclass
class JobParams:
    input_path: str
    box_x: int = 0
    box_y: int = 0
    box_w: int = 0
    box_h: int = 0
    # Optional mask keyframes for jumping/gliding/intermittent watermarks:
    # [{"time": float, "x": int, "y": int, "w": int, "h": int, "mode": "step"|"linear"|"off"}]
    keyframes: list[dict[str, Any]] = field(default_factory=list)
    # Window & Processing scale
    pad: int = 160
    proc_scale: float = 1.0
    # Mask & Compositing
    soften: float = 2.5
    mask_dilation: int = 8
    feather: int = 4
    flat_black: bool = True
    black_mean: float = 8.0
    black_std: float = 10.0
    # Chunking & Scene detection
    scene_threshold: float = 0.30
    chunk_size: int = 500
    # ProPainter speed/quality
    raft_iter: int = 20
    neighbor_length: int = 8
    ref_stride: int = 12
    subvideo_length: int = 50
    fp16: bool = True
    # Encoding & Output Resize
    crf: int = 16
    preset: str = "slow"
    output_dir: str = ""
    output_suffix: str = ".delogo"
    output_resize_mode: str = "native"   # native | 1080p | 720p | 480p | scale | custom
    output_resize_width: Optional[int] = None
    output_resize_height: Optional[int] = None
    output_resize_scale: Optional[float] = None
    # Optional clip trim (seconds)
    trim_start: Optional[float] = None
    trim_end: Optional[float] = None
    is_preview: bool = False
    keep_temp: bool = False


@dataclass
class JobRecord:
    id: str
    name: str
    params: dict[str, Any]
    status: str = "queued"      # queued | running | completed | failed | cancelled
    stage: str = "queued"
    progress: float = 0.0       # 0..100
    message: str = "Waiting in queue..."
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    output_path: Optional[str] = None
    error: Optional[str] = None
    stats: dict[str, Any] = field(default_factory=dict)
    logs: list[str] = field(default_factory=list)

    def to_dict(self, include_logs: bool = False) -> dict[str, Any]:
        d = {
            "id": self.id,
            "name": self.name,
            "params": self.params,
            "status": self.status,
            "stage": self.stage,
            "progress": round(self.progress, 1),
            "message": self.message,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "output_path": self.output_path,
            "error": self.error,
            "stats": self.stats,
        }
        if include_logs:
            d["logs"] = self.logs[-400:]
        return d


class JobCancelled(Exception):
    pass


class JobManager:
    """Manages queued, running, and completed delogo jobs with SSE broadcasting."""

    def __init__(self, launcher_root: str, propainter_dir: str, default_output_dir: str, work_root: str):
        self.launcher_root = launcher_root
        self.propainter_dir = propainter_dir
        self.default_output_dir = default_output_dir
        self.work_root = work_root
        os.makedirs(self.default_output_dir, exist_ok=True)
        os.makedirs(self.work_root, exist_ok=True)

        self._lock = threading.RLock()
        self._jobs: dict[str, JobRecord] = {}
        self._order: list[str] = []
        self._queue: queue.Queue[str] = queue.Queue()
        self._cancel_flags: dict[str, threading.Event] = {}
        self._active_procs: dict[str, subprocess.Popen] = {}
        self._subscribers: dict[str, list[queue.Queue]] = {}
        self._global_subscribers: list[queue.Queue] = []

        self._history_file = os.path.join(self.default_output_dir, ".jobs.json")
        self._load_history()

        self._worker = threading.Thread(target=self._worker_loop, name="delogo-worker", daemon=True)
        self._worker.start()

    # ── History persistence ──────────────────────────────────────────────
    def _load_history(self) -> None:
        if not os.path.isfile(self._history_file):
            return
        try:
            with open(self._history_file, "r", encoding="utf-8") as f:
                items = json.load(f)
            for item in items[-50:]:
                if item.get("status") in ("queued", "running"):
                    item["status"] = "cancelled"
                    item["message"] = "Interrupted by server restart"
                rec = JobRecord(
                    id=item["id"],
                    name=item.get("name", "Video"),
                    params=item.get("params", {}),
                    status=item.get("status", "completed"),
                    stage=item.get("stage", "done"),
                    progress=float(item.get("progress", 0.0)),
                    message=item.get("message", ""),
                    created_at=float(item.get("created_at", time.time())),
                    started_at=item.get("started_at"),
                    finished_at=item.get("finished_at"),
                    output_path=item.get("output_path"),
                    error=item.get("error"),
                    stats=item.get("stats", {}),
                )
                self._jobs[rec.id] = rec
                self._order.append(rec.id)
        except Exception:
            pass

    def _save_history(self) -> None:
        try:
            with self._lock:
                snapshot = [self._jobs[jid].to_dict(include_logs=False) for jid in self._order[-50:]]
            tmp = self._history_file + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(snapshot, f, indent=2)
            os.replace(tmp, self._history_file)
        except Exception:
            pass

    # ── Event subscriptions (SSE) ────────────────────────────────────────
    def subscribe(self, job_id: Optional[str] = None) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=256)
        with self._lock:
            if job_id is None:
                self._global_subscribers.append(q)
            else:
                self._subscribers.setdefault(job_id, []).append(q)
        return q

    def unsubscribe(self, q: queue.Queue, job_id: Optional[str] = None) -> None:
        with self._lock:
            lst = self._global_subscribers if job_id is None else self._subscribers.get(job_id, [])
            if q in lst:
                lst.remove(q)

    def _emit(self, job_id: str, event_type: str, payload: dict[str, Any]) -> None:
        msg = {"event": event_type, "data": payload}
        with self._lock:
            targets = list(self._subscribers.get(job_id, [])) + list(self._global_subscribers)
        for q in targets:
            try:
                q.put_nowait(msg)
            except queue.Full:
                pass

    # ── Job CRUD ─────────────────────────────────────────────────────────
    def enqueue(self, params: JobParams, name: Optional[str] = None) -> JobRecord:
        if not os.path.isfile(params.input_path):
            raise FileNotFoundError(f"Input video not found: {params.input_path}")
        kfs = normalize_keyframes(params.keyframes)
        params.keyframes = kfs
        if kfs:
            has_active = any(k["mode"] != "off" and k["w"] > 0 and k["h"] > 0 for k in kfs)
            if not has_active:
                raise ValueError("Keyframes must include at least one active mask box.")
        elif params.box_w <= 0 or params.box_h <= 0:
            raise ValueError("Logo bounding box width and height must be positive.")

        jid = uuid.uuid4().hex[:10]
        label = name or Path(params.input_path).name
        if params.is_preview:
            label = f"[Preview] {label}"
        rec = JobRecord(id=jid, name=label, params=asdict(params))
        with self._lock:
            self._jobs[jid] = rec
            self._order.append(jid)
            self._cancel_flags[jid] = threading.Event()
        self._save_history()
        self._emit(jid, "job_update", rec.to_dict())
        self._queue.put(jid)
        return rec

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._jobs[jid].to_dict(include_logs=False) for jid in reversed(self._order)]

    def get_job(self, job_id: str, include_logs: bool = True) -> Optional[dict[str, Any]]:
        with self._lock:
            rec = self._jobs.get(job_id)
            return rec.to_dict(include_logs=include_logs) if rec else None

    def get_record(self, job_id: str) -> Optional[JobRecord]:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            rec = self._jobs.get(job_id)
            if not rec:
                return None
            flag = self._cancel_flags.get(job_id)
            if flag:
                flag.set()
            if rec.status == "queued":
                rec.status = "cancelled"
                rec.stage = "cancelled"
                rec.message = "Cancelled before starting"
                rec.finished_at = time.time()
                self._save_history()
                self._emit(job_id, "job_update", rec.to_dict())
                return rec.to_dict()
            proc = self._active_procs.get(job_id)
            if proc and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
            rec.message = "Cancelling..."
            self._emit(job_id, "job_update", rec.to_dict())
            return rec.to_dict()

    def delete_job(self, job_id: str, delete_file: bool = False) -> bool:
        with self._lock:
            rec = self._jobs.get(job_id)
            if not rec:
                return False
            if rec.status in ("queued", "running"):
                self.cancel(job_id)
            out_path = rec.output_path
            del self._jobs[job_id]
            if job_id in self._order:
                self._order.remove(job_id)
            self._cancel_flags.pop(job_id, None)
        if delete_file and out_path and os.path.isfile(out_path):
            try:
                os.remove(out_path)
            except OSError:
                pass
        self._save_history()
        self._emit(job_id, "job_deleted", {"id": job_id})
        return True

    # ── Execution helpers ────────────────────────────────────────────────
    def _log(self, rec: JobRecord, line: str) -> None:
        text = line.rstrip("\r\n")
        if not text:
            return
        with self._lock:
            rec.logs.append(text)
            if len(rec.logs) > 600:
                rec.logs = rec.logs[-500:]
        self._emit(rec.id, "log", {"id": rec.id, "line": text})

    def _update(
        self,
        rec: JobRecord,
        *,
        status: Optional[str] = None,
        stage: Optional[str] = None,
        progress: Optional[float] = None,
        message: Optional[str] = None,
    ) -> None:
        with self._lock:
            if status is not None:
                rec.status = status
            if stage is not None:
                rec.stage = stage
            if progress is not None:
                rec.progress = max(0.0, min(100.0, float(progress)))
            if message is not None:
                rec.message = message
            payload = rec.to_dict(include_logs=False)
        self._emit(rec.id, "job_update", payload)

    def _check_cancel(self, job_id: str) -> None:
        flag = self._cancel_flags.get(job_id)
        if flag and flag.is_set():
            raise JobCancelled("Cancelled by user")

    def _run_subprocess(
        self,
        rec: JobRecord,
        cmd: list[str],
        *,
        cwd: Optional[str] = None,
        env: Optional[dict[str, str]] = None,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._check_cancel(rec.id)
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            errors="replace",
        )
        with self._lock:
            self._active_procs[rec.id] = proc
        try:
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.strip()
                if line:
                    self._log(rec, line)
                    if on_line:
                        on_line(line)
                if self._cancel_flags.get(rec.id) and self._cancel_flags[rec.id].is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise JobCancelled("Cancelled by user")
            rc = proc.wait()
            if self._cancel_flags.get(rec.id) and self._cancel_flags[rec.id].is_set():
                raise JobCancelled("Cancelled by user")
            if rc != 0:
                raise RuntimeError(f"Command failed (exit {rc}): {' '.join(cmd[:4])}")
        finally:
            with self._lock:
                self._active_procs.pop(rec.id, None)

    def _worker_loop(self) -> None:
        while True:
            jid = self._queue.get()
            try:
                rec = self.get_record(jid)
                if not rec or rec.status == "cancelled":
                    continue
                self._execute_job(rec)
            except Exception:
                pass
            finally:
                self._queue.task_done()

    def _execute_job(self, rec: JobRecord) -> None:
        p = JobParams(**rec.params)
        work = os.path.abspath(os.path.join(self.work_root, f"job_{rec.id}"))
        os.makedirs(work, exist_ok=True)
        timer = Timer()

        rec.started_at = time.time()
        self._update(rec, status="running", stage="probe", progress=2.0, message="Probing video stream...")
        self._save_history()

        try:
            # Verify ProPainter weights exist
            script = os.path.join(self.propainter_dir, "inference_propainter.py")
            if not os.path.isfile(script):
                raise FileNotFoundError(
                    f"ProPainter inference script not found at {script}. Please run Install first."
                )

            hw = detect_hardware(self.propainter_dir)
            use_fp16 = bool(p.fp16) and hw["device"] != "cpu"
            if p.fp16 and hw["device"] == "cpu":
                self._log(rec, "[info] CPU mode detected — automatically disabling fp16 (using fp32).")

            # Determine active input (handle optional trim range)
            active_input = p.input_path
            src_info = pd_probe.probe(p.input_path)
            trim_start = p.trim_start if (p.trim_start is not None and p.trim_start > 0) else None
            trim_end = (
                p.trim_end
                if (p.trim_end is not None and p.trim_end > 0 and (src_info.duration <= 0 or p.trim_end < src_info.duration - 0.05))
                else None
            )

            if trim_start is not None or trim_end is not None:
                self._update(rec, stage="trim", progress=5.0, message="Trimming clip segment...")
                trimmed_path = os.path.join(work, "trimmed_input.mp4")
                ff_trim = ["ffmpeg", "-y", "-loglevel", "error"]
                if trim_start is not None:
                    ff_trim += ["-ss", f"{trim_start:.3f}"]
                ff_trim += ["-i", p.input_path]
                if trim_end is not None:
                    dur = trim_end - (trim_start or 0.0)
                    if dur <= 0.05:
                        raise ValueError("Trim end time must be greater than trim start time.")
                    ff_trim += ["-t", f"{dur:.3f}"]
                ff_trim += [
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "12",
                    "-pix_fmt", "yuv420p", "-c:a", "copy", trimmed_path,
                ]
                with timer.stage("trim"):
                    self._run_subprocess(rec, ff_trim)
                active_input = trimmed_path
                self._log(rec, f"[trim] Segment extracted: {trim_start or 0.0:.2f}s -> {trim_end or src_info.duration:.2f}s")

            info = pd_probe.probe(active_input)
            kfs = normalize_keyframes(p.keyframes)
            use_keyframes = len(kfs) > 0
            trim_offset = float(trim_start or 0.0)

            fallback_box = Box(
                x=max(0, min(int(p.box_x), info.width - 1)),
                y=max(0, min(int(p.box_y), info.height - 1)),
                w=max(1, min(int(p.box_w or 1), info.width - max(0, int(p.box_x)))),
                h=max(1, min(int(p.box_h or 1), info.height - max(0, int(p.box_y)))),
            )
            out_w, out_h = _compute_output_dims(
                info.width,
                info.height,
                p.output_resize_mode,
                p.output_resize_width,
                p.output_resize_height,
                p.output_resize_scale,
            )

            out_dir = p.output_dir.strip() if p.output_dir else self.default_output_dir
            output_path = _unique_output_path(out_dir, p.input_path, p.output_suffix, p.is_preview)

            self._log(
                rec,
                f"[info] {info.width}x{info.height} @ {info.fps:.3f}fps (~{info.nframes} frames, audio={info.has_audio})",
            )
            if use_keyframes:
                self._log(rec, f"[info] Keyframed mask mode: {len(kfs)} keyframe(s)")
            else:
                init_win = compute_window(fallback_box, info.width, info.height, int(p.pad), float(p.proc_scale))
                self._log(
                    rec,
                    f"[info] box=({fallback_box.x},{fallback_box.y},{fallback_box.w}x{fallback_box.h}) | window native {init_win.w}x{init_win.h}@({init_win.x},{init_win.y}) -> proc {init_win.proc_w}x{init_win.proc_h}",
                )
            if (out_w, out_h) != (info.width, info.height):
                self._log(rec, f"[info] Output resize enabled: {info.width}x{info.height} -> {out_w}x{out_h}")

            # Build PipelineConfig for reference/compositing parameters
            cfg = PipelineConfig(
                input=active_input,
                output=output_path,
                box=fallback_box,
                propainter=self.propainter_dir,
                workdir=work,
                pad=int(p.pad),
                proc_scale=float(p.proc_scale),
                soften=float(p.soften),
                mask_dilation=int(p.mask_dilation),
                feather=int(p.feather),
                scene_threshold=float(p.scene_threshold),
                chunk_size=max(10, int(p.chunk_size)),
                raft_iter=max(1, int(p.raft_iter)),
                neighbor_length=max(2, int(p.neighbor_length)),
                ref_stride=max(2, int(p.ref_stride)),
                subvideo_length=max(10, int(p.subvideo_length)),
                flat_black=bool(p.flat_black),
                black_mean=float(p.black_mean),
                black_std=float(p.black_std),
                crf=int(p.crf),
                preset=str(p.preset),
                fp16=use_fp16,
                keep_temp=bool(p.keep_temp),
            )

            # Determine exact frame count + scene cuts + chunk plans
            self._check_cancel(rec.id)
            self._update(rec, stage="scenes", progress=7.0, message="Detecting scene cuts & planning chunks...")
            with timer.stage("scenes"):
                cuts = pd_scenes.detect_cuts(cfg.input, cfg.scene_threshold, info.fps)

            if not use_keyframes:
                # Classic fast single-window path
                window = compute_window(fallback_box, info.width, info.height, cfg.pad, cfg.proc_scale)
                self._update(rec, stage="extract", progress=10.0, message="Extracting cropped window frames...")
                frames_dir = os.path.join(work, "frames")
                mask_path = os.path.join(work, "mask.png")
                alpha_path = os.path.join(work, "alpha.png")
                with timer.stage("extract"):
                    nframes = pd_frames.extract_window(cfg.input, window, frames_dir)
                if nframes == 0:
                    raise RuntimeError("No frames were extracted from the video.")
                self._log(rec, f"[extract] {nframes} window frames extracted.")
                pd_mask.build(cfg.box, window, cfg.feather, mask_path, alpha_path)

                raw_chunks = pd_scenes.plan_chunks(nframes, cuts, cfg.chunk_size)
                chunk_plans = [
                    ChunkPlan(start=s, end=e, window=window, is_static=True, static_box=fallback_box)
                    for (s, e) in raw_chunks
                ]
                frame_boxes: list[Optional[Box]] = [fallback_box] * nframes
                chunk_input_dirs: list[str] = []
                chunk_mask_paths: list[str] = []
                chunk_alpha_paths: list[Optional[str]] = []
                for idx, cp in enumerate(chunk_plans, 1):
                    cdir = os.path.join(work, f"chunk{idx:02d}")
                    _link_chunk_cross_platform(frames_dir, cp.start, cp.end, cdir)
                    chunk_input_dirs.append(cdir)
                    chunk_mask_paths.append(mask_path)
                    chunk_alpha_paths.append(alpha_path)
                self._log(rec, f"[scenes] {len(cuts)} cut(s) -> {len(chunk_plans)} chunk(s)")
            else:
                # Keyframed multi-position / gliding / intermittent mask path
                self._update(rec, stage="extract", progress=10.0, message="Planning keyframed chunks & extracting windows...")
                cap_count = cv2.VideoCapture(cfg.input)
                exact_frames = int(cap_count.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                cap_count.release()
                nframes = exact_frames if exact_frames > 0 else max(1, info.nframes)

                # Evaluate per-frame boxes in source video time
                frame_boxes = []
                hard_breaks: set[int] = set()
                for n in range(nframes):
                    t_src = trim_offset + (n / info.fps if info.fps > 0 else 0.0)
                    b = evaluate_keyframes_at_time(kfs, t_src, info.width, info.height)
                    frame_boxes.append(b)
                    if n > 0:
                        prev_b = frame_boxes[n - 1]
                        if (prev_b is None) != (b is None):
                            hard_breaks.add(n)
                        elif prev_b is not None and b is not None:
                            if (
                                abs(b.x - prev_b.x) > max(24, prev_b.w // 3)
                                or abs(b.y - prev_b.y) > max(24, prev_b.h // 3)
                            ):
                                hard_breaks.add(n)

                for kf in kfs:
                    kf_frame = math.ceil((kf["time"] - trim_offset) * info.fps - 1e-6)
                    if 0 < kf_frame < nframes:
                        hard_breaks.add(kf_frame)

                chunk_plans = plan_keyframed_chunks(
                    frame_boxes, cuts, cfg.chunk_size, info.width, info.height, cfg.pad, cfg.proc_scale, hard_breaks
                )
                self._log(
                    rec,
                    f"[scenes] {len(cuts)} scene cut(s) + {len(kfs)} keyframe(s) -> {len(chunk_plans)} active chunk(s)",
                )

                chunk_input_dirs = []
                chunk_mask_paths = []
                chunk_alpha_paths = []
                frame_to_chunk: dict[int, tuple[int, int]] = {}
                for idx, cp in enumerate(chunk_plans, 1):
                    cdir = os.path.join(work, f"chunk{idx:02d}")
                    os.makedirs(cdir, exist_ok=True)
                    chunk_input_dirs.append(cdir)
                    for local_k, n in enumerate(range(cp.start, cp.end + 1)):
                        frame_to_chunk[n] = (idx - 1, local_k)

                with timer.stage("extract"):
                    cap_ex = cv2.VideoCapture(cfg.input)
                    n = 0
                    extracted_count = 0
                    try:
                        while True:
                            self._check_cancel(rec.id)
                            ok, fr = cap_ex.read()
                            if not ok:
                                break
                            mapping = frame_to_chunk.get(n)
                            if mapping is not None:
                                c_idx, local_k = mapping
                                cp = chunk_plans[c_idx]
                                win = cp.window
                                crop = fr[win.y:win.y + win.h, win.x:win.x + win.w]
                                if (win.proc_w, win.proc_h) != (win.w, win.h):
                                    crop = cv2.resize(crop, (win.proc_w, win.proc_h), interpolation=cv2.INTER_AREA)
                                cv2.imwrite(
                                    os.path.join(chunk_input_dirs[c_idx], f"f_{local_k + 1:06d}.png"),
                                    crop,
                                )
                                extracted_count += 1
                            n += 1
                    finally:
                        cap_ex.release()
                    nframes = n
                self._log(rec, f"[extract] {extracted_count} active window frames extracted across {len(chunk_plans)} chunk(s) (of {nframes} total).")

                for idx, cp in enumerate(chunk_plans, 1):
                    win = cp.window
                    if cp.is_static and cp.static_box is not None:
                        mp = os.path.join(work, f"chunk{idx:02d}_mask.png")
                        ap = os.path.join(work, f"chunk{idx:02d}_alpha.png")
                        pd_mask.build(cp.static_box, win, cfg.feather, mp, ap)
                        chunk_mask_paths.append(mp)
                        chunk_alpha_paths.append(ap)
                    else:
                        mdir = os.path.join(work, f"chunk{idx:02d}_masks")
                        os.makedirs(mdir, exist_ok=True)
                        for local_k, fn in enumerate(range(cp.start, cp.end + 1)):
                            fb = frame_boxes[fn]
                            m = np.zeros((win.proc_h, win.proc_w), np.uint8)
                            if fb is not None:
                                x0, y0, x1, y1 = pd_mask.box_in_window(fb, win)
                                m[y0:y1, x0:x1] = 255
                            cv2.imwrite(os.path.join(mdir, f"f_{local_k + 1:06d}.png"), m)
                        chunk_mask_paths.append(mdir)
                        chunk_alpha_paths.append(None)

            # Stage 5: ProPainter chunk-by-chunk inpainting (progress 18% -> 82%)
            self._check_cancel(rec.id)
            seg_root = os.path.join(work, "segout")
            env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1", PYTHONUNBUFFERED="1")
            frame_inpaint: dict[int, tuple[str, Window, Box, Optional[str]]] = {}
            total_active_frames = max(1, sum(cp.end - cp.start + 1 for cp in chunk_plans))
            frames_done_before = 0

            with timer.stage("inpaint"):
                for i, cp in enumerate(chunk_plans, 1):
                    self._check_cancel(rec.id)
                    start, end = cp.start, cp.end
                    chunk_len = end - start + 1
                    name = f"chunk{i:02d}"
                    chunk_dir = chunk_input_dirs[i - 1]
                    mp = chunk_mask_paths[i - 1]
                    ap = chunk_alpha_paths[i - 1]

                    # ProPainter optical flow requires >= 2 frames; pad isolated 1-frame chunk safely
                    padded_single = False
                    if chunk_len == 1:
                        src1 = os.path.join(chunk_dir, "f_000001.png")
                        dst2 = os.path.join(chunk_dir, "f_000002.png")
                        if os.path.isfile(src1) and not os.path.exists(dst2):
                            shutil.copy2(src1, dst2)
                            if os.path.isdir(mp):
                                m1 = os.path.join(mp, "f_000001.png")
                                m2 = os.path.join(mp, "f_000002.png")
                                if os.path.isfile(m1) and not os.path.exists(m2):
                                    shutil.copy2(m1, m2)
                            padded_single = True

                    base_pct = 18.0 + 64.0 * (frames_done_before / total_active_frames)
                    span_pct = 64.0 * (chunk_len / total_active_frames)
                    mode_tag = "static" if cp.is_static else "moving"
                    self._update(
                        rec,
                        stage="inpaint",
                        progress=base_pct,
                        message=f"Inpainting chunk {i}/{len(chunk_plans)} ({mode_tag}, {cp.window.proc_w}×{cp.window.proc_h}, {chunk_len}f)...",
                    )
                    self._log(
                        rec,
                        f"[inpaint] {name} ({mode_tag}): frames {start}-{end} ({chunk_len}f) | win {cp.window.w}x{cp.window.h}@({cp.window.x},{cp.window.y}) -> proc {cp.window.proc_w}x{cp.window.proc_h}",
                    )

                    shim = os.path.abspath(os.path.join(os.path.dirname(__file__), "propainter_shim.py"))
                    cmd = [
                        sys.executable,
                        shim,
                        os.path.abspath(script),
                        "-i", os.path.abspath(chunk_dir),
                        "-m", os.path.abspath(mp),
                        "-o", os.path.abspath(seg_root),
                        "--mask_dilation", str(cfg.mask_dilation),
                        "--subvideo_length", str(cfg.subvideo_length),
                        "--neighbor_length", str(cfg.neighbor_length),
                        "--ref_stride", str(cfg.ref_stride),
                        "--raft_iter", str(cfg.raft_iter),
                        "--save_frames",
                    ]
                    if cfg.fp16:
                        cmd.append("--fp16")

                    def _on_inpaint_line(line: str, bp: float = base_pct, sp: float = span_pct, idx: int = i, total_c: int = len(chunk_plans)) -> None:
                        m = TQDM_PCT_RE.search(line)
                        if m:
                            pct = int(m.group(1))
                            self._update(
                                rec,
                                progress=bp + sp * (pct / 100.0),
                                message=f"Inpainting chunk {idx}/{total_c} ({pct}%)...",
                            )

                    self._run_subprocess(rec, cmd, cwd=self.propainter_dir, env=env, on_line=_on_inpaint_line)

                    out_frames = os.path.join(seg_root, name, "frames")
                    files = sorted(f for f in os.listdir(out_frames) if f.endswith(".png"))
                    expected = 2 if padded_single else chunk_len
                    if len(files) < chunk_len or len(files) != expected:
                        raise RuntimeError(f"{name}: expected {expected} output frames, got {len(files)}")
                    for k, fn in enumerate(range(start, end + 1)):
                        fb = frame_boxes[fn] if fn < len(frame_boxes) else cp.static_box
                        if fb is not None:
                            frame_inpaint[fn] = (os.path.join(out_frames, files[k]), cp.window, fb, ap)
                    frames_done_before += chunk_len

            # Stage 6: Composite & encode (progress 82% -> 99%)
            self._check_cancel(rec.id)
            self._update(rec, stage="composite", progress=82.0, message="Compositing & encoding final video...")
            with timer.stage("composite"):
                written, skipped = self._composite_with_progress(
                    rec, cfg, info, frame_inpaint, out_w, out_h, nframes
                )

            self._log(rec, f"[composite] wrote {written} frames, {skipped} flat-black/off passthrough")
            self._log(rec, f"[done] -> {output_path}")
            self._log(rec, timer.summary())

            first_win = chunk_plans[0].window if chunk_plans else compute_window(fallback_box, info.width, info.height, cfg.pad, cfg.proc_scale)
            rec.output_path = output_path
            rec.finished_at = time.time()
            rec.stats = {
                "frames": written,
                "passthrough": skipped,
                "chunks": len(chunk_plans),
                "cuts": len(cuts),
                "keyframes": len(kfs),
                "source_size": [info.width, info.height],
                "output_size": [out_w, out_h],
                "window_native": [first_win.w, first_win.h],
                "window_proc": [first_win.proc_w, first_win.proc_h],
                "timing": {k: round(v, 2) for k, v in timer.stages.items()},
                "total_seconds": round(timer.total(), 2),
                "file_size_bytes": os.path.getsize(output_path) if os.path.isfile(output_path) else 0,
            }
            self._update(
                rec,
                status="completed",
                stage="done",
                progress=100.0,
                message=f"Done in {timer.total():.1f}s ({written} frames, {len(chunk_plans)} chunk{'s' if len(chunk_plans) != 1 else ''})",
            )
            self._save_history()

        except JobCancelled:
            rec.finished_at = time.time()
            self._log(rec, "[cancelled] Job cancelled by user.")
            self._update(rec, status="cancelled", stage="cancelled", message="Cancelled by user")
            self._save_history()
        except Exception as exc:
            rec.finished_at = time.time()
            rec.error = str(exc)
            self._log(rec, f"[error] {exc}")
            self._update(rec, status="failed", stage="failed", message=f"Failed: {exc}")
            self._save_history()
        finally:
            if not p.keep_temp:
                shutil.rmtree(work, ignore_errors=True)

    def _composite_with_progress(
        self,
        rec: JobRecord,
        cfg: PipelineConfig,
        info: pd_probe.VideoInfo,
        frame_inpaint: dict[int, tuple[str, Window, Box, Optional[str]]],
        out_w: int,
        out_h: int,
        total_frames: int,
    ) -> tuple[int, int]:
        alpha_cache: dict[str, np.ndarray] = {}

        cap = cv2.VideoCapture(cfg.input)
        ff_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{info.width}x{info.height}",
            "-r", f"{info.fps}",
            "-i", "-",
        ]
        if info.has_audio:
            ff_cmd += ["-i", cfg.input, "-map", "0:v", "-map", "1:a?", "-c:a", "copy"]
        if (out_w, out_h) != (info.width, info.height):
            ff_cmd += ["-vf", f"scale={out_w}:{out_h}:flags=lanczos"]
        ff_cmd += [
            "-c:v", "libx264", "-preset", cfg.preset, "-crf", str(cfg.crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", cfg.output,
        ]
        ff = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        stderr_chunks: list[bytes] = []

        def _drain_stderr() -> None:
            if ff.stderr:
                for chunk in iter(lambda: ff.stderr.read(4096), b""):
                    stderr_chunks.append(chunk)

        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        stderr_thread.start()
        with self._lock:
            self._active_procs[rec.id] = ff

        n = written = skipped = 0
        last_emit = 0.0
        try:
            assert ff.stdin is not None
            while True:
                if self._cancel_flags.get(rec.id) and self._cancel_flags[rec.id].is_set():
                    ff.terminate()
                    raise JobCancelled("Cancelled by user")
                ok, fr = cap.read()
                if not ok:
                    break
                entry = frame_inpaint.get(n)
                if entry is None:
                    skipped += 1
                else:
                    png_path, window, box, alpha_path = entry
                    bx0 = max(0, box.x - window.x)
                    by0 = max(0, box.y - window.y)
                    bx1 = min(window.w, box.x2 - window.x)
                    by1 = min(window.h, box.y2 - window.y)

                    win = fr[window.y:window.y + window.h, window.x:window.x + window.w]
                    box_region = win[by0:by1, bx0:bx1]
                    L = _luma(box_region)
                    if cfg.flat_black and box_region.size > 0 and L.mean() < cfg.black_mean and L.std() < cfg.black_std:
                        skipped += 1
                    else:
                        if alpha_path is not None:
                            alpha = alpha_cache.get(alpha_path)
                            if alpha is None:
                                raw_a = cv2.imread(alpha_path, cv2.IMREAD_GRAYSCALE)
                                alpha = cv2.resize(raw_a, (window.w, window.h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
                                alpha = alpha[..., None]
                                alpha_cache[alpha_path] = alpha
                        else:
                            alpha = _build_feathered_alpha_array(box, window, cfg.feather)

                        inp = cv2.imread(png_path)
                        inp = cv2.resize(inp, (window.w, window.h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
                        if cfg.soften > 0:
                            inp = cv2.GaussianBlur(inp, (0, 0), cfg.soften)
                        wf = win.astype(np.float32)
                        comp = wf * (1.0 - alpha) + inp * alpha
                        win[:] = np.clip(comp, 0, 255).astype(np.uint8)
                ff.stdin.write(fr.tobytes())
                n += 1
                written += 1

                now = time.time()
                if now - last_emit >= 0.35:
                    last_emit = now
                    pct = 82.0 + 17.0 * min(1.0, written / max(1, total_frames))
                    self._update(
                        rec,
                        progress=pct,
                        message=f"Compositing & encoding frame {written}/{total_frames}...",
                    )
            ff.stdin.close()
            rc = ff.wait()
            stderr_thread.join(timeout=2)
            stderr_out = b"".join(stderr_chunks).decode("utf-8", errors="replace")
            if rc != 0:
                raise RuntimeError(f"ffmpeg encode failed (exit {rc}): {stderr_out.strip()}")
            return written, skipped
        finally:
            cap.release()
            try:
                if ff.stdin and not ff.stdin.closed:
                    ff.stdin.close()
            except Exception:
                pass
            with self._lock:
                self._active_procs.pop(rec.id, None)
