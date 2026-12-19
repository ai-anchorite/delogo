"""FastAPI Web UI & REST API server for ProPainter-Delogo."""
from __future__ import annotations

import argparse
import asyncio
import json
import mimetypes
import os
import platform
import queue
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

# Resolve project paths regardless of CWD
WEBUI_DIR = Path(__file__).resolve().parent
LAUNCHER_ROOT = WEBUI_DIR.parent
APP_DIR = LAUNCHER_ROOT / "app"
PROPAINTER_DIR = APP_DIR / "third_party" / "ProPainter"
UPLOADS_DIR = LAUNCHER_ROOT / "uploads"
OUTPUTS_DIR = LAUNCHER_ROOT / "outputs"
WORK_DIR = LAUNCHER_ROOT / "work"
STATIC_DIR = WEBUI_DIR / "static"

for d in (UPLOADS_DIR, OUTPUTS_DIR, WORK_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Ensure propainter_delogo is importable even if launched directly
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(WEBUI_DIR) not in sys.path:
    sys.path.insert(0, str(WEBUI_DIR))

from propainter_delogo import probe as pd_probe
from propainter_delogo import scenes as pd_scenes
from propainter_delogo.config import Box, compute_window
from runner import VIDEO_EXTENSIONS, JobManager, JobParams, detect_hardware

app = FastAPI(
    title="ProPainter Delogo Studio",
    description="Remove static logos and watermarks from locally owned video using ProPainter flow-guided video inpainting.",
    version="1.0.0",
)

manager = JobManager(
    launcher_root=str(LAUNCHER_ROOT),
    propainter_dir=str(PROPAINTER_DIR),
    default_output_dir=str(OUTPUTS_DIR),
    work_root=str(WORK_DIR),
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ── Pydantic request schemas ─────────────────────────────────────────────
class ProbeRequest(BaseModel):
    path: str


class WindowPreviewRequest(BaseModel):
    frame_width: int
    frame_height: int
    box_x: int
    box_y: int
    box_w: int
    box_h: int
    pad: int = 160
    proc_scale: float = 1.0


class ScenesRequest(BaseModel):
    path: str
    scene_threshold: float = 0.30
    chunk_size: int = 500
    trim_start: Optional[float] = None
    trim_end: Optional[float] = None


class MaskKeyframe(BaseModel):
    time: float = Field(..., ge=0.0)
    x: int = 0
    y: int = 0
    w: int = 0
    h: int = 0
    mode: str = "step"  # "step" | "linear" | "off"


class JobCreateRequest(BaseModel):
    input_path: str
    name: Optional[str] = None
    box_x: int = 0
    box_y: int = 0
    box_w: int = 0
    box_h: int = 0
    keyframes: list[MaskKeyframe] = Field(default_factory=list)
    pad: int = 160
    proc_scale: float = 1.0
    soften: float = 2.5
    mask_dilation: int = 8
    feather: int = 4
    flat_black: bool = True
    black_mean: float = 8.0
    black_std: float = 10.0
    scene_threshold: float = 0.30
    chunk_size: int = 500
    raft_iter: int = 20
    neighbor_length: int = 8
    ref_stride: int = 12
    subvideo_length: int = 50
    fp16: bool = True
    crf: int = 16
    preset: str = "slow"
    output_dir: str = ""
    output_suffix: str = ".delogo"
    output_resize_mode: str = "native"
    output_resize_width: Optional[int] = None
    output_resize_height: Optional[int] = None
    output_resize_scale: Optional[float] = None
    trim_start: Optional[float] = None
    trim_end: Optional[float] = None
    is_preview: bool = False
    keep_temp: bool = False


class BatchCreateRequest(BaseModel):
    jobs: list[JobCreateRequest] = Field(..., min_length=1)


class OpenFolderRequest(BaseModel):
    path: str


# ── Helper functions ─────────────────────────────────────────────────────
def _probe_extended(path: str) -> dict[str, Any]:
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail=f"Video file not found: {path}")
    try:
        info = pd_probe.probe(path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"ffprobe failed: {exc}")

    codec = "unknown"
    try:
        raw = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name", "-of", "default=nw=1:nk=1", path],
            capture_output=True, text=True, check=False,
        ).stdout.strip()
        if raw:
            codec = raw
    except Exception:
        pass

    file_size = os.path.getsize(path)
    is_4k = info.width >= 3000 or info.height >= 1800
    is_long = info.nframes > 1500 or info.duration > 60
    suggested_proc_scale = 0.5 if is_4k else (0.75 if info.width >= 1920 and is_long else 1.0)
    suggested_chunk_size = 300 if is_4k else 500

    return {
        "path": os.path.abspath(path),
        "filename": Path(path).name,
        "width": info.width,
        "height": info.height,
        "fps": round(info.fps, 3),
        "nframes": info.nframes,
        "duration": round(info.duration, 3),
        "has_audio": info.has_audio,
        "codec": codec,
        "file_size_bytes": file_size,
        "recommendations": {
            "is_4k": is_4k,
            "is_long": is_long,
            "proc_scale": suggested_proc_scale,
            "chunk_size": suggested_chunk_size,
        },
    }


def _stream_video_range(file_path: str, request: Request) -> Response:
    if not os.path.isfile(file_path):
        raise HTTPException(status_code=404, detail="Video file not found")

    file_size = os.path.getsize(file_path)
    content_type = mimetypes.guess_type(file_path)[0] or "video/mp4"
    range_header = request.headers.get("range")

    if not range_header:
        return FileResponse(file_path, media_type=content_type)

    # Parse "bytes=start-end"
    try:
        range_spec = range_header.strip().lower().replace("bytes=", "")
        start_s, end_s = range_spec.split("-", 1)
        start = int(start_s) if start_s else 0
        end = int(end_s) if end_s else min(start + 2 * 1024 * 1024 - 1, file_size - 1)
        end = min(end, file_size - 1)
        if start < 0 or start > end or start >= file_size:
            raise ValueError("Invalid byte range")
    except Exception:
        return Response(status_code=416, headers={"Content-Range": f"bytes */{file_size}"})

    chunk_size = end - start + 1

    def iter_file():
        with open(file_path, "rb") as f:
            f.seek(start)
            remaining = chunk_size
            while remaining > 0:
                data = f.read(min(65536, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(chunk_size),
    }
    return StreamingResponse(iter_file(), status_code=206, media_type=content_type, headers=headers)


# ── Routes ───────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health():
    hw = detect_hardware(str(PROPAINTER_DIR))
    hw["default_output_dir"] = str(OUTPUTS_DIR)
    hw["uploads_dir"] = str(UPLOADS_DIR)
    hw["platform"] = platform.system()
    return hw


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    orig_name = Path(file.filename or "video.mp4").name
    safe_name = f"{uuid.uuid4().hex[:6]}_{orig_name}"
    dest = UPLOADS_DIR / safe_name
    try:
        with open(dest, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    finally:
        await file.close()
    return _probe_extended(str(dest))


@app.post("/api/probe")
async def probe_video(req: ProbeRequest):
    return _probe_extended(req.path.strip().strip('"').strip("'"))


@app.get("/api/frame")
async def get_frame(
    path: str = Query(..., description="Absolute path to video"),
    t: float = Query(1.0, ge=0.0, description="Timestamp in seconds"),
    max_width: int = Query(1600, ge=160, le=4096),
):
    clean_path = path.strip().strip('"').strip("'")
    if not os.path.isfile(clean_path):
        raise HTTPException(status_code=404, detail="Video not found")

    cmd = [
        "ffmpeg", "-v", "error",
        "-ss", f"{t:.3f}",
        "-i", clean_path,
        "-frames:v", "1",
        "-vf", f"scale='min({max_width},iw)':-2",
        "-q:v", "3",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        # Retry at t=0 if timestamp was past EOF
        cmd[4] = "0"
        proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        raise HTTPException(status_code=500, detail="Failed to extract video frame via ffmpeg")
    return Response(content=proc.stdout, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/video")
async def stream_local_video(request: Request, path: str = Query(...)):
    clean_path = path.strip().strip('"').strip("'")
    return _stream_video_range(clean_path, request)


@app.post("/api/window")
async def compute_window_preview(req: WindowPreviewRequest):
    box = Box(x=req.box_x, y=req.box_y, w=max(1, req.box_w), h=max(1, req.box_h))
    win = compute_window(box, req.frame_width, req.frame_height, max(0, req.pad), max(0.1, min(1.0, req.proc_scale)))
    native_px = max(1, win.w * win.h)
    proc_px = win.proc_w * win.proc_h
    return {
        "x": win.x,
        "y": win.y,
        "w": win.w,
        "h": win.h,
        "proc_w": win.proc_w,
        "proc_h": win.proc_h,
        "pixel_ratio": round(proc_px / native_px, 3),
    }


@app.post("/api/scenes")
async def preview_scenes(req: ScenesRequest):
    clean_path = req.path.strip().strip('"').strip("'")
    if not os.path.isfile(clean_path):
        raise HTTPException(status_code=404, detail="Video file not found")
    info = pd_probe.probe(clean_path)

    def _run():
        cuts = pd_scenes.detect_cuts(clean_path, req.scene_threshold, info.fps)
        nframes = info.nframes
        # If trim is specified, remap cuts into trimmed window
        if req.trim_start is not None or req.trim_end is not None:
            s_frame = int(round((req.trim_start or 0.0) * info.fps))
            e_frame = int(round((req.trim_end or info.duration) * info.fps))
            e_frame = min(info.nframes, max(s_frame + 1, e_frame))
            cuts = [c - s_frame for c in cuts if s_frame < c < e_frame]
            nframes = max(1, e_frame - s_frame)
        chunks = pd_scenes.plan_chunks(max(1, nframes), cuts, max(10, req.chunk_size))
        return {
            "fps": round(info.fps, 3),
            "nframes": nframes,
            "duration": round(nframes / info.fps if info.fps else info.duration, 3),
            "cuts": cuts,
            "cut_times": [round(c / info.fps, 3) for c in cuts if info.fps],
            "chunks": [{"index": i + 1, "start": s, "end": e, "frames": e - s + 1} for i, (s, e) in enumerate(chunks)],
        }

    return await asyncio.to_thread(_run)


@app.get("/api/browse")
async def browse_fs(dir: str = Query("", description="Directory path to inspect")):
    """Cross-platform local directory browser for picking large videos or batch folders."""
    target = dir.strip()
    if not target:
        if os.name == "nt":
            drives = []
            for letter in "CDEFGHIJKLMNOPQRSTUVWXYZ":
                dp = f"{letter}:\\"
                if os.path.exists(dp):
                    drives.append({"name": dp, "path": dp, "is_dir": True})
            return {
                "current": "",
                "parent": "",
                "shortcuts": [
                    {"name": "Outputs", "path": str(OUTPUTS_DIR)},
                    {"name": "Uploads", "path": str(UPLOADS_DIR)},
                    {"name": "Home", "path": str(Path.home())},
                    {"name": "Videos", "path": str(Path.home() / "Videos")},
                    {"name": "Downloads", "path": str(Path.home() / "Downloads")},
                ],
                "entries": drives,
            }
        target = str(Path.home())

    p = Path(target)
    if not p.exists() or not p.is_dir():
        raise HTTPException(status_code=400, detail=f"Directory not found: {target}")

    entries = []
    try:
        for child in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
            if child.name.startswith("."):
                continue
            try:
                if child.is_dir():
                    entries.append({"name": child.name, "path": str(child), "is_dir": True})
                elif child.suffix.lower() in VIDEO_EXTENSIONS:
                    entries.append({
                        "name": child.name,
                        "path": str(child),
                        "is_dir": False,
                        "size": child.stat().st_size,
                    })
            except PermissionError:
                continue
    except PermissionError:
        raise HTTPException(status_code=403, detail="Permission denied for directory")

    parent = str(p.parent) if p.parent != p else ""
    return {
        "current": str(p),
        "parent": parent,
        "shortcuts": [
            {"name": "Outputs", "path": str(OUTPUTS_DIR)},
            {"name": "Uploads", "path": str(UPLOADS_DIR)},
            {"name": "Home", "path": str(Path.home())},
            {"name": "Videos", "path": str(Path.home() / "Videos")},
            {"name": "Downloads", "path": str(Path.home() / "Downloads")},
        ],
        "entries": entries,
    }


@app.post("/api/open-folder")
async def open_folder(req: OpenFolderRequest):
    target = os.path.abspath(req.path)
    if not os.path.exists(target):
        raise HTTPException(status_code=404, detail="Path does not exist")
    try:
        if os.name == "nt":
            if os.path.isfile(target):
                subprocess.Popen(["explorer", "/select,", target])
            else:
                subprocess.Popen(["explorer", target])
        elif sys.platform == "darwin":
            if os.path.isfile(target):
                subprocess.Popen(["open", "-R", target])
            else:
                subprocess.Popen(["open", target])
        else:
            folder = os.path.dirname(target) if os.path.isfile(target) else target
            subprocess.Popen(["xdg-open", folder])
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/jobs")
async def list_jobs():
    return {"jobs": manager.list_jobs()}


@app.post("/api/jobs")
async def create_job(req: JobCreateRequest):
    data = req.model_dump()
    name = data.pop("name", None)
    try:
        rec = manager.enqueue(JobParams(**data), name=name)
        return rec.to_dict(include_logs=True)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/jobs/batch")
async def create_batch_jobs(req: BatchCreateRequest):
    created = []
    for item in req.jobs:
        data = item.model_dump()
        name = data.pop("name", None)
        try:
            rec = manager.enqueue(JobParams(**data), name=name)
            created.append(rec.to_dict(include_logs=False))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"{item.input_path}: {exc}")
    return {"count": len(created), "jobs": created}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    data = manager.get_job(job_id, include_logs=True)
    if not data:
        raise HTTPException(status_code=404, detail="Job not found")
    return data


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    data = manager.cancel(job_id)
    if not data:
        raise HTTPException(status_code=404, detail="Job not found")
    return data


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str, delete_file: bool = Query(False)):
    ok = manager.delete_job(job_id, delete_file=delete_file)
    if not ok:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"ok": True}


@app.get("/api/jobs/{job_id}/output")
async def get_job_output(job_id: str, request: Request, download: bool = Query(False)):
    rec = manager.get_record(job_id)
    if not rec or not rec.output_path or not os.path.isfile(rec.output_path):
        raise HTTPException(status_code=404, detail="Output video not available")
    if download:
        return FileResponse(rec.output_path, media_type="video/mp4", filename=Path(rec.output_path).name)
    return _stream_video_range(rec.output_path, request)


@app.get("/api/events")
async def global_events(request: Request):
    """Server-Sent Events stream for all job updates and logs."""
    q = manager.subscribe(None)

    async def event_stream():
        try:
            # Send initial snapshot
            init_payload = json.dumps({"jobs": manager.list_jobs()})
            yield f"event: snapshot\ndata: {init_payload}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    item = await asyncio.to_thread(q.get, True, 1.0)
                    yield f"event: {item['event']}\ndata: {json.dumps(item['data'])}\n\n"
                except queue.Empty:
                    yield ": ping\n\n"
        finally:
            manager.unsubscribe(q, None)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="ProPainter Delogo Studio Web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    print(f"ProPainter Delogo Studio running at http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
