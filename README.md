# ProPainter Delogo — Pinokio Launcher & Studio UI

A 1-click Pinokio launcher and interactive Web Studio UI for [QuantumWars/propainter-delogo](https://github.com/QuantumWars/propainter-delogo).

Remove static logos and watermarks from locally owned videos using [ProPainter](https://github.com/sczhou/ProPainter) flow-guided video inpainting — windowed, shot-aware, 4K-friendly, and audio-preserving.

> **Use responsibly:** Only remove logos or watermarks from footage you own or are authorized to modify.

---

## Features

- **Interactive Visual Logo Box Editor & Mask Keyframes:** Load a video (upload or browse local drives directly without copying multi-GB files), scrub frames, and click-drag/resize the logo rectangle with live context-window overlays. Add **Mask Keyframes** (`Step` for jumping corner logos, `Glide` for smoothly moving logos, and `Off` for logo-free sections) with real-time animated preview while scrubbing.
- **Resizing & Processing Scale Controls:**
  - **Inpaint Processing Scale (`proc_scale`):** Downscale only the cropped ProPainter window (e.g., `0.5×` at 4K) while keeping every pixel outside the box untouched at full native resolution.
  - **Final Output Resize:** Optionally export resized MP4s (`Native`, `1080p`, `720p`, `Scale %`, or `Custom W×H`) via `ffmpeg`.
- **Long-Clip Chunking & Batch Queue:**
  - Shot-aware scene-cut detection (`Preview Cuts` plots cut markers directly on the timeline) + `chunk_size` and `subvideo_length` memory controls.
  - **Test 3s Clip:** Quickly run a 3-second preview centered on the current playhead before processing a full-length video.
  - **Batch Video Stager:** Queue multiple local clips or an entire folder with shared or per-clip logo boxes (with optional proportional box scaling across resolutions).
- **Before / After Comparison Player:** Synchronized Split-Wipe slider, Side-by-Side view, and frame-stepping player right in the browser.
- **Cross-Platform Hardware Acceleration:** NVIDIA CUDA, AMD ROCm (via `torch_amd.js` on Windows & Linux), Apple Silicon MPS, and CPU fallback. Uses Pinokio's built-in `ffmpeg`/`ffprobe` and `uv`.

---

## How to Use

1. Click **Install** in Pinokio. This clones `propainter-delogo` and `ProPainter`, downloads the pretrained ProPainter weights (`raft-things.pth`, `recurrent_flow_completion.pth`, `ProPainter.pth`), creates a Python 3.13 virtual environment (`app/env`), and installs hardware-matched PyTorch.
2. Click **Start** and open the **Web UI**.
3. **Load a video** via Drag & Drop, **Upload Video**, or **Browse Local File** (recommended for large 4K clips).
4. **Box the logo** on the canvas (drag to draw/move/resize, or use corner snaps `TL`/`TR`/`BL`/`BR` and margin nudges). Scrub the timeline to verify the logo stays inside the red box across shots.
   - **Moving or jumping logos:** Draw the initial box, click **+ Keyframe**, then scrub to where the watermark moves or jumps and drag the box onto the new position (subsequent edits auto-keyframe). Choose **Step** for instant jumps between corners, **Glide** for smooth linear interpolation between keyframes, or **+ Skip Here (`Off`)** for watermark-free segments.
5. **Tune resizing & chunking:**
   - For **4K clips**, choose the **4K Fast** preset (`0.5×` processing scale, `RAFT 12`).
   - For **long videos or lower VRAM GPUs**, lower **Max Frames per Chunk** (`chunk_size`) and **ProPainter Sub-Video Length** (`subvideo_length`), and click **Preview Cuts** to inspect planned chunks.
6. Click **Test 3s Clip** to verify your settings quickly, **+ Add to Batch** to stage multiple videos, or **Start Logo Removal** to process immediately.
7. Inspect results in the **Before / After** tab, download the MP4, or click **Open Folder** to locate the file in `outputs/`.

---

## Programmatic REST API

When running, the studio server exposes a JSON + SSE REST API at `http://127.0.0.1:<PORT>` (check the Pinokio Terminal tab for the dynamically assigned port).

### Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Hardware backend, PyTorch version, `ffmpeg` and ProPainter weights status |
| `POST` | `/api/probe` | Probe a local video path (`width`, `height`, `fps`, `nframes`, `duration`, `has_audio`) |
| `POST` | `/api/upload` | Upload a video file (`multipart/form-data`) and return probed metadata |
| `GET` | `/api/frame` | Extract a JPEG preview frame (`?path=...&t=1.0&max_width=1600`) |
| `POST` | `/api/scenes` | Run scene-cut detection and return planned chunks |
| `POST` | `/api/jobs` | Enqueue a single delogo job |
| `POST` | `/api/jobs/batch` | Enqueue a batch of delogo jobs |
| `GET` | `/api/jobs` | List all queued, running, and historical jobs |
| `GET` | `/api/jobs/{id}` | Inspect a job's status, progress, stats, and logs |
| `POST` | `/api/jobs/{id}/cancel` | Cancel a queued or running job |
| `GET` | `/api/jobs/{id}/output` | Stream or download (`?download=true`) the output MP4 |
| `GET` | `/api/events` | Server-Sent Events stream for live progress and log updates |

### cURL Example

```bash
# 1. Check server & GPU health
curl http://127.0.0.1:7860/api/health

# 2. Enqueue a delogo job on a local file (static box, or optional `keyframes` array for jumping/gliding logos)
curl -X POST http://127.0.0.1:7860/api/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "input_path": "/path/to/clip.mp4",
    "box_x": 64,
    "box_y": 74,
    "box_w": 248,
    "box_h": 172,
    "keyframes": [
      { "time": 0.0, "x": 64, "y": 74, "w": 248, "h": 172, "mode": "step" },
      { "time": 5.0, "x": 1600, "y": 860, "w": 248, "h": 172, "mode": "linear" },
      { "time": 10.0, "x": 100, "y": 860, "w": 248, "h": 172, "mode": "off" }
    ],
    "pad": 160,
    "proc_scale": 0.5,
    "chunk_size": 400,
    "raft_iter": 12,
    "output_resize_mode": "native"
  }'

# 3. Poll job status (replace JOB_ID)
curl http://127.0.0.1:7860/api/jobs/JOB_ID

# 4. Download the completed video
curl -L "http://127.0.0.1:7860/api/jobs/JOB_ID/output?download=true" -o clip.delogo.mp4
```

### Python Example

```python
import time
import requests

BASE = "http://127.0.0.1:7860"

# Probe video first
meta = requests.post(f"{BASE}/api/probe", json={"path": "C:/Videos/clip.mp4"}).json()
print("Probed:", meta["width"], "x", meta["height"], "@", meta["fps"], "fps")

# Enqueue delogo job
job = requests.post(f"{BASE}/api/jobs", json={
    "input_path": meta["path"],
    "box_x": 64,
    "box_y": 74,
    "box_w": 248,
    "box_h": 172,
    "proc_scale": 0.5,
    "chunk_size": 500,
    "raft_iter": 12,
    "output_resize_mode": "native",
}).json()

job_id = job["id"]
while True:
    status = requests.get(f"{BASE}/api/jobs/{job_id}").json()
    print(f"[{status['status']}] {status['progress']}% — {status['message']}")
    if status["status"] in ("completed", "failed", "cancelled"):
        break
    time.sleep(2)

if status["status"] == "completed":
    print("Output saved at:", status["output_path"])
```

### JavaScript Example

```javascript
const BASE = "http://127.0.0.1:7860";

async function delogoVideo(inputPath, box) {
  const res = await fetch(`${BASE}/api/jobs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      input_path: inputPath,
      box_x: box.x,
      box_y: box.y,
      box_w: box.w,
      box_h: box.h,
      proc_scale: 0.5,
      chunk_size: 400,
      raft_iter: 12,
      output_resize_mode: "native",
    }),
  });
  const job = await res.json();

  // Stream live updates until completed
  while (true) {
    const cur = await fetch(`${BASE}/api/jobs/${job.id}`).then((r) => r.json());
    console.log(`${cur.status} (${cur.progress}%): ${cur.message}`);
    if (["completed", "failed", "cancelled"].includes(cur.status)) return cur;
    await new Promise((r) => setTimeout(r, 2000));
  }
}

delogoVideo("/path/to/clip.mp4", { x: 64, y: 74, w: 248, h: 172 });
```

---

## Credits & License

- Launcher & Studio UI: MIT
- Upstream pipeline: [QuantumWars/propainter-delogo](https://github.com/QuantumWars/propainter-delogo) (MIT)
- Core inpainting model: [sczhou/ProPainter](https://github.com/sczhou/ProPainter) (S-Lab License — review terms before commercial use)
