/* ProPainter Delogo Studio — Frontend Controller */
(() => {
  "use strict";

  // ── State ────────────────────────────────────────────────────────
  const state = {
    video: null,          // probed metadata for active editor video
    frameImg: null,       // HTMLImageElement of currently loaded frame
    currentTime: 0,
    box: { x: 0, y: 0, w: 0, h: 0 }, // in native video pixels
    boxOff: false,        // true when currentTime falls inside an "off" keyframe segment
    keyframes: [],        // [{ time, x, y, w, h, mode: "step"|"linear"|"off" }]
    defaultKfMode: "step",
    windowRect: null,     // { x, y, w, h, proc_w, proc_h }
    outputResizeMode: "native",
    sceneInfo: null,
    stagedBatch: [],      // [{ path, filename, width, height, duration, nframes, fps, customBox }]
    jobs: [],
    selectedJobId: null,
    compareJobId: null,
    hw: null,
    drag: null,           // canvas drag state
    frameFetchTimer: null,
    frameSeq: 0,
  };

  // ── DOM Shortcuts ────────────────────────────────────────────────
  const $ = (id) => document.getElementById(id);
  const canvas = $("frame-canvas");
  const ctx = canvas.getContext("2d");

  // ── Formatting helpers ───────────────────────────────────────────
  function fmtTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "00:00.0";
    const m = Math.floor(sec / 60);
    const s = sec - m * 60;
    return `${String(m).padStart(2, "0")}:${s.toFixed(1).padStart(4, "0")}`;
  }

  function fmtBytes(bytes) {
    if (!bytes) return "0 B";
    const units = ["B", "KB", "MB", "GB"];
    let i = 0;
    let v = bytes;
    while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
    return `${v.toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
  }

  function toast(msg, kind = "info") {
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = msg;
    $("toast-stack").appendChild(el);
    setTimeout(() => el.remove(), 4200);
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, opts);
    if (!res.ok) {
      let detail = `${res.status} ${res.statusText}`;
      try {
        const j = await res.json();
        if (j.detail) detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

  function roundUp8(x) {
    return Math.ceil(x / 8) * 8;
  }

  function computeWindowLocal(box, fw, fh, pad, scale) {
    if (!box || box.w <= 0 || box.h <= 0 || !fw || !fh) return null;
    const x = Math.max(0, box.x - pad);
    const y = Math.max(0, box.y - pad);
    const x2 = Math.min(fw, box.x + box.w + pad);
    const y2 = Math.min(fh, box.y + box.h + pad);
    const w = Math.min(roundUp8(x2 - x), fw - x);
    const h = Math.min(roundUp8(y2 - y), fh - y);
    const proc_w = roundUp8(Math.max(8, Math.round(w * scale)));
    const proc_h = roundUp8(Math.max(8, Math.round(h * scale)));
    return { x, y, w, h, proc_w, proc_h };
  }

  function makeEven(n) {
    const v = Math.max(2, Math.round(n));
    return v % 2 === 0 ? v : v - 1;
  }

  // ── Navigation ───────────────────────────────────────────────────
  function switchView(name) {
    document.querySelectorAll(".nav-tab").forEach((t) => {
      const on = t.dataset.view === name;
      t.classList.toggle("active", on);
      t.setAttribute("aria-selected", on ? "true" : "false");
    });
    document.querySelectorAll(".view").forEach((v) => {
      v.classList.toggle("active", v.id === `view-${name}`);
    });
    if (name === "compare") {
      populateCompareDropdown();
    }
  }

  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  // ── Health & Hardware Detection ──────────────────────────────────
  async function loadHealth() {
    try {
      const hw = await api("/api/health");
      state.hw = hw;
      const dot = $("hw-dot");
      const txt = $("hw-text");
      if (hw.device === "cuda" || hw.device === "mps") {
        dot.className = "dot ok";
        txt.textContent = `${hw.backend}${hw.gpu_name ? " · " + hw.gpu_name : ""}`;
      } else {
        dot.className = "dot warn";
        txt.textContent = `CPU Mode · PyTorch ${hw.torch_version || "?"}`;
        $("fp16").checked = false;
      }
      if (!$("output-dir").value) {
        $("output-dir").placeholder = hw.default_output_dir || "outputs/";
      }
      const banner = $("setup-banner");
      if (!hw.propainter_ready) {
        banner.classList.remove("hidden");
        banner.textContent = `ProPainter weights or checkout missing (${hw.missing_weights.join(", ") || "third_party/ProPainter"}). Run Pinokio Install to download them.`;
      } else if (!hw.ffmpeg || !hw.ffprobe) {
        banner.classList.remove("hidden");
        banner.textContent = "ffmpeg / ffprobe was not found on PATH.";
      } else {
        banner.classList.add("hidden");
      }
    } catch (err) {
      $("hw-dot").className = "dot err";
      $("hw-text").textContent = "Server offline";
    }
  }

  // ── Video Loading (Upload / Path / Drop) ─────────────────────────
  async function loadVideoMetadata(meta, keepBox = false) {
    state.video = meta;
    state.sceneInfo = null;
    $("source-path-input").value = meta.path;
    $("empty-stage").classList.add("hidden");
    canvas.classList.remove("hidden");
    $("video-meta-strip").classList.remove("hidden");

    $("meta-filename").textContent = meta.filename;
    $("meta-res").textContent = `${meta.width}×${meta.height}`;
    $("meta-fps").textContent = `${meta.fps} fps`;
    $("meta-dur").textContent = `${fmtTime(meta.duration)} (${meta.nframes}f)`;
    $("meta-audio").textContent = meta.has_audio ? "Audio preserved" : "No audio";
    $("meta-size").textContent = fmtBytes(meta.file_size_bytes);

    const smartBtn = $("btn-apply-smart");
    if (meta.recommendations && (meta.recommendations.is_4k || meta.recommendations.is_long)) {
      smartBtn.classList.remove("hidden");
    } else {
      smartBtn.classList.add("hidden");
    }

    const slider = $("timeline-slider");
    slider.disabled = false;
    slider.min = "0";
    slider.max = String(Math.max(0.1, meta.duration));
    const initTime = Math.min(1.0, Math.max(0, meta.duration * 0.1));
    slider.value = String(initTime);
    state.currentTime = initTime;
    $("duration-display").textContent = fmtTime(meta.duration);
    $("trim-start").value = "";
    $("trim-end").value = "";
    $("scene-markers").innerHTML = "";
    $("scene-summary").textContent = "Click 'Preview Cuts' to map shots on timeline";
    updateTrimHighlight();

    if (!keepBox) {
      state.keyframes = [];
      state.boxOff = false;
      // Default starter box in top-right corner (~12% width x 8% height) so user sees immediate overlay
      const bw = Math.max(40, Math.round(meta.width * 0.12));
      const bh = Math.max(28, Math.round(meta.height * 0.08));
      setBox({ x: meta.width - bw - Math.round(meta.width * 0.03), y: Math.round(meta.height * 0.03), w: bw, h: bh }, false);
      renderKeyframesUI();
    } else {
      syncBoxInputs();
      updateWindowAndStats();
      renderKeyframesUI();
    }

    updateChunkEstimate();
    updateOutputResPreview();
    await fetchFrame(initTime);
  }

  async function uploadFile(file) {
    if (!file) return;
    toast(`Uploading ${file.name}...`, "info");
    const fd = new FormData();
    fd.append("file", file);
    try {
      const meta = await api("/api/upload", { method: "POST", body: fd });
      await loadVideoMetadata(meta);
      toast(`Loaded ${meta.filename} (${meta.width}×${meta.height})`, "ok");
    } catch (err) {
      toast(`Upload failed: ${err.message}`, "err");
    }
  }

  async function loadLocalPath(pathStr, keepBox = false) {
    const clean = (pathStr || "").trim();
    if (!clean) return;
    try {
      const meta = await api("/api/probe", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: clean }),
      });
      await loadVideoMetadata(meta, keepBox);
      toast(`Loaded ${meta.filename}`, "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  }

  $("file-upload-input").addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) uploadFile(e.target.files[0]);
    e.target.value = "";
  });

  $("btn-load-path").addEventListener("click", () => loadLocalPath($("source-path-input").value));
  $("source-path-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") loadLocalPath($("source-path-input").value);
  });

  // Drag & drop on canvas card
  const dropZone = $("drop-zone");
  ["dragenter", "dragover"].forEach((ev) => {
    dropZone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropZone.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    dropZone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropZone.classList.remove("drag-over");
    });
  });
  dropZone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) uploadFile(file);
  });

  // ── Frame Fetching & Canvas Rendering ────────────────────────────
  async function fetchFrame(t) {
    if (!state.video) return;
    const seq = ++state.frameSeq;
    $("frame-loading").classList.remove("hidden");
    $("time-display").textContent = fmtTime(t);
    $("frame-num-display").textContent = `(frame ${Math.round(t * state.video.fps)})`;
    try {
      const url = `/api/frame?path=${encodeURIComponent(state.video.path)}&t=${t.toFixed(3)}&max_width=1600`;
      const res = await fetch(url);
      if (!res.ok) throw new Error("Frame extract failed");
      const blob = await res.blob();
      if (seq !== state.frameSeq) return;
      const objUrl = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => {
        if (state.frameImg && state.frameImg._objUrl) URL.revokeObjectURL(state.frameImg._objUrl);
        img._objUrl = objUrl;
        state.frameImg = img;
        canvas.width = img.naturalWidth;
        canvas.height = img.naturalHeight;
        drawCanvas();
        $("frame-loading").classList.add("hidden");
      };
      img.onerror = () => {
        URL.revokeObjectURL(objUrl);
        $("frame-loading").classList.add("hidden");
      };
      img.src = objUrl;
    } catch (_) {
      if (seq === state.frameSeq) $("frame-loading").classList.add("hidden");
    }
  }

  function scheduleFrameFetch(t) {
    state.currentTime = t;
    $("time-display").textContent = fmtTime(t);
    if (state.video) {
      $("frame-num-display").textContent = `(frame ${Math.round(t * state.video.fps)})`;
    }
    if (state.keyframes.length > 0) {
      applyKeyframedBoxAtTime(t);
    }
    clearTimeout(state.frameFetchTimer);
    state.frameFetchTimer = setTimeout(() => fetchFrame(t), 120);
  }

  function videoToCanvasScale() {
    if (!state.video || !canvas.width) return { sx: 1, sy: 1 };
    return { sx: canvas.width / state.video.width, sy: canvas.height / state.video.height };
  }

  function drawCanvas() {
    if (!state.frameImg || !state.video) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(state.frameImg, 0, 0, canvas.width, canvas.height);

    const { sx, sy } = videoToCanvasScale();
    const b = state.box;

    // If inside an "Off" (No Logo / Passthrough) keyframe segment
    if (state.keyframes.length > 0 && state.boxOff) {
      ctx.save();
      const fontSize = Math.max(13, Math.round(canvas.width / 68));
      ctx.font = `700 ${fontSize}px Inter, system-ui, sans-serif`;
      const msg = "NO MASK AT THIS TIME (PASSTHROUGH)";
      const tw = ctx.measureText(msg).width + 20;
      const th = fontSize + 14;
      ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
      ctx.strokeStyle = "rgba(148, 163, 184, 0.65)";
      ctx.lineWidth = 1.5;
      ctx.fillRect(14, 14, tw, th);
      ctx.strokeRect(14, 14, tw, th);
      ctx.fillStyle = "#cbd5e1";
      ctx.fillText(msg, 24, 14 + fontSize + 3);
      ctx.restore();
      return;
    }

    // 1. Context window dashed rectangle
    if ($("toggle-show-window").checked && state.windowRect) {
      const w = state.windowRect;
      ctx.save();
      ctx.strokeStyle = "#22d3ee";
      ctx.lineWidth = Math.max(1.5, canvas.width / 700);
      ctx.setLineDash([8, 6]);
      ctx.fillStyle = "rgba(34, 211, 238, 0.08)";
      ctx.fillRect(w.x * sx, w.y * sy, w.w * sx, w.h * sy);
      ctx.strokeRect(w.x * sx, w.y * sy, w.w * sx, w.h * sy);
      ctx.restore();
    }

    // 2. Logo mask box
    if (b.w > 0 && b.h > 0) {
      const rx = b.x * sx;
      const ry = b.y * sy;
      const rw = b.w * sx;
      const rh = b.h * sy;

      ctx.save();
      ctx.fillStyle = "rgba(244, 63, 94, 0.22)";
      ctx.strokeStyle = "#fb7185";
      ctx.lineWidth = Math.max(2, canvas.width / 550);
      ctx.fillRect(rx, ry, rw, rh);
      ctx.strokeRect(rx, ry, rw, rh);

      // Corner handles
      const hs = Math.max(7, canvas.width / 150);
      ctx.fillStyle = "#ffffff";
      ctx.strokeStyle = "#f43f5e";
      ctx.lineWidth = 1.5;
      for (const [hx, hy] of getHandlePoints(rx, ry, rw, rh)) {
        ctx.fillRect(hx - hs / 2, hy - hs / 2, hs, hs);
        ctx.strokeRect(hx - hs / 2, hy - hs / 2, hs, hs);
      }

      // Label tag
      const label = `${b.w}×${b.h} @ (${b.x}, ${b.y})`;
      const fontSize = Math.max(12, Math.round(canvas.width / 80));
      ctx.font = `600 ${fontSize}px ui-monospace, monospace`;
      const tw = ctx.measureText(label).width + 12;
      const th = fontSize + 8;
      const ly = ry > th + 6 ? ry - th - 4 : ry + rh + 4;
      const lx = Math.max(4, Math.min(rx, canvas.width - tw - 4));
      ctx.fillStyle = "rgba(11, 14, 20, 0.85)";
      ctx.fillRect(lx, ly, tw, th);
      ctx.fillStyle = "#fda4af";
      ctx.fillText(label, lx + 6, ly + fontSize + 1);
      ctx.restore();
    }
  }

  function getHandlePoints(rx, ry, rw, rh) {
    return [
      [rx, ry, "nw"],
      [rx + rw / 2, ry, "n"],
      [rx + rw, ry, "ne"],
      [rx + rw, ry + rh / 2, "e"],
      [rx + rw, ry + rh, "se"],
      [rx + rw / 2, ry + rh, "s"],
      [rx, ry + rh, "sw"],
      [rx, ry + rh / 2, "w"],
    ];
  }

  function setBox(newBox, syncKeyframe = false) {
    if (!state.video) return;
    const fw = state.video.width;
    const fh = state.video.height;
    let x = Math.max(0, Math.min(Math.round(newBox.x), fw - 1));
    let y = Math.max(0, Math.min(Math.round(newBox.y), fh - 1));
    let w = Math.max(0, Math.min(Math.round(newBox.w), fw - x));
    let h = Math.max(0, Math.min(Math.round(newBox.h), fh - y));
    state.box = { x, y, w, h };
    if (w > 0 && h > 0) state.boxOff = false;
    syncBoxInputs();
    updateWindowAndStats();
    drawCanvas();
    if (syncKeyframe && state.keyframes.length > 0 && w > 0 && h > 0) {
      upsertKeyframeAtTime(state.currentTime, state.box, null, true);
    }
  }

  // ── Mask Keyframes Engine (mirrors runner.py evaluate_keyframes_at_time) ──
  function evalKeyframesAtTime(kfs, t) {
    if (!kfs || kfs.length === 0) return { off: false, box: state.box };
    const sorted = [...kfs].sort((a, b) => a.time - b.time);
    if (t < sorted[0].time || sorted.length === 1) {
      const k0 = sorted[0];
      if (k0.mode === "off") return { off: true, box: null };
      return { off: false, box: { x: k0.x, y: k0.y, w: k0.w, h: k0.h } };
    }
    const last = sorted[sorted.length - 1];
    if (t >= last.time) {
      if (last.mode === "off") return { off: true, box: null };
      return { off: false, box: { x: last.x, y: last.y, w: last.w, h: last.h } };
    }
    let idx = 0;
    for (let i = 0; i < sorted.length - 1; i++) {
      if (sorted[i].time <= t && t < sorted[i + 1].time) {
        idx = i;
        break;
      }
    }
    const a = sorted[idx];
    const b = sorted[idx + 1];
    if (a.mode === "off") return { off: true, box: null };
    if (a.mode === "linear" && b.mode !== "off" && b.time > a.time && b.w > 0 && b.h > 0) {
      const alpha = Math.max(0, Math.min(1, (t - a.time) / (b.time - a.time)));
      return {
        off: false,
        box: {
          x: Math.round(a.x + (b.x - a.x) * alpha),
          y: Math.round(a.y + (b.y - a.y) * alpha),
          w: Math.round(a.w + (b.w - a.w) * alpha),
          h: Math.round(a.h + (b.h - a.h) * alpha),
        },
      };
    }
    return { off: false, box: { x: a.x, y: a.y, w: a.w, h: a.h } };
  }

  function applyKeyframedBoxAtTime(t) {
    if (!state.video || state.keyframes.length === 0) return;
    const res = evalKeyframesAtTime(state.keyframes, t);
    state.boxOff = res.off;
    if (res.off || !res.box) {
      state.windowRect = null;
      $("window-stat-badge").textContent = "No mask at this time (passthrough)";
    } else {
      state.box = { ...res.box };
      syncBoxInputs();
      updateWindowAndStats();
    }
    drawCanvas();
    renderKeyframesUI();
  }

  function findNearbyKeyframeIndex(t, tol = 0.15) {
    let bestIdx = -1;
    let bestDist = tol;
    state.keyframes.forEach((kf, idx) => {
      const d = Math.abs(kf.time - t);
      if (d <= bestDist) {
        bestDist = d;
        bestIdx = idx;
      }
    });
    return bestIdx;
  }

  function upsertKeyframeAtTime(t, box, forcedMode = null, silent = false) {
    if (!state.video) return;
    const cleanT = Number(Math.max(0, Math.min(state.video.duration, t)).toFixed(2));
    const idx = findNearbyKeyframeIndex(cleanT);
    const mode = forcedMode || (idx >= 0 && state.keyframes[idx].mode !== "off" ? state.keyframes[idx].mode : state.defaultKfMode);
    const kf = {
      time: idx >= 0 ? state.keyframes[idx].time : cleanT,
      x: mode === "off" ? 0 : Math.round(box.x),
      y: mode === "off" ? 0 : Math.round(box.y),
      w: mode === "off" ? 0 : Math.round(box.w),
      h: mode === "off" ? 0 : Math.round(box.h),
      mode,
    };
    if (idx >= 0) {
      state.keyframes[idx] = kf;
    } else {
      state.keyframes.push(kf);
      state.keyframes.sort((a, b) => a.time - b.time);
      if (!silent) toast(`Added ${mode} keyframe at ${fmtTime(kf.time)}`, "ok");
    }
    state.boxOff = mode === "off";
    renderKeyframesUI();
    drawCanvas();
  }

  function seekToTime(t) {
    if (!state.video) return;
    const clamped = Math.max(0, Math.min(state.video.duration, t));
    $("timeline-slider").value = String(clamped);
    state.currentTime = clamped;
    if (state.keyframes.length > 0) applyKeyframedBoxAtTime(clamped);
    fetchFrame(clamped);
  }

  function renderKeyframesUI() {
    const kfs = state.keyframes;
    const hasKfs = kfs.length > 0;
    $("btn-kf-prev").classList.toggle("hidden", !hasKfs);
    $("btn-kf-next").classList.toggle("hidden", !hasKfs);
    $("btn-kf-clear").classList.toggle("hidden", !hasKfs);

    const statusHint = $("kf-status-hint");
    if (!hasKfs) {
      statusHint.textContent = "Static single box (add keyframes for moving/jumping logos)";
    } else {
      const glides = kfs.filter((k) => k.mode === "linear").length;
      const offs = kfs.filter((k) => k.mode === "off").length;
      const parts = [`${kfs.length} keyframe${kfs.length === 1 ? "" : "s"}`];
      if (glides) parts.push(`${glides} glide`);
      if (offs) parts.push(`${offs} skip`);
      parts.push("dragging box auto-updates/adds keyframe");
      statusHint.textContent = parts.join(" · ");
    }

    // Timeline diamond markers
    const markers = $("kf-markers");
    markers.innerHTML = "";
    const dur = Math.max(0.1, state.video ? state.video.duration : 1);
    const activeIdx = findNearbyKeyframeIndex(state.currentTime, 0.15);

    kfs.forEach((kf, idx) => {
      const d = document.createElement("div");
      d.className = `kf-diamond mode-${kf.mode}${idx === activeIdx ? " active" : ""}`;
      d.style.left = `${Math.max(0, Math.min(100, (kf.time / dur) * 100))}%`;
      d.title = `${fmtTime(kf.time)} · ${kf.mode.toUpperCase()}${kf.mode === "off" ? " (No Mask)" : ` · ${kf.w}×${kf.h} @ (${kf.x},${kf.y})`}`;
      d.addEventListener("click", (e) => {
        e.stopPropagation();
        seekToTime(kf.time);
      });
      markers.appendChild(d);
    });

    // Keyframe pills bar
    const list = $("kf-list");
    list.classList.toggle("hidden", !hasKfs);
    list.innerHTML = "";
    const modeLabel = { step: "Step", linear: "Glide", off: "Off" };
    const nextMode = { step: "linear", linear: "off", off: "step" };

    kfs.forEach((kf, idx) => {
      const pill = document.createElement("div");
      pill.className = `kf-pill${idx === activeIdx ? " active" : ""}`;
      pill.innerHTML = `
        <span class="kf-dot mode-${kf.mode}"></span>
        <span class="mono">${fmtTime(kf.time)}</span>
        <button class="kf-mode-badge mode-${kf.mode}" title="Click to cycle Step → Glide → Off">${modeLabel[kf.mode]}</button>
        <span class="muted">${kf.mode === "off" ? "Skip" : `${kf.w}×${kf.h}`}</span>
        <button class="kf-del-btn" title="Remove keyframe">✕</button>
      `;
      pill.addEventListener("click", () => seekToTime(kf.time));
      pill.querySelector(".kf-mode-badge").addEventListener("click", (e) => {
        e.stopPropagation();
        const nm = nextMode[kf.mode] || "step";
        kf.mode = nm;
        if (nm !== "off" && (kf.w <= 0 || kf.h <= 0)) {
          kf.x = state.box.x; kf.y = state.box.y;
          kf.w = Math.max(24, state.box.w || 120);
          kf.h = Math.max(24, state.box.h || 60);
        }
        applyKeyframedBoxAtTime(state.currentTime);
      });
      pill.querySelector(".kf-del-btn").addEventListener("click", (e) => {
        e.stopPropagation();
        state.keyframes.splice(idx, 1);
        if (state.keyframes.length === 0) {
          state.boxOff = false;
          renderKeyframesUI();
          updateWindowAndStats();
          drawCanvas();
        } else {
          applyKeyframedBoxAtTime(state.currentTime);
        }
      });
      list.appendChild(pill);
    });
  }

  function syncBoxInputs() {
    $("box-x").value = state.box.x;
    $("box-y").value = state.box.y;
    $("box-w").value = state.box.w;
    $("box-h").value = state.box.h;
  }

  function updateWindowAndStats() {
    if (!state.video || state.box.w <= 0 || state.box.h <= 0) {
      state.windowRect = null;
      $("window-stat-badge").textContent = "Draw a box over the logo";
      return;
    }
    const pad = parseInt($("pad").value, 10) || 160;
    const scale = parseFloat($("proc-scale").value) || 1.0;
    const win = computeWindowLocal(state.box, state.video.width, state.video.height, pad, scale);
    state.windowRect = win;
    const ratio = ((win.proc_w * win.proc_h) / Math.max(1, win.w * win.h)) * 100;
    const speedup = ratio < 99 ? ` · ~${(100 / Math.max(5, ratio)).toFixed(1)}× faster` : "";
    $("window-stat-badge").textContent = `Window ${win.w}×${win.h} → Inpaint ${win.proc_w}×${win.proc_h}${speedup}`;
  }

  // ── Canvas Pointer Interaction (Draw, Move, Resize) ──────────────
  function clientToVideoCoords(e) {
    const rect = canvas.getBoundingClientRect();
    const nx = (e.clientX - rect.left) / rect.width;
    const ny = (e.clientY - rect.top) / rect.height;
    return {
      vx: Math.max(0, Math.min(state.video.width, nx * state.video.width)),
      vy: Math.max(0, Math.min(state.video.height, ny * state.video.height)),
      cx: nx * canvas.width,
      cy: ny * canvas.height,
    };
  }

  function hitTest(cx, cy) {
    const b = state.box;
    if (b.w <= 0 || b.h <= 0) return { mode: "draw" };
    const { sx, sy } = videoToCanvasScale();
    const rx = b.x * sx, ry = b.y * sy, rw = b.w * sx, rh = b.h * sy;
    const tol = Math.max(12, canvas.width / 80);
    for (const [hx, hy, name] of getHandlePoints(rx, ry, rw, rh)) {
      if (Math.abs(cx - hx) <= tol && Math.abs(cy - hy) <= tol) {
        return { mode: "resize", handle: name };
      }
    }
    if (cx >= rx && cx <= rx + rw && cy >= ry && cy <= ry + rh) {
      return { mode: "move" };
    }
    return { mode: "draw" };
  }

  canvas.addEventListener("pointerdown", (e) => {
    if (!state.video) return;
    canvas.setPointerCapture(e.pointerId);
    const pt = clientToVideoCoords(e);
    const hit = hitTest(pt.cx, pt.cy);
    state.drag = {
      ...hit,
      startX: pt.vx,
      startY: pt.vy,
      origBox: { ...state.box },
    };
  });

  canvas.addEventListener("pointermove", (e) => {
    if (!state.video) return;
    const pt = clientToVideoCoords(e);
    if (!state.drag) {
      const hit = hitTest(pt.cx, pt.cy);
      if (hit.mode === "move") canvas.style.cursor = "move";
      else if (hit.mode === "resize") {
        const map = { nw: "nwse-resize", se: "nwse-resize", ne: "nesw-resize", sw: "nesw-resize", n: "ns-resize", s: "ns-resize", e: "ew-resize", w: "ew-resize" };
        canvas.style.cursor = map[hit.handle] || "crosshair";
      } else {
        canvas.style.cursor = "crosshair";
      }
      return;
    }

    const d = state.drag;
    const dx = pt.vx - d.startX;
    const dy = pt.vy - d.startY;
    const ob = d.origBox;
    const fw = state.video.width;
    const fh = state.video.height;

    if (d.mode === "draw") {
      const x = Math.min(d.startX, pt.vx);
      const y = Math.min(d.startY, pt.vy);
      const w = Math.abs(pt.vx - d.startX);
      const h = Math.abs(pt.vy - d.startY);
      setBox({ x, y, w, h });
    } else if (d.mode === "move") {
      const nx = Math.max(0, Math.min(fw - ob.w, ob.x + dx));
      const ny = Math.max(0, Math.min(fh - ob.h, ob.y + dy));
      setBox({ x: nx, y: ny, w: ob.w, h: ob.h });
    } else if (d.mode === "resize") {
      let x1 = ob.x, y1 = ob.y, x2 = ob.x + ob.w, y2 = ob.y + ob.h;
      if (d.handle.includes("w")) x1 = Math.max(0, Math.min(x2 - 8, ob.x + dx));
      if (d.handle.includes("e")) x2 = Math.min(fw, Math.max(x1 + 8, ob.x + ob.w + dx));
      if (d.handle.includes("n")) y1 = Math.max(0, Math.min(y2 - 8, ob.y + dy));
      if (d.handle.includes("s")) y2 = Math.min(fh, Math.max(y1 + 8, ob.y + ob.h + dy));
      setBox({ x: x1, y: y1, w: x2 - x1, h: y2 - y1 });
    }
  });

  canvas.addEventListener("pointerup", () => {
    if (state.drag && state.keyframes.length > 0 && state.box.w > 0 && state.box.h > 0) {
      upsertKeyframeAtTime(state.currentTime, state.box);
    }
    state.drag = null;
  });
  canvas.addEventListener("pointercancel", () => { state.drag = null; });

  // Numeric box inputs & snap/margin controls
  ["box-x", "box-y", "box-w", "box-h"].forEach((id) => {
    $(id).addEventListener("input", () => {
      setBox({
        x: parseInt($("box-x").value, 10) || 0,
        y: parseInt($("box-y").value, 10) || 0,
        w: parseInt($("box-w").value, 10) || 0,
        h: parseInt($("box-h").value, 10) || 0,
      }, true);
    });
  });

  function expandBox(delta) {
    if (!state.video || state.box.w <= 0) return;
    const b = state.box;
    setBox({
      x: Math.max(0, b.x - delta),
      y: Math.max(0, b.y - delta),
      w: Math.max(12, b.w + delta * 2),
      h: Math.max(12, b.h + delta * 2),
    }, true);
  }
  $("btn-box-shrink").addEventListener("click", () => expandBox(-4));
  $("btn-box-grow").addEventListener("click", () => expandBox(4));
  $("btn-box-grow12").addEventListener("click", () => expandBox(12));
  $("toggle-show-window").addEventListener("change", drawCanvas);

  document.querySelectorAll("[data-snap]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!state.video) return;
      const m = btn.dataset.snap;
      if (m === "clear") {
        setBox({ x: 0, y: 0, w: 0, h: 0 }, false);
        return;
      }
      const fw = state.video.width, fh = state.video.height;
      const bw = state.box.w > 16 ? state.box.w : Math.round(fw * 0.14);
      const bh = state.box.h > 16 ? state.box.h : Math.round(fh * 0.09);
      const mx = Math.round(fw * 0.025), my = Math.round(fh * 0.025);
      if (m === "tl") setBox({ x: mx, y: my, w: bw, h: bh }, true);
      if (m === "tr") setBox({ x: fw - bw - mx, y: my, w: bw, h: bh }, true);
      if (m === "bl") setBox({ x: mx, y: fh - bh - my, w: bw, h: bh }, true);
      if (m === "br") setBox({ x: fw - bw - mx, y: fh - bh - my, w: bw, h: bh }, true);
    });
  });

  // Keyframe toolbar listeners
  document.querySelectorAll("#kf-mode-seg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.defaultKfMode = btn.dataset.kfmode;
      document.querySelectorAll("#kf-mode-seg .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      // If currently parked on an existing keyframe, update its mode directly
      const idx = findNearbyKeyframeIndex(state.currentTime, 0.15);
      if (idx >= 0) {
        state.keyframes[idx].mode = state.defaultKfMode;
        if (state.defaultKfMode !== "off" && (state.keyframes[idx].w <= 0 || state.keyframes[idx].h <= 0)) {
          state.keyframes[idx].x = state.box.x;
          state.keyframes[idx].y = state.box.y;
          state.keyframes[idx].w = Math.max(24, state.box.w || 120);
          state.keyframes[idx].h = Math.max(24, state.box.h || 60);
        }
        applyKeyframedBoxAtTime(state.currentTime);
      }
    });
  });

  $("btn-kf-add").addEventListener("click", () => {
    if (!state.video) { toast("Load a video first", "err"); return; }
    if (state.defaultKfMode !== "off" && (state.box.w <= 0 || state.box.h <= 0)) {
      toast("Draw a logo box first (or switch mode to Off)", "err");
      return;
    }
    upsertKeyframeAtTime(state.currentTime, state.box, state.defaultKfMode, false);
  });

  $("btn-kf-add-off").addEventListener("click", () => {
    if (!state.video) { toast("Load a video first", "err"); return; }
    upsertKeyframeAtTime(state.currentTime, { x: 0, y: 0, w: 0, h: 0 }, "off", false);
  });

  $("btn-kf-prev").addEventListener("click", () => {
    const prev = [...state.keyframes].reverse().find((k) => k.time < state.currentTime - 0.12);
    if (prev) seekToTime(prev.time);
    else if (state.keyframes.length) seekToTime(state.keyframes[0].time);
  });

  $("btn-kf-next").addEventListener("click", () => {
    const next = state.keyframes.find((k) => k.time > state.currentTime + 0.12);
    if (next) seekToTime(next.time);
    else if (state.keyframes.length) seekToTime(state.keyframes[state.keyframes.length - 1].time);
  });

  $("btn-kf-clear").addEventListener("click", () => {
    state.keyframes = [];
    state.boxOff = false;
    renderKeyframesUI();
    updateWindowAndStats();
    drawCanvas();
    toast("Cleared keyframes — reverted to single static box", "info");
  });

  // ── Timeline, Trim & Scene Cuts ──────────────────────────────────
  $("timeline-slider").addEventListener("input", (e) => {
    scheduleFrameFetch(parseFloat(e.target.value));
  });

  document.querySelectorAll("[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!state.video) return;
      seekToTime(state.video.duration * parseFloat(btn.dataset.jump));
    });
  });

  function updateTrimHighlight() {
    const hl = $("trim-highlight");
    if (!state.video || state.video.duration <= 0) {
      hl.classList.add("hidden");
      return;
    }
    const ts = parseFloat($("trim-start").value);
    const te = parseFloat($("trim-end").value);
    if (!Number.isFinite(ts) && !Number.isFinite(te)) {
      hl.classList.add("hidden");
      updateChunkEstimate();
      return;
    }
    const s = Number.isFinite(ts) ? Math.max(0, ts) : 0;
    const e = Number.isFinite(te) ? Math.min(state.video.duration, te) : state.video.duration;
    if (e <= s) {
      hl.classList.add("hidden");
      return;
    }
    hl.classList.remove("hidden");
    hl.style.left = `${(s / state.video.duration) * 100}%`;
    hl.style.width = `${((e - s) / state.video.duration) * 100}%`;
    updateChunkEstimate();
  }

  $("btn-set-in").addEventListener("click", () => {
    if (!state.video) return;
    $("trim-start").value = state.currentTime.toFixed(1);
    updateTrimHighlight();
  });
  $("btn-set-out").addEventListener("click", () => {
    if (!state.video) return;
    $("trim-end").value = state.currentTime.toFixed(1);
    updateTrimHighlight();
  });
  $("btn-clear-trim").addEventListener("click", () => {
    $("trim-start").value = "";
    $("trim-end").value = "";
    updateTrimHighlight();
  });
  $("trim-start").addEventListener("input", updateTrimHighlight);
  $("trim-end").addEventListener("input", updateTrimHighlight);

  $("btn-scan-scenes").addEventListener("click", async () => {
    if (!state.video) {
      toast("Load a video first", "err");
      return;
    }
    const btn = $("btn-scan-scenes");
    btn.disabled = true;
    btn.textContent = "Scanning...";
    $("scene-summary").textContent = "Running ffmpeg scene-cut detection...";
    try {
      const ts = parseFloat($("trim-start").value);
      const te = parseFloat($("trim-end").value);
      const data = await api("/api/scenes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          path: state.video.path,
          scene_threshold: parseFloat($("scene-threshold").value),
          chunk_size: parseInt($("chunk-size").value, 10),
          trim_start: Number.isFinite(ts) ? ts : null,
          trim_end: Number.isFinite(te) ? te : null,
        }),
      });
      state.sceneInfo = data;
      const markers = $("scene-markers");
      markers.innerHTML = "";
      const offset = Number.isFinite(ts) ? ts : 0;
      for (const ct of data.cut_times) {
        const pct = ((ct + offset) / Math.max(0.1, state.video.duration)) * 100;
        if (pct >= 0 && pct <= 100) {
          const m = document.createElement("div");
          m.className = "scene-marker";
          m.style.left = `${pct}%`;
          m.title = `Scene cut at ${fmtTime(ct + offset)}`;
          markers.appendChild(m);
        }
      }
      $("scene-summary").textContent = `${data.cuts.length} cut(s) detected → ${data.chunks.length} chunk(s) planned`;
      toast(`Found ${data.cuts.length} scene cuts (${data.chunks.length} chunks)`, "ok");
    } catch (err) {
      $("scene-summary").textContent = `Scene scan failed: ${err.message}`;
      toast(err.message, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "Preview Cuts";
    }
  });

  // ── Parameter Sliders & Presets ──────────────────────────────────
  function bindSlider(id, valId, fmt, onChange) {
    const el = $(id);
    const update = () => {
      $(valId).textContent = fmt(el.value);
      if (onChange) onChange(el.value);
    };
    el.addEventListener("input", update);
    update();
  }

  bindSlider("proc-scale", "proc-scale-val", (v) => `${parseFloat(v).toFixed(2)}×`, (v) => {
    const num = parseFloat(v);
    document.querySelectorAll("#proc-scale-presets .seg-btn").forEach((b) => {
      b.classList.toggle("active", Math.abs(parseFloat(b.dataset.scale) - num) < 0.01);
    });
    updateWindowAndStats();
    drawCanvas();
  });

  document.querySelectorAll("#proc-scale-presets .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("proc-scale").value = btn.dataset.scale;
      $("proc-scale").dispatchEvent(new Event("input"));
    });
  });

  bindSlider("pad", "pad-val", (v) => `${v} px`, () => {
    updateWindowAndStats();
    drawCanvas();
  });
  bindSlider("chunk-size", "chunk-size-val", (v) => `${v} f`, updateChunkEstimate);
  bindSlider("scene-threshold", "scene-threshold-val", (v) => parseFloat(v).toFixed(2));
  bindSlider("subvideo-length", "subvideo-length-val", (v) => `${v} f`);
  bindSlider("mask-dilation", "mask-dilation-val", (v) => `${v} px`);
  bindSlider("feather", "feather-val", (v) => `${v} px`);
  bindSlider("soften", "soften-val", (v) => parseFloat(v).toFixed(2));
  bindSlider("raft-iter", "raft-iter-val", (v) => v);
  bindSlider("neighbor-length", "neighbor-length-val", (v) => v);
  bindSlider("ref-stride", "ref-stride-val", (v) => v);
  bindSlider("crf", "crf-val", (v) => v);
  bindSlider("output-resize-scale", "output-resize-scale-val", (v) => `${Math.round(parseFloat(v) * 100)}%`, updateOutputResPreview);

  $("flat-black").addEventListener("change", (e) => {
    $("flat-black-thresholds").classList.toggle("hidden", !e.target.checked);
  });

  function updateChunkEstimate() {
    if (!state.video) {
      $("chunk-estimate").textContent = "Splits long clips into shot-aligned chunks so VRAM stays bounded.";
      return;
    }
    const ts = parseFloat($("trim-start").value);
    const te = parseFloat($("trim-end").value);
    const dur = (Number.isFinite(te) ? te : state.video.duration) - (Number.isFinite(ts) ? ts : 0);
    const frames = Math.max(1, Math.round(dur * state.video.fps));
    const cs = parseInt($("chunk-size").value, 10) || 500;
    const minChunks = Math.max(1, Math.ceil(frames / cs));
    $("chunk-estimate").textContent = `~${frames.toLocaleString()} frames → at least ${minChunks} chunk${minChunks === 1 ? "" : "s"} (plus scene-cut splits).`;
  }

  // Output video resize segmented control
  function updateOutputResPreview() {
    const mode = state.outputResizeMode;
    $("output-resize-scale-wrap").classList.toggle("hidden", mode !== "scale");
    $("output-resize-custom-wrap").classList.toggle("hidden", mode !== "custom");
    const badge = $("output-res-preview");
    if (!state.video) {
      badge.textContent = mode === "native" ? "Keep Native" : mode.toUpperCase();
      return;
    }
    const sw = state.video.width, sh = state.video.height;
    let ow = sw, oh = sh;
    if (mode === "1080p" && sh > 1080) { ow = makeEven(sw * (1080 / sh)); oh = 1080; }
    else if (mode === "720p" && sh > 720) { ow = makeEven(sw * (720 / sh)); oh = 720; }
    else if (mode === "scale") {
      const s = parseFloat($("output-resize-scale").value) || 0.5;
      ow = makeEven(sw * s); oh = makeEven(sh * s);
    } else if (mode === "custom") {
      const cw = parseInt($("output-resize-w").value, 10) || 0;
      const ch = parseInt($("output-resize-h").value, 10) || 0;
      if (cw > 0 && ch > 0) { ow = makeEven(cw); oh = makeEven(ch); }
      else if (cw > 0) { ow = makeEven(cw); oh = makeEven(sh * (cw / sw)); }
      else if (ch > 0) { ow = makeEven(sw * (ch / sh)); oh = makeEven(ch); }
    }
    badge.textContent = (ow === sw && oh === sh) ? `Native (${sw}×${sh})` : `${sw}×${sh} → ${ow}×${oh}`;
  }

  document.querySelectorAll("#output-resize-mode .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.outputResizeMode = btn.dataset.mode;
      document.querySelectorAll("#output-resize-mode .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      updateOutputResPreview();
    });
  });
  $("output-resize-w").addEventListener("input", updateOutputResPreview);
  $("output-resize-h").addEventListener("input", updateOutputResPreview);

  // Performance presets
  const PRESETS = {
    balanced:    { proc_scale: 1.0,  chunk_size: 500, subvideo_length: 50, raft_iter: 20, crf: 16, preset: "slow" },
    "4k_fast":   { proc_scale: 0.5,  chunk_size: 350, subvideo_length: 45, raft_iter: 12, crf: 16, preset: "medium" },
    low_vram:    { proc_scale: 0.5,  chunk_size: 200, subvideo_length: 30, raft_iter: 12, crf: 18, preset: "fast" },
    max_quality: { proc_scale: 1.0,  chunk_size: 500, subvideo_length: 60, raft_iter: 24, crf: 14, preset: "slow" },
  };

  function applyPreset(key) {
    const p = PRESETS[key];
    if (!p) return;
    $("proc-scale").value = p.proc_scale;
    $("chunk-size").value = p.chunk_size;
    $("subvideo-length").value = p.subvideo_length;
    $("raft-iter").value = p.raft_iter;
    $("crf").value = p.crf;
    $("encode-preset").value = p.preset;
    ["proc-scale", "chunk-size", "subvideo-length", "raft-iter", "crf"].forEach((id) => {
      $(id).dispatchEvent(new Event("input"));
    });
    document.querySelectorAll(".preset-btn").forEach((b) => b.classList.toggle("active", b.dataset.preset === key));
  }

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
  });
  $("btn-apply-smart").addEventListener("click", () => {
    applyPreset("4k_fast");
    toast("Applied 4K / Long-Clip preset (0.5× processing scale, RAFT 12, 350f chunks)", "ok");
  });

  // ── Build Job Payload ────────────────────────────────────────────
  function collectJobPayload(overrides = {}) {
    if (!state.video && !overrides.input_path) {
      throw new Error("Please load a video first.");
    }
    const keyframes = overrides.keyframes !== undefined ? overrides.keyframes : state.keyframes;
    const hasKfs = Array.isArray(keyframes) && keyframes.length > 0;
    const box = overrides.box || state.box;
    if (hasKfs) {
      const anyActive = keyframes.some((k) => k.mode !== "off" && k.w > 0 && k.h > 0);
      if (!anyActive) {
        throw new Error("Keyframes must include at least one active mask box.");
      }
    } else if (!box || box.w <= 0 || box.h <= 0) {
      throw new Error("Please draw a logo bounding box on the video frame.");
    }
    const ts = parseFloat($("trim-start").value);
    const te = parseFloat($("trim-end").value);

    return {
      input_path: overrides.input_path || state.video.path,
      name: overrides.name || null,
      box_x: Math.round(box ? box.x : 0),
      box_y: Math.round(box ? box.y : 0),
      box_w: Math.round(box ? box.w : 0),
      box_h: Math.round(box ? box.h : 0),
      keyframes: hasKfs ? keyframes.map((k) => ({ ...k })) : [],
      pad: parseInt($("pad").value, 10),
      proc_scale: parseFloat($("proc-scale").value),
      soften: parseFloat($("soften").value),
      mask_dilation: parseInt($("mask-dilation").value, 10),
      feather: parseInt($("feather").value, 10),
      flat_black: $("flat-black").checked,
      black_mean: parseFloat($("black-mean").value) || 8.0,
      black_std: parseFloat($("black-std").value) || 10.0,
      scene_threshold: parseFloat($("scene-threshold").value),
      chunk_size: parseInt($("chunk-size").value, 10),
      raft_iter: parseInt($("raft-iter").value, 10),
      neighbor_length: parseInt($("neighbor-length").value, 10),
      ref_stride: parseInt($("ref-stride").value, 10),
      subvideo_length: parseInt($("subvideo-length").value, 10),
      fp16: $("fp16").checked,
      crf: parseInt($("crf").value, 10),
      preset: $("encode-preset").value,
      output_dir: $("output-dir").value.trim(),
      output_suffix: $("output-suffix").value.trim() || ".delogo",
      output_resize_mode: state.outputResizeMode,
      output_resize_width: parseInt($("output-resize-w").value, 10) || null,
      output_resize_height: parseInt($("output-resize-h").value, 10) || null,
      output_resize_scale: parseFloat($("output-resize-scale").value) || null,
      trim_start: overrides.trim_start !== undefined ? overrides.trim_start : (Number.isFinite(ts) ? ts : null),
      trim_end: overrides.trim_end !== undefined ? overrides.trim_end : (Number.isFinite(te) ? te : null),
      is_preview: Boolean(overrides.is_preview),
      keep_temp: $("keep-temp").checked,
    };
  }

  $("btn-run-now").addEventListener("click", async () => {
    try {
      const payload = collectJobPayload();
      const job = await api("/api/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.selectedJobId = job.id;
      toast(`Started delogo job: ${job.name}`, "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btn-test-preview").addEventListener("click", async () => {
    try {
      if (!state.video) throw new Error("Load a video first.");
      const half = 1.5;
      const start = Math.max(0, state.currentTime - half);
      const end = Math.min(state.video.duration, start + 3.0);
      const payload = collectJobPayload({
        trim_start: Number(start.toFixed(2)),
        trim_end: Number(end.toFixed(2)),
        is_preview: true,
      });
      const job = await api("/api/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.selectedJobId = job.id;
      toast(`Queued 3s test preview (${fmtTime(start)}–${fmtTime(end)})`, "info");
    } catch (err) {
      toast(err.message, "err");
    }
  });

  // ── Batch Stager ─────────────────────────────────────────────────
  function renderBatchList() {
    const list = $("batch-list");
    $("batch-count").textContent = String(state.stagedBatch.length);
    $("btn-batch-enqueue-all").disabled = state.stagedBatch.length === 0;
    if (state.stagedBatch.length === 0) {
      list.innerHTML = `<div class="empty-inline">No videos staged yet. Click <strong>+ Add Videos / Folder</strong> or use <strong>+ Add to Batch</strong> from the Studio Editor.</div>`;
      return;
    }
    list.innerHTML = "";
    state.stagedBatch.forEach((item, idx) => {
      const div = document.createElement("div");
      div.className = "batch-item";
      const boxLabel = item.customKeyframes && item.customKeyframes.length
        ? `Custom keyframes (${item.customKeyframes.length})`
        : item.customBox
          ? `Custom box: ${item.customBox.w}×${item.customBox.h} @ (${item.customBox.x},${item.customBox.y})`
          : state.keyframes.length
            ? `Shared keyframes (${state.keyframes.length})`
            : `Shared editor box (${state.box.w}×${state.box.h})`;
      div.innerHTML = `
        <div class="batch-item-top">
          <strong class="job-title">${escapeHtml(item.filename)}</strong>
          <div class="job-actions">
            <button class="btn btn-ghost btn-xs" data-bedit="${idx}">Open in Editor</button>
            <button class="btn btn-danger btn-xs" data-brm="${idx}">Remove</button>
          </div>
        </div>
        <div class="job-meta">
          <span>${item.width}×${item.height}</span>
          <span>${fmtTime(item.duration)} (${item.nframes}f)</span>
          <span>${boxLabel}</span>
        </div>
      `;
      list.appendChild(div);
    });

    list.querySelectorAll("[data-brm]").forEach((b) => {
      b.addEventListener("click", () => {
        state.stagedBatch.splice(parseInt(b.dataset.brm, 10), 1);
        renderBatchList();
      });
    });
    list.querySelectorAll("[data-bedit]").forEach((b) => {
      b.addEventListener("click", async () => {
        const item = state.stagedBatch[parseInt(b.dataset.bedit, 10)];
        if (!item) return;
        await loadLocalPath(item.path, false);
        if (item.customKeyframes && item.customKeyframes.length) {
          state.keyframes = item.customKeyframes.map((k) => ({ ...k }));
          applyKeyframedBoxAtTime(state.currentTime);
        } else if (item.customBox) {
          setBox(item.customBox, false);
        }
        switchView("studio");
      });
    });
  }

  $("btn-stage-batch").addEventListener("click", () => {
    if (!state.video) { toast("Load a video first", "err"); return; }
    if (state.keyframes.length === 0 && (state.box.w <= 0 || state.box.h <= 0)) {
      toast("Draw a logo box first", "err");
      return;
    }
    const existing = state.stagedBatch.findIndex((x) => x.path === state.video.path);
    const entry = {
      path: state.video.path,
      filename: state.video.filename,
      width: state.video.width,
      height: state.video.height,
      duration: state.video.duration,
      nframes: state.video.nframes,
      fps: state.video.fps,
      customBox: { ...state.box },
      customKeyframes: state.keyframes.map((k) => ({ ...k })),
    };
    if (existing >= 0) state.stagedBatch[existing] = entry;
    else state.stagedBatch.push(entry);
    renderBatchList();
    toast(`Staged ${entry.filename} in Batch Queue (${state.stagedBatch.length} total)`, "ok");
  });

  $("btn-batch-clear").addEventListener("click", () => {
    state.stagedBatch = [];
    renderBatchList();
  });

  $("btn-batch-enqueue-all").addEventListener("click", async () => {
    if (state.stagedBatch.length === 0) return;
    const scaleShared = $("batch-scale-box").checked;
    const refW = state.video ? state.video.width : 0;
    const refH = state.video ? state.video.height : 0;
    const jobs = [];
    try {
      for (const item of state.stagedBatch) {
        let box = item.customBox ? { ...item.customBox } : { ...state.box };
        let kfs = item.customKeyframes ? item.customKeyframes.map((k) => ({ ...k })) : state.keyframes.map((k) => ({ ...k }));
        const usingShared = !item.customBox && !item.customKeyframes;
        if (usingShared && scaleShared && refW > 0 && refH > 0 && (item.width !== refW || item.height !== refH)) {
          const rx = item.width / refW;
          const ry = item.height / refH;
          box = {
            x: Math.round(box.x * rx),
            y: Math.round(box.y * ry),
            w: Math.max(8, Math.round(box.w * rx)),
            h: Math.max(8, Math.round(box.h * ry)),
          };
          kfs = kfs.map((k) => k.mode === "off" ? k : {
            ...k,
            x: Math.round(k.x * rx),
            y: Math.round(k.y * ry),
            w: Math.max(8, Math.round(k.w * rx)),
            h: Math.max(8, Math.round(k.h * ry)),
          });
        }
        jobs.push(collectJobPayload({
          input_path: item.path,
          name: item.filename,
          box,
          keyframes: kfs,
          trim_start: null,
          trim_end: null,
          is_preview: false,
        }));
      }
      const res = await api("/api/jobs/batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ jobs }),
      });
      state.stagedBatch = [];
      renderBatchList();
      toast(`Enqueued ${res.count} batch job(s)!`, "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  });

  // ── Jobs Queue, SSE & Logs ───────────────────────────────────────
  function escapeHtml(s) {
    return String(s || "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function renderJobs() {
    const list = $("jobs-list");
    const activeCount = state.jobs.filter((j) => j.status === "running" || j.status === "queued").length;
    const badge = $("queue-badge");
    badge.textContent = String(activeCount);
    badge.classList.toggle("hidden", activeCount === 0);

    // Update mini progress strip in Studio view
    const latest = state.jobs.find((j) => j.status === "running") || state.jobs[0];
    const mini = $("mini-progress-card");
    if (latest) {
      mini.classList.remove("hidden");
      $("mini-status-dot").className = `status-dot ${latest.status}`;
      $("mini-job-name").textContent = latest.name;
      $("mini-job-msg").textContent = latest.message || "";
      $("mini-job-pct").textContent = `${Math.round(latest.progress || 0)}%`;
      $("mini-progress-fill").style.width = `${latest.progress || 0}%`;
      $("btn-mini-cancel").classList.toggle("hidden", !(latest.status === "running" || latest.status === "queued"));
      $("btn-mini-cancel").onclick = () => cancelJob(latest.id);
      $("btn-mini-compare").classList.toggle("hidden", latest.status !== "completed");
      $("btn-mini-compare").onclick = () => openCompare(latest.id);
    } else {
      mini.classList.add("hidden");
    }

    if (state.jobs.length === 0) {
      list.innerHTML = `<div class="empty-inline">No jobs yet.</div>`;
      return;
    }

    list.innerHTML = "";
    for (const j of state.jobs) {
      const el = document.createElement("div");
      el.className = `job-item ${state.selectedJobId === j.id ? "selected" : ""}`;
      const statsStr = j.stats && j.stats.total_seconds
        ? `${j.stats.total_seconds}s · ${j.stats.frames}f · ${j.stats.chunks} chunk(s) · ${fmtBytes(j.stats.file_size_bytes)}`
        : (j.message || "");

      el.innerHTML = `
        <div class="job-item-top">
          <div class="job-title">
            <span class="status-tag ${j.status}">${j.status}</span>
            <span>${escapeHtml(j.name)}</span>
          </div>
          <span class="mono small">${Math.round(j.progress || 0)}%</span>
        </div>
        <div class="progress-track">
          <div class="progress-fill" style="width: ${j.progress || 0}%"></div>
        </div>
        <div class="job-meta">
          <span>${escapeHtml(statsStr)}</span>
          ${j.params ? `<span>scale ${j.params.proc_scale}× · chunk ${j.params.chunk_size}f</span>` : ""}
        </div>
        <div class="job-actions">
          <button class="btn btn-ghost btn-xs" data-jlog="${j.id}">Logs</button>
          ${j.status === "running" || j.status === "queued" ? `<button class="btn btn-danger btn-xs" data-jcancel="${j.id}">Cancel</button>` : ""}
          ${j.status === "completed" ? `
            <button class="btn btn-primary btn-xs" data-jcmp="${j.id}">Compare</button>
            <button class="btn btn-secondary btn-xs" data-jfolder="${j.id}">Open Folder</button>
            <a class="btn btn-ghost btn-xs" href="/api/jobs/${j.id}/output?download=true" download>Download</a>
          ` : ""}
          ${j.status !== "running" ? `<button class="btn btn-ghost btn-xs" data-jdel="${j.id}">Remove</button>` : ""}
        </div>
      `;
      list.appendChild(el);
    }

    list.querySelectorAll("[data-jlog]").forEach((b) => b.addEventListener("click", () => selectJobLogs(b.dataset.jlog)));
    list.querySelectorAll("[data-jcancel]").forEach((b) => b.addEventListener("click", () => cancelJob(b.dataset.jcancel)));
    list.querySelectorAll("[data-jcmp]").forEach((b) => b.addEventListener("click", () => openCompare(b.dataset.jcmp)));
    list.querySelectorAll("[data-jfolder]").forEach((b) => {
      b.addEventListener("click", () => {
        const job = state.jobs.find((x) => x.id === b.dataset.jfolder);
        if (job && job.output_path) openLocalFolder(job.output_path);
      });
    });
    list.querySelectorAll("[data-jdel]").forEach((b) => {
      b.addEventListener("click", async () => {
        try {
          await api(`/api/jobs/${b.dataset.jdel}`, { method: "DELETE" });
        } catch (err) { toast(err.message, "err"); }
      });
    });
  }

  async function selectJobLogs(jobId) {
    state.selectedJobId = jobId;
    renderJobs();
    try {
      const full = await api(`/api/jobs/${jobId}`);
      $("log-job-label").textContent = `— ${full.name} (${full.id})`;
      const term = $("job-log-output");
      term.textContent = (full.logs && full.logs.length) ? full.logs.join("\n") : "(No log lines recorded yet)";
      term.scrollTop = term.scrollHeight;
    } catch (_) {}
  }

  async function cancelJob(jobId) {
    try {
      await api(`/api/jobs/${jobId}/cancel`, { method: "POST" });
      toast("Cancellation requested", "info");
    } catch (err) { toast(err.message, "err"); }
  }

  async function openLocalFolder(pathStr) {
    try {
      await api("/api/open-folder", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: pathStr }),
      });
    } catch (err) { toast(err.message, "err"); }
  }

  $("btn-mini-open-queue").addEventListener("click", () => {
    const latest = state.jobs.find((j) => j.status === "running") || state.jobs[0];
    if (latest) selectJobLogs(latest.id);
    switchView("queue");
  });

  $("btn-refresh-jobs").addEventListener("click", async () => {
    const res = await api("/api/jobs");
    state.jobs = res.jobs || [];
    renderJobs();
  });

  $("btn-copy-logs").addEventListener("click", () => {
    navigator.clipboard.writeText($("job-log-output").textContent || "");
    toast("Log copied to clipboard", "ok");
  });

  function upsertJob(job) {
    const idx = state.jobs.findIndex((j) => j.id === job.id);
    const prevStatus = idx >= 0 ? state.jobs[idx].status : null;
    if (idx >= 0) state.jobs[idx] = { ...state.jobs[idx], ...job };
    else state.jobs.unshift(job);
    renderJobs();
    if (prevStatus && prevStatus !== "completed" && job.status === "completed") {
      toast(`Completed: ${job.name}`, "ok");
      populateCompareDropdown();
    } else if (prevStatus && prevStatus !== "failed" && job.status === "failed") {
      toast(`Failed: ${job.name} — ${job.error || ""}`, "err");
    }
  }

  function connectSSE() {
    const es = new EventSource("/api/events");
    es.addEventListener("snapshot", (e) => {
      const data = JSON.parse(e.data);
      state.jobs = data.jobs || [];
      renderJobs();
      populateCompareDropdown();
    });
    es.addEventListener("job_update", (e) => {
      upsertJob(JSON.parse(e.data));
    });
    es.addEventListener("job_deleted", (e) => {
      const { id } = JSON.parse(e.data);
      state.jobs = state.jobs.filter((j) => j.id !== id);
      renderJobs();
      populateCompareDropdown();
    });
    es.addEventListener("log", (e) => {
      const { id, line } = JSON.parse(e.data);
      if (!state.selectedJobId || state.selectedJobId === id) {
        state.selectedJobId = id;
        const term = $("job-log-output");
        if (term.textContent.startsWith("Select or start") || term.textContent.startsWith("(No log")) {
          term.textContent = "";
        }
        term.textContent += (term.textContent ? "\n" : "") + line;
        term.scrollTop = term.scrollHeight;
      }
    });
    es.onerror = () => {
      es.close();
      setTimeout(connectSSE, 3000);
    };
  }

  // ── Before / After Comparison Player ─────────────────────────────
  const vidBefore = $("vid-before");
  const vidAfter = $("vid-after");
  let cmpPlaying = false;
  let cmpOffset = 0; // trim_start offset on original video

  function populateCompareDropdown() {
    const sel = $("compare-job-select");
    const completed = state.jobs.filter((j) => j.status === "completed" && j.output_path);
    const cur = state.compareJobId || sel.value;
    sel.innerHTML = `<option value="">-- Select a completed job (${completed.length}) --</option>`;
    for (const j of completed) {
      const opt = document.createElement("option");
      opt.value = j.id;
      opt.textContent = `${j.name} (${j.stats?.total_seconds || "?"}s)`;
      sel.appendChild(opt);
    }
    if (cur && completed.some((j) => j.id === cur)) {
      sel.value = cur;
    }
  }

  function openCompare(jobId) {
    state.compareJobId = jobId;
    switchView("compare");
    populateCompareDropdown();
    $("compare-job-select").value = jobId;
    loadCompareJob(jobId);
  }

  function loadCompareJob(jobId) {
    const job = state.jobs.find((j) => j.id === jobId);
    if (!job || !job.output_path) {
      $("compare-empty").classList.remove("hidden");
      $("compare-player-wrap").classList.add("hidden");
      $("compare-stats-bar").classList.add("hidden");
      $("btn-compare-open-folder").disabled = true;
      $("btn-compare-download").classList.add("disabled");
      return;
    }
    state.compareJobId = jobId;
    $("compare-empty").classList.add("hidden");
    $("compare-player-wrap").classList.remove("hidden");
    $("btn-compare-open-folder").disabled = false;
    $("btn-compare-open-folder").onclick = () => openLocalFolder(job.output_path);

    const dl = $("btn-compare-download");
    dl.classList.remove("disabled");
    dl.href = `/api/jobs/${job.id}/output?download=true`;

    cmpOffset = (job.params && Number.isFinite(job.params.trim_start)) ? Number(job.params.trim_start) : 0;
    vidAfter.pause();
    vidBefore.pause();
    cmpPlaying = false;
    $("btn-cmp-play").textContent = "Play";

    vidAfter.src = `/api/jobs/${job.id}/output`;
    vidBefore.src = `/api/video?path=${encodeURIComponent(job.params.input_path)}`;
    vidAfter.loop = $("cmp-loop").checked;
    vidBefore.loop = false;

    vidAfter.onloadedmetadata = () => {
      $("cmp-scrubber").max = String(vidAfter.duration || 1);
      $("cmp-scrubber").value = "0";
      vidBefore.currentTime = cmpOffset;
    };

    // Stats bar
    const sb = $("compare-stats-bar");
    sb.classList.remove("hidden");
    const st = job.stats || {};
    const timing = st.timing
      ? Object.entries(st.timing).map(([k, v]) => `${k}: ${v}s`).join(" · ")
      : "";
    sb.innerHTML = `
      <span class="meta-chip">Output: ${st.output_size ? st.output_size.join("×") : "?"}</span>
      <span class="meta-chip">Frames: ${st.frames || "?"} (${st.passthrough || 0} passthrough)</span>
      <span class="meta-chip">Chunks: ${st.chunks || "?"}</span>
      ${st.keyframes ? `<span class="meta-chip">Keyframes: ${st.keyframes}</span>` : ""}
      <span class="meta-chip">Size: ${fmtBytes(st.file_size_bytes)}</span>
      <span class="meta-chip">Total: ${st.total_seconds || "?"}s</span>
      ${timing ? `<span class="meta-chip">${escapeHtml(timing)}</span>` : ""}
    `;
  }

  $("compare-job-select").addEventListener("change", (e) => loadCompareJob(e.target.value));

  document.querySelectorAll("#compare-mode-seg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#compare-mode-seg .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      $("compare-player-wrap").dataset.mode = btn.dataset.cmode;
    });
  });

  $("btn-cmp-play").addEventListener("click", () => {
    if (vidAfter.paused) {
      vidBefore.currentTime = cmpOffset + vidAfter.currentTime;
      vidAfter.play();
      vidBefore.play().catch(() => {});
      cmpPlaying = true;
      $("btn-cmp-play").textContent = "Pause";
    } else {
      vidAfter.pause();
      vidBefore.pause();
      cmpPlaying = false;
      $("btn-cmp-play").textContent = "Play";
    }
  });

  vidAfter.addEventListener("timeupdate", () => {
    $("cmp-scrubber").value = String(vidAfter.currentTime);
    $("cmp-time").textContent = fmtTime(vidAfter.currentTime);
    const targetBefore = cmpOffset + vidAfter.currentTime;
    if (Math.abs(vidBefore.currentTime - targetBefore) > 0.12) {
      vidBefore.currentTime = targetBefore;
    }
  });

  vidAfter.addEventListener("pause", () => {
    vidBefore.pause();
    $("btn-cmp-play").textContent = "Play";
  });

  $("cmp-scrubber").addEventListener("input", (e) => {
    const t = parseFloat(e.target.value);
    vidAfter.currentTime = t;
    vidBefore.currentTime = cmpOffset + t;
    $("cmp-time").textContent = fmtTime(t);
  });

  $("cmp-loop").addEventListener("change", (e) => { vidAfter.loop = e.target.checked; });
  $("btn-cmp-step-back").addEventListener("click", () => {
    vidAfter.pause(); vidBefore.pause();
    const t = Math.max(0, vidAfter.currentTime - 1 / 30);
    vidAfter.currentTime = t; vidBefore.currentTime = cmpOffset + t;
  });
  $("btn-cmp-step-fwd").addEventListener("click", () => {
    vidAfter.pause(); vidBefore.pause();
    const t = Math.min(vidAfter.duration || 0, vidAfter.currentTime + 1 / 30);
    vidAfter.currentTime = t; vidBefore.currentTime = cmpOffset + t;
  });

  // Split-wipe divider drag
  let wipeDragging = false;
  function updateWipe(clientX) {
    const rect = $("compare-viewport").getBoundingClientRect();
    const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
    $("before-layer").style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    $("wipe-handle").style.left = `${pct}%`;
  }
  $("wipe-handle").addEventListener("pointerdown", (e) => {
    wipeDragging = true;
    $("wipe-handle").setPointerCapture(e.pointerId);
  });
  $("wipe-handle").addEventListener("pointermove", (e) => { if (wipeDragging) updateWipe(e.clientX); });
  $("wipe-handle").addEventListener("pointerup", () => { wipeDragging = false; });

  // ── Local Filesystem Browser Modal ───────────────────────────────
  const modalState = {
    mode: "file", // "file" | "dir" | "multi"
    currentDir: "",
    parentDir: "",
    entries: [],
    selectedPaths: new Set(),
    onConfirm: null,
  };

  async function openBrowserModal(mode, initialDir, onConfirm) {
    modalState.mode = mode;
    modalState.selectedPaths.clear();
    modalState.onConfirm = onConfirm;
    $("modal-title").textContent =
      mode === "dir" ? "Select Output Folder" :
      mode === "multi" ? "Add Videos or Folder to Batch" : "Select Local Video";
    $("btn-modal-select-dir").classList.toggle("hidden", mode !== "dir");
    $("btn-modal-add-folder").classList.toggle("hidden", mode !== "multi");
    $("btn-modal-confirm-multi").classList.toggle("hidden", mode !== "multi");
    $("modal-hint").textContent =
      mode === "dir" ? "Navigate to a folder and click 'Use This Folder'." :
      mode === "multi" ? "Click video files to toggle selection, or add all videos in the folder." :
      "Click a video file to load it directly without uploading.";
    $("browser-modal").classList.remove("hidden");
    await browseTo(initialDir || "");
  }

  function closeBrowserModal() {
    $("browser-modal").classList.add("hidden");
  }

  async function browseTo(dirPath) {
    try {
      const data = await api(`/api/browse?dir=${encodeURIComponent(dirPath || "")}`);
      modalState.currentDir = data.current;
      modalState.parentDir = data.parent;
      modalState.entries = data.entries || [];
      $("modal-path-input").value = data.current || "";
      $("btn-modal-up").disabled = !data.current;

      const sc = $("modal-shortcuts");
      sc.innerHTML = "";
      for (const s of data.shortcuts || []) {
        const b = document.createElement("button");
        b.className = "chip-btn";
        b.textContent = s.name;
        b.addEventListener("click", () => browseTo(s.path));
        sc.appendChild(b);
      }

      const list = $("modal-list");
      list.innerHTML = "";
      if (modalState.entries.length === 0) {
        list.innerHTML = `<div class="empty-inline">No subfolders or video files in this directory.</div>`;
      }
      for (const ent of modalState.entries) {
        if (modalState.mode === "dir" && !ent.is_dir) continue;
        const row = document.createElement("div");
        row.className = `fs-row ${modalState.selectedPaths.has(ent.path) ? "selected" : ""}`;
        row.innerHTML = `
          <span class="fs-icon">${ent.is_dir ? "📁" : "🎬"}</span>
          <span class="fs-name">${escapeHtml(ent.name)}</span>
          <span class="fs-size">${ent.is_dir ? "" : fmtBytes(ent.size)}</span>
        `;
        row.addEventListener("click", () => {
          if (ent.is_dir) {
            browseTo(ent.path);
          } else if (modalState.mode === "file") {
            closeBrowserModal();
            if (modalState.onConfirm) modalState.onConfirm(ent.path);
          } else if (modalState.mode === "multi") {
            if (modalState.selectedPaths.has(ent.path)) modalState.selectedPaths.delete(ent.path);
            else modalState.selectedPaths.add(ent.path);
            row.classList.toggle("selected");
            $("modal-sel-count").textContent = String(modalState.selectedPaths.size);
          }
        });
        list.appendChild(row);
      }
      $("modal-sel-count").textContent = String(modalState.selectedPaths.size);
    } catch (err) {
      toast(err.message, "err");
    }
  }

  $("btn-modal-close").addEventListener("click", closeBrowserModal);
  $("btn-modal-cancel").addEventListener("click", closeBrowserModal);
  $("modal-backdrop").addEventListener("click", closeBrowserModal);
  $("btn-modal-up").addEventListener("click", () => browseTo(modalState.parentDir));
  $("btn-modal-go").addEventListener("click", () => browseTo($("modal-path-input").value.trim()));
  $("modal-path-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") browseTo($("modal-path-input").value.trim());
  });
  $("btn-modal-select-dir").addEventListener("click", () => {
    if (modalState.currentDir && modalState.onConfirm) modalState.onConfirm(modalState.currentDir);
    closeBrowserModal();
  });
  $("btn-modal-confirm-multi").addEventListener("click", () => {
    const paths = Array.from(modalState.selectedPaths);
    closeBrowserModal();
    if (paths.length && modalState.onConfirm) modalState.onConfirm(paths);
  });
  $("btn-modal-add-folder").addEventListener("click", () => {
    const vids = modalState.entries.filter((e) => !e.is_dir).map((e) => e.path);
    closeBrowserModal();
    if (vids.length && modalState.onConfirm) modalState.onConfirm(vids);
    else toast("No video files found in this folder", "err");
  });

  $("btn-browse-source").addEventListener("click", () => openBrowserModal("file", "", (p) => loadLocalPath(p)));
  $("btn-browse-empty").addEventListener("click", () => openBrowserModal("file", "", (p) => loadLocalPath(p)));
  $("btn-browse-outdir").addEventListener("click", () => {
    openBrowserModal("dir", $("output-dir").value.trim() || state.hw?.default_output_dir || "", (dir) => {
      $("output-dir").value = dir;
    });
  });
  $("btn-batch-add-files").addEventListener("click", () => {
    openBrowserModal("multi", "", async (paths) => {
      let added = 0;
      for (const p of paths) {
        try {
          const meta = await api("/api/probe", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ path: p }),
          });
          if (!state.stagedBatch.some((x) => x.path === meta.path)) {
            state.stagedBatch.push({
              path: meta.path,
              filename: meta.filename,
              width: meta.width,
              height: meta.height,
              duration: meta.duration,
              nframes: meta.nframes,
              fps: meta.fps,
              customBox: null,
            });
            added++;
          }
          // If editor has no video loaded yet, load the first one automatically so user can draw the shared box!
          if (!state.video) {
            await loadVideoMetadata(meta);
          }
        } catch (err) {
          toast(`Skipped ${p}: ${err.message}`, "err");
        }
      }
      renderBatchList();
      if (added > 0) toast(`Added ${added} video(s) to Batch Stager`, "ok");
    });
  });

  // ── Boot ─────────────────────────────────────────────────────────
  loadHealth();
  connectSSE();
})();
