/**
 * VisionGuard AI — Demo Dashboard Client
 * Connects to the FastAPI server to run REAL model inference
 * on sample videos and user-uploaded clips.
 */

// ─── State ───────────────────────────────────────────────────────────────────
const state = {
  samples: [],
  filteredSamples: [],
  activeFilter: "all",
  activeSample: null,
  isPlaying: false,
  hasVideo: false,
  inferenceLog: [],
  chartHistory: [],
  serverOnline: false,
};

// ─── DOM References ──────────────────────────────────────────────────────────
const $ = (id) => document.getElementById(id);

const video = $("main-video");
const videoGrid = $("video-grid");
const sampleCountPill = $("sample-count-pill");
const playerTitle = $("player-title");
const liveDot = $("live-dot");
const emptyState = $("empty-state");
const videoLoading = $("video-loading");
const hudOverlay = $("hud-overlay");
const hudBadge = $("hud-badge");
const hudLabel = $("hud-label");
const hudConf = $("hud-conf");
const alertFrame = $("alert-frame");
const btnPlay = $("btn-play");
const playIcon = $("play-icon");
const btnRestart = $("btn-restart");
const timeCode = $("time-code");
const seekbar = $("seekbar");
const btnRunInference = $("btn-run-inference");
const btnFullscreen = $("btn-fullscreen");

// Probability elements
const fillNormal = $("fill-normal");
const fillViolence = $("fill-violence");
const fillWeaponized = $("fill-weaponized");
const pctNormal = $("pct-normal");
const pctViolence = $("pct-violence");
const pctWeaponized = $("pct-weaponized");
const probStatus = $("prob-status");

// Verdict elements
const verdictIcon = $("verdict-icon");
const verdictLabel = $("verdict-label");
const verdictConf = $("verdict-conf");
const verdictDesc = $("verdict-desc");

// Chart
const historyCanvas = $("history-canvas");
const chartCtx = historyCanvas.getContext("2d");
const chartCount = $("chart-count");

// Log
const logScroll = $("log-scroll");
const logEmpty = $("log-empty");

// KPIs
const kpiAccuracy = $("kpi-accuracy");
const kpiDevice = $("kpi-device");
const serverPill = $("server-pill");
const serverStatusText = $("server-status-text");
const clockChip = $("clock-chip");

// ─── Clock ───────────────────────────────────────────────────────────────────
function startClock() {
  function tick() {
    const now = new Date();
    clockChip.textContent = now.toTimeString().split(" ")[0];
  }
  tick();
  setInterval(tick, 1000);
}

// ─── Server Health Check ─────────────────────────────────────────────────────
async function checkServer() {
  try {
    const res = await fetch("/api/stats");
    const data = await res.json();
    state.serverOnline = true;
    serverPill.classList.add("online");
    serverStatusText.textContent = `ENGINE ONLINE • ${data.gpu_device || "CPU"}`;
    kpiDevice.textContent = data.gpu_device || "CPU";

    if (data.model && data.model.accuracy) {
      kpiAccuracy.textContent = `${(data.model.accuracy * 100).toFixed(1)}%`;
    }
  } catch (e) {
    state.serverOnline = false;
    serverPill.classList.remove("online");
    serverStatusText.textContent = "SERVER OFFLINE";
    kpiDevice.textContent = "—";
  }
}

// ─── Load Sample Videos ──────────────────────────────────────────────────────
async function loadSamples() {
  try {
    const res = await fetch("/api/samples");
    const data = await res.json();
    state.samples = data.samples || [];
    applyFilter();
  } catch (e) {
    console.error("Failed to load samples:", e);
    videoGrid.innerHTML = `
      <div class="grid-placeholder">
        <span style="color:var(--red)">Failed to load videos. Is the server running?</span>
      </div>`;
  }
}

function applyFilter() {
  const cat = state.activeFilter;
  state.filteredSamples =
    cat === "all"
      ? state.samples
      : state.samples.filter((s) => s.category === cat);

  sampleCountPill.textContent = `${state.filteredSamples.length} videos`;
  renderVideoGrid();
}

function renderVideoGrid() {
  if (state.filteredSamples.length === 0) {
    videoGrid.innerHTML = `
      <div class="grid-placeholder">
        <span>No videos found in this category</span>
      </div>`;
    return;
  }

  videoGrid.innerHTML = "";
  state.filteredSamples.forEach((sample) => {
    const el = document.createElement("div");
    el.className = `vid-item ${state.activeSample?.id === sample.id ? "active" : ""}`;
    el.id = `vid-${sample.id}`;

    el.innerHTML = `
      <div class="vid-item__badge ${sample.category}"></div>
      <div class="vid-item__text">
        <div class="vid-item__name">${sample.filename}</div>
        <div class="vid-item__cat">${sample.label}</div>
      </div>
      <span class="vid-item__tag ${sample.category}">${sample.label}</span>
    `;

    el.addEventListener("click", () => selectVideo(sample));
    videoGrid.appendChild(el);
  });
}

// ─── Select & Play Video ─────────────────────────────────────────────────────
function selectVideo(sample) {
  state.activeSample = sample;
  state.hasVideo = true;
  playerTitle.textContent = `${sample.filename} — ${sample.label}`;
  liveDot.classList.add("active");
  emptyState.style.display = "none";

  video.muted = true;
  video.src = sample.url;
  video.load();
  video
    .play()
    .then(() => {
      state.isPlaying = true;
      updatePlayIcon();
    })
    .catch((err) => {
      console.warn("Autoplay blocked or awaiting interaction:", err.message);
      state.isPlaying = false;
      updatePlayIcon();
    });

  // Reset HUD
  hudOverlay.style.display = "none";
  alertFrame.classList.remove("active");

  renderVideoGrid();
}

function updatePlayIcon() {
  if (state.isPlaying) {
    playIcon.innerHTML = `<rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/>`;
  } else {
    playIcon.innerHTML = `<polygon points="5 3 19 12 5 21 5 3"/>`;
  }
}

// Keep play state in sync with the actual video element
video.addEventListener("play", () => { state.isPlaying = true; updatePlayIcon(); });
video.addEventListener("pause", () => { state.isPlaying = false; updatePlayIcon(); });
video.addEventListener("ended", () => { state.isPlaying = false; updatePlayIcon(); });
video.addEventListener("error", (e) => {
  console.error("Video error:", e);
  state.isPlaying = false;
  updatePlayIcon();
});

// Click anywhere on the video itself to toggle play/pause
video.style.cursor = "pointer";
video.addEventListener("click", () => {
  if (!state.hasVideo) return;
  if (video.paused) {
    video.play().catch((err) => console.warn("Play failed:", err.message));
  } else {
    video.pause();
  }
});

// ─── Video Controls ──────────────────────────────────────────────────────────
btnPlay.addEventListener("click", () => {
  if (!state.hasVideo) return;
  if (video.paused) {
    video.play().catch((err) => console.warn("Play failed:", err.message));
  } else {
    video.pause();
  }
});

btnRestart.addEventListener("click", () => {
  if (!state.hasVideo) return;
  video.currentTime = 0;
  video.play().catch((err) => console.warn("Play failed:", err.message));
});

seekbar.addEventListener("input", (e) => {
  if (video.duration) {
    video.currentTime = (e.target.value / 1000) * video.duration;
  }
});

btnFullscreen.addEventListener("click", () => {
  const vp = $("video-viewport");
  if (!document.fullscreenElement) {
    vp.requestFullscreen().catch(() => {});
  } else {
    document.exitFullscreen().catch(() => {});
  }
});

// Time update loop
function updateTimeUI() {
  if (video.duration && !isNaN(video.duration)) {
    const cur = video.currentTime;
    const dur = video.duration;
    seekbar.value = (cur / dur) * 1000;

    const fmt = (s) => {
      const m = Math.floor(s / 60);
      const sec = Math.floor(s % 60);
      return `${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}`;
    };
    timeCode.textContent = `${fmt(cur)} / ${fmt(dur)}`;
  }
  requestAnimationFrame(updateTimeUI);
}

// ─── Run Inference ───────────────────────────────────────────────────────────
btnRunInference.addEventListener("click", () => runInference());

async function runInference() {
  if (!state.activeSample && !video.src) {
    return;
  }

  if (!state.serverOnline) {
    alert("Server is offline. Start the server with: python server.py");
    return;
  }

  // Show loading
  videoLoading.style.display = "flex";
  probStatus.textContent = "Running…";
  probStatus.className = "card-badge running";
  btnRunInference.disabled = true;

  try {
    let data;

    if (state.activeSample && state.activeSample.url) {
      // Use the predict_sample endpoint for server-side files
      const url = `/api/predict_sample?path=${encodeURIComponent(state.activeSample.url)}`;
      const res = await fetch(url);
      if (!res.ok) throw new Error(`Server error: ${res.status}`);
      data = await res.json();
    } else {
      // Shouldn't reach here for server samples, but handle uploaded files
      alert("No video selected.");
      return;
    }

    displayResults(data);
    addToLog(data);
    addToChart(data);
  } catch (e) {
    console.error("Inference failed:", e);
    probStatus.textContent = "Error";
    probStatus.className = "card-badge";
    alert(`Inference failed: ${e.message}`);
  } finally {
    videoLoading.style.display = "none";
    btnRunInference.disabled = false;
  }
}

// Handle uploaded file inference
async function runInferenceOnUpload(file) {
  if (!state.serverOnline) {
    alert("Server is offline. Start the server with: python server.py");
    return;
  }

  videoLoading.style.display = "flex";
  probStatus.textContent = "Running…";
  probStatus.className = "card-badge running";
  btnRunInference.disabled = true;

  try {
    const formData = new FormData();
    formData.append("file", file);

    const res = await fetch("/api/predict_clip", {
      method: "POST",
      body: formData,
    });

    if (!res.ok) throw new Error(`Server error: ${res.status}`);
    const data = await res.json();

    displayResults(data);
    addToLog(data, file.name);
    addToChart(data);
  } catch (e) {
    console.error("Inference failed:", e);
    probStatus.textContent = "Error";
    probStatus.className = "card-badge";
    alert(`Inference failed: ${e.message}`);
  } finally {
    videoLoading.style.display = "none";
    btnRunInference.disabled = false;
  }
}

// ─── Display Results ─────────────────────────────────────────────────────────
function displayResults(data) {
  const probs = data.probabilities;
  const pN = probs.Normal;
  const pV = probs.Violence;
  const pW = probs.Weaponized;

  // Update probability bars
  fillNormal.style.width = `${(pN * 100).toFixed(1)}%`;
  fillViolence.style.width = `${(pV * 100).toFixed(1)}%`;
  fillWeaponized.style.width = `${(pW * 100).toFixed(1)}%`;
  pctNormal.textContent = `${(pN * 100).toFixed(1)}%`;
  pctViolence.textContent = `${(pV * 100).toFixed(1)}%`;
  pctWeaponized.textContent = `${(pW * 100).toFixed(1)}%`;
  probStatus.textContent = "Complete";
  probStatus.className = "card-badge done";

  // Verdict
  const prediction = data.prediction;
  const confidence = data.confidence;
  const type = prediction.toLowerCase() === "weaponized" ? "weaponized"
    : prediction.toLowerCase() === "violence" ? "violence"
    : "normal";

  verdictLabel.textContent = prediction === "Normal" ? "Normal Activity"
    : prediction === "Violence" ? "Physical Violence / Fight"
    : "Weaponized Violence";
  verdictConf.textContent = `${(confidence * 100).toFixed(1)}%`;

  // Verdict icon
  const iconSVGs = {
    normal: `<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>`,
    violence: `<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 2 7.86 7.86 2"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>`,
    weaponized: `<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`,
  };

  verdictIcon.className = `verdict-icon ${type}`;
  verdictIcon.innerHTML = iconSVGs[type];

  const descs = {
    normal: "The model classifies this clip as showing normal, non-violent activity.",
    violence: "The model detects physical violence or a fight occurring in this clip.",
    weaponized: "The model detects weaponized violence — a weapon is being used in the altercation.",
  };
  verdictDesc.textContent = descs[type];

  // HUD Overlay
  hudOverlay.style.display = "block";
  hudBadge.className = `hud-badge ${type}`;
  hudLabel.textContent = prediction.toUpperCase();
  hudConf.textContent = `${(confidence * 100).toFixed(1)}%`;

  // Alert frame
  if (type === "violence" || type === "weaponized") {
    alertFrame.classList.add("active");
  } else {
    alertFrame.classList.remove("active");
  }
}

// ─── Inference Log ───────────────────────────────────────────────────────────
function addToLog(data, customFilename) {
  const filename = customFilename || state.activeSample?.filename || "Unknown";
  const entry = {
    prediction: data.prediction,
    confidence: data.confidence,
    probabilities: data.probabilities,
    filename: filename,
    timestamp: new Date().toLocaleTimeString(),
  };

  state.inferenceLog.unshift(entry);
  renderLog();
}

function renderLog() {
  if (state.inferenceLog.length === 0) {
    logEmpty.style.display = "flex";
    return;
  }

  logEmpty.style.display = "none";
  // Only add the newest entry at the top
  const entry = state.inferenceLog[0];
  const type = entry.prediction.toLowerCase() === "weaponized" ? "weaponized"
    : entry.prediction.toLowerCase() === "violence" ? "violence"
    : "normal";

  const pN = entry.probabilities.Normal;
  const pV = entry.probabilities.Violence;
  const pW = entry.probabilities.Weaponized;

  // Find the max probability for highlighting
  const maxKey = pN >= pV && pN >= pW ? "N" : pV >= pW ? "V" : "W";

  const el = document.createElement("div");
  el.className = `log-entry ${type}`;
  el.innerHTML = `
    <div class="log-entry__top">
      <span class="log-entry__label">${entry.prediction}</span>
      <span class="log-entry__time">${entry.timestamp}</span>
    </div>
    <div class="log-entry__video">${entry.filename}</div>
    <div class="log-entry__probs">
      <span class="${maxKey === "N" ? "highlight" : ""}">N:${(pN * 100).toFixed(1)}%</span>
      <span class="${maxKey === "V" ? "highlight" : ""}">V:${(pV * 100).toFixed(1)}%</span>
      <span class="${maxKey === "W" ? "highlight" : ""}">W:${(pW * 100).toFixed(1)}%</span>
    </div>
  `;

  // Insert at the top of the scroll area (after logEmpty)
  if (logScroll.children.length > 1) {
    logScroll.insertBefore(el, logScroll.children[1]);
  } else {
    logScroll.appendChild(el);
  }
}

// Clear log
$("btn-clear-log").addEventListener("click", () => {
  state.inferenceLog = [];
  // Remove all log entries but keep the empty state
  const entries = logScroll.querySelectorAll(".log-entry");
  entries.forEach((e) => e.remove());
  logEmpty.style.display = "flex";
});

// Export log
$("btn-export").addEventListener("click", () => {
  if (state.inferenceLog.length === 0) return;
  const json = JSON.stringify(state.inferenceLog, null, 2);
  const blob = new Blob([json], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `visionguard_inference_log_${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(url);
});

// ─── Inference History Chart ─────────────────────────────────────────────────
function addToChart(data) {
  const probs = data.probabilities;
  state.chartHistory.push([probs.Normal, probs.Violence, probs.Weaponized]);
  if (state.chartHistory.length > 50) state.chartHistory.shift();
  chartCount.textContent = `${state.chartHistory.length} predictions`;
  drawChart();
}

function drawChart() {
  const canvas = historyCanvas;
  const ctx = chartCtx;
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  if (state.chartHistory.length < 2) return;

  // Grid lines
  ctx.strokeStyle = "rgba(255, 255, 255, 0.04)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let y = 0; y < h; y += 28) {
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
  }
  ctx.stroke();

  // Draw threshold line at 50%
  ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(0, h * 0.5);
  ctx.lineTo(w, h * 0.5);
  ctx.stroke();
  ctx.setLineDash([]);

  const series = [
    { idx: 0, color: "#10b981", width: 2 },
    { idx: 1, color: "#f43f5e", width: 2.5 },
    { idx: 2, color: "#a855f7", width: 2 },
  ];

  const stepX = w / (state.chartHistory.length - 1);
  const pad = 8;

  series.forEach((s) => {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width;
    ctx.beginPath();

    state.chartHistory.forEach((point, i) => {
      const val = point[s.idx];
      const x = i * stepX;
      const y = h - pad - val * (h - 2 * pad);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });

    ctx.stroke();

    // Draw last point dot
    if (state.chartHistory.length > 0) {
      const lastIdx = state.chartHistory.length - 1;
      const lastVal = state.chartHistory[lastIdx][s.idx];
      const lx = lastIdx * stepX;
      const ly = h - pad - lastVal * (h - 2 * pad);
      ctx.fillStyle = s.color;
      ctx.beginPath();
      ctx.arc(lx, ly, 4, 0, Math.PI * 2);
      ctx.fill();
    }
  });
}

// ─── Upload Handling ─────────────────────────────────────────────────────────
const dropArea = $("drop-area");
const fileInput = $("file-input");

dropArea.addEventListener("click", () => fileInput.click());

dropArea.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropArea.classList.add("dragover");
});

dropArea.addEventListener("dragleave", () => {
  dropArea.classList.remove("dragover");
});

dropArea.addEventListener("drop", (e) => {
  e.preventDefault();
  dropArea.classList.remove("dragover");
  if (e.dataTransfer.files.length > 0) {
    handleUpload(e.dataTransfer.files[0]);
  }
});

fileInput.addEventListener("change", (e) => {
  if (e.target.files.length > 0) {
    handleUpload(e.target.files[0]);
  }
});

function handleUpload(file) {
  const url = URL.createObjectURL(file);
  state.hasVideo = true;
  state.activeSample = {
    id: `upload-${Date.now()}`,
    filename: file.name,
    label: "Uploaded",
    category: "upload",
    url: null, // This is a local blob, no server path
    _file: file, // Keep the file reference
  };

  playerTitle.textContent = `Upload: ${file.name}`;
  liveDot.classList.add("active");
  emptyState.style.display = "none";

  video.src = url;
  video.load();
  video.play().then(() => {
    state.isPlaying = true;
    updatePlayIcon();
  }).catch(() => {
    state.isPlaying = false;
    updatePlayIcon();
  });

  hudOverlay.style.display = "none";
  alertFrame.classList.remove("active");
  renderVideoGrid();

  // Auto-run inference on uploaded file
  runInferenceOnUpload(file);
}

// Override inference button for uploads
const originalRunInference = runInference;
btnRunInference.removeEventListener("click", originalRunInference);
btnRunInference.addEventListener("click", () => {
  if (state.activeSample && state.activeSample._file) {
    runInferenceOnUpload(state.activeSample._file);
  } else {
    runInference();
  }
});

// ─── Category Tab Switching ──────────────────────────────────────────────────
document.querySelectorAll(".cat-tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".cat-tab").forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    state.activeFilter = tab.dataset.cat;
    applyFilter();
  });
});

// ─── Initialization ──────────────────────────────────────────────────────────
window.addEventListener("DOMContentLoaded", async () => {
  startClock();
  requestAnimationFrame(updateTimeUI);

  await checkServer();
  await loadSamples();

  // Periodically re-check server status
  setInterval(checkServer, 15000);
});
