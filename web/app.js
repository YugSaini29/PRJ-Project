/**
 * VisionGuard AI — Demo Dashboard Client
 * Runs real-time concurrent sliding-window inference while videos play,
 * and supports scrubbing + biometric face identification when violence is detected.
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

  // Real-time concurrent inference state
  liveEnabled: true,
  activeVideoToken: 0,
  liveTimer: null,
  liveAbortController: null,
  liveInFlight: false,
  probSmoothingBuffer: [],
  lastLoggedPred: null,
  lastLoggedAt: 0,

  // E2: face recognition
  lastPrediction: null,        // "Normal" | "Violence" | "Weaponized" | null
  violenceDetectedInClip: false,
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
const btnLiveLabel = $("btn-live-label");
const btnFullscreen = $("btn-fullscreen");
const btnIdentify = $("btn-identify");

// Face Identification Modal
const faceModal = $("face-modal");
const faceModalBackdrop = $("face-modal-backdrop");
const faceModalClose = $("face-modal-close");
const scanAnimation = $("scan-animation");
const faceResults = $("face-results");
const faceResultsSummary = $("face-results-summary");
const faceGrid = $("face-grid");
const faceError = $("face-error");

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

// ─── Helpers: UI Button States ───────────────────────────────────────────────
function setIdentifyButtonState(enabled) {
  if (!btnIdentify) return;
  btnIdentify.disabled = !enabled;
  btnIdentify.classList.toggle("enabled", enabled);
  btnIdentify.title = enabled
    ? "Identify persons involved in this incident (scrub video if faces are hidden)"
    : "Face identification unlocks automatically when violence is detected";
}

function setLiveButtonState(enabled) {
  if (!btnRunInference) return;
  btnRunInference.classList.toggle("live-active", enabled);
  btnRunInference.classList.toggle("live-paused", !enabled);
  if (btnLiveLabel) {
    btnLiveLabel.textContent = enabled ? "Live AI: ON" : "Live AI: OFF";
  }
}

function resetAnalysisDisplay() {
  hudOverlay.style.display = "none";
  alertFrame.classList.remove("active");
  fillNormal.style.width = "0%";
  fillViolence.style.width = "0%";
  fillWeaponized.style.width = "0%";
  pctNormal.textContent = "—";
  pctViolence.textContent = "—";
  pctWeaponized.textContent = "—";
  probStatus.textContent = state.liveEnabled ? "Streaming…" : "Paused";
  probStatus.className = state.liveEnabled ? "card-badge running" : "card-badge";
  verdictLabel.textContent = state.liveEnabled ? "Analyzing stream…" : "Live AI paused";
  verdictConf.textContent = "";
  verdictDesc.textContent = state.liveEnabled
    ? "Running concurrent sliding-window inference as the video plays."
    : "Enable Live AI to resume real-time concurrent inference.";
  state.lastPrediction = null;
  state.violenceDetectedInClip = false;
  state.probSmoothingBuffer = [];
  state.lastLoggedPred = null;
  state.lastLoggedAt = 0;
  setIdentifyButtonState(false);
}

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
  stopLiveAnalysis();
  state.activeVideoToken += 1;
  state.activeSample = sample;
  state.hasVideo = true;

  playerTitle.textContent = `${sample.filename} — ${sample.label}`;
  liveDot.classList.add("active");
  emptyState.style.display = "none";

  resetAnalysisDisplay();
  if (faceModal) faceModal.style.display = "none";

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

  renderVideoGrid();

  // Start real-time concurrent analysis immediately
  if (state.liveEnabled) {
    startLiveAnalysisLoop();
  }
}

function updatePlayIcon() {
  if (state.isPlaying) {
    playIcon.innerHTML = `<rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/>`;
  } else {
    playIcon.innerHTML = `<polygon points="5 3 19 12 5 21 5 3"/>`;
  }
}

// Keep play state in sync with the actual video element
video.addEventListener("play", () => {
  state.isPlaying = true;
  updatePlayIcon();
  if (state.liveEnabled && state.activeSample?.url && !state.liveInFlight) {
    scheduleNextLiveStep(40);
  }
});

video.addEventListener("pause", () => {
  state.isPlaying = false;
  updatePlayIcon();
});

video.addEventListener("ended", () => {
  state.isPlaying = false;
  updatePlayIcon();
});

video.addEventListener("seeked", () => {
  if (!state.liveEnabled || !state.activeSample?.url) return;
  // Clear smoothing buffer on manual scrub so HUD reflects the exact new position immediately
  state.probSmoothingBuffer = [];
  runSingleWindowInference(video.currentTime || 0, state.activeVideoToken, { isSeek: true });
});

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
  state.probSmoothingBuffer = [];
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
    vp.requestFullscreen().catch(() => { });
  } else {
    document.exitFullscreen().catch(() => { });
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

// ─── Real-Time Concurrent Inference Loop ─────────────────────────────────────
function stopLiveAnalysis() {
  if (state.liveTimer) {
    clearTimeout(state.liveTimer);
    state.liveTimer = null;
  }
  if (state.liveAbortController) {
    state.liveAbortController.abort();
    state.liveAbortController = null;
  }
  state.liveInFlight = false;
}

function scheduleNextLiveStep(delayMs = 300) {
  if (state.liveTimer) {
    clearTimeout(state.liveTimer);
  }
  const token = state.activeVideoToken;
  state.liveTimer = setTimeout(() => {
    if (token !== state.activeVideoToken || !state.liveEnabled) return;
    if (!video.paused && !video.ended) {
      runLiveLoopStep(token);
    }
  }, delayMs);
}

function startLiveAnalysisLoop() {
  stopLiveAnalysis();
  const token = state.activeVideoToken;
  runLiveLoopStep(token);
}

async function runLiveLoopStep(token) {
  if (
    token !== state.activeVideoToken ||
    !state.liveEnabled ||
    !state.serverOnline ||
    !state.activeSample?.url
  ) {
    return;
  }

  await runSingleWindowInference(video.currentTime || 0, token, { isSeek: false });

  if (token === state.activeVideoToken && state.liveEnabled && !video.paused && !video.ended) {
    scheduleNextLiveStep(280);
  }
}

async function runSingleWindowInference(timestampSec, token, { isSeek = false } = {}) {
  if (
    token !== state.activeVideoToken ||
    !state.serverOnline ||
    !state.activeSample?.url
  ) {
    return;
  }

  if (state.liveInFlight) {
    if (isSeek && state.liveAbortController) {
      state.liveAbortController.abort();
    } else {
      return;
    }
  }

  const controller = new AbortController();
  state.liveAbortController = controller;
  state.liveInFlight = true;

  probStatus.textContent = "Live • Running";
  probStatus.className = "card-badge running";

  try {
    const url = `/api/predict_window?path=${encodeURIComponent(state.activeSample.url)}&t=${timestampSec.toFixed(3)}&window=1.0`;
    const res = await fetch(url, { signal: controller.signal });
    if (!res.ok) throw new Error(`Server error: ${res.status}`);
    const data = await res.json();

    if (token !== state.activeVideoToken) return;
    applySmoothedWindowResult(data, timestampSec, { isSeek });
  } catch (e) {
    if (e.name === "AbortError") return;
    console.error("Live window inference failed:", e);
    probStatus.textContent = "Error";
    probStatus.className = "card-badge";
  } finally {
    if (state.liveAbortController === controller) {
      state.liveAbortController = null;
      state.liveInFlight = false;
    }
  }
}

function applySmoothedWindowResult(rawData, timestampSec, { isSeek = false } = {}) {
  const probs = rawData.probabilities;
  const vec = [probs.Normal, probs.Violence, probs.Weaponized];

  if (isSeek) {
    state.probSmoothingBuffer = [vec];
  } else {
    state.probSmoothingBuffer.push(vec);
    if (state.probSmoothingBuffer.length > 3) {
      state.probSmoothingBuffer.shift();
    }
  }

  const n = state.probSmoothingBuffer.length;
  const avg = [0, 0, 0];
  for (const v of state.probSmoothingBuffer) {
    avg[0] += v[0] / n;
    avg[1] += v[1] / n;
    avg[2] += v[2] / n;
  }

  const classes = ["Normal", "Violence", "Weaponized"];
  let topIdx = 0;
  if (avg[1] > avg[topIdx]) topIdx = 1;
  if (avg[2] > avg[topIdx]) topIdx = 2;

  const smoothed = {
    prediction: classes[topIdx],
    confidence: avg[topIdx],
    probabilities: {
      Normal: avg[0],
      Violence: avg[1],
      Weaponized: avg[2],
    },
    timestampSec,
  };

  displayResults(smoothed, { isLive: true });
  addToChart(smoothed);
  maybeAddToLog(smoothed);
}

// Toggle Live AI button
btnRunInference.addEventListener("click", () => {
  state.liveEnabled = !state.liveEnabled;
  setLiveButtonState(state.liveEnabled);

  if (state.liveEnabled) {
    if (state.activeSample?.url) {
      startLiveAnalysisLoop();
    }
  } else {
    stopLiveAnalysis();
    probStatus.textContent = "Paused";
    probStatus.className = "card-badge";
  }
});

// ─── Display Results ─────────────────────────────────────────────────────────
function displayResults(data, { isLive = false } = {}) {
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
  probStatus.textContent = isLive ? "LIVE" : "Complete";
  probStatus.className = "card-badge done";

  // Verdict
  const prediction = data.prediction;
  const confidence = data.confidence;
  const type = prediction.toLowerCase() === "weaponized" ? "weaponized"
    : prediction.toLowerCase() === "violence" ? "violence"
      : "normal";

  state.lastPrediction = prediction;

  verdictLabel.textContent = prediction === "Normal" ? "Normal Activity"
    : prediction === "Violence" ? "Physical Violence / Fight"
      : "Weaponized Violence";
  verdictConf.textContent = `${(confidence * 100).toFixed(1)}%`;

  const iconSVGs = {
    normal: `<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>`,
    violence: `<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 2 7.86 7.86 2"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>`,
    weaponized: `<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`,
  };

  verdictIcon.className = `verdict-icon ${type}`;
  verdictIcon.innerHTML = iconSVGs[type];

  const descs = {
    normal: "The model classifies this window as showing normal, non-violent activity.",
    violence: "Physical violence detected — click Identify Persons or scrub to a clear face frame.",
    weaponized: "Weaponized violence detected — click Identify Persons or scrub to a clear face frame.",
  };
  verdictDesc.textContent = descs[type];

  // HUD Overlay
  hudOverlay.style.display = "block";
  hudBadge.className = `hud-badge ${type}`;
  hudLabel.textContent = prediction.toUpperCase();
  hudConf.textContent = `${(confidence * 100).toFixed(1)}%`;

  // Alert frame & Face Identification button
  if (type === "violence" || type === "weaponized") {
    alertFrame.classList.add("active");
    state.violenceDetectedInClip = true;
    setIdentifyButtonState(true);
  } else {
    alertFrame.classList.remove("active");
    // Keep Identify enabled if violence was detected earlier in this clip so operator can scrub back
    setIdentifyButtonState(state.violenceDetectedInClip);
  }
}

// ─── Inference Log ───────────────────────────────────────────────────────────
function maybeAddToLog(data) {
  const now = Date.now();
  const changed = state.lastLoggedPred !== data.prediction;
  const alertRepeat = data.prediction !== "Normal" && now - state.lastLoggedAt > 3000;
  if (!changed && !alertRepeat) return;

  state.lastLoggedPred = data.prediction;
  state.lastLoggedAt = now;
  const tLabel = typeof data.timestampSec === "number" ? ` @ ${data.timestampSec.toFixed(1)}s` : "";
  addToLog(data, `${state.activeSample?.filename || "Unknown"}${tLabel}`);
}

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
  const entry = state.inferenceLog[0];
  const type = entry.prediction.toLowerCase() === "weaponized" ? "weaponized"
    : entry.prediction.toLowerCase() === "violence" ? "violence"
      : "normal";

  const pN = entry.probabilities.Normal;
  const pV = entry.probabilities.Violence;
  const pW = entry.probabilities.Weaponized;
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

  if (logScroll.children.length > 1) {
    logScroll.insertBefore(el, logScroll.children[1]);
  } else {
    logScroll.appendChild(el);
  }
}

$("btn-clear-log").addEventListener("click", () => {
  state.inferenceLog = [];
  const entries = logScroll.querySelectorAll(".log-entry");
  entries.forEach((e) => e.remove());
  logEmpty.style.display = "flex";
});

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

  ctx.strokeStyle = "rgba(255, 255, 255, 0.04)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let y = 0; y < h; y += 28) {
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
  }
  ctx.stroke();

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

async function handleUpload(file) {
  stopLiveAnalysis();
  state.activeVideoToken += 1;
  const token = state.activeVideoToken;

  const blobUrl = URL.createObjectURL(file);
  state.hasVideo = true;
  state.activeSample = {
    id: `upload-${Date.now()}`,
    filename: file.name,
    label: "Uploaded",
    category: "upload",
    url: null,
    _file: file,
  };

  playerTitle.textContent = `Upload: ${file.name}`;
  liveDot.classList.add("active");
  emptyState.style.display = "none";
  resetAnalysisDisplay();
  if (faceModal) faceModal.style.display = "none";

  video.muted = true;
  video.src = blobUrl;
  video.load();
  video.play().then(() => {
    state.isPlaying = true;
    updatePlayIcon();
  }).catch(() => {
    state.isPlaying = false;
    updatePlayIcon();
  });

  renderVideoGrid();

  // Persist uploaded video on server so real-time sliding-window & face ID both work
  if (!state.serverOnline) return;
  probStatus.textContent = "Syncing…";
  probStatus.className = "card-badge running";

  try {
    const formData = new FormData();
    formData.append("file", file);
    const res = await fetch("/api/upload_video", {
      method: "POST",
      body: formData,
    });
    if (!res.ok) throw new Error(`Upload failed: HTTP ${res.status}`);
    const data = await res.json();
    if (token !== state.activeVideoToken) return;

    state.activeSample.url = data.url;

    // Browsers cannot play .avi/.mkv via local blob URLs; switch to server-transcoded H.264 stream
    if (video.videoWidth === 0 || video.error || !file.name.toLowerCase().endsWith(".mp4")) {
      URL.revokeObjectURL(blobUrl);
      video.src = data.url;
      video.load();
      video.play().then(() => {
        state.isPlaying = true;
        updatePlayIcon();
      }).catch(() => {});
    }

    if (state.liveEnabled) {
      startLiveAnalysisLoop();
    }
  } catch (err) {
    console.error("Upload sync failed:", err);
    if (token === state.activeVideoToken) {
      probStatus.textContent = "Error";
      probStatus.className = "card-badge";
    }
  }
}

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
  setLiveButtonState(state.liveEnabled);
  setIdentifyButtonState(false);

  await checkServer();
  await loadSamples();

  setInterval(checkServer, 15000);
});

// ─── Face Identification Flow ────────────────────────────────────────────────
if (btnIdentify) {
  btnIdentify.addEventListener("click", () => openFaceIdentification());
}

if (faceModalClose) {
  faceModalClose.addEventListener("click", () => {
    faceModal.style.display = "none";
  });
}

if (faceModalBackdrop) {
  faceModalBackdrop.addEventListener("click", () => {
    faceModal.style.display = "none";
  });
}

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && faceModal && faceModal.style.display !== "none") {
    faceModal.style.display = "none";
  }
});

async function openFaceIdentification() {
  if (!state.activeSample || !state.activeSample.url) {
    alert("Please wait for the video to finish loading before running face identification.");
    return;
  }

  // Pause video at the current frame so operator can inspect
  video.pause();
  const currentSec = video.currentTime || 0;

  // Open modal & start scanning animation
  faceModal.style.display = "flex";
  scanAnimation.style.display = "flex";
  faceResults.style.display = "none";
  faceError.style.display = "none";
  faceGrid.innerHTML = "";

  try {
    const res = await fetch("/api/identify_faces", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video_path: state.activeSample.url,
        timestamp_seconds: currentSec,
      }),
    });

    if (!res.ok) {
      throw new Error(`Server returned HTTP ${res.status}`);
    }

    const data = await res.json();
    if (data.error) {
      scanAnimation.style.display = "none";
      faceError.style.display = "block";
      faceError.textContent = data.error;
      return;
    }

    renderFaceResults(data.faces || [], currentSec);
  } catch (err) {
    console.error("Face identification error:", err);
    scanAnimation.style.display = "none";
    faceError.style.display = "block";
    faceError.textContent = `Identification failed: ${err.message}`;
  }
}

function renderFaceResults(faces, timestampSec) {
  scanAnimation.style.display = "none";
  faceResults.style.display = "block";
  faceGrid.innerHTML = "";

  const matchedCount = faces.filter((f) => f.matched).length;
  const unknownCount = faces.length - matchedCount;

  faceResultsSummary.innerHTML = `
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
      <span>Scanned at <strong>${timestampSec.toFixed(1)}s</strong> • <strong>${faces.length}</strong> face(s) detected</span>
      <span>
        <span style="color:var(--green); font-weight:700;">${matchedCount} Matched</span> | 
        <span style="color:var(--red); font-weight:700;">${unknownCount} Unidentified</span>
      </span>
    </div>
  `;

  if (faces.length === 0) {
    faceGrid.innerHTML = `
      <div style="grid-column: 1/-1; text-align:center; padding: 32px 16px; color: var(--text-2);">
        <div style="font-size: 2rem; margin-bottom: 8px;">👤❓</div>
        <div style="font-weight:700; margin-bottom: 6px; font-size: 0.95rem;">No Clear Faces Visible at ${timestampSec.toFixed(1)}s</div>
        <p style="font-size:0.75rem; color:var(--text-3); max-width:440px; margin:0 auto 16px; line-height:1.5;">
          During fights and altercations, people frequently turn away or move rapidly. Scrub the video timeline to a frame where the person's face is clearly visible, then re-scan.
        </p>
        <button class="ctrl-btn run-btn identify-btn enabled" style="display:inline-flex; margin:0 auto; padding:8px 16px;" onclick="openFaceIdentification()">
          🔄 Re-Scan Current Video Frame
        </button>
      </div>
    `;
    return;
  }

  faces.forEach((face, idx) => {
    const card = document.createElement("div");
    card.className = `face-card ${face.matched ? "matched" : "unknown"}`;
    card.style.animationDelay = `${idx * 0.08}s`;

    const imgTag = face.face_image_b64
      ? `<img src="data:image/jpeg;base64,${face.face_image_b64}" alt="${face.name}" />`
      : `<div class="face-card__img-placeholder">NO FACE CROP</div>`;

    const statusPill = face.matched
      ? `<span class="face-badge matched-badge">MATCHED</span>`
      : `<span class="face-badge unknown-badge">UNIDENTIFIED</span>`;

    const confDisplay = face.confidence ? `${(face.confidence * 100).toFixed(1)}%` : "0.0%";

    card.innerHTML = `
      <div class="face-card__img-wrap">
        ${imgTag}
        <div class="face-card__scan"></div>
        ${statusPill}
      </div>
      <div class="face-card__body">
        <div class="face-card__name">${face.name}</div>
        <div class="face-card__id">${face.student_id ? "ID: " + face.student_id : "UNREGISTERED"}</div>
        <div class="face-card__conf">Confidence: <span>${confDisplay}</span></div>
      </div>
    `;

    faceGrid.appendChild(card);
  });
}
