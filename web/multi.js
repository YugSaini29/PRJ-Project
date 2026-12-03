(() => {
  const $ = (id) => document.getElementById(id);

  let currentMode = "demo";
  let currentLibCat = "all";
  let libraryFeeds = [];
  let ws = null;
  let spotlightCamId = null;
  let lastSnapshot = null;

  const tileRefs = new Map();

  // ─── WebSocket Connection ────────────────────────────────────────────────
  function connectWS() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${proto}//${location.host}/ws/multi`);

    ws.onopen = () => {
      $("ws-pill").className = "ws-pill connected";
      $("ws-status-text").textContent = "Live Stream Active";
    };

    ws.onmessage = (evt) => {
      try {
        const data = JSON.parse(evt.data);
        lastSnapshot = data;
        renderTelemetry(data);
      } catch (err) {
        console.error("WS parse error:", err);
      }
    };

    ws.onclose = () => {
      $("ws-pill").className = "ws-pill error";
      $("ws-status-text").textContent = "Reconnecting…";
      setTimeout(connectWS, 1500);
    };
  }

  // ─── Render Telemetry & Camera Grid ──────────────────────────────────────
  function renderTelemetry(data) {
    const stats = data.stats || {};
    $("kpi-active").textContent = stats.active_cameras ?? 0;
    $("kpi-batch").textContent = `${stats.last_batch_size ?? 0} / ${stats.max_batch ?? 8}`;
    $("kpi-latency").textContent = `${stats.avg_latency_ms ?? 0} ms`;
    $("kpi-inferences").textContent = stats.total_inferences ?? 0;
    $("kpi-alerts").textContent = stats.alert_cameras ?? 0;
    $("kpi-device").textContent = (stats.device || "cpu").toUpperCase();

    const cameras = data.cameras || [];
    const grid = $("cctv-grid");
    const emptyEl = $("grid-empty");

    if (cameras.length === 0) {
      emptyEl.classList.remove("hidden");
    } else {
      emptyEl.classList.add("hidden");
    }

    const activeIds = new Set(cameras.map((c) => c.cam_id));

    // Remove stale tiles
    for (const [cid, ref] of tileRefs.entries()) {
      if (!activeIds.has(cid)) {
        ref.el.remove();
        tileRefs.delete(cid);
      }
    }

    // Create or update tiles
    for (const cam of cameras) {
      let ref = tileRefs.get(cam.cam_id);
      if (!ref) {
        ref = createCameraTile(cam);
        tileRefs.set(cam.cam_id, ref);
        grid.appendChild(ref.el);
      }
      updateCameraTile(ref, cam);

      if (spotlightCamId === cam.cam_id) {
        updateSpotlight(cam);
      }
    }

    renderAlerts(data.alerts || []);
  }

  function createCameraTile(cam) {
    const el = document.createElement("div");
    el.className = "cam-tile";
    el.dataset.camId = cam.cam_id;

    el.innerHTML = `
      <div class="cam-head">
        <div class="cam-title-wrap">
          <span class="cam-id-badge">${escapeHtml(cam.cam_id)}</span>
          <span class="cam-name">${escapeHtml(cam.name)}</span>
        </div>
        <div class="cam-head-right">
          <span class="cam-fps">0.0 FPS</span>
          <button class="btn-remove-cam" title="Remove feed">×</button>
        </div>
      </div>
      <div class="cam-video-box">
        <img alt="${escapeHtml(cam.cam_id)}">
        <div class="cam-hud normal">NORMAL · 100%</div>
        <div class="cam-status-tag connecting">CONNECTING</div>
      </div>
      <div class="cam-foot">
        <div class="mini-bars">
          <div class="mini-bar-track"><div class="mini-bar-fill n" style="width:100%"></div></div>
          <div class="mini-bar-track"><div class="mini-bar-fill v" style="width:0%"></div></div>
          <div class="mini-bar-track"><div class="mini-bar-fill w" style="width:0%"></div></div>
        </div>
        <div class="cam-meta-row">
          <span class="cam-loc">${escapeHtml(cam.location || cam.mode.toUpperCase())}</span>
          <span class="cam-inf mono">0 inf</span>
        </div>
      </div>
    `;

    el.querySelector(".btn-remove-cam").addEventListener("click", (e) => {
      e.stopPropagation();
      removeCamera(cam.cam_id);
    });

    el.addEventListener("click", () => openSpotlight(cam.cam_id));

    return {
      el,
      img: el.querySelector("img"),
      hud: el.querySelector(".cam-hud"),
      status: el.querySelector(".cam-status-tag"),
      fps: el.querySelector(".cam-fps"),
      barN: el.querySelector(".mini-bar-fill.n"),
      barV: el.querySelector(".mini-bar-fill.v"),
      barW: el.querySelector(".mini-bar-fill.w"),
      inf: el.querySelector(".cam-inf"),
      lastSeq: -1,
    };
  }

  function updateCameraTile(ref, cam) {
    if (cam.frame_b64 && cam.frame_seq !== ref.lastSeq) {
      ref.img.src = `data:image/jpeg;base64,${cam.frame_b64}`;
      ref.lastSeq = cam.frame_seq;
    }

    const pred = cam.prediction || "Normal";
    const confPct = Math.round((cam.confidence || 0) * 100);
    ref.hud.textContent = `${pred.toUpperCase()} · ${confPct}%`;
    ref.hud.className = `cam-hud ${pred.toLowerCase()}`;

    ref.el.classList.toggle("alert", Boolean(cam.is_alert));

    ref.status.textContent = (cam.status || "connecting").toUpperCase();
    ref.status.className = `cam-status-tag ${cam.status || "connecting"}`;
    ref.fps.textContent = `${(cam.fps || 0).toFixed(1)} FPS`;
    ref.inf.textContent = `${cam.inferences_count || 0} inf`;

    const probs = cam.probabilities || {};
    ref.barN.style.width = `${Math.round((probs.Normal || 0) * 100)}%`;
    ref.barV.style.width = `${Math.round((probs.Violence || 0) * 100)}%`;
    ref.barW.style.width = `${Math.round((probs.Weaponized || 0) * 100)}%`;
  }

  function renderAlerts(alerts) {
    const container = $("alert-log");
    $("alert-log-count").textContent = alerts.length;
    if (!alerts.length) {
      container.innerHTML = `<div class="empty-msg">No violence or weapon alerts detected.</div>`;
      return;
    }
    container.innerHTML = alerts
      .slice(0, 12)
      .map((a) => {
        const t = new Date(a.timestamp * 1000).toLocaleTimeString();
        const pct = Math.round((a.confidence || 0) * 100);
        return `
          <div class="alert-item" data-cam="${escapeHtml(a.cam_id)}">
            <div class="alert-item-top">
              <span>${escapeHtml(a.cam_id)} · ${escapeHtml(a.prediction)}</span>
              <span>${pct}%</span>
            </div>
            <div class="alert-item-sub">${escapeHtml(a.location || a.name)} · ${t}</div>
          </div>
        `;
      })
      .join("");

    container.querySelectorAll(".alert-item").forEach((item) => {
      item.addEventListener("click", () => openSpotlight(item.dataset.cam));
    });
  }

  // ─── Spotlight Modal ─────────────────────────────────────────────────────
  function openSpotlight(camId) {
    spotlightCamId = camId;
    $("spotlight-modal").classList.remove("hidden");
    const cam = lastSnapshot?.cameras?.find((c) => c.cam_id === camId);
    if (cam) updateSpotlight(cam);
  }

  function updateSpotlight(cam) {
    $("spot-cam-id").textContent = cam.cam_id;
    $("spot-cam-name").textContent = cam.name;
    $("spot-cam-loc").textContent = cam.location || "";
    if (cam.frame_b64) {
      $("spot-img").src = `data:image/jpeg;base64,${cam.frame_b64}`;
    }
    const conf = Math.round((cam.confidence || 0) * 100);
    $("spot-hud").textContent = `${(cam.prediction || "Normal").toUpperCase()} · ${conf}%`;

    const probs = cam.probabilities || {};
    const pn = Math.round((probs.Normal || 0) * 100);
    const pv = Math.round((probs.Violence || 0) * 100);
    const pw = Math.round((probs.Weaponized || 0) * 100);
    $("spot-p-normal").style.width = `${pn}%`;
    $("spot-p-violence").style.width = `${pv}%`;
    $("spot-p-weaponized").style.width = `${pw}%`;
    $("spot-v-normal").textContent = `${pn}%`;
    $("spot-v-violence").textContent = `${pv}%`;
    $("spot-v-weaponized").textContent = `${pw}%`;
    $("spot-meta").textContent = `Mode: ${cam.mode.toUpperCase()} · Status: ${cam.status} · FPS: ${cam.fps} · Source: ${cam.source}`;
  }

  $("btn-close-spotlight").addEventListener("click", () => {
    spotlightCamId = null;
    $("spotlight-modal").classList.add("hidden");
  });

  // ─── Demo Library Management ─────────────────────────────────────────────
  async function loadLibrary() {
    const res = await fetch("/api/multi/library");
    const data = await res.json();
    libraryFeeds = data.feeds || [];
    $("library-count").textContent = `${libraryFeeds.length} feeds`;
    renderLibrary();
  }

  function renderLibrary() {
    const list = $("library-list");
    const filtered =
      currentLibCat === "all"
        ? libraryFeeds
        : libraryFeeds.filter((f) => f.category === currentLibCat);

    if (!filtered.length) {
      list.innerHTML = `<div class="empty-msg">No feeds in this category.</div>`;
      return;
    }

    list.innerHTML = filtered
      .map(
        (f) => `
        <div class="lib-item">
          <div class="lib-info">
            <div class="lib-name" title="${escapeHtml(f.filename)}">${escapeHtml(f.filename)}</div>
            <div class="lib-cat">${escapeHtml(f.label)}</div>
          </div>
          <div class="lib-actions">
            <button class="btn-mini add-feed-btn" data-source="${escapeHtml(f.source)}" data-name="${escapeHtml(f.id)}" data-label="${escapeHtml(f.label)}">+ Add</button>
            ${
              f.custom
                ? `<button class="btn-mini del del-lib-btn" data-filename="${escapeHtml(f.filename)}" title="Delete from library">×</button>`
                : ""
            }
          </div>
        </div>
      `
      )
      .join("");

    list.querySelectorAll(".add-feed-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        addDemoFeed(btn.dataset.source, btn.dataset.name, btn.dataset.label);
      });
    });

    list.querySelectorAll(".del-lib-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await fetch(`/api/multi/library/${encodeURIComponent(btn.dataset.filename)}`, {
          method: "DELETE",
        });
        loadLibrary();
      });
    });
  }

  async function addDemoFeed(source, name, label) {
    await fetch("/api/multi/cameras/add", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: "demo",
        source,
        name,
        location: `DB Feed · ${label}`,
        category: label,
      }),
    });
  }

  async function removeCamera(camId) {
    await fetch(`/api/multi/cameras/${encodeURIComponent(camId)}`, { method: "DELETE" });
  }

  // ─── Event Listeners ─────────────────────────────────────────────────────
  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentMode = btn.dataset.mode;
      $("panel-demo").classList.toggle("hidden", currentMode !== "demo");
      $("panel-rtsp").classList.toggle("hidden", currentMode !== "rtsp");
    });
  });

  document.querySelectorAll(".cols-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".cols-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const grid = $("cctv-grid");
      grid.className = `cctv-grid cols-${btn.dataset.cols}`;
    });
  });

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const count = Number(btn.dataset.count);
      const category = $("preset-category").value;
      btn.disabled = true;
      try {
        await fetch("/api/multi/cameras/load_preset", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ count, category, clear_existing: true }),
        });
      } finally {
        btn.disabled = false;
      }
    });
  });

  $("lib-cat-tabs").querySelectorAll(".cat-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      $("lib-cat-tabs").querySelectorAll(".cat-tab").forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      currentLibCat = tab.dataset.cat;
      renderLibrary();
    });
  });

  $("lib-upload-input").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    await fetch("/api/multi/library/upload", { method: "POST", body: fd });
    e.target.value = "";
    loadLibrary();
  });

  $("rtsp-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const name = $("rtsp-name").value.trim();
    const location = $("rtsp-location").value.trim();
    const source = $("rtsp-source").value.trim();
    if (!source) return;

    const btn = $("btn-connect-rtsp");
    btn.disabled = true;
    try {
      const res = await fetch("/api/multi/cameras/add", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: "rtsp", name, location, source }),
      });
      if (!res.ok) {
        const err = await res.json();
        alert(err.detail || "Failed to connect stream");
      } else {
        $("rtsp-name").value = "";
        $("rtsp-location").value = "";
        $("rtsp-source").value = "";
      }
    } finally {
      btn.disabled = false;
    }
  });

  $("btn-clear-all").addEventListener("click", async () => {
    await fetch("/api/multi/cameras/clear", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
  });

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  loadLibrary();
  connectWS();
})();
