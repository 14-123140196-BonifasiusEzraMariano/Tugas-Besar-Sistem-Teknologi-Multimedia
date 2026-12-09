const state = {
  features: [],
  activeMode: "idle",
  ws: null,
  lastTelemetry: {},
  lastScreenshotUrl: null,
};

const el = {
  homeView: document.getElementById("home-view"),
  liveView: document.getElementById("live-view"),
  featureGrid: document.getElementById("feature-grid"),
  cameraSelect: document.getElementById("camera-select"),
  globalStatus: document.getElementById("global-status"),
  stageTitle: document.getElementById("stage-title"),
  stageSubtitle: document.getElementById("stage-subtitle"),
  liveFeed: document.getElementById("live-feed"),
  telemetryFps: document.getElementById("telemetry-fps"),
  dynamicControls: document.getElementById("dynamic-controls"),
  dynamicTelemetry: document.getElementById("dynamic-telemetry"),
  shortcutBar: document.getElementById("shortcut-bar"),
  errorBanner: document.getElementById("error-banner"),
  glassesGuideBar: document.getElementById("glasses-guide-bar"),
  glassesGuideText: document.getElementById("glasses-guide-text"),
  glassesClicksPill: document.getElementById("glasses-clicks-pill"),
  toast: document.getElementById("toast"),
};

function showToast(msg) {
  if (!msg) return;
  el.toast.textContent = msg;
  el.toast.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.toast.classList.add("hidden"), 2600);
}

async function apiPost(url, body = {}) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Permintaan gagal.");
  }
  return res.json();
}

async function sendAction(action, payload = {}) {
  try {
    const data = await apiPost("/api/action", { action, payload });
    if (data.result && data.result.url) {
      state.lastScreenshotUrl = data.result.url;
    }
    if (data.result && data.result.message) {
      showToast(data.result.message);
    }
    if (data.state) {
      applyTelemetry(data.state);
    }
    return data;
  } catch (err) {
    showToast(err.message);
  }
}

function renderHomeCards() {
  el.featureGrid.innerHTML = "";
  for (const feat of state.features) {
    const card = document.createElement("article");
    card.className = "feature-card";

    const reqHtml = feat.requirements.map((r) => `<span class="chip">${r}</span>`).join("");
    const ctrlHtml = feat.controls.map((c) => `<li>${c}</li>`).join("");

    const demoBtn =
      feat.id === "mood"
        ? `<button class="btn btn-secondary" data-launch="${feat.id}" data-demo="true">Mode Demo</button>`
        : "";

    const launchLabel = feat.id === "winkbeat" ? "Buka Semua Fitur (Live)" : "Buka Live";

    card.innerHTML = `
      <div>
        <span class="card-badge">${feat.badge}</span>
        <h3>${feat.title}</h3>
        <p class="subtitle">${feat.subtitle}</p>
        <p class="desc">${feat.description}</p>
        <div class="meta-block">
          <h4>Requirements Terjaga</h4>
          <div class="chip-list">${reqHtml}</div>
        </div>
        <div class="meta-block">
          <h4>Kontrol</h4>
          <ul class="ctrl-list">${ctrlHtml}</ul>
        </div>
      </div>
      <div class="card-actions">
        <button class="btn btn-primary" data-launch="${feat.id}">${launchLabel}</button>
        ${demoBtn}
      </div>
    `;
    el.featureGrid.appendChild(card);
  }

  el.featureGrid.querySelectorAll("[data-launch]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const mode = btn.getAttribute("data-launch");
      const wantDemo = btn.getAttribute("data-demo") === "true";
      await launchMode(mode, wantDemo);
    });
  });
}

function connectTelemetryWS() {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) return;
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/telemetry`);
  ws.onmessage = (ev) => {
    try {
      const data = JSON.parse(ev.data);
      applyTelemetry(data);
    } catch (_) { }
  };
  ws.onclose = () => {
    if (state.activeMode !== "idle") {
      setTimeout(connectTelemetryWS, 800);
    }
  };
  state.ws = ws;
}

function closeTelemetryWS() {
  if (state.ws) {
    state.ws.close();
    state.ws = null;
  }
}

function startVideoStream(mode) {
  el.liveFeed.src = `/stream/video?mode=${encodeURIComponent(mode)}&t=${Date.now()}`;
}

function stopVideoStream() {
  el.liveFeed.removeAttribute("src");
}

async function launchMode(mode, startInDemo = false) {
  const cameraIndex = parseInt(el.cameraSelect.value, 10) || 0;
  state.lastScreenshotUrl = null;
  const resp = await apiPost(`/api/mode/${mode}`, { camera_index: cameraIndex });
  state.activeMode = mode;

  if (mode === "mood" && startInDemo) {
    await sendAction("toggle_demo");
  }

  const meta = state.features.find((f) => f.id === mode);
  el.stageTitle.textContent = meta ? meta.title : mode;
  el.stageSubtitle.textContent = meta ? meta.subtitle : "";

  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.getAttribute("data-mode") === mode);
  });

  el.homeView.classList.remove("active");
  el.liveView.classList.add("active");
  el.globalStatus.textContent = `Live: ${meta ? meta.title : mode}`;
  el.globalStatus.className = "status-pill status-live";

  buildControlsForMode(mode);
  startVideoStream(mode);
  connectTelemetryWS();
  if (resp.state) applyTelemetry(resp.state);
}

async function backToHome() {
  closeTelemetryWS();
  stopVideoStream();
  await apiPost("/api/mode/idle");
  state.activeMode = "idle";
  el.liveView.classList.remove("active");
  el.homeView.classList.add("active");
  el.globalStatus.textContent = "Standby";
  el.globalStatus.className = "status-pill status-idle";
}

function buildControlsForMode(mode) {
  el.glassesGuideBar.classList.add("hidden");
  el.liveFeed.classList.remove("clickable-calibration");

  if (mode === "winkbeat") {
    el.glassesGuideBar.classList.remove("hidden");
    el.shortcutBar.innerHTML = `
      <span>Klik 3 titik wajah untuk aktifkan kacamata</span>
      <span><strong>[C]</strong> Ganti Warna</span>
      <span><strong>[R]</strong> Reset Kedip</span>
      <span><strong>[E]</strong> Mode Emoticon</span>
      <span><strong>[S]</strong> Screenshot</span>
    `;
    el.dynamicControls.innerHTML = `
      <div class="btn-row">
        <button class="btn btn-warn btn-sm" id="btn-wb-reset-glasses">Kalibrasi Kacamata</button>
        <button class="btn btn-primary btn-sm" id="btn-wb-color">Ganti Warna (C)</button>
      </div>
      <div class="btn-row">
        <button class="btn btn-secondary btn-sm" id="btn-wb-reset-blink">Reset Kedipan (R)</button>
        <button class="btn btn-secondary btn-sm" id="btn-wb-landmarks">Landmark Mata</button>
      </div>
      <div class="btn-row">
        <button class="btn btn-accent btn-sm" id="btn-wb-calib-mood">Kalibrasi Mood</button>
        <button class="btn btn-secondary btn-sm" id="btn-wb-emo">Mode Emoticon (E)</button>
      </div>
      <div class="btn-row">
        <button class="btn btn-primary btn-sm" id="btn-wb-shot">Screenshot (S)</button>
      </div>
      <div class="slider-group">
        <label>Ambang Tepukan Mic: <strong id="lbl-wb-clap">0.035</strong></label>
        <input type="range" id="rng-wb-clap" min="0.010" max="0.100" step="0.005" value="0.035" />
      </div>
      <div class="slider-group">
        <label>EAR Threshold Kedip: <strong id="lbl-wb-ear">0.210</strong></label>
        <input type="range" id="rng-wb-ear" min="0.12" max="0.32" step="0.005" value="0.21" />
      </div>
      <div id="shot-box" class="shot-preview hidden"></div>
    `;
    document.getElementById("btn-wb-reset-glasses").onclick = () => sendAction("reset_glasses");
    document.getElementById("btn-wb-color").onclick = () => sendAction("cycle_color");
    document.getElementById("btn-wb-reset-blink").onclick = () => sendAction("reset_blink");
    document.getElementById("btn-wb-landmarks").onclick = () => sendAction("toggle_landmarks");
    document.getElementById("btn-wb-calib-mood").onclick = () => sendAction("calibrate_mood");
    document.getElementById("btn-wb-emo").onclick = () => sendAction("cycle_emoticon");
    document.getElementById("btn-wb-shot").onclick = () => sendAction("screenshot");

    const rngClap = document.getElementById("rng-wb-clap");
    rngClap.oninput = (e) => {
      document.getElementById("lbl-wb-clap").textContent = parseFloat(e.target.value).toFixed(3);
    };
    rngClap.onchange = (e) => sendAction("set_clap_threshold", { value: parseFloat(e.target.value) });

    const rngEar = document.getElementById("rng-wb-ear");
    rngEar.oninput = (e) => {
      document.getElementById("lbl-wb-ear").textContent = parseFloat(e.target.value).toFixed(3);
    };
    rngEar.onchange = (e) => sendAction("set_ear_threshold", { value: parseFloat(e.target.value) });
  } else if (mode === "blink") {
    el.shortcutBar.innerHTML = "<span>Shortcut: <strong>[R]</strong> Reset Hitungan</span>";
    el.dynamicControls.innerHTML = `
      <div class="btn-row">
        <button class="btn btn-warn btn-sm" id="btn-blink-reset">Reset Hitungan (R)</button>
        <button class="btn btn-secondary btn-sm" id="btn-blink-landmarks">Toggle Landmark Mata</button>
      </div>
      <div class="slider-group">
        <label>EAR Threshold: <strong id="lbl-ear-thresh">0.210</strong></label>
        <input type="range" id="rng-ear-thresh" min="0.12" max="0.32" step="0.005" value="0.21" />
      </div>
    `;
    document.getElementById("btn-blink-reset").onclick = () => sendAction("reset");
    document.getElementById("btn-blink-landmarks").onclick = () => sendAction("toggle_landmarks");
    const rng = document.getElementById("rng-ear-thresh");
    rng.oninput = (e) => {
      document.getElementById("lbl-ear-thresh").textContent = parseFloat(e.target.value).toFixed(3);
    };
    rng.onchange = (e) => sendAction("set_threshold", { value: parseFloat(e.target.value) });
  } else if (mode === "mood") {
    el.shortcutBar.innerHTML = `
      <span>Shortcut: <strong>[C]</strong> Kalibrasi Netral</span>
      <span><strong>[R]</strong> Reset</span>
      <span><strong>[E]</strong> Mode Emoticon</span>
      <span><strong>[S]</strong> Screenshot</span>
    `;
    el.dynamicControls.innerHTML = `
      <div class="btn-row">
        <button class="btn btn-accent btn-sm" id="btn-mood-calib">Kalibrasi Netral (C)</button>
        <button class="btn btn-secondary btn-sm" id="btn-mood-reset">Reset (R)</button>
      </div>
      <div class="btn-row">
        <button class="btn btn-secondary btn-sm" id="btn-mood-emo">Mode Emoticon (E)</button>
        <button class="btn btn-secondary btn-sm" id="btn-mood-demo">Toggle Demo Sintetis</button>
      </div>
      <div class="btn-row">
        <button class="btn btn-primary btn-sm" id="btn-mood-shot">Screenshot (S)</button>
      </div>
      <div class="slider-group">
        <label>Jeda Transisi Mood: <strong id="lbl-mood-delay">1.50s</strong></label>
        <input type="range" id="rng-mood-delay" min="0" max="5" step="0.1" value="1.5" />
      </div>
      <div id="shot-box" class="shot-preview hidden"></div>
    `;
    document.getElementById("btn-mood-calib").onclick = () => sendAction("calibrate");
    document.getElementById("btn-mood-reset").onclick = () => sendAction("reset");
    document.getElementById("btn-mood-emo").onclick = () => sendAction("cycle_emoticon");
    document.getElementById("btn-mood-demo").onclick = () => sendAction("toggle_demo");
    document.getElementById("btn-mood-shot").onclick = () => sendAction("screenshot");
    const rng = document.getElementById("rng-mood-delay");
    rng.oninput = (e) => {
      document.getElementById("lbl-mood-delay").textContent = `${parseFloat(e.target.value).toFixed(2)}s`;
    };
    rng.onchange = (e) => sendAction("set_mood_delay", { value: parseFloat(e.target.value) });
  } else if (mode === "glasses") {
    el.glassesGuideBar.classList.remove("hidden");
    el.shortcutBar.innerHTML = `
      <span>Klik 3 titik langsung pada video untuk kalibrasi</span>
      <span>Shortcut: <strong>[C]</strong> Ganti Warna</span>
      <span><strong>[R]</strong> Kalibrasi Ulang</span>
    `;
    el.dynamicControls.innerHTML = `
      <div class="btn-row">
        <button class="btn btn-warn btn-sm" id="btn-vg-reset">Kalibrasi Ulang (R)</button>
        <button class="btn btn-primary btn-sm" id="btn-vg-color">Ganti Warna (C)</button>
      </div>
      <div class="slider-group">
        <label>Ambang Tepukan Mic: <strong id="lbl-vg-thresh">0.035</strong></label>
        <input type="range" id="rng-vg-thresh" min="0.010" max="0.100" step="0.005" value="0.035" />
      </div>
    `;
    document.getElementById("btn-vg-reset").onclick = () => sendAction("reset");
    document.getElementById("btn-vg-color").onclick = () => sendAction("cycle_color");
    const rng = document.getElementById("rng-vg-thresh");
    rng.oninput = (e) => {
      document.getElementById("lbl-vg-thresh").textContent = parseFloat(e.target.value).toFixed(3);
    };
    rng.onchange = (e) => sendAction("set_threshold", { value: parseFloat(e.target.value) });
  }
}

function applyTelemetry(data) {
  state.lastTelemetry = data;

  if (data.error) {
    el.errorBanner.textContent = data.error;
    el.errorBanner.classList.remove("hidden");
  } else {
    el.errorBanner.classList.add("hidden");
  }

  el.telemetryFps.textContent = data.fps !== undefined ? Number(data.fps).toFixed(1) : "0.0";

  if (data.feature === "winkbeat") {
    const isCalib = data.tracking_status !== "aktif";
    el.liveFeed.classList.toggle("clickable-calibration", isCalib);
    el.glassesGuideText.textContent = isCalib
      ? `Langkah ${(data.clicks_count || 0) + 1}/3: ${data.next_guide || ""}`
      : data.next_guide || "Aktif";
    el.glassesClicksPill.textContent = `${data.clicks_count || 0} / 3 Titik`;

    el.dynamicTelemetry.innerHTML = `
      <div class="stat-row"><span class="stat-label">Total Kedipan</span><span class="stat-val">${data.blink_count ?? 0}</span></div>
      <div class="stat-row"><span class="stat-label">EAR Mata</span><span class="stat-val">${(data.ear ?? 0).toFixed(4)}</span></div>
      <div class="stat-row"><span class="stat-label">Mood Aktif</span><span class="stat-val">${data.mood_label ?? "-"} (${data.emoticon_mode ?? "-"})</span></div>
      <div class="stat-row"><span class="stat-label">Kacamata</span><span class="stat-val">${data.tracking_status ?? "-"} (${data.color_name ?? "-"})</span></div>
      <div class="stat-row"><span class="stat-label">Mikrofon & Tepukan</span><span class="stat-val">${data.mic_active ? "Aktif" : "Off"} | ${data.total_claps ?? 0}x</span></div>
      <div class="stat-row"><span class="stat-label">Level Suara</span><span class="stat-val">${(data.sound_level ?? 0).toFixed(3)} / ${(data.trigger ?? 0).toFixed(3)}</span></div>
    `;

    const shotBox = document.getElementById("shot-box");
    if (shotBox && state.lastScreenshotUrl) {
      shotBox.classList.remove("hidden");
      shotBox.innerHTML = `Tersimpan: <a href="${state.lastScreenshotUrl}" target="_blank" download>Unduh Screenshot</a>`;
    }
  } else if (data.feature === "blink") {
    el.dynamicTelemetry.innerHTML = `
      <div class="stat-row"><span class="stat-label">Total Kedipan</span><span class="stat-val">${data.blink_count ?? 0}</span></div>
      <div class="stat-row"><span class="stat-label">EAR Saat Ini</span><span class="stat-val">${(data.ear ?? 0).toFixed(4)}</span></div>
      <div class="stat-row"><span class="stat-label">Jarak Kelopak</span><span class="stat-val">${(data.eyelid_dist_px ?? 0).toFixed(1)} px</span></div>
      <div class="stat-row"><span class="stat-label">Status Wajah</span><span class="stat-val">${data.face_detected ? "Terdeteksi" : "Tidak Terdeteksi"}</span></div>
      <div class="stat-row"><span class="stat-label">Status Kedip</span><span class="stat-val">${data.is_blinking ? "Tertutup" : "Terbuka"}</span></div>
    `;
  } else if (data.feature === "mood") {
    const scores = data.scores || {};
    const barsHtml = ["happy", "sad", "angry", "neutral"]
      .map((m) => {
        const pct = Math.round((scores[m] || 0) * 100);
        return `
          <div class="score-item">
            <span>${m}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
            <span>${pct}%</span>
          </div>`;
      })
      .join("");

    const calibStatus = data.calibrating
      ? `Kalibrasi ${Math.round((data.calib_progress || 0) * 100)}%`
      : data.calibrated
        ? "Terkalibrasi"
        : "Default Baseline";

    el.dynamicTelemetry.innerHTML = `
      <div class="stat-row"><span class="stat-label">Mood Aktif</span><span class="stat-val">${data.mood_label ?? "-"}</span></div>
      <div class="stat-row"><span class="stat-label">Mode Sumber</span><span class="stat-val">${data.demo_mode ? "Demo Sintetis" : "Webcam Live"}</span></div>
      <div class="stat-row"><span class="stat-label">Mode Emoticon</span><span class="stat-val">${data.emoticon_mode ?? "-"}</span></div>
      <div class="stat-row"><span class="stat-label">Kalibrasi</span><span class="stat-val">${calibStatus}</span></div>
      <div class="stat-row"><span class="stat-label">Jarak Wajah</span><span class="stat-val">${Math.round((data.distance_confidence || 0) * 100)}% (${data.distance_status || "-"})</span></div>
      <div class="score-bar-wrap">${barsHtml}</div>
    `;

    const shotBox = document.getElementById("shot-box");
    if (shotBox && state.lastScreenshotUrl) {
      shotBox.classList.remove("hidden");
      shotBox.innerHTML = `Tersimpan: <a href="${state.lastScreenshotUrl}" target="_blank" download>Unduh Screenshot</a>`;
    }
  } else if (data.feature === "glasses") {
    const isCalib = data.tracking_status !== "aktif";
    el.liveFeed.classList.toggle("clickable-calibration", isCalib);
    el.glassesGuideText.textContent = isCalib
      ? `Langkah ${(data.clicks_count || 0) + 1}/3: ${data.next_guide || ""}`
      : data.next_guide || "Aktif";
    el.glassesClicksPill.textContent = `${data.clicks_count || 0} / 3 Titik`;

    el.dynamicTelemetry.innerHTML = `
      <div class="stat-row"><span class="stat-label">Tracking</span><span class="stat-val">${data.tracking_status ?? "-"}</span></div>
      <div class="stat-row"><span class="stat-label">Warna Bingkai</span><span class="stat-val">${data.color_name ?? "-"}</span></div>
      <div class="stat-row"><span class="stat-label">Mikrofon</span><span class="stat-val">${data.mic_active ? "Aktif" : "Nonaktif"}</span></div>
      <div class="stat-row"><span class="stat-label">Total Tepukan</span><span class="stat-val">${data.total_claps ?? 0}</span></div>
      <div class="stat-row"><span class="stat-label">Level Suara</span><span class="stat-val">${(data.sound_level ?? 0).toFixed(3)} / ${(data.trigger ?? 0).toFixed(3)}</span></div>
      <div class="stat-row"><span class="stat-label">Audio Terakhir</span><span class="stat-val">${data.last_result ?? "-"}</span></div>
    `;
  }
}

el.liveFeed.addEventListener("click", (e) => {
  if (state.activeMode !== "glasses" && state.activeMode !== "winkbeat") return;
  if (state.lastTelemetry.tracking_status === "aktif") return;
  if (!el.liveFeed.naturalWidth || !el.liveFeed.naturalHeight) return;

  const rect = el.liveFeed.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;

  const scaleX = el.liveFeed.naturalWidth / rect.width;
  const scaleY = el.liveFeed.naturalHeight / rect.height;
  const x = Math.round((e.clientX - rect.left) * scaleX);
  const y = Math.round((e.clientY - rect.top) * scaleY);
  sendAction("click", { x, y });
});

document.getElementById("btn-back-home").addEventListener("click", backToHome);
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const mode = btn.getAttribute("data-mode");
    if (mode && mode !== state.activeMode) {
      await launchMode(mode, false);
    }
  });
});

document.addEventListener("keydown", (e) => {
  if (state.activeMode === "idle") return;
  if (e.target && ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;

  const key = e.key.toLowerCase();
  if (state.activeMode === "winkbeat") {
    if (key === "c") sendAction("cycle_color");
    else if (key === "r") sendAction("reset_blink");
    else if (key === "e") sendAction("cycle_emoticon");
    else if (key === "s") sendAction("screenshot");
  } else if (state.activeMode === "blink") {
    if (key === "r") sendAction("reset");
  } else if (state.activeMode === "mood") {
    if (key === "c") sendAction("calibrate");
    else if (key === "r") sendAction("reset");
    else if (key === "e") sendAction("cycle_emoticon");
    else if (key === "s") sendAction("screenshot");
  } else if (state.activeMode === "glasses") {
    if (key === "r") sendAction("reset");
    else if (key === "c") sendAction("cycle_color");
  }
});

async function init() {
  const res = await fetch("/api/features");
  const data = await res.json();
  state.features = data.features || [];
  renderHomeCards();
}

init();