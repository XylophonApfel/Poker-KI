// Poker-KI Handy-App: Kamera/Foto -> YOLO-Erkennung im Browser -> Pokerhand.
import { CardDetector } from "./detector.js";
import { groupAndEvaluate, cardSymbol, formatCard, isRed, parseCard } from "./poker.js";

const $ = (id) => document.getElementById(id);
const video = $("video");
const view = $("view");
const vctx = view.getContext("2d");
const still = document.createElement("canvas"); // eingefrorenes Foto
const MAX_STILL = 1920; // groessere Fotos werden verkleinert (spart Speicher, Modell rechnet eh mit imgsz)

const detector = new CardDetector();
const state = {
  mode: "idle", // idle | camera | still
  live: false,
  busy: false,
  conf: 0.25,
  last: null, // letzte Auswertung {detections, duplicates, ms, analysis}
  stream: null,
};

// ---------- Rechen-Modi ----------
// Von schnell bis sparsam. Stuerzt die Seite ab (z. B. Speicher voll auf dem iPhone),
// merkt sich die App das und nimmt beim naechsten Start automatisch den naechst sparsameren Modus.
const MODES = [
  { name: "Schnell (Grafikchip, WebGPU)", backend: "webgpu", threads: 4, coi: true },
  { name: "Normal (Prozessor, mehrere Threads)", backend: "wasm", threads: 4, coi: true },
  { name: "Sparsam (Prozessor, 1 Thread)", backend: "wasm", threads: 1, coi: false },
  { name: "Sehr sparsam (1 Thread, kleines Bild)", backend: "wasm", threads: 1, coi: false, imgsz: 640 },
];
const IS_IOS = /iphone|ipad|ipod/i.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
const DEFAULT_MODE = IS_IOS ? 2 : "gpu" in navigator ? 0 : 1;
const store = {
  get: (k, d) => { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set: (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* egal */ } },
  del: (k) => { try { localStorage.removeItem(k); } catch { /* egal */ } },
};
let modeIndex = store.get("pk-mode", DEFAULT_MODE);

/** Vor riskanten Schritten merken, was gerade passiert. Kommt die App nach einem Absturz
 *  wieder, steht der Eintrag noch da. */
const markRisky = () => store.set("pk-pending", modeIndex);
const clearRisky = () => store.del("pk-pending");

// Normales Schliessen/Wechseln ist kein Absturz
addEventListener("pagehide", clearRisky);

function checkPreviousCrash() {
  const pending = store.get("pk-pending", null);
  if (pending === null) return;
  clearRisky();
  if (pending < MODES.length - 1) {
    modeIndex = Math.max(modeIndex, pending + 1);
    store.set("pk-mode", modeIndex);
    store.set("pk-note", `Die App ist beim letzten Mal abgestürzt (wahrscheinlich zu wenig Speicher). Sie nutzt jetzt den Modus „${MODES[modeIndex].name}“.`);
  } else {
    store.set("pk-note", "Die App ist auch im sparsamsten Modus abgestürzt. Schließe andere Apps/Tabs und versuche es erneut.");
  }
}

// ---------- Start ----------
boot();

async function boot() {
  checkPreviousCrash();
  const mode = MODES[modeIndex];
  await ensureServiceWorker(mode.coi);
  setStatus("Startet …");
  const imgsz = mode.imgsz ?? store.get("pk-imgsz", IS_IOS ? 960 : null);
  try {
    await detector.load(new URL("./model/", location.href).href, { backend: mode.backend, threads: mode.threads, imgsz }, (p) => {
      $("bar-fill").style.width = `${Math.round(p * 100)}%`;
      $("loader-text").textContent = p < 1 ? `Modell wird geladen … ${Math.round(p * 100)} %` : "Modell wird vorbereitet …";
      if (p >= 1) markRisky(); // Download fertig, jetzt kommt der speicherintensive Teil
    });
  } catch (e) {
    clearRisky();
    console.error(e);
    $("loader-text").innerHTML = `<span class="error">Modell konnte nicht geladen werden.</span>`;
    $("loader-hint").textContent = String(e.message || e);
    setStatus("Fehler");
    setupSettings();
    return;
  }
  clearRisky();
  $("loader").hidden = true;
  const m = detector.meta;
  $("model-info").textContent = `Modell: ${m.title || "best.onnx"} · ${detector.imgsz}px · ${detector.names.length} Klassen · ${detector.backend}`;
  const note = store.get("pk-note", "");
  if (note) {
    $("result").innerHTML = `<p class="warn">${note}</p>`;
    store.del("pk-note");
  }
  updateOfflineStatus();
  setupInstallHint();
  setupSettings();
}

function setupSettings() {
  const sel = $("set-mode");
  sel.innerHTML = MODES.map((m, i) => `<option value="${i}" ${i === modeIndex ? "selected" : ""}>${m.name}</option>`).join("");
  const sizeSel = $("set-size");
  if (detector.dynamic) {
    const sizes = [640, 960, 1280, 1600].filter((v) => v <= detector.maxImgsz);
    if (!sizes.includes(detector.maxImgsz)) sizes.push(detector.maxImgsz);
    sizeSel.innerHTML = sizes.map((v) => `<option value="${v}" ${v === detector.imgsz ? "selected" : ""}>${v} px${v === detector.maxImgsz ? " (wie im Training)" : ""}</option>`).join("");
    $("size-row").hidden = false;
  }
  $("set-apply").onclick = () => {
    store.set("pk-mode", Number(sel.value));
    if (detector.dynamic) store.set("pk-imgsz", Number(sizeSel.value));
    sessionStorage.removeItem("sw-reloaded");
    location.reload();
  };
}

function setStatus(text) {
  $("status").textContent = text;
}

async function updateOfflineStatus() {
  let offline = false;
  try {
    offline = !!navigator.serviceWorker?.controller && (await caches.keys()).length > 0;
  } catch { /* egal */ }
  setStatus(`${detector.backend.split(" ")[0]} · ${offline ? "offline bereit ✓" : "nur online"}`);
}

/** Service Worker registrieren und ihm sagen, ob er die Seite fuer mehrere Threads
 *  isolieren soll (COOP/COEP). Wenn sich dadurch etwas aendert, einmal neu laden. */
async function ensureServiceWorker(wantCoi) {
  if (!("serviceWorker" in navigator) || !window.isSecureContext) return;
  try {
    const cache = await caches.open("poker-ki-settings");
    await cache.put("coi", new Response(wantCoi ? "1" : "0"));
  } catch { /* egal */ }
  try {
    await navigator.serviceWorker.register("sw.js");
  } catch (e) {
    console.warn("Service Worker nicht registriert:", e);
    return;
  }
  const reloadOnce = () => {
    if (sessionStorage.getItem("sw-reloaded")) return false; // nie in einer Schleife neu laden
    sessionStorage.setItem("sw-reloaded", "1");
    location.reload();
    return true;
  };
  if (navigator.serviceWorker.controller) {
    if (!!self.crossOriginIsolated !== !!wantCoi && reloadOnce()) await new Promise(() => {});
    return;
  }
  await new Promise((resolve) => {
    const t = setTimeout(resolve, 4000);
    navigator.serviceWorker.addEventListener("controllerchange", () => {
      clearTimeout(t);
      if (!reloadOnce()) resolve();
    });
  });
}

// ---------- Kamera ----------
$("btn-camera").addEventListener("click", async () => {
  if (state.mode === "camera") {
    stopCamera();
    state.mode = state.last && still.width ? "still" : "idle";
    render();
    return;
  }
  await startCamera();
});

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    alertBox("Dieser Browser erlaubt keinen Kamerazugriff. Nutze „Bild wählen“.");
    return;
  }
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 } },
      audio: false,
    });
  } catch (e) {
    alertBox("Kamera nicht verfügbar oder Zugriff verweigert. Erlaube die Kamera in den Browser-Einstellungen.");
    return;
  }
  video.srcObject = state.stream;
  await video.play();
  state.mode = "camera";
  state.last = null;
  $("placeholder").hidden = true;
  $("btn-camera").textContent = "⏹ Kamera aus";
  $("btn-shot").disabled = false;
  $("btn-shot").textContent = "Foto auswerten";
  requestAnimationFrame(cameraLoop);
  if (state.live) liveLoop();
}

function stopCamera() {
  state.stream?.getTracks().forEach((t) => t.stop());
  state.stream = null;
  video.srcObject = null;
  $("btn-camera").textContent = "📷 Kamera";
  $("btn-shot").disabled = true;
}

function cameraLoop() {
  if (state.mode !== "camera") return;
  if (video.videoWidth) {
    sizeView(video.videoWidth, video.videoHeight);
    vctx.drawImage(video, 0, 0);
    if (state.live && state.last) drawBoxes(state.last);
  }
  requestAnimationFrame(cameraLoop);
}

async function liveLoop() {
  while (state.live && state.mode === "camera") {
    if (!video.videoWidth) {
      await sleep(100);
      continue;
    }
    await analyze(video, false);
    await sleep(30); // kurz Luft fuer die Anzeige lassen
  }
}

// ---------- Foto ----------
$("btn-shot").addEventListener("click", async () => {
  if (state.mode === "still" && state.stream) {
    // zurueck zur Kamera
    state.mode = "camera";
    state.last = null;
    $("btn-shot").textContent = "Foto auswerten";
    requestAnimationFrame(cameraLoop);
    if (state.live) liveLoop();
    return;
  }
  if (state.mode !== "camera" || !video.videoWidth) return;
  captureStill(video, video.videoWidth, video.videoHeight);
  state.mode = "still";
  $("btn-shot").textContent = "↩ Neues Foto";
  await analyze(still, true);
});

$("file").addEventListener("change", async (ev) => {
  const file = ev.target.files?.[0];
  ev.target.value = "";
  if (!file) return;
  let img;
  try {
    img = await createImageBitmap(file, { imageOrientation: "from-image" });
  } catch {
    alertBox("Das Bild konnte nicht geöffnet werden (Format nicht unterstützt?).");
    return;
  }
  captureStill(img, img.width, img.height);
  img.close?.();
  state.mode = "still";
  $("placeholder").hidden = true;
  if (state.stream) $("btn-shot").textContent = "↩ Neues Foto";
  await analyze(still, true);
});

function captureStill(src, w, h) {
  const k = Math.min(1, MAX_STILL / Math.max(w, h));
  still.width = Math.round(w * k);
  still.height = Math.round(h * k);
  still.getContext("2d").drawImage(src, 0, 0, still.width, still.height);
}

// ---------- Einstellungen ----------
$("conf").addEventListener("input", (e) => {
  state.conf = Number(e.target.value);
  $("conf-val").textContent = `${Math.round(state.conf * 100)} %`;
});
$("conf").addEventListener("change", () => {
  if (state.mode === "still") analyze(still, true);
});
$("live").addEventListener("change", (e) => {
  state.live = e.target.checked;
  if (state.live && state.mode === "camera") liveLoop();
  if (!state.live && state.mode === "camera") {
    state.last = null;
    showResult(null);
  }
});

// ---------- Auswertung ----------
async function analyze(source, showBusy) {
  if (state.busy || !detector.session) return;
  state.busy = true;
  if (showBusy) $("busy").hidden = false;
  await sleep(16); // Anzeige von "KI rechnet" zulassen
  try {
    markRisky();
    const res = await detector.detect(source, { conf: state.conf });
    clearRisky();
    res.analysis = groupAndEvaluate(res.detections);
    // Bei Live-Ansicht nur uebernehmen, wenn noch Kamera aktiv ist
    if (source === still || state.mode === "camera") {
      state.last = res;
      showResult(res);
      if (source === still) render();
    }
  } catch (e) {
    clearRisky();
    console.error(e);
    alertBox(`Fehler bei der Erkennung: ${e.message || e}`);
    if (MODES[modeIndex].backend === "webgpu") {
      // WebGPU klappt auf diesem Geraet nicht: dauerhaft auf Prozessor wechseln
      store.set("pk-mode", 1);
      alertBox("Der Grafikchip-Modus funktioniert auf diesem Gerät nicht. Die App lädt neu im Prozessor-Modus …");
      sessionStorage.removeItem("sw-reloaded");
      setTimeout(() => location.reload(), 1500);
    }
  } finally {
    state.busy = false;
    $("busy").hidden = true;
  }
}

function render() {
  if (state.mode === "still") {
    sizeView(still.width, still.height);
    vctx.drawImage(still, 0, 0);
    if (state.last) drawBoxes(state.last);
  } else if (state.mode === "idle") {
    $("placeholder").hidden = false;
    vctx.clearRect(0, 0, view.width, view.height);
  }
}

function sizeView(w, h) {
  if (view.width !== w || view.height !== h) {
    view.width = w;
    view.height = h;
  }
}

const GROUP_COLORS = ["#4fc3f7", "#ff8a65", "#ba68c8", "#81c784", "#f06292", "#fff176"];

function drawBoxes(res) {
  const a = res.analysis;
  const colorOf = new Map();
  if (a?.board) a.board.detections.forEach((d) => colorOf.set(d, "#f5c542"));
  a?.players.forEach((p, i) => p.detections.forEach((d) => colorOf.set(d, GROUP_COLORS[i % GROUP_COLORS.length])));

  const lw = Math.max(2, Math.round(Math.max(view.width, view.height) / 300));
  const fs = Math.max(14, Math.round(Math.max(view.width, view.height) / 45));
  vctx.font = `bold ${fs}px system-ui, sans-serif`;
  vctx.textBaseline = "top";
  for (const d of res.detections) {
    const [x1, y1, x2, y2] = d.box;
    const c = colorOf.get(d) || "#ffffff";
    vctx.strokeStyle = c;
    vctx.lineWidth = lw;
    vctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const text = `${parseCard(d.label) ? cardSymbol(d.label) : d.label} ${Math.round(d.conf * 100)}%`;
    const tw = vctx.measureText(text).width + 8;
    const ty = y1 - fs - 6 >= 0 ? y1 - fs - 6 : y1;
    vctx.fillStyle = c;
    vctx.fillRect(x1, ty, tw, fs + 6);
    vctx.fillStyle = "#111";
    vctx.fillText(text, x1 + 4, ty + 3);
  }

  // Gruppenrahmen fuer Board und Spieler
  const frame = (box, color, label) => {
    const pad = lw * 4;
    vctx.setLineDash([lw * 4, lw * 3]);
    vctx.strokeStyle = color;
    vctx.strokeRect(box[0] - pad, box[1] - pad, box[2] - box[0] + 2 * pad, box[3] - box[1] + 2 * pad);
    vctx.setLineDash([]);
    vctx.fillStyle = color;
    vctx.fillText(label, box[0] - pad, box[3] + pad + 4);
  };
  if (a?.board) frame(a.board.box, "#f5c542", "Board");
  a?.players.forEach((p, i) => frame(p.box, GROUP_COLORS[i % GROUP_COLORS.length], p.name));
}

function cardChips(dets) {
  return `<div class="cards">${dets
    .map((d) => `<span class="pc ${isRed(d.label) ? "red" : ""}" title="${formatCard(d.label)}">${cardSymbol(d.label)}<small>${Math.round(d.conf * 100)} %</small></span>`)
    .join("")}</div>`;
}

function showResult(res) {
  const el = $("result");
  if (!res) {
    el.innerHTML = `<p class="muted">Noch keine Auswertung.</p>`;
    return;
  }
  const a = res.analysis;
  const nCards = res.detections.filter((d) => parseCard(d.label)).length;
  const timing = `<p class="muted">${nCards} Karte(n) · ${(res.ms / 1000).toFixed(1)} s Rechenzeit</p>`;
  if (!res.detections.length) {
    el.innerHTML = `<h2>Keine Karte erkannt</h2><p class="muted">Tipp: näher ran, gutes Licht, Karten flach hinlegen oder die Mindest-Sicherheit senken.</p>${timing}`;
    return;
  }
  let html = "";
  if (a.overall) html += `<h2>Beste Hand aus allen Karten</h2><div class="hand">${a.overall.hand}</div>`;
  html += `<div class="group-title">Spielphase: <b>${a.phase}</b></div>`;
  if (a.board) html += `<div class="group"><div class="group-title">Board</div>${cardChips(a.board.detections)}</div>`;
  for (const p of a.players) {
    html += `<div class="group"><div class="group-title">${p.name}: <b>${p.hand}</b></div>${cardChips(p.detections)}</div>`;
  }
  const rest = a.other.flatMap((o) => o.detections);
  if (rest.length) html += `<div class="group"><div class="group-title">Weitere Karten</div>${cardChips(rest)}</div>`;
  const unknown = res.detections.filter((d) => !parseCard(d.label));
  if (unknown.length) html += `<div class="group"><div class="group-title">Andere Objekte</div>${unknown.map((d) => d.label).join(", ")}</div>`;
  if (res.duplicates.length) {
    html += `<p class="warn">⚠ Doppelt erkannt (nur sicherste behalten): ${res.duplicates.map(formatCard).join(", ")}</p>`;
  }
  el.innerHTML = html + timing;
}

function alertBox(msg) {
  $("result").innerHTML = `<p class="error">${msg}</p>`;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------- Installationshinweis ----------
let installEvent = null;
window.addEventListener("beforeinstallprompt", (e) => {
  e.preventDefault();
  installEvent = e;
  setupInstallHint();
});

function setupInstallHint() {
  const box = $("install");
  const standalone = matchMedia("(display-mode: standalone)").matches || navigator.standalone;
  if (standalone) {
    box.hidden = true;
    return;
  }
  const ios = /iphone|ipad|ipod/i.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  if (installEvent) {
    box.innerHTML = `<b>Als App installieren</b><br>Dann startet Poker-KI wie eine normale App vom Startbildschirm.<br><button class="btn primary" id="btn-install">App installieren</button>`;
    $("btn-install").onclick = async () => {
      installEvent.prompt();
      await installEvent.userChoice;
      installEvent = null;
      box.hidden = true;
    };
  } else if (ios) {
    box.innerHTML = `<b>Als App installieren (iPhone/iPad)</b><br>In Safari unten auf <b>Teilen</b> (Quadrat mit Pfeil) tippen, dann <b>„Zum Home-Bildschirm“</b>.`;
  } else {
    box.innerHTML = `<b>Als App installieren</b><br>Im Browser-Menü (⋮) <b>„App installieren“</b> oder <b>„Zum Startbildschirm hinzufügen“</b> wählen.`;
  }
  box.hidden = false;
}
