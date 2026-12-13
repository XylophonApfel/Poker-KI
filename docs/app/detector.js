// YOLO-Kartenerkennung im Browser mit ONNX Runtime Web.
// Entspricht src/app/detector.py: Letterbox-Vorverarbeitung, Konfidenzschwelle,
// Agnostic-NMS und Duplikatpruefung (jede Karte nur einmal).

import * as ort from "./ort/ort.webgpu.min.mjs";

ort.env.wasm.wasmPaths = new URL("./ort/", import.meta.url).href;

export class CardDetector {
  constructor() {
    this.session = null;
    this.backend = "";
    this.imgsz = 640;
    this.names = [];
    this.canvas = document.createElement("canvas");
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
  }

  /**
   * Laedt model.json + model.onnx.
   * opts.backend: "webgpu" oder "wasm", opts.threads: Prozessor-Threads (nur mit wasm),
   * opts.imgsz: Bildgroesse (nur wirksam, wenn das Modell mit flexibler Groesse exportiert wurde).
   * onProgress(anteil 0..1) fuer die Ladeanzeige.
   */
  async load(baseUrl, opts = {}, onProgress = () => {}) {
    const meta = await (await fetch(`${baseUrl}model.json`, { cache: "no-cache" })).json();
    this.meta = meta;
    this.names = meta.names;
    this.dynamic = !!meta.dynamic;
    this.maxImgsz = meta.imgsz;
    this.imgsz = this.dynamic && opts.imgsz ? Math.min(opts.imgsz, meta.imgsz) : meta.imgsz;

    const threads = self.crossOriginIsolated ? Math.max(1, opts.threads ?? 1) : 1;
    ort.env.wasm.numThreads = threads;
    let backend = opts.backend === "webgpu" && "gpu" in navigator ? "webgpu" : "wasm";

    let bytes = await fetchWithProgress(`${baseUrl}model.onnx?v=${encodeURIComponent(meta.version)}`, onProgress);
    try {
      this.session = await ort.InferenceSession.create(bytes, { executionProviders: [backend], graphOptimizationLevel: "all" });
    } catch (e) {
      if (backend !== "webgpu") throw e;
      console.warn("WebGPU nicht nutzbar, nehme WASM:", e);
      backend = "wasm";
      this.session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    }
    bytes = null; // Speicher freigeben, das Modell liegt jetzt in ONNX Runtime
    this.backend = backend === "webgpu" ? "WebGPU (Grafikchip)" : `WASM (Prozessor, ${threads} Thread${threads > 1 ? "s" : ""})`;
  }

  /**
   * Erkennt Karten in einem Bild/Video/Canvas.
   * Rueckgabe: { detections: [{label, conf, box:[x1,y1,x2,y2]}], duplicates: [label], ms }
   */
  async detect(source, { conf = 0.25, iou = 0.45, uniqueCards = true } = {}) {
    const t0 = performance.now();
    const srcW = source.videoWidth || source.naturalWidth || source.width;
    const srcH = source.videoHeight || source.naturalHeight || source.height;
    const s = this.imgsz;

    // Letterbox: Seitenverhaeltnis behalten, Rand grau (114) wie bei Ultralytics
    const scale = Math.min(s / srcW, s / srcH);
    const w = Math.round(srcW * scale);
    const h = Math.round(srcH * scale);
    const padX = Math.floor((s - w) / 2);
    const padY = Math.floor((s - h) / 2);
    this.canvas.width = s;
    this.canvas.height = s;
    this.ctx.fillStyle = "rgb(114,114,114)";
    this.ctx.fillRect(0, 0, s, s);
    this.ctx.drawImage(source, 0, 0, srcW, srcH, padX, padY, w, h);
    const { data } = this.ctx.getImageData(0, 0, s, s);

    const area = s * s;
    if (!this.input || this.input.length !== 3 * area) this.input = new Float32Array(3 * area);
    const input = this.input; // wiederverwenden statt jedes Mal neu anlegen (spart Speicher)
    for (let i = 0, p = 0; i < area; i++, p += 4) {
      input[i] = data[p] / 255;
      input[i + area] = data[p + 1] / 255;
      input[i + 2 * area] = data[p + 2] / 255;
    }

    const feeds = { [this.session.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, s, s]) };
    const results = await this.session.run(feeds);
    const out = results[this.session.outputNames[0]];
    const [, channels, n] = out.dims; // [1, 4 + Klassen, Anzahl Vorschlaege]
    const o = out.data;
    const nc = channels - 4;

    // Kandidaten ueber der Schwelle sammeln
    const cand = [];
    for (let i = 0; i < n; i++) {
      let best = 0;
      let cls = -1;
      for (let c = 0; c < nc; c++) {
        const v = o[(4 + c) * n + i];
        if (v > best) {
          best = v;
          cls = c;
        }
      }
      if (best < conf) continue;
      const cx = o[i], cy = o[n + i], bw = o[2 * n + i], bh = o[3 * n + i];
      cand.push({
        cls,
        conf: best,
        box: [
          (cx - bw / 2 - padX) / scale,
          (cy - bh / 2 - padY) / scale,
          (cx + bw / 2 - padX) / scale,
          (cy + bh / 2 - padY) / scale,
        ],
      });
    }
    out.dispose?.();

    // Agnostic-NMS: ueberlappende Boxen unabhaengig von der Klasse zusammenfassen
    cand.sort((a, b) => b.conf - a.conf);
    const kept = [];
    for (const c of cand) {
      if (kept.every((k) => boxIoU(k.box, c.box) <= iou)) kept.push(c);
      if (kept.length >= 300) break;
    }

    const all = kept.map((k) => ({
      label: this.names[k.cls] ?? String(k.cls),
      conf: k.conf,
      box: k.box.map((v, j) => Math.round(Math.max(0, Math.min(v, j % 2 ? srcH : srcW)))),
    }));

    // Duplikatpruefung: dieselbe Karte darf nur einmal vorkommen
    const seen = new Set();
    const duplicates = [];
    const filtered = [];
    for (const d of all) {
      if (seen.has(d.label)) {
        if (!duplicates.includes(d.label)) duplicates.push(d.label);
      } else {
        seen.add(d.label);
        filtered.push(d);
      }
    }
    return { detections: uniqueCards ? filtered : all, duplicates, ms: performance.now() - t0 };
  }
}

function boxIoU(a, b) {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy;
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}

async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Modell nicht gefunden (${res.status}). Wurde export_onnx.py ausgeführt?`);
  const total = Number(res.headers.get("content-length")) || 0;
  if (!res.body || !total) {
    const buf = new Uint8Array(await res.arrayBuffer());
    onProgress(1);
    return buf;
  }
  const reader = res.body.getReader();
  const buf = new Uint8Array(total);
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (received + value.length > buf.length) {
      // Server hat komprimiert ausgeliefert: content-length passt nicht, dann einfach anhaengen
      const bigger = new Uint8Array(Math.max(buf.length * 2, received + value.length));
      bigger.set(buf.subarray(0, received));
      return finishGrow(reader, bigger, received, value, onProgress);
    }
    buf.set(value, received);
    received += value.length;
    onProgress(Math.min(1, received / total));
  }
  onProgress(1);
  return received === total ? buf : buf.subarray(0, received);
}

async function finishGrow(reader, buf, received, first, onProgress) {
  let chunk = first;
  for (;;) {
    if (received + chunk.length > buf.length) {
      const bigger = new Uint8Array(Math.max(buf.length * 2, received + chunk.length));
      bigger.set(buf.subarray(0, received));
      buf = bigger;
    }
    buf.set(chunk, received);
    received += chunk.length;
    const { done, value } = await reader.read();
    if (done) break;
    chunk = value;
  }
  onProgress(1);
  return buf.subarray(0, received);
}
