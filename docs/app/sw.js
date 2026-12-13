// Service Worker der Poker-KI-App.
// 1. Offline: App-Dateien, ONNX Runtime und das Modell werden auf dem Handy gespeichert.
// 2. Tempo: setzt COOP/COEP-Header, damit die KI mehrere Prozessor-Threads nutzen darf
//    (GitHub Pages kann diese Header selbst nicht setzen).

const VERSION = "v2";
const SHELL_CACHE = `poker-ki-shell-${VERSION}`;
const BIG_CACHE = "poker-ki-big"; // Modell + ONNX Runtime (gross, aendert sich selten)

const SHELL = [
  "./",
  "index.html",
  "style.css",
  "app.js",
  "detector.js",
  "poker.js",
  "manifest.webmanifest",
  "model/model.json",
  "icons/icon-192.png",
  "icons/icon-512.png",
  "icons/apple-touch-icon.png",
];

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(SHELL_CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    (async () => {
      for (const key of await caches.keys()) {
        if (key.startsWith("poker-ki-shell-") && key !== SHELL_CACHE) await caches.delete(key);
      }
      await self.clients.claim();
    })()
  );
});

// Soll die Seite fuer mehrere Threads isoliert werden? Die App legt das in "poker-ki-settings" ab
// (auf dem iPhone standardmaessig aus, weil das dort viel Speicher kostet).
let coiEnabled = !/iphone|ipad|ipod/i.test(self.navigator.userAgent);
async function refreshCoiSetting() {
  try {
    const res = await (await caches.open("poker-ki-settings")).match("coi");
    if (res) coiEnabled = (await res.text()) === "1";
  } catch { /* Standard behalten */ }
}

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  if (req.mode === "navigate") {
    event.respondWith(refreshCoiSetting().then(() => staleWhileRevalidate(req, event)));
    return;
  }

  const isBig = url.pathname.includes("/ort/") || url.pathname.endsWith(".onnx");
  event.respondWith(isBig ? cacheFirst(req, url) : staleWhileRevalidate(req, event));
});

// Grosse Dateien: einmal laden, danach immer aus dem Speicher.
async function cacheFirst(req, url) {
  const cache = await caches.open(BIG_CACHE);
  const hit = await cache.match(req);
  if (hit) return withIsolation(hit);
  const res = await fetch(req);
  if (res.ok) {
    if (url.pathname.endsWith(".onnx")) {
      // alte Modellversionen entfernen (anderer ?v=...)
      for (const k of await cache.keys()) {
        if (new URL(k.url).pathname === url.pathname && k.url !== req.url) await cache.delete(k);
      }
    }
    await cache.put(req, res.clone());
  }
  return withIsolation(res);
}

// App-Dateien: sofort aus dem Speicher, im Hintergrund aktualisieren.
async function staleWhileRevalidate(req, event) {
  const cache = await caches.open(SHELL_CACHE);
  const hit = await cache.match(req, { ignoreSearch: true });
  const update = fetch(req)
    .then(async (res) => {
      if (res.ok) await cache.put(req, res.clone());
      return res;
    })
    .catch(() => null);
  if (hit) {
    event.waitUntil(update);
    return withIsolation(hit);
  }
  const res = await update;
  if (res) return withIsolation(res);
  if (req.mode === "navigate") {
    const shell = await cache.match("index.html");
    if (shell) return withIsolation(shell);
  }
  return new Response("Offline und nicht im Speicher", { status: 504 });
}

function withIsolation(res) {
  if (!coiEnabled || !res || res.status === 0 || res.type === "opaque") return res;
  const headers = new Headers(res.headers);
  headers.set("Cross-Origin-Opener-Policy", "same-origin");
  headers.set("Cross-Origin-Embedder-Policy", "require-corp");
  headers.set("Cross-Origin-Resource-Policy", "same-origin");
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
}
