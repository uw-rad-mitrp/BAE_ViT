// Service worker. Three jobs, all same-origin only:
//  1. Security headers. Static hosts such as GitHub Pages cannot set response headers, so they are added
//     here: COOP + COEP make the page cross-origin isolated (which unlocks WebAssembly threads), and the
//     Content-Security-Policy also reaches worker scripts, which a <meta> policy does not cover.
//  2. Offline use: the app shell is cached and served when the network is unavailable.
//  3. Nothing else. Requests to other origins are never touched, and the page makes none.
//
// Freshness: network first, cache only as a fallback, so a deploy is picked up on the next load.
// The model weights are content-addressed and cached by js/worker.js, not here.

const CACHE = "baevit-shell-v1";

// Keep in sync with the <meta http-equiv="Content-Security-Policy"> in index.html and with _headers.
const CSP = [
  "default-src 'none'",
  "script-src 'self' 'wasm-unsafe-eval'",
  "worker-src 'self' blob:",
  "connect-src 'self'",
  "img-src 'self'",
  "style-src 'self'",
  "manifest-src 'self'",
  "base-uri 'none'",
  "form-action 'none'",
  "frame-ancestors 'none'",
  "require-trusted-types-for 'script'",
  "trusted-types baevit default",
].join("; ");

const HEADERS = {
  "Content-Security-Policy": CSP,
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
  "Cross-Origin-Resource-Policy": "same-origin",
  "X-Content-Type-Options": "nosniff",
  "Referrer-Policy": "no-referrer",
  "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
};

self.addEventListener("install", () => self.skipWaiting());

self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    for (const key of await caches.keys()) {
      if (key.startsWith("baevit-shell-") && key !== CACHE) await caches.delete(key);
    }
    await self.clients.claim();
  })());
});

function withHeaders(response) {
  if (response.type !== "basic") return response;
  const headers = new Headers(response.headers);
  for (const [name, value] of Object.entries(HEADERS)) headers.set(name, value);
  const nullBody = [101, 204, 205, 304].includes(response.status);
  return new Response(nullBody ? null : response.body, { status: response.status, statusText: response.statusText, headers });
}

async function respond(event) {
  const { request } = event;
  const isWeights = /\/model\/weights-[0-9a-f]+\.bin$/.test(new URL(request.url).pathname);
  try {
    const response = await fetch(request);
    if (response.ok && response.type === "basic" && !isWeights) {
      const copy = response.clone();
      event.waitUntil(caches.open(CACHE).then((cache) => cache.put(request, copy)).catch(() => {}));
    }
    return withHeaders(response);
  } catch (error) {
    const cached = await caches.match(request, { cacheName: CACHE, ignoreSearch: request.mode === "navigate" });
    if (cached) return withHeaders(cached);
    throw error;
  }
}

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET" || new URL(request.url).origin !== self.location.origin) return;
  event.respondWith(respond(event));
});
