const CACHE = 'tasmee-v26';
const SHELL = ['./', './index.html', './app.js', './qcore.js', './prayer.js', './manifest.json', './icon-192.png', './icon-512.png',
  './demo-mistake.mp3', './demo-clean.mp3', './data/index.json', './data/pages.json', './data/warsh/index.json', './data/warsh/pages.json', './fonts/amiri-quran.woff2', './fonts/kfgqpc-warsh.ttf'];

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', (e) => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim()));
});
self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  const isCode = req.mode === 'navigate' || (url.origin === location.origin && /\.(html|js)$/.test(url.pathname));
  if (isCode) {
    e.respondWith(fetch(req).then(resp => {
      const copy = resp.clone();
      caches.open(CACHE).then(c => c.put(req, copy)).catch(() => {});
      return resp;
    }).catch(() => caches.match(req).then(h => h || caches.match('./index.html'))));
    return;
  }
  // audio, surah text, icons, model files: cache-first (stored on the device after first use)
  e.respondWith(caches.match(req).then(hit => hit || fetch(req).then(resp => {
    const cacheable = resp.ok && (url.origin === location.origin ||
      /(^|\.)everyayah\.com$|(^|\.)quran\.com$|(^|\.)huggingface\.co$|(^|\.)jsdelivr\.net$/.test(url.host));
    if (cacheable) { const copy = resp.clone(); caches.open(CACHE).then(c => c.put(req, copy)).catch(() => {}); }
    return resp;
  })).catch(() => caches.match(req)));
});
