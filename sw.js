const CACHE = 'tasmee-v9';
const SHELL = ['./', './index.html', './app.js', './qcore.js', './data.js', './manifest.json',
  './audio/001001.mp3','./audio/001002.mp3','./audio/001003.mp3','./audio/001004.mp3','./audio/001005.mp3','./audio/001006.mp3','./audio/001007.mp3',
  './audio/103001.mp3','./audio/103002.mp3','./audio/103003.mp3',
  './audio/108001.mp3','./audio/108002.mp3','./audio/108003.mp3',
  './audio/112001.mp3','./audio/112002.mp3','./audio/112003.mp3','./audio/112004.mp3',
  './audio/113001.mp3','./audio/113002.mp3','./audio/113003.mp3','./audio/113004.mp3','./audio/113005.mp3',
  './audio/114001.mp3','./audio/114002.mp3','./audio/114003.mp3','./audio/114004.mp3','./audio/114005.mp3','./audio/114006.mp3',
  './demo-mistake.mp3','./demo-clean.mp3'];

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
  const isDoc = req.mode === 'navigate' || (url.origin === location.origin && /\.(html|js|json)$/.test(url.pathname));
  if (isDoc) {
    // network-first so an updated app is never served stale; falls back to cache offline
    e.respondWith(fetch(req).then(resp => {
      const copy = resp.clone();
      caches.open(CACHE).then(c => c.put(req, copy)).catch(() => {});
      return resp;
    }).catch(() => caches.match(req).then(h => h || caches.match('./index.html'))));
    return;
  }
  // audio, icons, model files: cache-first
  e.respondWith(caches.match(req).then(hit => hit || fetch(req).then(resp => {
    const cacheable = resp.ok && (url.origin === location.origin || /huggingface\.co|cdn\.jsdelivr\.net/.test(url.host));
    if (cacheable) { const copy = resp.clone(); caches.open(CACHE).then(c => c.put(req, copy)).catch(() => {}); }
    return resp;
  })).catch(() => caches.match('./index.html')));
});
