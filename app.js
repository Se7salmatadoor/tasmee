import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.4.0/dist/transformers.min.js';
import { norm, alignWords } from './qcore.js';

env.allowLocalModels = false;
env.useBrowserCache = true;

const MODEL_ID = 'emadjumaah/mishkat-whisper-tiny-ar-quran-onnx';
const DEMOS = { '1:2': 'demo-mistake.mp3', '112:1': 'demo-clean.mp3' };
const AR = ['٠','١','٢','٣','٤','٥','٦','٧','٨','٩'];
const ar = (n) => String(n).split('').map(d => AR[+d] ?? d).join('');
const KEY_PROG = 'tasmee.progress.v2';
const KEY_DAY  = 'tasmee.today.v2';

const $ = (s) => document.querySelector(s);
const el = {
  home: $('#home'), practice: $('#practice'), surahList: $('#surahList'),
  loadbar: $('#loadbar'), loadTxt: $('#loadTxt'), loadProg: $('#loadProg'),
  streak: $('#todayCount'), demoBtn: $('#demoBtn'), startBtn: $('#startBtn'),
  backBtn: $('#backBtn'), hideBtn: $('#hideBtn'), pSurah: $('#pSurah'), pCount: $('#pCount'),
  pBar: $('#pBar'), ayahText: $('#ayahText'), listenBtn: $('#listenBtn'), retryBtn: $('#retryBtn'),
  resultSlot: $('#resultSlot'), micBtn: $('#micBtn'), micHint: $('#micHint'),
  noticeHome: $('#noticeHome'), noticePractice: $('#noticePractice'),
};

const state = { asr: null, ready: false, surah: 0, idx: 0, busy: false, rec: null, hidden: false, attempts: {} };

/* ---------------- storage ---------------- */
function loadJSON(k, d) { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } }
function saveJSON(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch {} }
let progress = loadJSON(KEY_PROG, {});
let today = loadJSON(KEY_DAY, { date: '', count: 0, words: 0 });

function todayKey() { const d = new Date(); return d.getFullYear() + '-' + (d.getMonth() + 1) + '-' + d.getDate(); }
function bumpToday(words) {
  if (today.date !== todayKey()) today = { date: todayKey(), count: 0, words: 0 };
  today.count += 1; today.words += words || 0;
  saveJSON(KEY_DAY, today); renderToday();
}
function renderToday() {
  if (today.date !== todayKey()) today = { date: todayKey(), count: 0, words: 0 };
  el.streak.textContent = ar(today.count);
}

/* ---------------- model ---------------- */
async function loadModel() {
  const seen = {};
  try {
    state.asr = await pipeline('automatic-speech-recognition', MODEL_ID, {
      dtype: 'int8', device: 'wasm',
      progress_callback: (p) => {
        if (p && p.status === 'progress' && p.total) {
          seen[p.file] = Math.min(1, p.loaded / p.total);
          const avg = Object.values(seen).reduce((a, b) => a + b, 0) / Object.keys(seen).length;
          el.loadProg.style.width = Math.round(avg * 100) + '%';
          el.loadTxt.textContent = 'بنحمّل نموذج السماع — ' + Math.round(avg * 100) + '%';
        }
      },
    });
    state.ready = true;
    el.loadbar.classList.remove('show');
    toast('النموذج جاهز. اضغط المايك واقرأ.');
  } catch (e) {
    console.error(e);
    el.loadTxt.textContent = 'مش عارفين نحمّل النموذج. اتأكد من الإنترنت وحدّث الصفحة.';
  }
}

/* ---------------- home ---------------- */
function passedCount(s) { return s.ayahs.filter(a => (progress[a.key] || {}).state === 'clean').length; }

function renderHome() {
  el.surahList.innerHTML = '';
  for (const s of window.SURAHS) {
    const passed = passedCount(s), total = s.ayahs.length, pct = passed / total;
    const card = document.createElement('button');
    card.className = 'surah' + (passed === total ? ' done' : '');
    const C = 2 * Math.PI * 18;
    card.innerHTML =
      '<span class="ring">' +
        '<svg viewBox="0 0 44 44"><circle cx="22" cy="22" r="18" fill="none" stroke="#e7ecdf" stroke-width="4"/>' +
        '<circle cx="22" cy="22" r="18" fill="none" stroke="#c8a24a" stroke-width="4" stroke-linecap="round" ' +
        'stroke-dasharray="' + C.toFixed(1) + '" stroke-dashoffset="' + (C * (1 - pct)).toFixed(1) + '"/></svg>' +
        '<span class="num">' + ar(passed) + '/' + ar(total) + '</span></span>' +
      '<span class="meta"><h3>' + s.name + '</h3><span>' + ar(total) + ' آيات' +
        (passed === total ? ' · خلصتها' : passed ? ' · فاضل ' + ar(total - passed) : ' · لسه ما بدأتش') + '</span></span>' +
      '<span class="go"><svg viewBox="0 0 24 24"><path d="M14.7 5.3 8 12l6.7 6.7 1.4-1.4L10.8 12l5.3-5.3z"/></svg></span>';
    card.onclick = () => openPractice(s.num, nextIndex(s));
    el.surahList.appendChild(card);
  }
  renderToday();
}

function nextIndex(s) {
  const i = s.ayahs.findIndex(a => (progress[a.key] || {}).state !== 'clean');
  return i < 0 ? 0 : i;
}
function surahByNum(n) { return window.SURAHS.find(s => s.num === n); }

/* ---------------- practice ---------------- */
function show(view) {
  el.home.hidden = view !== 'home';
  el.practice.hidden = view !== 'practice';
  window.scrollTo(0, 0);
}

function openPractice(surahNum, idx) {
  state.surah = surahNum; state.idx = Math.max(0, Math.min(idx, surahByNum(surahNum).ayahs.length - 1));
  show('practice');
  renderAyah();
}

function currentAyah() { return surahByNum(state.surah).ayahs[state.idx]; }

function renderAyah() {
  const s = surahByNum(state.surah), a = currentAyah();
  el.pSurah.textContent = s.name;
  el.pCount.textContent = 'آية ' + ar(state.idx + 1) + ' من ' + ar(s.ayahs.length);
  el.pBar.style.width = ((state.idx) / s.ayahs.length * 100) + '%';
  el.resultSlot.innerHTML = '';
  el.retryBtn.hidden = true;
  el.micBtn.style.display = '';
  const tools = document.querySelector('.ayah-tools'); if (tools) tools.hidden = false;
  el.hideBtn.hidden = false;
  el.ayahText.classList.toggle('blur', state.hidden);
  el.ayahText.innerHTML = '';
  a.words.forEach((w, i) => {
    const sp = document.createElement('span');
    sp.className = 'w'; sp.dataset.i = i; sp.textContent = w;
    el.ayahText.appendChild(sp);
    el.ayahText.appendChild(document.createTextNode(' '));
  });
  setMicIdle();
}

function setMicIdle() {
  el.micBtn.classList.remove('live', 'busy');
  el.micHint.innerHTML = state.hidden ? 'الآية مخفية — اقرأ من حفظك' : 'اضغط واقرأ الآية';
}

/* ---------------- audio ---------------- */
async function pcmFromBlob(blob) {
  const ab = await blob.arrayBuffer();
  const AC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  const ctx = new AC(1, 16000, 16000);
  const buf = await ctx.decodeAudioData(ab.slice(0));
  const n = buf.length, ch = buf.numberOfChannels, out = new Float32Array(n);
  for (let c = 0; c < ch; c++) { const d = buf.getChannelData(c); for (let i = 0; i < n; i++) out[i] += d[i] / ch; }
  return cleanPcm(out);
}
function cleanPcm(x) {
  let peak = 0;
  for (let i = 0; i < x.length; i++) { const v = Math.abs(x[i]); if (v > peak) peak = v; }
  if (peak > 0.0001) for (let i = 0; i < x.length; i++) x[i] = x[i] / peak * 0.92;
  const th = 0.02; let s = 0, e = x.length - 1;
  while (s < x.length && Math.abs(x[s]) < th) s++;
  while (e > s && Math.abs(x[e]) < th) e--;
  const pad = 1600;
  return x.slice(Math.max(0, s - pad), Math.min(x.length - 1, e + pad) + 1);
}

/* ---------------- recording ---------------- */
async function toggleMic() {
  if (state.rec) { state.rec.stop(); return; }
  if (!state.ready) { toast('النموذج لسه بيحمّل، لحظة.'); return; }
  if (state.busy) return;
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
  } catch (e) {
    toast('محتاج إذن المايك. اسمح بالمايك من إعدادات المتصفح، أو جرّب «مثال».', 6000);
    return;
  }
  let mime = '';
  for (const m of ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4']) {
    if (window.MediaRecorder && MediaRecorder.isTypeSupported(m)) { mime = m; break; }
  }
  let mr;
  try { mr = mime ? new MediaRecorder(stream, { mimeType: mime }) : new MediaRecorder(stream); }
  catch { stream.getTracks().forEach(t => t.stop()); toast('المتصفح مش داعم التسجيل.'); return; }

  const chunks = [];
  mr.ondataavailable = (ev) => { if (ev.data && ev.data.size) chunks.push(ev.data); };
  const t0 = Date.now();
  el.micBtn.classList.add('live');
  const tick = setInterval(() => {
    el.micHint.innerHTML = '<span class="timer">● ' + ar(Math.floor((Date.now() - t0) / 1000)) + 'ث</span> — اضغط للإيقاف';
    if (Date.now() - t0 > 45000) stop();
  }, 400);

  function stop() {
    clearInterval(tick);
    try { if (mr.state !== 'inactive') mr.stop(); } catch {}
    stream.getTracks().forEach(t => t.stop());
    state.rec = null;
    el.micBtn.classList.remove('live');
  }
  state.rec = { stop };

  mr.onstop = async () => {
    el.micBtn.classList.remove('live');
    el.micBtn.classList.add('busy');
    el.micHint.textContent = 'بنحلّل تلاوتك…';
    const blob = new Blob(chunks, { type: mime || 'audio/webm' });
    if (blob.size < 800) { el.micBtn.classList.remove('busy'); setMicIdle(); toast('التسجيل قصير جدًا، جرّب تاني.'); return; }
    try {
      const pcm = await pcmFromBlob(blob);
      await analyze(pcm);
    } catch (e) {
      console.error(e);
      el.micBtn.classList.remove('busy'); setMicIdle();
      toast('حصلت مشكلة في التحليل. جرّب تسجل تاني.');
    }
  };
  mr.start();
}

/* ---------------- analysis ---------------- */
async function analyze(pcm) {
  const a = currentAyah();
  state.busy = true;
  let out;
  try { out = await state.asr(pcm, { language: 'ar', task: 'transcribe' }); }
  finally { state.busy = false; }
  const hypRaw = (out && out.text) ? out.text.trim() : '';
  const hyp = norm(hypRaw);
  const hypWords = hyp ? hyp.split(' ').filter(Boolean) : [];
  const al = alignWords(a.words.map(w => norm(w)), hypWords);
  el.micBtn.classList.remove('busy');
  el.ayahText.classList.remove('blur');
  paintWords(al);
  const bad = [];
  al.words.forEach((w, i) => { if (w.status === 'wrong' || w.status === 'missing') bad.push({ i, w, ref: a.words[i] }); });
  const close = [];
  al.words.forEach((w, i) => { if (w.status === 'close') close.push({ i, w, ref: a.words[i] }); });
  const clean = !!hypRaw && bad.length === 0 && close.length === 0;
  const prev = progress[a.key];
  const best = clean || (prev && prev.state === 'clean');
  progress[a.key] = { state: best ? 'clean' : 'review', ts: Date.now() };
  saveJSON(KEY_PROG, progress);
  bumpToday(clean ? 0 : bad.length);
  showResult({ al, hypRaw, bad, close, clean });
  el.retryBtn.hidden = false;
  setMicIdle();
  el.micHint.textContent = clean ? 'تمام! تقدر تكمل' : 'راجع الكلمات المعلّمة وجرّب تاني';
  renderHome();
  return { clean, bad };
}

function paintWords(al) {
  el.ayahText.querySelectorAll('.w').forEach((sp, i) => {
    const st = (al.words[i] || {}).status || 'ok';
    sp.className = 'w';
    setTimeout(() => { sp.classList.add(st); }, i * 55);
  });
}

function showResult({ hypRaw, bad, close, clean }) {
  const wrap = document.createElement('div');
  wrap.className = 'sheet';
  const hasNext = state.idx < surahByNum(state.surah).ayahs.length - 1;

  if (!hypRaw) {
    wrap.innerHTML = '<h4>❓ مسمعناش حاجة واضحة</h4>' +
      '<div class="heard">قرّب الموبايل واقرأ بصوت أعلى شوية، وجرّب تاني.</div>' +
      '<div class="acts"><button class="btn-primary" data-act="retry">جرّب تاني</button></div>';
  } else if (clean) {
    wrap.classList.add('clean');
    wrap.innerHTML = '<h4>✅ تلاوة مطابقة</h4>' +
      '<div class="heard">سمعنا الآية كاملة صح. كمّل اللي بعدها.</div>' +
      '<div class="acts">' +
        (hasNext ? '<button class="btn-primary" data-act="next">الآية التالية ←</button>' : '<button class="btn-primary" data-act="finish">خلصت السورة 🎉</button>') +
        '<button class="btn-ghost" data-act="retry">أعد</button></div>';
  } else {
    const chips = [];
    for (const b of bad) {
      const cls = b.w.status === 'missing' ? 'm' : '';
      chips.push('<span class="chip-w ' + cls + '">' + b.ref + (b.w.status === 'missing' ? ' · ناقصة' : ' · سمعنا «' + (b.w.hyp || '؟') + '»') + '</span>');
    }
    for (const c of close) chips.push('<span class="chip-w c">' + c.ref + ' · قريبة</span>');
    wrap.innerHTML = '<h4>راجع ' + ar(bad.length + close.length) + ' كلمة</h4>' +
      '<div class="heard" style="margin-top:2px">ده جزء من الحفظ، مش مشكلة. راجعهم وجرّب تاني.</div>' +
      '<div class="chips">' + chips.join('') + '</div>' +
      (hypRaw ? '<details class="heard"><summary>اللي سمعناه</summary>' + esc(hypRaw) + '</details>' : '') +
      '<div class="acts"><button class="btn-primary" data-act="retry">أعد المحاولة</button>' +
      (hasNext ? '<button class="btn-ghost" data-act="next">اللي بعدها ←</button>' : '<button class="btn-ghost" data-act="finish">خلصت</button>') + '</div>';
  }

  wrap.addEventListener('click', (ev) => {
    const b = ev.target.closest('button[data-act]');
    if (!b) return;
    const act = b.dataset.act;
    if (act === 'retry') { el.resultSlot.innerHTML = ''; el.retryBtn.hidden = true; el.ayahText.querySelectorAll('.w').forEach(s => s.className = 'w'); el.micHint.textContent = 'اضغط واقرأ الآية'; }
    if (act === 'next') goNext();
    if (act === 'finish') finishSurah();
  });
  el.resultSlot.innerHTML = '';
  el.resultSlot.appendChild(wrap);
}

function esc(s) { return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])); }

function goNext() {
  const s = surahByNum(state.surah);
  if (state.idx < s.ayahs.length - 1) { state.idx++; renderAyah(); }
  else finishSurah();
}

function finishSurah() {
  const s = surahByNum(state.surah);
  const passed = passedCount(s);
  el.pBar.style.width = '100%';
  el.resultSlot.innerHTML = '';
  el.ayahText.innerHTML = '';
  el.ayahText.classList.remove('blur');
  const tools = document.querySelector('.ayah-tools'); if (tools) tools.hidden = true;
  el.hideBtn.hidden = true;
  el.ayahText.innerHTML = '<div class="done-card"><div class="big">✓</div><h2>خلصت ' + s.name + '</h2>' +
    '<p>راجعت ' + ar(s.ayahs.length) + ' آية. كمّل على السورة اللي بعدها أو أعدها مرة تانية.</p>' +
    '<div class="stat-row"><div class="stat"><b>' + ar(passed) + '/' + ar(s.ayahs.length) + '</b><span>آيات مطابقة</span></div>' +
    '<div class="stat"><b>' + ar(today.count) + '</b><span>محاولات النهاردة</span></div></div></div>';
  el.pCount.textContent = 'خلصت السورة';
  const nextS = window.SURAHS[window.SURAHS.findIndex(x => x.num === s.num) + 1];
  el.resultSlot.innerHTML = '<div class="sheet"><div class="acts">' +
    (nextS ? '<button class="btn-primary" data-act="nextS">' + nextS.name + ' ←</button>' : '') +
    '<button class="btn-ghost" data-act="again">أعد السورة</button></div></div>';
  el.resultSlot.firstElementChild.addEventListener('click', (ev) => {
    const b = ev.target.closest('button[data-act]'); if (!b) return;
    if (b.dataset.act === 'again') openPractice(s.num, 0);
    if (b.dataset.act === 'nextS') openPractice(nextS.num, 0);
  });
  setMicIdle();
  el.micHint.textContent = '';
  el.micBtn.style.display = 'none';
  renderHome();
}

/* ---------------- demo ---------------- */
async function runDemo() {
  if (!state.ready) { toast('النموذج لسه بيحمّل، لحظة.'); return; }
  openPractice(1, 1);
  el.micBtn.classList.add('busy');
  el.micHint.textContent = 'بنجرب مثال فيه غلطة مقصودة…';
  try {
    const resp = await fetch(DEMOS['1:2'], { cache: 'force-cache' });
    const pcm = await pcmFromBlob(await resp.blob());
    await analyze(pcm);
  } catch (e) { console.error(e); el.micBtn.classList.remove('busy'); setMicIdle(); toast('المثال مش راضي يشتغل.'); }
}

/* ---------------- events ---------------- */
el.micBtn.onclick = toggleMic;
el.backBtn.onclick = () => { if (state.rec) state.rec.stop(); show('home'); renderHome(); };
el.startBtn.onclick = () => {
  const s = window.SURAHS.find(x => passedCount(x) < x.ayahs.length) || window.SURAHS[0];
  openPractice(s.num, nextIndex(s));
};
el.demoBtn.onclick = runDemo;
el.hideBtn.onclick = () => { state.hidden = !state.hidden; el.ayahText.classList.toggle('blur', state.hidden); el.hideBtn.style.background = state.hidden ? '#e6efe6' : '#fff'; setMicIdle(); };
el.listenBtn.onclick = () => { const a = currentAyah(); const au = new Audio(a.audio); au.play().catch(() => toast('مش عارفين نشغل الصوت.')); };
el.retryBtn.onclick = () => { el.resultSlot.innerHTML = ''; el.retryBtn.hidden = true; el.ayahText.querySelectorAll('.w').forEach(s => s.className = 'w'); el.micHint.textContent = 'اضغط واقرأ الآية'; };

document.addEventListener('visibilitychange', () => { if (document.hidden && state.rec) state.rec.stop(); });
window.addEventListener('offline', () => toast('أوفلاين — كل حاجة شغالة على الجهاز.'));

let toastT;
function toast(msg, ms = 4000) {
  const box = el.practice.hidden ? el.noticeHome : el.noticePractice;
  const other = box === el.noticeHome ? el.noticePractice : el.noticeHome;
  other.hidden = true;
  box.textContent = msg; box.hidden = false;
  clearTimeout(toastT); toastT = setTimeout(() => { box.hidden = true; }, ms);
}

/* ---------------- boot ---------------- */
el.loadbar.classList.add('show');
renderHome();
loadModel();
if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => {});
window.__app = { state, analyze, openPractice, toggleMic, progress: () => progress };
