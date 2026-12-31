import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.4.0/dist/transformers.min.js';
import { norm, alignWords } from './qcore.js';
import { computeTimes, fmt as fmtTime, METHODS, tzOffsetFor } from './prayer.js';

env.allowLocalModels = false;
env.useBrowserCache = true;

const MODEL_ID = 'emadjumaah/mishkat-whisper-tiny-ar-quran-onnx';
const DEMOS = { '1:2': 'demo-mistake.mp3' };
const AR = ['٠','١','٢','٣','٤','٥','٦','٧','٨','٩'];
const ar = (n) => String(n).split('').map(d => AR[+d] ?? d).join('');
const pad3 = (n) => String(n).padStart(3, '0');

const RECITERS = [
  { id: 'Abdul_Basit_Murattal_192kbps', name: 'عبد الباسط عبد الصمد (مرتل)', base: 'https://everyayah.com/data/Abdul_Basit_Murattal_192kbps/' },
  { id: 'Abdul_Basit_Mujawwad_128kbps', name: 'عبد الباسط عبد الصمد (مجود)', base: 'https://everyayah.com/data/Abdul_Basit_Mujawwad_128kbps/' },
  { id: 'Abdurrahmaan_As-Sudais_192kbps', name: 'عبدالرحمن السديس', base: 'https://everyayah.com/data/Abdurrahmaan_As-Sudais_192kbps/' },
  { id: 'Alafasy_128kbps', name: 'مشاري العفاسي', base: 'https://everyayah.com/data/Alafasy_128kbps/' },
  { id: 'Husary_128kbps', name: 'محمود خليل الحصري (مرتل)', base: 'https://everyayah.com/data/Husary_128kbps/' },
  { id: 'Husary_Mujawwad_64kbps', name: 'محمود خليل الحصري (مجود)', base: 'https://everyayah.com/data/Husary_Mujawwad_64kbps/' },
  { id: 'Minshawy_Murattal_128kbps', name: 'محمد صديق المنشاوي (مرتل)', base: 'https://everyayah.com/data/Minshawy_Murattal_128kbps/' },
  { id: 'Minshawy_Mujawwad_192kbps', name: 'محمد صديق المنشاوي (مجود)', base: 'https://everyayah.com/data/Minshawy_Mujawwad_192kbps/' },
  { id: 'Saood_ash-Shuraym_128kbps', name: 'سعود الشريم', base: 'https://everyayah.com/data/Saood_ash-Shuraym_128kbps/' },
  { id: 'Ghamadi_40kbps', name: 'سعد الغامدي', base: 'https://everyayah.com/data/Ghamadi_40kbps/' },
  { id: 'Maher_AlMuaiqly_64kbps', name: 'ماهر المعيقلي', base: 'https://everyayah.com/data/Maher_AlMuaiqly_64kbps/' },
  { id: 'Muhammad_Ayyoub_128kbps', name: 'محمد أيوب', base: 'https://everyayah.com/data/Muhammad_Ayyoub_128kbps/' },
  { id: 'Hudhaify_128kbps', name: 'علي الحذيفي', base: 'https://everyayah.com/data/Hudhaify_128kbps/' },
  { id: 'Abu_Bakr_Ash-Shaatree_128kbps', name: 'أبو بكر الشاطري', base: 'https://everyayah.com/data/Abu_Bakr_Ash-Shaatree_128kbps/' },
  { id: 'Nasser_Alqatami_128kbps', name: 'ناصر القطامي', base: 'https://everyayah.com/data/Nasser_Alqatami_128kbps/' },
  { id: 'Yasser_Ad-Dussary_128kbps', name: 'ياسر الدوسري', base: 'https://everyayah.com/data/Yasser_Ad-Dussary_128kbps/' },
  { id: 'Ahmed_Neana_128kbps', name: 'أحمد نعينع', base: 'https://everyayah.com/data/Ahmed_Neana_128kbps/' },
  { id: 'Ali_Jaber_64kbps', name: 'علي جابر', base: 'https://everyayah.com/data/Ali_Jaber_64kbps/' },
  { id: 'Abdullah_Basfar_192kbps', name: 'عبدالله بصفر', base: 'https://everyayah.com/data/Abdullah_Basfar_192kbps/' },
  { id: 'Muhammad_Jibreel_128kbps', name: 'محمد جبريل', base: 'https://everyayah.com/data/Muhammad_Jibreel_128kbps/' },
  { id: 'Mustafa_Ismail_48kbps', name: 'مصطفى إسماعيل', base: 'https://everyayah.com/data/Mustafa_Ismail_48kbps/' },
  { id: 'Abdullah_Matroud_128kbps', name: 'عبدالله مطرود', base: 'https://everyayah.com/data/Abdullah_Matroud_128kbps/' },
  { id: 'Akram_AlAlaqimy_128kbps', name: 'أكرم العلاقمي', base: 'https://everyayah.com/data/Akram_AlAlaqimy_128kbps/' },
  { id: 'Ayman_Sowaid_64kbps', name: 'أيمن سويد', base: 'https://everyayah.com/data/Ayman_Sowaid_64kbps/' },
  { id: 'Ali_Hajjaj_AlSuesy_128kbps', name: 'علي حجاج السويسي', base: 'https://everyayah.com/data/Ali_Hajjaj_AlSuesy_128kbps/' },
  { id: 'Abdullaah_3awwaad_Al-Juhaynee_128kbps', name: 'عبدالله عواد الجهني', base: 'https://everyayah.com/data/Abdullaah_3awwaad_Al-Juhaynee_128kbps/' },
  { id: 'Ibrahim_Akhdar_32kbps', name: 'إبراهيم الأخضر', base: 'https://everyayah.com/data/Ibrahim_Akhdar_32kbps/' },
  { id: 'Muhammad_AbdulKareem_128kbps', name: 'محمد عبدالكريم', base: 'https://everyayah.com/data/Muhammad_AbdulKareem_128kbps/' },
  { id: 'Salah_Al_Budair_128kbps', name: 'صلاح البدير', base: 'https://everyayah.com/data/Salah_Al_Budair_128kbps/' },
  { id: 'Parhizgar_48kbps', name: 'پرهیزگار', base: 'https://everyayah.com/data/Parhizgar_48kbps/' },
  { id: 'Fares_Abbad_64kbps', name: 'فارس عباد', base: 'https://everyayah.com/data/Fares_Abbad_64kbps/' },
  { id: 'Hani_Rifai_192kbps', name: 'هاني الرفاعي', base: 'https://everyayah.com/data/Hani_Rifai_192kbps/' },
  { id: 'Husary_Muallim_128kbps', name: 'الحصري (تعليمي — كلمة بكلمة)', base: 'https://everyayah.com/data/Husary_Muallim_128kbps/' },
  { id: 'Karim_Mansoori_40kbps', name: 'كريم منصوري', base: 'https://everyayah.com/data/Karim_Mansoori_40kbps/' },
  { id: 'Khaalid_Abdullaah_al-Qahtaanee_192kbps', name: 'خالد القهطاني', base: 'https://everyayah.com/data/Khaalid_Abdullaah_al-Qahtaanee_192kbps/' },
  { id: 'Minshawy_Teacher_128kbps', name: 'المنشاوي (تعليمي)', base: 'https://everyayah.com/data/Minshawy_Teacher_128kbps/' },
  { id: 'Mohammad_al_Tablaway_128kbps', name: 'محمد الطبلاوي', base: 'https://everyayah.com/data/Mohammad_al_Tablaway_128kbps/' },
  { id: 'Muhsin_Al_Qasim_192kbps', name: 'محسن القاسم', base: 'https://everyayah.com/data/Muhsin_Al_Qasim_192kbps/' },
  { id: 'Nabil_Rifa3i_48kbps', name: 'نبيل الرفاعي', base: 'https://everyayah.com/data/Nabil_Rifa3i_48kbps/' },
  { id: 'Sahl_Yassin_128kbps', name: 'سهل ياسين', base: 'https://everyayah.com/data/Sahl_Yassin_128kbps/' },
  { id: 'Salaah_AbdulRahman_Bukhatir_128kbps', name: 'صلاح بوخاطر', base: 'https://everyayah.com/data/Salaah_AbdulRahman_Bukhatir_128kbps/' },
  { id: 'Yaser_Salamah_128kbps', name: 'ياسر سلامة', base: 'https://everyayah.com/data/Yaser_Salamah_128kbps/' },
  { id: 'ahmed_ibn_ali_al_ajamy_128kbps', name: 'أحمد بن علي العجمي', base: 'https://everyayah.com/data/ahmed_ibn_ali_al_ajamy_128kbps/' },
  { id: 'aziz_alili_128kbps', name: 'عزيز عليلي', base: 'https://everyayah.com/data/aziz_alili_128kbps/' },
  { id: 'khalefa_al_tunaiji_64kbps', name: 'خليفة الطنيجي', base: 'https://everyayah.com/data/khalefa_al_tunaiji_64kbps/' },
  { id: 'mahmoud_ali_al_banna_32kbps', name: 'محمود علي البنا', base: 'https://everyayah.com/data/mahmoud_ali_al_banna_32kbps/' }
];

const K_PROG = 'tasmee.progress.v2', K_DAY = 'tasmee.today.v2', K_REC = 'tasmee.reciter.v1', K_LAST = 'tasmee.last.v1', K_PLACE = 'tasmee.place.v1', K_RIW = 'tasmee.riwayah.v1';

const $ = (s) => document.querySelector(s);
const el = {
  home: $('#home'), practice: $('#practice'), surahList: $('#surahList'), searchInput: $('#searchInput'),
  listTitle: $('#listTitle'), resumeBtn: $('#resumeBtn'), settingsBtn: $('#settingsBtn'), settings: $('#settings'),
  reciterList: $('#reciterList'), settingsClose: $('#settingsClose'),
  loadbar: $('#loadbar'), loadTxt: $('#loadTxt'), loadProg: $('#loadProg'), streak: $('#todayCount'),
  demoBtn: $('#demoBtn'), startBtn: $('#startBtn'), backBtn: $('#backBtn'), hideBtn: $('#hideBtn'),
  pSurah: $('#pSurah'), pCount: $('#pCount'), pBar: $('#pBar'), ayahText: $('#ayahText'),
  listenBtn: $('#listenBtn'), retryBtn: $('#retryBtn'), resultSlot: $('#resultSlot'),
  micBtn: $('#micBtn'), micHint: $('#micHint'), noticeHome: $('#noticeHome'), noticePractice: $('#noticePractice'),
  mushaf: $('#mushaf'), mContent: $('#mContent'), mJuz: $('#mJuz'), mBack: $('#mBack'), mGo: $('#mGo'),
  mPrev: $('#mPrev'), mNext: $('#mNext'), mPos: $('#mPos'), mTapL: $('#mTapL'), mTapR: $('#mTapR'), mTapC: $('#mTapC'), mFrame: $('#mFrame'),
  readSheet: $('#readSheet'), readSheetBody: $('#readSheetBody'), readSheetClose: $('#readSheetClose'),
  practiceBook: $('#practiceBook'), riwayatBtn: $('#riwayatBtn'), riwayatSheet: $('#riwayatSheet'),
  riwayatList: $('#riwayatList'), riwayatClose: $('#riwayatClose'),
  prayerCard: $('#prayerCard'), pcName: $('#pcName'), pcNext: $('#pcNext'), pcTime: $('#pcTime'),
  prayer: $('#prayer'), ptCity: $('#ptCity'), ptDate: $('#ptDate'), ptList: $('#ptList'), ptNote: $('#ptNote'),
  prayerBack: $('#prayerBack'), prayerSettings: $('#prayerSettings'), prayerSheet: $('#prayerSheet'),
  gpsBtn: $('#gpsBtn'), citySearch: $('#citySearch'), cityList: $('#cityList'), methodList: $('#methodList'),
  prayerSheetClose: $('#prayerSheetClose'),
};

const state = { asr: null, ready: false, index: [], surahs: {}, meta: {}, pages: null, page: 1, surah: 1, idx: 0, busy: false, rec: null, hidden: false, tafsirId: 14 };

function loadJSON(k, d) { try { const v = JSON.parse(localStorage.getItem(k)); return v ?? d; } catch { return d; } }
function saveJSON(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch {} }
let progress = loadJSON(K_PROG, {});
let today = loadJSON(K_DAY, { date: '', count: 0 });
let reciter = loadJSON(K_REC, 'Husary_128kbps');
let last = loadJSON(K_LAST, null);
const RIWAYAT_UI = [
  { id: 'hafs', name: 'حفص عن عاصم', note: 'مصر والمشرق — التسميع والتفسير والصوت' },
  { id: 'warsh', name: 'ورش عن نافع', note: 'المغرب العربي — قراءة فقط' },
  { id: 'qalun', name: 'قالون عن نافع', note: 'ليبيا وتونس — قراءة فقط' },
  { id: 'shubah', name: 'شعبة عن عاصم', note: 'الراوية التانية لعاصم — قراءة فقط' },
  { id: 'susi', name: 'السوسي عن أبي عمرو', note: 'قراءة فقط' },
  { id: 'duri', name: 'الدوري عن أبي عمرو', note: 'السودان وغرب أفريقيا — قراءة فقط' },
  { id: 'bazzi', name: 'البزي عن ابن كثير', note: 'قراءة فقط' },
];
state.riwayah = loadJSON(K_RIW, 'hafs');
if (!RIWAYAT_UI.some(r => r.id === state.riwayah)) state.riwayah = 'hafs';
const isHafs = () => state.riwayah === 'hafs';
const srcBase = () => isHafs() ? 'data/' : 'data/' + state.riwayah + '/';
const rPrefix = () => isHafs() ? '' : (state.riwayah === 'warsh' ? 'w:' : state.riwayah + ':');
const pKey = (n, i) => rPrefix() + n + ':' + (i + 1);
const pPrefix = (n) => rPrefix() + n + ':';
const pageCount = () => (state.pages && state.pages.length) || 604;
const MARKER_RE = /[\s\u00a0]+(?:[\u06dd\u06de][\u0660-\u0669\u06f0-\u06f9]*|[\uFC00-\uFDFF])\s*$/;
state.page = loadJSON('tasmee.page.v1', 1);

const todayKey = () => { const d = new Date(); return d.getFullYear() + '-' + (d.getMonth() + 1) + '-' + d.getDate(); };
function bumpToday() {
  if (today.date !== todayKey()) today = { date: todayKey(), count: 0 };
  today.count++; saveJSON(K_DAY, today); renderToday();
}
function renderToday() {
  if (today.date !== todayKey()) today = { date: todayKey(), count: 0 };
  el.streak.textContent = ar(today.count);
}

/* ---------- model ---------- */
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
    if (el.mushaf && el.mushaf.hidden) toast('النموذج جاهز. اختار سورة وابدأ.');
  } catch (e) {
    console.error(e);
    el.loadTxt.textContent = 'مش عارفين نحمّل النموذج. اتأكد من الإنترنت وحدّث الصفحة.';
  }
}

/* ---------- data ---------- */
async function loadIndex() {
  if (state.indexBy && state.indexBy[state.riwayah]) { state.index = state.indexBy[state.riwayah]; return; }
  state.indexBy = state.indexBy || {};
  const r = await fetch(srcBase() + 'index.json');
  state.index = await r.json();
  state.indexBy[state.riwayah] = state.index;
}
async function loadSurah(n) {
  const ck = state.riwayah + ':' + n;
  if (state.surahs[ck]) return state.surahs[ck];
  const r = await fetch(srcBase() + n + '.json');
  const d = await r.json();
  state.surahs[ck] = d.w;
  state.meta[ck] = d.m;
  return d.w;
}
const surahMeta = (n) => state.index.find(s => s.n === n);
const ayahsOf = (n) => state.surahs[state.riwayah + ':' + n] || [];
const wordsOf = (n, i) => (state.surahs[state.riwayah + ':' + n] || [])[i] || [];
const reciterObj = () => RECITERS.find(r => r.id === reciter) || RECITERS.find(r => r.id === 'Husary_128kbps') || RECITERS[0];
const audioUrl = (n, i) => reciterObj().base + pad3(n) + pad3(i + 1) + '.mp3';

/* ---------- home ---------- */
function passed(n) {
  let c = 0;
  const pre = pPrefix(n);
  for (const k in progress) if (k.startsWith(pre) && progress[k].state === 'clean') c++;
  return c;
}
function renderHome() {
  const q = norm(el.searchInput.value || '');
  const list = el.surahList;
  list.innerHTML = '';
  const frag = document.createDocumentFragment();
  let shown = 0;
  for (const s of state.index) {
    const p = passed(s.n);
    const hay = norm(s.name) + ' ' + s.n + ' ' + ar(s.n);
    if (q && !hay.includes(q) && !String(s.n).includes(q)) continue;
    shown++;
    const b = document.createElement('button');
    b.className = 'surah';
    b.innerHTML =
      '<span class="snum">' + ar(s.n) + '</span>' +
      '<span class="meta"><h3>' + s.name + '</h3><span>' + ar(s.ayahs) + ' آيات · ' + (s.place === 'makkah' ? 'مكية' : 'مدنية') + '</span></span>' +
      (p ? '<span class="prog-chip">' + ar(p) + '/' + ar(s.ayahs) + '</span>' : '') +
      '<span class="go"><svg viewBox="0 0 24 24"><path d="M14.7 5.3 8 12l6.7 6.7 1.4-1.4L10.8 12l5.3-5.3z"/></svg></span>';
    b.onclick = () => openPractice(s.n, nextIndex(s.n));
    frag.appendChild(b);
  }
  list.appendChild(frag);
  el.listTitle.textContent = q ? 'نتايج البحث — ' + ar(shown) : 'كل السور — ' + ar(state.index.length);
  renderResume();
  renderToday();
}
function nextIndex(n) {
  const total = surahMeta(n) ? surahMeta(n).ayahs : 0;
  for (let i = 0; i < total; i++) if ((progress[pKey(n, i)] || {}).state !== 'clean') return i;
  return 0;
}
function renderResume() {
  if (!last || !surahMeta(last.s) || (last.r && last.r !== state.riwayah)) { el.resumeBtn.hidden = true; return; }
  const m = surahMeta(last.s);
  el.resumeBtn.hidden = false;
  el.resumeBtn.innerHTML = '<span><b>كمّل من حيث وقفت</b><span>' + m.name + ' · آية ' + ar(last.i + 1) + '</span></span><span class="arrow">←</span>';
  el.resumeBtn.onclick = () => openPractice(last.s, last.i);
}

/* ---------- practice ---------- */
function show(v) { el.home.hidden = v !== 'home'; el.practice.hidden = v !== 'practice'; if (el.mushaf) el.mushaf.hidden = v !== 'mushaf'; if (el.prayer) el.prayer.hidden = v !== 'prayer'; window.scrollTo(0, 0); }

async function openPractice(n, idx) {
  if (!isHafs()) {
    toast('التسميع بالصوت برواية حفص فقط', 3500);
    await loadSurah(n);
    openMushaf(pageOfAyah(n, 0));
    return;
  }
  show('practice');
  el.pSurah.textContent = surahMeta(n) ? surahMeta(n).name : '';
  el.pCount.textContent = 'بنحمّل السورة…';
  el.ayahText.innerHTML = '<span style="font-size:15px;color:#6f7a72">لحظة…</span>';
  el.resultSlot.innerHTML = '';
  try { await loadSurah(n); } catch (e) { el.pCount.textContent = 'مش عارفين نحمّل السورة'; return; }
  const total = ayahsOf(n).length;
  state.surah = n;
  state.idx = Math.max(0, Math.min(idx, total - 1));
  renderAyah();
}

function renderAyah() {
  const n = state.surah, i = state.idx, total = ayahsOf(n).length;
  const m = surahMeta(n);
  el.pSurah.textContent = m ? m.name : '';
  el.pCount.textContent = 'آية ' + ar(i + 1) + ' من ' + ar(total);
  el.pBar.style.width = (i / total * 100) + '%';
  el.resultSlot.innerHTML = '';
  el.retryBtn.hidden = true;
  el.micBtn.style.display = '';
  const tools = document.querySelector('.ayah-tools'); if (tools) tools.hidden = false;
  el.hideBtn.hidden = false;
  el.ayahText.classList.toggle('blur', state.hidden);
  el.ayahText.innerHTML = '';
  wordsOf(n, i).forEach((w, wi) => {
    const sp = document.createElement('span');
    sp.className = 'w'; sp.dataset.i = wi; sp.textContent = w;
    el.ayahText.appendChild(sp);
    el.ayahText.appendChild(document.createTextNode(' '));
  });
  setMicIdle();
  last = { s: n, i, r: state.riwayah }; saveJSON(K_LAST, last);
  prefetchAhead(n, i);
}
function prefetchAhead(n, i) {
  for (let k = i; k < Math.min(i + 3, ayahsOf(n).length); k++) {
    fetch(audioUrl(n, k)).catch(() => {});
  }
}
function setMicIdle() {
  el.micBtn.classList.remove('live', 'busy');
  el.micHint.innerHTML = state.hidden ? 'الآية مخفية — اقرأ من حفظك' : 'اضغط واقرأ الآية';
}

/* ---------- audio ---------- */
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
  const p = 1600;
  return x.slice(Math.max(0, s - p), Math.min(x.length - 1, e + p) + 1);
}

/* ---------- recording ---------- */
async function toggleMic() {
  if (state.rec) { state.rec.stop(); return; }
  if (!state.ready) { toast('النموذج لسه بيحمّل، لحظة.'); return; }
  if (state.busy) return;
  let stream;
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } }); }
  catch { toast('محتاج إذن المايك. اسمح بالمايك من إعدادات المتصفح، أو جرّب «مثال».', 6000); return; }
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
    el.micBtn.classList.remove('live'); el.micBtn.classList.add('busy');
    el.micHint.textContent = 'بنحلّل تلاوتك…';
    const blob = new Blob(chunks, { type: mime || 'audio/webm' });
    if (blob.size < 800) { el.micBtn.classList.remove('busy'); setMicIdle(); toast('التسجيل قصير جدًا، جرّب تاني.'); return; }
    try { await analyze(await pcmFromBlob(blob)); }
    catch (e) { console.error(e); el.micBtn.classList.remove('busy'); setMicIdle(); toast('حصلت مشكلة في التحليل. جرّب تسجل تاني.'); }
  };
  mr.start();
}

/* ---------- analysis ---------- */
async function analyze(pcm) {
  const n = state.surah, i = state.idx;
  const words = wordsOf(n, i);
  state.busy = true;
  let out;
  try { out = await state.asr(pcm, { language: 'ar', task: 'transcribe' }); }
  finally { state.busy = false; }
  const hypRaw = (out && out.text) ? out.text.trim() : '';
  const hyp = norm(hypRaw);
  const al = alignWords(words.map(norm), hyp ? hyp.split(' ').filter(Boolean) : []);
  el.micBtn.classList.remove('busy');
  el.ayahText.classList.remove('blur');
  paintWords(al);
  const bad = [], close = [];
  al.words.forEach((w, k) => {
    if (w.status === 'wrong' || w.status === 'missing') bad.push({ i: k, w, ref: words[k] });
    else if (w.status === 'close') close.push({ i: k, w, ref: words[k] });
  });
  const clean = !!hypRaw && bad.length === 0 && close.length === 0;
  const pk = pKey(n, i);
  const prev = progress[pk];
  progress[pk] = { state: (clean || (prev && prev.state === 'clean')) ? 'clean' : 'review', ts: Date.now() };
  saveJSON(K_PROG, progress);
  bumpToday();
  showResult({ hypRaw, bad, close, clean });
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
    setTimeout(() => sp.classList.add(st), i * 45);
  });
}
function showResult({ hypRaw, bad, close, clean }) {
  const total = ayahsOf(state.surah).length;
  const hasNext = state.idx < total - 1;
  const wrap = document.createElement('div');
  wrap.className = 'sheet';
  if (!hypRaw) {
    wrap.innerHTML = '<h4>❓ مسمعناش حاجة واضحة</h4><div class="heard">قرّب الموبايل واقرأ بصوت أعلى شوية، وجرّب تاني.</div>' +
      '<div class="acts"><button class="btn-primary" data-act="retry">جرّب تاني</button></div>';
  } else if (clean) {
    wrap.classList.add('clean');
    wrap.innerHTML = '<h4>✅ تلاوة مطابقة</h4><div class="heard">سمعنا الآية كاملة صح. كمّل اللي بعدها.</div>' +
      '<div class="acts">' + (hasNext ? '<button class="btn-primary" data-act="next">الآية التالية ←</button>' : '<button class="btn-primary" data-act="finish">خلصت السورة</button>') +
      '<button class="btn-ghost" data-act="retry">أعد</button></div>';
  } else {
    const chips = [];
    for (const b of bad) chips.push('<span class="chip-w ' + (b.w.status === 'missing' ? 'm' : '') + '">' + b.ref + (b.w.status === 'missing' ? ' · ناقصة' : ' · سمعنا «' + (b.w.hyp || '؟') + '»') + '</span>');
    for (const c of close) chips.push('<span class="chip-w c">' + c.ref + ' · قريبة</span>');
    wrap.innerHTML = '<h4>راجع ' + ar(bad.length + close.length) + ' كلمة</h4>' +
      '<div class="heard" style="margin-top:2px">ده جزء من الحفظ، مش مشكلة. راجعهم وجرّب تاني.</div>' +
      '<div class="chips">' + chips.join('') + '</div>' +
      (hypRaw ? '<details class="heard"><summary>اللي سمعناه</summary>' + esc(hypRaw) + '</details>' : '') +
      '<div class="acts"><button class="btn-primary" data-act="retry">أعد المحاولة</button>' +
      (hasNext ? '<button class="btn-ghost" data-act="next">اللي بعدها ←</button>' : '<button class="btn-ghost" data-act="finish">خلصت</button>') + '</div>';
  }
  wrap.addEventListener('click', (ev) => {
    const b = ev.target.closest('button[data-act]'); if (!b) return;
    const a = b.dataset.act;
    if (a === 'retry') { el.resultSlot.innerHTML = ''; el.retryBtn.hidden = true; el.ayahText.querySelectorAll('.w').forEach(s => s.className = 'w'); el.micHint.textContent = 'اضغط واقرأ الآية'; }
    if (a === 'next') goNext();
    if (a === 'finish') finishSurah();
  });
  el.resultSlot.innerHTML = '';
  el.resultSlot.appendChild(wrap);
}
const esc = (s) => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

function goNext() {
  if (state.idx < ayahsOf(state.surah).length - 1) { state.idx++; renderAyah(); }
  else finishSurah();
}
function finishSurah() {
  const n = state.surah, m = surahMeta(n), total = ayahsOf(n).length;
  const done = passed(n);
  el.pBar.style.width = '100%';
  el.pCount.textContent = 'خلصت السورة';
  el.resultSlot.innerHTML = '';
  const tools = document.querySelector('.ayah-tools'); if (tools) tools.hidden = true;
  el.hideBtn.hidden = true;
  el.micBtn.style.display = 'none';
  el.ayahText.classList.remove('blur');
  el.ayahText.innerHTML = '<div class="done-card"><div class="big">✓</div><h2>خلصت ' + (m ? m.name : '') + '</h2>' +
    '<p>راجعت ' + ar(total) + ' آية. كمّل على السورة اللي بعدها أو أعدها مرة تانية.</p>' +
    '<div class="stat-row"><div class="stat"><b>' + ar(done) + '/' + ar(total) + '</b><span>آيات مطابقة</span></div>' +
    '<div class="stat"><b>' + ar(today.count) + '</b><span>محاولات النهاردة</span></div></div></div>';
  const nextN = n < 114 ? n + 1 : null;
  el.resultSlot.innerHTML = '<div class="sheet"><div class="acts">' +
    (nextN ? '<button class="btn-primary" data-act="nextS">' + (surahMeta(nextN) ? surahMeta(nextN).name : 'السورة اللي بعدها') + ' ←</button>' : '') +
    '<button class="btn-ghost" data-act="again">أعد السورة</button></div></div>';
  el.resultSlot.firstElementChild.addEventListener('click', (ev) => {
    const b = ev.target.closest('button[data-act]'); if (!b) return;
    if (b.dataset.act === 'again') openPractice(n, 0);
    if (b.dataset.act === 'nextS' && nextN) openPractice(nextN, 0);
  });
  setMicIdle();
  el.micHint.textContent = '';
  renderHome();
}

/* ---------- demo ---------- */
async function runDemo() {
  if (!state.ready) { toast('النموذج لسه بيحمّل، لحظة.'); return; }
  await openPractice(1, 1);
  el.micBtn.classList.add('busy');
  el.micHint.textContent = 'بنجرب مثال فيه غلطة مقصودة…';
  try {
    const resp = await fetch(DEMOS['1:2'], { cache: 'force-cache' });
    await analyze(await pcmFromBlob(await resp.blob()));
  } catch (e) { console.error(e); el.micBtn.classList.remove('busy'); setMicIdle(); toast('المثال مش راضي يشتغل.'); }
}

/* ---------- settings ---------- */
function renderRiwayah() {
  const box = document.getElementById('riwayahList');
  if (!box) return;
  box.innerHTML = '';
  for (const r of RIWAYAT_UI) {
    const on = r.id === state.riwayah;
    const b = document.createElement('button');
    b.style.cssText = 'text-align:right;padding:11px 13px;border-radius:13px;border:1px solid ' + (on ? '#0b3b2e' : '#e8e0cd') + ';background:' + (on ? '#eef3ee' : '#fff') + ';font-family:inherit';
    b.innerHTML = '<div style="font-size:14.5px;font-weight:700;color:#0b3b2e">' + (on ? '✓ ' : '') + r.name + '</div>' +
      '<div style="font-size:12px;color:#6f7a72;margin-top:2px">' + r.note + '</div>';
    b.onclick = async () => {
      if (state.riwayah === r.id) return;
      state.riwayah = r.id; saveJSON(K_RIW, state.riwayah);
      state.pages = null;
      renderRiwayah();
      await loadIndex();
      renderHome();
      toast('اتغيرت الرواية إلى ' + r.name);
    };
    box.appendChild(b);
  }
}

function renderReciters() {
  const q = norm((document.querySelector('#reciterSearch') || {}).value || '');
  el.reciterList.innerHTML = '';
  let shown = 0;
  for (const r of RECITERS) {
    if (q && !norm(r.name).includes(q) && !r.id.toLowerCase().includes(q.toLowerCase())) continue;
    shown++;
    const b = document.createElement('button');
    const on = r.id === reciter;
    b.style.cssText = 'text-align:right;padding:12px 14px;border-radius:14px;border:1px solid ' + (on ? '#0b3b2e' : '#e8e0cd') +
      ';background:' + (on ? '#eef3ee' : '#fff') + ';font-size:14.5px;display:flex;align-items:center;gap:8px;font-family:inherit';
    const kbps = (r.id.match(/(\d+)kbps/) || [])[1];
    b.innerHTML = '<span style="flex:1">' + (on ? '✓ ' : '') + r.name + '</span>' +
      (kbps ? '<span class="prog-chip">' + kbps + 'k</span>' : '');
    b.onclick = () => { reciter = r.id; saveJSON(K_REC, reciter); renderReciters(); toast('اتغير القارئ لـ ' + r.name); };
    el.reciterList.appendChild(b);
  }
  const cnt = document.querySelector('#reciterCount');
  if (cnt) cnt.textContent = q ? 'نتايج: ' + ar(shown) : ar(RECITERS.length) + ' قارئ';
}

/* ---------- mushaf (604 pages) ---------- */
const TAFSIRS = { 14: 'تفسير ابن كثير', 15: 'تفسير الطبري', 90: 'تفسير القرطبي' };
const BASMALA = 'بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ';

async function warshBasmala() {
  if (state.wBasmala !== undefined) return state.wBasmala;
  try {
    const r = await fetch('data/warsh/1.json');
    const d = await r.json();
    state.wBasmala = ((d.w || [])[0] || []).join(' ');
  } catch { state.wBasmala = ''; }
  return state.wBasmala;
}

async function loadPages() {
  state.pagesBy = state.pagesBy || {};
  if (state.pagesBy[state.riwayah]) { state.pages = state.pagesBy[state.riwayah]; return state.pages; }
  const r = await fetch(srcBase() + 'pages.json');
  state.pages = await r.json();
  state.pagesBy[state.riwayah] = state.pages;
  return state.pages;
}
function pageOfAyah(n, i) {
  const m = state.meta[state.riwayah + ':' + n] || [];
  return (m[i] && m[i][0]) ? m[i][0] : 1;
}
async function openMushaf(page) {
  show('mushaf');
  try { await loadPages(); } catch { toast('مش عارفين نحمّل المصحف.'); return; }
  renderMushafPage(page || state.page || 1);
}
async function renderMushafPage(p) {
  p = Math.max(1, Math.min(pageCount(), p));
  state.page = p; saveJSON('tasmee.page.v1', p);
  const entries = state.pages[p - 1] || [];
  const juz = entries.length ? entries[0][2] : 1;
  state.juzBase = 'الجزء ' + ar(juz) + ' · صفحة ' + ar(p);
  el.mJuz.classList.remove('flash');
  el.mJuz.textContent = state.juzBase;
  el.mPos.textContent = ar(p) + ' / ' + ar(pageCount());
  el.mPrev.disabled = p <= 1; el.mNext.disabled = p >= pageCount();
  el.mPrev.style.opacity = p <= 1 ? .4 : 1; el.mNext.style.opacity = p >= pageCount() ? .4 : 1;
  for (const r of RIWAYAT_UI) el.mushaf.classList.toggle('r-' + r.id, state.riwayah === r.id);
  const needed = [...new Set(entries.map(e => e[0]))];
  await Promise.all(needed.map(n => loadSurah(n).catch(() => {})));
  let html = '', curS = 0;
  for (const [sn, ay, , , sajda] of entries) {
    if (sn !== curS) {
      curS = sn;
      const meta = surahMeta(sn);
      html += '<div class="m-surah">سورة ' + (meta ? meta.name : '') + '</div>';
      if (sn !== 9) {
        // some riwayat count the basmala as the first ayah of al-Fatiha; only add the
        // separate basmala line where the text does not already start with it
        const first = ((state.surahs[state.riwayah + ':' + sn] || [])[0] || []).join(' ').slice(0, 24);
        const hasIt = /بِ[\u0652\u06e1]?س[\u0652\u06e1]?م/.test(first);
        if (!hasIt) html += '<div class="m-basmala">' + BASMALA + '</div>';
      }
    }
    const words = (state.surahs[state.riwayah + ':' + sn] || [])[ay - 1] || [];
    let txt = words.join(' ');
    // every KFGQPC package carries its own end-of-ayah marker (a glyph plus the number,
    // or a presentation-form character for al-Duri); it draws as a blank ornament in
    // these fonts, so drop it and draw our readable numbered medallion instead
    if (!isHafs()) txt = txt.replace(MARKER_RE, '').trim();
    const num = ' <span class="m-num">' + ar(ay) + '</span>';
    html += '<span class="m-ay" data-s="' + sn + '" data-a="' + ay + '">' + txt + num + '</span> ';
  }
  el.mContent.innerHTML = '<div class="m-text" id="mText">' + html + '</div>' +
    '<div class="m-foot"><span class="m-pnum">' + ar(p) + '</span></div>';
  scheduleFit();
}
function scheduleFit() {
  requestAnimationFrame(() => {
    fitPage();
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => fitPage());
    [120, 350, 700, 1200, 1800, 2600, 3600].forEach(ms => setTimeout(fitPage, ms));
  });
}
function fitPage() {
  const t = document.getElementById('mText');
  if (!t) return;
  const fits = () => t.scrollHeight <= t.clientHeight + 1;
  // grow for short pages, shrink for dense ones, so every page fills like print
  let fs = 18;
  t.style.fontSize = fs + 'px';
  void t.offsetHeight;
  while (fs < 34 && fits()) { fs += 0.5; t.style.fontSize = fs + 'px'; }
  while (!fits() && fs > 13) { fs -= 0.5; t.style.fontSize = fs + 'px'; }
  for (let i = 0; i < 10 && !fits() && fs > 12; i++) { fs -= 0.5; t.style.fontSize = fs + 'px'; }
  if (!fits()) t.style.fontSize = Math.max(12, fs - 0.5) + 'px';
}

function turnPage(d) { renderMushafPage((state.page || 1) + d); }

function stripTags(h) {
  const d = document.createElement('div');
  d.innerHTML = h;
  d.querySelectorAll('script,style').forEach(x => x.remove());
  let t = d.innerText || d.textContent || '';
  return t.replace(/\n{3,}/g, '\n\n').trim();
}

async function openReadSheet(n, i) {
  const words = (state.surahs[state.riwayah + ':' + n] || [])[i] || [];
  if (!isHafs()) {
    const rn = (RIWAYAT_UI.find(r => r.id === state.riwayah) || {}).name || '';
    el.readSheetBody.innerHTML = '<div class="rsAyah">' + words.join(' ') + '</div>' +
      '<div class="heard" style="text-align:center">رواية ' + rn + ' — قراءة فقط. التفسير والتسميع والصوت متاحة حاليًا برواية حفص.</div>';
    el.readSheet.style.display = 'flex';
    return;
  }
  el.readSheetBody.innerHTML =
    '<div class="rsAyah">' + words.join(' ') + ' <span class="aynum">' + ar(i + 1) + '</span></div>' +
    '<div class="rsActs">' +
      '<button class="btn-ghost" data-a="play">▶ اسمع</button>' +
      '<button class="btn-ghost" data-a="test">🎙 اختبر حفظك</button>' +
    '</div>' +
    '<div class="rsTaf">' +
      '<div class="rsTafPick">' + Object.entries(TAFSIRS).map(([id, nm]) =>
        '<button class="tafChip' + (+id === state.tafsirId ? ' on' : '') + '" data-taf="' + id + '">' + nm.replace('تفسير ', '') + '</button>').join('') + '</div>' +
      '<div class="rsTafBody" id="rsTafBody">بنحمّل التفسير…</div>' +
    '</div>';
  el.readSheet.style.display = 'flex';
  el.readSheetBody.onclick = (ev) => {
    const tf = ev.target.closest('button[data-taf]');
    if (tf) { state.tafsirId = +tf.dataset.taf; openReadSheet(n, i); return; }
    const b = ev.target.closest('button[data-a]'); if (!b) return;
    if (b.dataset.a === 'play') { const a = new Audio(audioUrl(n, i)); a.onerror = () => toast('مفيش تسجيل للآية دي بالقارئ الحالي.'); a.play().catch(() => {}); }
    if (b.dataset.a === 'test') { el.readSheet.style.display = 'none'; openPractice(n, i); }
  };
  const box = document.getElementById('rsTafBody');
  try {
    const r = await fetch('https://api.quran.com/api/v4/tafsirs/' + state.tafsirId + '/by_ayah/' + n + ':' + (i + 1));
    const d = await r.json();
    const txt = stripTags(d.tafsir.text || '');
    box.textContent = txt || 'مفيش تفسير للآية دي في المصدر.';
  } catch {
    box.textContent = 'مش عارفين نحمّل التفسير. اتأكد من الإنترنت وجرّب تاني.';
  }
}

/* ---------- prayer times ---------- */
const PRAYERS = [['fajr','الفجر'],['sunrise','الشروق'],['dhuhr','الظهر'],['asr','العصر'],['maghrib','المغرب'],['isha','العشاء']];
let place = loadJSON(K_PLACE, { city: 'القاهرة', lat: 30.0444, lng: 31.2357, tz: 'Africa/Cairo', method: 'egypt' });
let prayerTimer = null, cities = [];

function todayTimes() {
  const off = tzOffsetFor(new Date(), place.tz);
  return computeTimes(new Date(), place.lat, place.lng, off, place.method);
}
function nextPrayer(times) {
  const now = new Date();
  const mins = now.getHours() * 60 + now.getMinutes();
  for (const [k, label] of PRAYERS) {
    const v = times[k];
    if (v == null) continue;
    if (v * 60 > mins) return { key: k, label, at: v };
  }
  return { key: 'fajr', label: 'الفجر', at: times.fajr, tomorrow: true };
}
function renderPrayerCard() {
  if (!el.prayerCard) return;
  el.prayerCard.hidden = false;
  const t = todayTimes();
  const n = nextPrayer(t);
  el.pcName.textContent = 'مواقيت الصلاة · ' + place.city;
  el.pcNext.textContent = 'باقي على ' + n.label;
  el.pcTime.textContent = fmtTime(n.at);
}
function renderPrayerScreen() {
  const t = todayTimes();
  const n = nextPrayer(t);
  el.ptCity.textContent = place.city;
  const d = new Date();
  el.ptDate.textContent = d.toLocaleDateString('ar-EG', { weekday: 'long', day: 'numeric', month: 'long' });
  el.ptList.innerHTML = '';
  for (const [k, label] of PRAYERS) {
    const row = document.createElement('div');
    row.className = 'pt-row' + (k === n.key ? ' now' : '');
    row.innerHTML = '<span class="nm">' + label + '</span>' + (k === n.key ? '<span class="prog-chip">الجاية</span>' : '') +
      '<span class="tm">' + fmtTime(t[k]) + '</span>';
    el.ptList.appendChild(row);
  }
  el.ptNote.textContent = 'طريقة الحساب: ' + (METHODS[place.method] || METHODS.egypt).name +
    ' · كل الحساب على جهازك من غير إنترنت. الأوقات تقريبية؛ اتأكد من مسجدك.';
  clearInterval(prayerTimer);
  prayerTimer = setInterval(() => { renderPrayerCard(); if (!el.prayer.hidden) renderPrayerScreen(); }, 60000);
}
async function loadCities() {
  if (cities.length) return cities;
  try { cities = await (await fetch('data/cities.json')).json(); } catch { cities = []; }
  return cities;
}
async function openPrayer() {
  show('prayer');
  renderPrayerScreen();
  await loadCities();
}
function renderCityList() {
  const q = norm(el.citySearch.value || '');
  el.cityList.innerHTML = '';
  let n = 0;
  for (const c of cities) {
    if (q && !norm(c.n).includes(q)) continue;
    n++;
    const b = document.createElement('button');
    b.style.cssText = 'text-align:right;padding:10px 13px;border-radius:12px;border:1px solid ' + (c.n === place.city ? '#0b3b2e' : '#e8e0cd') + ';background:' + (c.n === place.city ? '#eef3ee' : '#fff') + ';font-size:14px;font-family:inherit';
    b.textContent = c.n;
    b.onclick = () => { place = { ...place, city: c.n, lat: c.lat, lng: c.lng, tz: c.tz }; saveJSON(K_PLACE, place); renderCityList(); renderPrayerScreen(); renderPrayerCard(); };
    el.cityList.appendChild(b);
  }
  if (!n) el.cityList.innerHTML = '<div style="font-size:13px;color:#6f7a72">مفيش نتايج</div>';
}
function renderMethodList() {
  el.methodList.innerHTML = '';
  for (const [id, m] of Object.entries(METHODS)) {
    const b = document.createElement('button');
    const on = id === place.method;
    b.style.cssText = 'text-align:right;padding:10px 13px;border-radius:12px;border:1px solid ' + (on ? '#0b3b2e' : '#e8e0cd') + ';background:' + (on ? '#eef3ee' : '#fff') + ';font-size:14px;font-family:inherit';
    b.textContent = (on ? '✓ ' : '') + m.name;
    b.onclick = () => { place = { ...place, method: id }; saveJSON(K_PLACE, place); renderMethodList(); renderPrayerScreen(); renderPrayerCard(); };
    el.methodList.appendChild(b);
  }
}

/* ---------- riwayat ---------- */
const RIWAYAT = [
  ['حفص عن عاصم', 'أشهر رواية في مصر والمشرق ومعظم المصاحف المطبوعة اليوم. متاحة في التطبيق بالتسميع والتفسير والصوت.', 1],
  ['ورش عن نافع', 'رواية أهل المغرب العربي (المغرب والجزائر وتونس وليبيا) وأجزاء من غرب أفريقيا. متاحة للقراءة.', 1],
  ['قالون عن نافع', 'الراوية التانية لنافع، مشهورة في ليبيا وتونس. متاحة للقراءة.', 1],
  ['شعبة عن عاصم', 'الراوية التانية للإمام عاصم، تختلف عن حفص في بعض الكلمات. متاحة للقراءة.', 1],
  ['السوسي عن أبي عمرو', 'الراوية التانية لأبي عمرو البصري. متاحة للقراءة.', 1],
  ['الدوري عن أبي عمرو', 'مشهورة في السودان وأجزاء من غرب أفريقيا. متاحة للقراءة.', 1],
  ['البزي عن ابن كثير', 'رواية أهل مكة. متاحة للقراءة.', 1],
  ['هشام وابن ذكوان عن ابن عامر', 'رواية أهل الشام. لسه مش متاحة في التطبيق.', 0],
  ['خلف وخلاد عن حمزة', 'من روايات الإمام حمزة. لسه مش متاحة في التطبيق.', 0],
  ['أبو الحارث والدوري عن الكسائي', 'من روايات الإمام الكسائي. لسه مش متاحة في التطبيق.', 0],
];
function renderRiwayat() {
  el.riwayatList.innerHTML = RIWAYAT.map(([n, d, ok]) =>
    '<div style="background:' + (ok ? '#eef3ee' : '#faf7ef') + ';border:1px solid ' + (ok ? '#0b3b2e' : '#eee6d3') + ';border-radius:12px;padding:10px 12px">' +
    '<div style="font-size:14.5px;font-weight:700;color:#0b3b2e">' + n + (ok ? ' ✓' : '') + '</div>' +
    '<div style="font-size:13px;line-height:1.9;color:#4b5563;margin-top:3px">' + d + '</div></div>').join('');
}

/* ---------- events ---------- */
el.micBtn.onclick = toggleMic;
el.practiceBook.onclick = async () => { if (state.rec) state.rec.stop(); await loadSurah(state.surah); openMushaf(pageOfAyah(state.surah, state.idx)); };
el.mBack.onclick = () => { show('home'); renderHome(); };
el.mGo.onclick = () => { const e = (state.pages && state.pages[(state.page||1)-1]) || []; if (e.length) openPractice(e[0][0], e[0][1] - 1); };
el.mPrev.onclick = () => turnPage(-1);
el.mNext.onclick = () => turnPage(1);
el.mTapC.onclick = () => { el.mushaf.classList.toggle('zen'); setTimeout(() => { if (!el.mushaf.hidden) fitPage(); }, 300); };
el.mTapL.onclick = () => turnPage(1);
el.mTapR.onclick = () => turnPage(-1);
el.mContent.addEventListener('click', (ev) => {
  const a = ev.target.closest('.m-ay'); if (!a) return;
  openReadSheet(+a.dataset.s, +a.dataset.a - 1);
});
let touchX = null;
el.mFrame.addEventListener('touchstart', (e) => { touchX = e.touches[0].clientX; }, { passive: true });
el.mFrame.addEventListener('touchend', (e) => {
  if (touchX == null) return;
  const dx = e.changedTouches[0].clientX - touchX;
  if (Math.abs(dx) > 50) turnPage(dx > 0 ? -1 : 1);
  touchX = null;
}, { passive: true });
window.addEventListener('resize', () => { if (!el.mushaf.hidden) fitPage(); });
// keep the page fitted whenever the frame changes height (toast, banner, address bar, rotation)
if (window.ResizeObserver) {
  const ro = new ResizeObserver(() => {
    if (el.mushaf.hidden) return;
    cancelAnimationFrame(state.__fitRaf);
    state.__fitRaf = requestAnimationFrame(fitPage);
  });
  const pg = document.querySelector('.m-page');
  if (pg) ro.observe(pg);
}
window.addEventListener('keydown', (e) => {
  if (el.mushaf.hidden) return;
  if (e.key === 'ArrowLeft') turnPage(1);
  if (e.key === 'ArrowRight') turnPage(-1);
});
el.readSheetClose.onclick = () => { el.readSheet.style.display = 'none'; };
el.readSheet.addEventListener('click', (e) => { if (e.target === el.readSheet) el.readSheet.style.display = 'none'; });
if (el.riwayatBtn) el.riwayatBtn.onclick = () => { renderRiwayat(); el.riwayatSheet.style.display = 'flex'; };
if (el.riwayatClose) el.riwayatClose.onclick = () => { el.riwayatSheet.style.display = 'none'; };
if (el.riwayatSheet) el.riwayatSheet.addEventListener('click', (e) => { if (e.target === el.riwayatSheet) el.riwayatSheet.style.display = 'none'; });
if (el.prayerCard) el.prayerCard.onclick = openPrayer;
if (el.prayerBack) el.prayerBack.onclick = () => { show('home'); renderHome(); };
if (el.prayerSettings) el.prayerSettings.onclick = async () => { await loadCities(); renderCityList(); renderMethodList(); el.prayerSheet.style.display = 'flex'; };
if (el.prayerSheetClose) el.prayerSheetClose.onclick = () => { el.prayerSheet.style.display = 'none'; };
if (el.citySearch) el.citySearch.oninput = renderCityList;
if (el.gpsBtn) el.gpsBtn.onclick = () => {
  if (!navigator.geolocation) { toast('الجهاز مش بيدعم تحديد الموقع.'); return; }
  el.gpsBtn.textContent = 'بنحدد موقعك…';
  navigator.geolocation.getCurrentPosition(
    (pos) => {
      const tz = Intl.DateTimeFormat().resolvedOptions().timeZone || place.tz;
      place = { ...place, city: 'موقعي الحالي', lat: +pos.coords.latitude.toFixed(4), lng: +pos.coords.longitude.toFixed(4), tz };
      saveJSON(K_PLACE, place);
      el.gpsBtn.textContent = '📍 استخدم موقعي الحالي (GPS)';
      renderCityList(); renderPrayerScreen(); renderPrayerCard();
      toast('اتحدد موقعك: ' + place.lat + ', ' + place.lng);
    },
    () => { el.gpsBtn.textContent = '📍 استخدم موقعي الحالي (GPS)'; toast('مقدرناش نحدد موقعك. اختار مدينة من القايمة.'); },
    { timeout: 10000 }
  );
};
el.backBtn.onclick = () => { if (state.rec) state.rec.stop(); show('home'); renderHome(); };
el.startBtn.onclick = () => { const n = last ? last.s : 1; openPractice(n, last ? last.i : 0); };
el.demoBtn.onclick = runDemo;
el.hideBtn.onclick = () => { state.hidden = !state.hidden; el.ayahText.classList.toggle('blur', state.hidden); el.hideBtn.style.background = state.hidden ? '#e6efe6' : '#fff'; setMicIdle(); };
el.listenBtn.onclick = () => {
  const a = new Audio(audioUrl(state.surah, state.idx));
  a.onerror = () => toast('القارئ ده مش عنده التسجيل للآية دي — اختار قارئ تاني من الإعدادات.');
  a.play().catch(() => toast('مش عارفين نشغل الصوت.'));
};
el.retryBtn.onclick = () => { el.resultSlot.innerHTML = ''; el.retryBtn.hidden = true; el.ayahText.querySelectorAll('.w').forEach(s => s.className = 'w'); el.micHint.textContent = 'اضغط واقرأ الآية'; };
el.searchInput.oninput = renderHome;
const recSearch = document.querySelector('#reciterSearch');
if (recSearch) recSearch.oninput = () => renderReciters();
el.settingsBtn.onclick = () => { const f=document.querySelector('#reciterSearch'); if(f) f.value=''; renderRiwayah(); renderReciters(); el.settings.style.display = 'flex'; };
el.settingsClose.onclick = () => { el.settings.style.display = 'none'; };
el.settings.addEventListener('click', (e) => { if (e.target === el.settings) el.settings.style.display = 'none'; });
document.addEventListener('visibilitychange', () => { if (document.hidden && state.rec) state.rec.stop(); });
window.addEventListener('offline', () => toast('أوفلاين — السور اللي فتحتها قبل كده شغالة.'));

let toastT;
function toast(msg, ms = 4000) {
  // a mushaf page must never be covered by a message: flash the header line instead
  if (el.mushaf && !el.mushaf.hidden) {
    if (!el.mJuz) return;
    clearTimeout(toastT);
    const base = state.juzBase || '';
    el.mJuz.textContent = msg;
    el.mJuz.classList.add('flash');
    toastT = setTimeout(() => {
      el.mJuz.textContent = state.juzBase || base;
      el.mJuz.classList.remove('flash');
    }, ms);
    return;
  }
  const all = [el.noticeHome, el.noticePractice].filter(Boolean);
  let box = el.noticeHome;
  if (!el.practice.hidden) box = el.noticePractice;
  all.forEach(b => { if (b !== box) b.hidden = true; });
  box.textContent = msg; box.hidden = false;
  clearTimeout(toastT); toastT = setTimeout(() => { box.hidden = true; }, ms);
}

/* ---------- boot ---------- */
el.loadbar.classList.add('show');
loadIndex().then(() => renderHome()).catch(() => { el.listTitle.textContent = 'مش عارفين نحمّل قايمة السور'; });
try { renderPrayerCard(); } catch (e) { console.error(e); }
loadModel();
if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => {});
window.__app = { state, analyze, openPractice, toggleMic, openMushaf, turnPage, progress: () => progress, reciter: () => reciter };
