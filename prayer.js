// Offline prayer-time calculation (PrayTimes-style solar algorithm). No network, no API.
const DEG = Math.PI / 180;
const sin = (d) => Math.sin(d * DEG), cos = (d) => Math.cos(d * DEG);
const tan = (d) => Math.tan(d * DEG);
const asin = (x) => Math.asin(x) / DEG, acos = (x) => Math.acos(x) / DEG, atan2 = (y, x) => Math.atan2(y, x) / DEG;
const fixAngle = (a) => ((a % 360) + 360) % 360;
const fixHour = (h) => ((h % 24) + 24) % 24;

export const METHODS = {
  egypt:    { name: 'الهيئة المصرية العامة للمساحة', fajr: 19.5, isha: 17.5 },
  umm:      { name: 'أم القرى (مكة)',                fajr: 18.5, ishaMin: 90 },
  mwl:      { name: 'رابطة العالم الإسلامي',          fajr: 18,   isha: 17 },
  isna:     { name: 'ISNA (أمريكا الشمالية)',         fajr: 15,   isha: 15 },
  karachi:  { name: 'جامعة العلوم الإسلامية كراتشي',  fajr: 18,   isha: 18 },
  dubai:    { name: 'الإمارات',                       fajr: 18.2, isha: 18.2 },
};

function julian(y, m, d) {
  if (m <= 2) { y -= 1; m += 12; }
  const A = Math.floor(y / 100), B = 2 - A + Math.floor(A / 4);
  return Math.floor(365.25 * (y + 4716)) + Math.floor(30.6001 * (m + 1)) + d + B - 1524.5;
}
function sunPosition(jd) {
  const D = jd - 2451545.0;
  const g = fixAngle(357.529 + 0.98560028 * D);
  const q = fixAngle(280.459 + 0.98564736 * D);
  const L = fixAngle(q + 1.915 * sin(g) + 0.020 * sin(2 * g));
  const e = 23.439 - 0.00000036 * D;
  const RA = fixHour(atan2(cos(e) * sin(L), cos(L)) / 15);
  return { decl: asin(sin(e) * sin(L)), eqt: q / 15 - RA };
}

export function computeTimes(date, lat, lng, tzHours, methodId = 'egypt') {
  const M = METHODS[methodId] || METHODS.egypt;
  const jd = julian(date.getFullYear(), date.getMonth() + 1, date.getDate()) - lng / (15 * 24);
  const midDay = (t) => fixHour(12 - sunPosition(jd + t).eqt);
  const angleTime = (angle, t, ccw) => {
    const decl = sunPosition(jd + t).decl;
    const noon = midDay(t);
    const v = (-sin(angle) - sin(decl) * sin(lat)) / (cos(decl) * cos(lat));
    if (v > 1 || v < -1) return NaN;
    const h = acos(v) / 15;
    return noon + (ccw ? -h : h);
  };
  const asrTime = (factor, t) => {
    const decl = sunPosition(jd + t).decl;
    const angle = -atan2(1, factor + tan(Math.abs(lat - decl)));
    return angleTime(angle, t, false);
  };
  const riseSet = 0.833;
  const t = {
    fajr: angleTime(M.fajr, 5 / 24, true),
    sunrise: angleTime(riseSet, 6 / 24, true),
    dhuhr: midDay(12 / 24),
    asr: asrTime(1, 13 / 24),
    sunset: angleTime(riseSet, 18 / 24, false),
  };
  t.maghrib = t.sunset;
  t.isha = M.ishaMin ? t.maghrib + M.ishaMin / 60 : angleTime(M.isha, 18 / 24, false);
  const shift = (h) => (isNaN(h) ? null : fixHour(h + tzHours - lng / 15));
  const out = {};
  for (const k of ['fajr', 'sunrise', 'dhuhr', 'asr', 'maghrib', 'isha']) out[k] = shift(t[k]);
  return out;
}

export function fmt(h) {
  if (h == null || isNaN(h)) return '—';
  let hh = Math.floor(h), mm = Math.round((h - hh) * 60);
  if (mm === 60) { mm = 0; hh = (hh + 1) % 24; }
  const p = (n) => String(n).padStart(2, '0');
  return p(hh) + ':' + p(mm);
}

export function tzOffsetFor(date, iana) {
  try {
    const dtf = new Intl.DateTimeFormat('en-US', { timeZone: iana, hour12: false, year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit' });
    const p = {};
    for (const part of dtf.formatToParts(date)) p[part.type] = part.value;
    const asUTC = Date.UTC(+p.year, +p.month - 1, +p.day, +p.hour % 24, +p.minute, +p.second);
    return (asUTC - date.getTime()) / 3600000;
  } catch { return -date.getTimezoneOffset() / 60; }
}
