import csv, glob, json, os, re, shutil, sys, zipfile

ID, ZIP = sys.argv[1], sys.argv[2]
APP = '/workspace/quran-app'
OUT, FONTS = f'{APP}/data/{ID}', f'{APP}/fonts'
tmp = f'/tmp/bpkg-{ID}'
shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp, exist_ok=True)
zipfile.ZipFile(ZIP).extractall(tmp)
txt = glob.glob(f'{tmp}/**/*.txt', recursive=True)[0]
ttf = glob.glob(f'{tmp}/**/*.ttf', recursive=True)[0]
rows = list(csv.DictReader(open(txt, encoding='utf-8-sig'), delimiter='\t'))
col = 'aya_text_unicode' if 'aya_text_unicode' in rows[0] else 'aya_text'

MARK = re.compile(r'[\s\u00a0]+(?:[\u06dd\u06de][\u0660-\u0669\u06f0-\u06f9]*|[\uFC00-\uFDFF])\s*$')
def clean(t):
    t2 = MARK.sub('', t)
    if t2 == t:
        raise SystemExit(f'{ID}: could not strip end-of-ayah marker: {t[-12:]!r}')
    return re.sub(r'[\s\u00a0]+', ' ', t2).strip()

hafs = json.load(open(f'{APP}/data/index.json'))
place = {s['n']: s['place'] for s in hafs}
name = {s['n']: s['name'] for s in hafs}

per, pages = {}, {}
for r in rows:
    s, a, p, j, i = (int(r['sura_no']), int(r['aya_no']), int(str(r['page']).split('-')[0]),
                     int(str(r['jozz']).split('-')[0]), int(r['id']))
    per.setdefault(s, []).append((a, p, j, clean(r[col])))
    pages.setdefault(p, []).append((i, s, a, j))
npages = max(pages)
empty = [p for p in range(1, npages + 1) if p not in pages]
page_list = [[[s, a, j] for (_, s, a, j) in sorted(pages[p])] for p in range(1, npages + 1)]

os.makedirs(OUT, exist_ok=True)
index = []
for s in range(1, 115):
    ay = sorted(per[s], key=lambda x: x[0])
    nums = [x[0] for x in ay]
    assert nums == list(range(1, len(ay) + 1)), f'{ID} sura {s}: ayah numbers {nums[:5]}'
    w = [x[3].split(' ') for x in ay]
    m = [[x[1], x[2], 0, 0] for x in ay]
    json.dump({'w': w, 'm': m}, open(f'{OUT}/{s}.json', 'w'), ensure_ascii=False)
    index.append({'n': s, 'name': name[s], 'ayahs': len(ay), 'place': place[s]})
json.dump(index, open(f'{OUT}/index.json', 'w'), ensure_ascii=False)
json.dump(page_list, open(f'{OUT}/pages.json', 'w'), ensure_ascii=False)
shutil.copy(ttf, f'{FONTS}/kfgqpc-{ID}.ttf')
print(json.dumps({'id': ID, 'ayahs': len(rows), 'pages': npages, 'empty_pages': empty,
                  'surahs': len(index), 'font': os.path.basename(ttf),
                  'font_kb': round(os.path.getsize(ttf) / 1024)}, ensure_ascii=False))
