"""Clean every BCMID image and write a per-image log: run_prep.py DATA_DIR OUT_DIR"""
import os, sys, glob, csv
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bcmid_prep import clean_mammogram, clean_ultrasound


def work(args):
    src, dst, mod = args
    if os.path.getsize(src) == 0:
        return {'file': src, 'modality': mod, 'status': 'excluded: empty file (0 bytes)'}
    try:
        im, info = (clean_mammogram if mod == 'Mammogram' else clean_ultrasound)(src)
    except Exception as e:
        return {'file': src, 'modality': mod, 'status': f'excluded: unreadable ({e})'}
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    im.save(dst)
    return {'file': src, 'modality': mod, 'status': 'ok', 'out': dst, 'w': im.width, 'h': im.height, **info}


if __name__ == '__main__':
    data, out = sys.argv[1], sys.argv[2]
    jobs = [(p, os.path.join(out, os.path.relpath(p, data)), mod)
            for mod in ('Mammogram', 'Ultrasound') for p in sorted(glob.glob(os.path.join(data, '*', mod, '*.png')))]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(work, jobs, chunksize=4))
    keys = sorted({k for r in rows for k in r}, key=lambda k: ['file', 'modality', 'status', 'out'].index(k) if k in ('file', 'modality', 'status', 'out') else 9)
    with open(os.path.join(out, 'prep_log.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, keys); wr.writeheader(); wr.writerows(rows)
    print('processed', len(rows))
