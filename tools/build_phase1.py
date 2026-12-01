"""Builds BCMID_Phase1_Colab.ipynb (and a .py of its code cells for local smoke tests).

usage: build_phase1.py OUT.ipynb OUT_smoke.py PREP_MODULE.py STATS_MODULE.py FOLDS.csv
"""
import json, sys, pathlib, csv, collections

out_nb, out_py, prep_src, stats_src, folds_src = sys.argv[1:6]
PREP = pathlib.Path(prep_src).read_text(encoding='utf-8')
STATS = pathlib.Path(stats_src).read_text(encoding='utf-8')
FOLDS = pathlib.Path(folds_src).read_text(encoding='utf-8').strip()
with open(pathlib.Path(folds_src).with_name('images.csv'), newline='') as f:
    EXPECTED = dict(sorted(collections.Counter(r['modality'] for r in csv.DictReader(f)).items()))
for src in (PREP, STATS):
    assert '"""' not in src, 'embedded modules must not contain triple double quotes'

cells = []
def md(s): cells.append(("markdown", s.strip("\n")))
def code(s): cells.append(("code", s.strip("\n")))

md("""
# BCMID — Phase 1: 3 backbones × 3 inputs, fixed folds, statistics

**Stage A** trains MobileNetV3-Large, EfficientNet-B0 and ResNet18 on ultrasound and on mammograms (seed 42) for every
fold in the Phase 0 fold file (`folds_v2.csv`: repeat case numbers grouped as one person); Fusion = mean of the two patient scores → 9 models.
**Stage B** re-trains the best of the 9 with seeds 43 and 44 for seed variance.

Runs on **Colab** or **Kaggle** (the platform is detected automatically).

*Colab:* outputs go to `My Drive/BCMID_runs/phase1_v2/` (the first run with `folds_v1` stays in `phase1/`). Each (seed, backbone, modality, fold) unit is saved as soon as it
finishes and skipped on re-run, so if Colab disconnects, reconnect and Run all again.

*Kaggle:* add the BCMID dataset (the uploaded `BCMID.zip`, extracted or not) as input; optionally also the earlier
`oof_predictions.csv` (ResNet18 gap diagnostic) and the output of a previous version of this notebook (finished units are
copied in and skipped). Settings: Accelerator GPU T4 or P100, Internet on (ImageNet weights). Use **Save Version → Save &
Run All (Commit)** so it runs in the background; outputs land in `/kaggle/working/BCMID_runs/phase1_v2/` (Output tab).

Outputs:
`oof_all.csv` (patient-level OOF probabilities, every seed/model/pooling — all later tests use this file),
`results.csv`, `delong.csv`, `gap_diagnostic.csv`, `seed_variance.csv`, `phase1_results.md`, `roc_phase1.png`.

Runtime: T4 GPU. Expect roughly 2–2.5 h for Stage A and 1–1.5 h for Stage B.
""")

code("""
import os, sys, time
IN_COLAB = 'google.colab' in sys.modules
IN_KAGGLE = os.path.isdir(os.environ.get('BCMID_KAGGLE_IN', '/kaggle/input'))

# --- config -----------------------------------------------------------------
if IN_KAGGLE:
    KAGGLE_IN  = os.environ.get('BCMID_KAGGLE_IN', '/kaggle/input')
    ZIP_PATH   = os.environ.get('BCMID_ZIP', '')
    DATA_DIR   = os.environ.get('BCMID_DATA', '/tmp/BCMID')        # used only if the dataset is a raw zip
    CLEAN_DIR  = os.environ.get('BCMID_CLEAN', '/tmp/bcmid_clean')  # /tmp: keep cleaned images out of the Output
    RUNS_DIR   = os.environ.get('BCMID_RUNS', '/kaggle/working/BCMID_runs')
else:
    DRIVE      = '/content/drive/MyDrive'
    ZIP_PATH   = os.environ.get('BCMID_ZIP', f'{DRIVE}/BCMID.zip')
    DATA_DIR   = os.environ.get('BCMID_DATA', '/content/BCMID')
    CLEAN_DIR  = os.environ.get('BCMID_CLEAN', '/content/bcmid_clean')
    RUNS_DIR   = os.environ.get('BCMID_RUNS', f'{DRIVE}/BCMID_runs')
FOLDS_PATH = f'{RUNS_DIR}/folds_v2.csv'  # v2: repeat case numbers grouped (v1 = folds.csv, first Phase 1 run)
P1_DIR     = f'{RUNS_DIR}/phase1_v2'
PRED_DIR   = f'{P1_DIR}/preds'          # one CSV per (seed, backbone, modality, fold)
CKPT_DIR   = f'{P1_DIR}/checkpoints'    # primary seed only

BACKBONES  = ['mobilenet_v3_large', 'efficientnet_b0', 'resnet18']
MODALITIES = ['Ultrasound', 'Mammogram']
INPUTS     = ['Ultrasound', 'Mammogram', 'Fusion']
PRIMARY_SEED = 42
EXTRA_SEEDS  = [43, 44]                 # Stage B, best model only
N_FOLDS    = 5
IMG_SIZE   = {'Ultrasound': 384, 'Mammogram': 512}
BATCH      = {'mobilenet_v3_large': 32, 'efficientnet_b0': 24, 'resnet18': 32}
EPOCHS, PATIENCE, LR, WEIGHT_DECAY = 25, 7, 3e-4, 1e-4
NUM_WORKERS = 0   # images are pre-loaded into RAM: no worker processes (they could deadlock silently)
N_BOOT     = 2000
SMOKE      = os.environ.get('BCMID_SMOKE') == '1'  # tiny local test run
if SMOKE:
    EPOCHS, IMG_SIZE, NUM_WORKERS, N_BOOT = 1, {'Ultrasound': 64, 'Mammogram': 64}, 0, 200
    BATCH = {b: 4 for b in BACKBONES}
""")

code("""
# --- Colab: mount Drive and unzip the dataset | Kaggle: locate inputs ---------
import glob, shutil
def find_data_root(root):
    '''Folder holding the raw patient folders (the zip may unpack one level deeper); None if not there.'''
    hits = glob.glob(os.path.join(root, '**', '*_US_MG_Report.pdf'), recursive=True)  # only raw folders carry the reports
    return os.path.dirname(os.path.dirname(hits[0])) if hits else None

if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    if find_data_root(DATA_DIR) is None:   # missing, or left empty by an interrupted unzip: unzip again
        assert os.path.exists(ZIP_PATH), f'{ZIP_PATH} not found: put BCMID.zip in My Drive or set BCMID_ZIP'
        shutil.rmtree(DATA_DIR, ignore_errors=True)
        !cp "{ZIP_PATH}" /content/BCMID.zip
        !mkdir -p "{DATA_DIR}" && unzip -q /content/BCMID.zip -d "{DATA_DIR}" && rm /content/BCMID.zip
    !nvidia-smi --query-gpu=name,memory.total --format=csv
elif IN_KAGGLE:
    # dataset: Kaggle extracts uploaded zips, so look for a patient folder; otherwise unzip a BCMID.zip from the inputs
    if find_data_root(KAGGLE_IN):
        DATA_DIR = find_data_root(KAGGLE_IN)
    elif find_data_root(DATA_DIR) is None:
        ZIP_PATH = ZIP_PATH or (glob.glob(os.path.join(KAGGLE_IN, '**', 'BCMID*.zip'), recursive=True) or [''])[0]
        assert ZIP_PATH, 'BCMID dataset not found: add it to this notebook with "Add Input"'
        shutil.rmtree(DATA_DIR, ignore_errors=True)
        !mkdir -p "{DATA_DIR}" && unzip -q "{ZIP_PATH}" -d "{DATA_DIR}"
    os.makedirs(PRED_DIR, exist_ok=True)
    # resume: copy finished units from a previous version's output attached as input
    for f in glob.glob(os.path.join(KAGGLE_IN, '**', os.path.basename(P1_DIR), 'preds', '*.csv'), recursive=True):
        if not os.path.exists(os.path.join(PRED_DIR, os.path.basename(f))):
            shutil.copy(f, PRED_DIR)
    print('finished units carried over:', len(glob.glob(os.path.join(PRED_DIR, '*.csv'))))
    # earlier ResNet18 OOF predictions for the gap diagnostic (optional)
    old = glob.glob(os.path.join(KAGGLE_IN, '**', 'oof_predictions.csv'), recursive=True)
    if old:
        os.makedirs(os.path.join(RUNS_DIR, 'resnet18'), exist_ok=True)
        shutil.copy(old[0], os.path.join(RUNS_DIR, 'resnet18', 'oof_predictions.csv'))
    print('earlier ResNet18 OOF:', old[0] if old else 'not attached (gap diagnostic runs on the new models only)')
    !nvidia-smi --query-gpu=name,memory.total --format=csv
for d in (PRED_DIR, CKPT_DIR):
    os.makedirs(d, exist_ok=True)   # only after mounting: Drive won't mount over a non-empty folder
DATA_DIR = find_data_root(DATA_DIR) or DATA_DIR
n_patients = len(glob.glob(os.path.join(DATA_DIR, '*', 'Mammogram')))
print('dataset:', DATA_DIR, '|', n_patients, 'patient folders')
assert n_patients > 0, f'no patient folders under {DATA_DIR}: check that BCMID.zip unzipped (or delete {DATA_DIR} and re-run)'
""")

code('''
# --- fold file (v2): written once, then always read back; must match this notebook's copy ---
FOLDS_CSV = """
''' + FOLDS + '''
"""
if not os.path.exists(FOLDS_PATH):
    with open(FOLDS_PATH, 'w') as f:
        f.write(FOLDS_CSV.strip() + '\\n')
with open(FOLDS_PATH) as f:
    assert f.read().strip() == FOLDS_CSV.strip(), f'{FOLDS_PATH} differs from the Phase 0 fold file'
''')

code('''
# --- embedded modules: image cleaning (Phase 0) and statistics ----------------
PREP_SRC = r"""
''' + PREP + '''
"""
STATS_SRC = r"""
''' + STATS + '''
"""
MOD_DIR = os.path.dirname(os.path.abspath(CLEAN_DIR))
os.makedirs(MOD_DIR, exist_ok=True)
for name, src in (('bcmid_prep.py', PREP_SRC), ('bcmid_stats.py', STATS_SRC)):
    with open(os.path.join(MOD_DIR, name), 'w', encoding='utf-8') as f:
        f.write(src)
sys.path.insert(0, MOD_DIR)
''')

code("""
import glob, random, numpy as np, pandas as pd, torch
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from bcmid_prep import clean_mammogram, clean_ultrasound

folds = pd.read_csv(FOLDS_PATH, dtype={'pid': str, 'group': str})
assert len(folds) == 327, f'unexpected fold file: {len(folds)} patients'
if SMOKE:
    folds = folds.groupby(['fold', 'y']).head(3)

def clean_one(args):
    src, mod = args
    dst = os.path.join(CLEAN_DIR, os.path.relpath(src, DATA_DIR))
    if os.path.getsize(src) == 0:
        return src, mod, None, 'empty file (0 bytes)'
    if os.path.exists(dst):
        return src, mod, dst, 'ok'
    try:
        im, info = (clean_mammogram if mod == 'Mammogram' else clean_ultrasound)(src)
    except Exception as e:
        return src, mod, None, f'unreadable ({e})'
    if info.get('blank'):
        return src, mod, None, 'blank ultrasound frame'
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    im.save(dst)
    return src, mod, dst, 'ok'

EXPECTED_COUNTS = __EXPECTED_COUNTS__  # usable images per modality in the Phase 0 report
jobs = [(p, mod) for pid in folds['pid'] for mod in MODALITIES
        for p in sorted(glob.glob(os.path.join(DATA_DIR, pid, mod, '*.png')))]
assert jobs, (f'no images found under DATA_DIR={DATA_DIR} for the {len(folds)} patients in the fold file: '
              're-run the mount/unzip cell above (it must print "332 patient folders")')
Pool = ProcessPoolExecutor if sys.platform.startswith('linux') else ThreadPoolExecutor  # processes need fork
with Pool() as ex:
    res = pd.DataFrame(list(ex.map(clean_one, jobs, chunksize=4)), columns=['path', 'modality', 'cached', 'status'])
print(res['status'].value_counts().to_string())
images = res[res.status == 'ok'].assign(pid=lambda d: d['path'].map(lambda p: os.path.basename(os.path.dirname(os.path.dirname(p)))))
images = images.merge(folds[['pid', 'y']], on='pid')
counts = images.groupby('modality').size().to_dict()
print('usable images:', counts, '| patients:', images.pid.nunique())
if not SMOKE:
    assert counts == EXPECTED_COUNTS, f'image counts differ from the Phase 0 report: {EXPECTED_COUNTS}'
""")

code("""
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms as T
from sklearn.metrics import roc_auc_score

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
HFLIP = {'Ultrasound': True, 'Mammogram': False}  # mammograms are side-normalised (chest wall left): no flips

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def letterbox(im):
    s = max(im.size)
    canvas = Image.new(im.mode, (s, s))
    canvas.paste(im, (0, (s - im.height) // 2))  # left-aligned: chest wall stays on the left edge
    return canvas

def make_tf(size, train, hflip):
    if train:
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            T.RandomHorizontalFlip(0.5 if hflip else 0.0),
            T.RandomRotation(10),
            T.ColorJitter(0.2, 0.2),
            T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])

RAM = {}  # cleaned image path -> letterboxed greyscale image at training size, loaded once per session

def preload(mod):
    paths = [p for p in images.loc[images.modality == mod, 'cached'] if p not in RAM]
    size = IMG_SIZE[mod]
    for p in paths:
        RAM[p] = letterbox(Image.open(p).convert('L')).resize((size, size), Image.BILINEAR)
    if paths:
        print(f'loaded {len(paths)} {mod} images into RAM', flush=True)

class ImgDS(Dataset):
    def __init__(self, df, tf):
        self.paths, self.y, self.pid, self.tf = df['cached'].tolist(), df['y'].tolist(), df['pid'].tolist(), tf
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        return self.tf(RAM[self.paths[i]].convert('RGB')), torch.tensor(self.y[i], dtype=torch.float32), i

def build_model(backbone):
    pre = not SMOKE
    if backbone == 'resnet18':
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pre else None)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, 1))
    elif backbone == 'efficientnet_b0':
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pre else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    elif backbone == 'mobilenet_v3_large':
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pre else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, 1)
    else:
        raise ValueError(backbone)
    return m.to(DEVICE)

@torch.no_grad()
def predict_images(model, df, mod, batch):
    '''Per-image probabilities (row order of df), with horizontal-flip TTA where flips are allowed.'''
    model.eval()
    dl = DataLoader(ImgDS(df, make_tf(IMG_SIZE[mod], False, HFLIP[mod])), batch_size=batch, num_workers=NUM_WORKERS)
    out = np.zeros(len(df))
    for x, _, idx in dl:
        x = x.to(DEVICE)
        with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
            logit = model(x)
            if HFLIP[mod]:
                logit = (logit + model(torch.flip(x, dims=[3]))) / 2
        out[idx.numpy()] = torch.sigmoid(logit.float()).squeeze(1).cpu().numpy()
    return out

def patient_auc(df, prob):
    p = pd.Series(prob, index=df.index).groupby(df['pid']).mean()
    y = df.groupby('pid')['y'].first()[p.index]
    return roc_auc_score(y, p) if y.nunique() > 1 else float('nan')
""")

code("""
def train_one(train_df, val_df, mod, backbone, tag, save_ckpt):
    model = build_model(backbone)
    pos = train_df['y'].mean()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, device=DEVICE))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler('cuda', enabled=DEVICE == 'cuda')
    bs = BATCH[backbone]
    dl = DataLoader(ImgDS(train_df, make_tf(IMG_SIZE[mod], True, HFLIP[mod])), batch_size=bs, shuffle=True,
                    num_workers=NUM_WORKERS, drop_last=len(train_df) > bs)
    best_auc, best_state, best_ep, wait = -1, None, 0, 0
    t_ep = time.time()
    for ep in range(EPOCHS):
        model.train(); total = 0
        for x, y, _ in dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
                loss = loss_fn(model(x).squeeze(1), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            total += loss.item() * len(y)
        sched.step()
        auc = patient_auc(val_df, predict_images(model, val_df, mod, bs))  # checkpoint selection on mean pooling
        print(f'    epoch {ep + 1:2d}  loss {total / len(train_df):.3f}  val AUC {auc:.3f}  ({time.time() - t_ep:.0f}s)', flush=True)
        t_ep = time.time()
        improved = not np.isnan(auc) and auc > best_auc
        if improved or best_state is None:
            best_auc, best_ep, wait = (auc if improved else best_auc), ep + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if wait >= PATIENCE:
            break
    model.load_state_dict(best_state)
    if save_ckpt:
        torch.save(best_state, os.path.join(CKPT_DIR, f'{tag}.pth'))
    print(f'    best epoch {best_ep}/{ep + 1}, val AUC {best_auc:.3f}')
    return model

def run_unit(seed, backbone, mod, k):
    '''Train one (seed, backbone, modality, fold) model; save val + test image predictions. Skips finished units.'''
    tag = f's{seed}_{backbone}_{mod.lower()}_fold{k}'
    out = os.path.join(PRED_DIR, f'{tag}.csv')
    if os.path.exists(out):
        return
    t0 = time.time()
    print(f'  {tag}', flush=True)
    preload(mod)
    seed_all(seed * 100 + k)
    te_p = folds.loc[folds.fold == k, 'pid']
    va_p = folds.loc[(folds.fold != k) & (folds[f'val_when_test_fold{k}'] == 1), 'pid']
    tr_p = folds.loc[(folds.fold != k) & (folds[f'val_when_test_fold{k}'] == 0), 'pid']
    mi = images[images.modality == mod]
    model = train_one(mi[mi.pid.isin(tr_p)], mi[mi.pid.isin(va_p)], mod, backbone, tag, seed == PRIMARY_SEED)
    parts = []
    for split, pids in (('val', va_p), ('test', te_p)):
        d = mi[mi.pid.isin(pids)]
        parts.append(pd.DataFrame({'seed': seed, 'backbone': backbone, 'modality': mod, 'fold': k, 'split': split,
                                   'pid': d['pid'].values, 'image': d['cached'].map(os.path.basename).values,
                                   'prob': predict_images(model, d, mod, BATCH[backbone])}))
    pd.concat(parts).to_csv(out + '.tmp', index=False)
    os.replace(out + '.tmp', out)  # only complete files count as finished
    del model; torch.cuda.empty_cache()
    print(f'    done in {(time.time() - t0) / 60:.1f} min')
""")

code("""
# --- Stage A: all 3 backbones x 2 modalities x 5 folds, primary seed ---------
for backbone in BACKBONES:
    print(f'\\n##### {backbone} (seed {PRIMARY_SEED})')
    for k in range(1, N_FOLDS + 1):
        for mod in MODALITIES:
            run_unit(PRIMARY_SEED, backbone, mod, k)
""")

code("""
# --- patient-level OOF table: every seed / backbone / input / pooling / fold / split ---------
from bcmid_stats import delong_paired, holm, youden_threshold, bootstrap_ci, gap_diagnostic

KEYS = ['seed', 'backbone', 'fold', 'split', 'pid']

def build_oof():
    img = pd.concat([pd.read_csv(f, dtype={'pid': str}) for f in sorted(glob.glob(os.path.join(PRED_DIR, '*.csv')))])
    g = img.groupby(KEYS + ['modality'])['prob']
    pat = pd.concat([g.mean().rename('mean'), g.max().rename('max')], axis=1).reset_index()
    pat = pat.melt(id_vars=KEYS + ['modality'], value_vars=['mean', 'max'], var_name='pooling', value_name='prob')
    wide = pat.pivot_table(index=KEYS + ['pooling'], columns='modality', values='prob').reset_index()
    for m in MODALITIES:
        if m not in wide:
            wide[m] = np.nan
    # Fusion needs both modality models for that seed/backbone/fold; patients without a usable
    # ultrasound then get the mammogram score alone
    both = img.groupby(['seed', 'backbone', 'fold'])['modality'].nunique().eq(2).rename('both').reset_index()
    wide = wide.merge(both, on=['seed', 'backbone', 'fold'])
    wide['Fusion'] = wide[MODALITIES].mean(axis=1).where(wide['both'])
    oof = wide.melt(id_vars=KEYS + ['pooling'], value_vars=INPUTS, var_name='input', value_name='prob').dropna(subset=['prob'])
    oof = oof.merge(folds[['pid', 'y']], on='pid')
    return oof[['seed', 'backbone', 'input', 'pooling', 'fold', 'split', 'pid', 'y', 'prob']].sort_values(
        ['seed', 'backbone', 'input', 'pooling', 'fold', 'split', 'pid']).reset_index(drop=True)

def pooled_aucs(oof):
    t = oof[(oof.split == 'test') & (oof.pooling == 'mean')]
    return t.groupby(['seed', 'backbone', 'input']).apply(lambda d: roc_auc_score(d.y, d.prob)).rename('pooled_auc').reset_index()

oof = build_oof()
pa = pooled_aucs(oof[oof.seed == PRIMARY_SEED])
best = pa.sort_values('pooled_auc', ascending=False).iloc[0]
BEST_BACKBONE, BEST_INPUT = best['backbone'], best['input']
print(pa.pivot(index='backbone', columns='input', values='pooled_auc').round(3).to_string())
print(f'\\nbest model (seed {PRIMARY_SEED}, mean pooling, pooled AUC): {BEST_BACKBONE} / {BEST_INPUT} = {best.pooled_auc:.3f}')
""")

code("""
# --- Stage B: best model with the extra seeds ----------------------------------------
best_mods = MODALITIES if BEST_INPUT == 'Fusion' else [BEST_INPUT]
for seed in EXTRA_SEEDS:
    print(f'\\n##### {BEST_BACKBONE} {BEST_INPUT} (seed {seed})')
    for k in range(1, N_FOLDS + 1):
        for mod in best_mods:
            run_unit(seed, BEST_BACKBONE, mod, k)
oof = build_oof()
oof.to_csv(os.path.join(P1_DIR, 'oof_all.csv'), index=False)
print('oof_all.csv:', len(oof), 'rows')
""")

code("""
# --- thresholds fixed inside the training folds + bootstrap CIs -------------------------------
def evaluate(oof):
    rows, calls = [], []
    for (seed, bb, inp, pool), d in oof.groupby(['seed', 'backbone', 'input', 'pooling']):
        parts, thrs = [], []
        for k, dk in d.groupby('fold'):
            val, te = dk[dk.split == 'val'], dk[dk.split == 'test'].copy()
            thr = youden_threshold(val.y, val.prob)   # chosen on validation patients of the training folds
            te['threshold'], te['pred'] = thr, (te.prob >= thr).astype(int)
            parts.append(te); thrs.append(thr)
        te = pd.concat(parts)
        calls.append(te)
        per_fold = [roc_auc_score(g.y, g.prob) for _, g in te.groupby('fold') if g.y.nunique() > 1]
        ci = bootstrap_ci(te.y.values, te.prob.values, te.pred.values, n=N_BOOT, seed=PRIMARY_SEED)
        rows.append({'seed': seed, 'backbone': bb, 'input': inp, 'pooling': pool, 'patients': len(te), **ci,
                     'fold_auc_mean': np.mean(per_fold), 'fold_auc_std': np.std(per_fold),
                     'per_fold_auc': ' '.join(f'{a:.3f}' for a in per_fold),
                     'thresholds': ' '.join(f'{t:.3f}' for t in thrs)})
    return pd.DataFrame(rows), pd.concat(calls)

results, calls = evaluate(oof)
results.to_csv(os.path.join(P1_DIR, 'results.csv'), index=False)
calls.to_csv(os.path.join(P1_DIR, 'test_calls.csv'), index=False)

def fmt(r):
    return pd.Series({'AUC (95% CI)': f'{r.auc:.3f} ({r.auc_lo:.3f}–{r.auc_hi:.3f})',
                      'Sensitivity (95% CI)': f'{r.sens:.3f} ({r.sens_lo:.3f}–{r.sens_hi:.3f})',
                      'Specificity (95% CI)': f'{r.spec:.3f} ({r.spec_lo:.3f}–{r.spec_hi:.3f})',
                      'Fold AUC mean ± std': f'{r.fold_auc_mean:.3f} ± {r.fold_auc_std:.3f}'})
main = results[(results.seed == PRIMARY_SEED) & (results.pooling == 'mean')]
main_table = pd.concat([main[['backbone', 'input']].reset_index(drop=True), main.apply(fmt, axis=1).reset_index(drop=True)], axis=1)
print(main_table.to_string(index=False))
""")

code("""
# --- paired DeLong: Fusion vs each single modality, per backbone (6 tests, Holm) ---------------
t = oof[(oof.seed == PRIMARY_SEED) & (oof.split == 'test') & (oof.pooling == 'mean')]
tests = []
for bb in BACKBONES:
    w = t[t.backbone == bb].pivot_table(index=['pid', 'y'], columns='input', values='prob').dropna().reset_index()
    for other in MODALITIES:   # paired: patients with both modalities only
        r = delong_paired(w.y.values, w['Fusion'].values, w[other].values)
        tests.append({'backbone': bb, 'comparison': f'Fusion vs {other}', 'patients': len(w),
                      'auc_fusion': r['auc_a'], 'auc_other': r['auc_b'], 'diff': r['diff'],
                      'diff_95ci': f"{r['diff_ci_lo']:.3f} to {r['diff_ci_hi']:.3f}", 'z': r['z'], 'p': r['p']})
delong = pd.DataFrame(tests)
delong['p_holm'] = holm(delong['p'])
delong['significant_0.05'] = delong['p_holm'] < 0.05
delong.to_csv(os.path.join(P1_DIR, 'delong.csv'), index=False)
print(delong.round(4).to_string(index=False))
""")

code("""
# --- fold mean vs pooled AUC: gap diagnostic (all 9 models + the earlier ResNet18 run) -----------
gaps, per_fold_tables = [], {}
for (bb, inp), d in t.groupby(['backbone', 'input']):
    s, pf = gap_diagnostic(d)
    gaps.append({'run': 'phase1', 'backbone': bb, 'input': inp, **s})
    per_fold_tables[(bb, inp)] = pf
old_path = os.path.join(RUNS_DIR, 'resnet18', 'oof_predictions.csv')
if os.path.exists(old_path):
    old = pd.read_csv(old_path, dtype={'pid': str})
    for inp in INPUTS:
        s, pf = gap_diagnostic(old.rename(columns={inp: 'prob'}))
        gaps.append({'run': 'earlier ResNet18 (raw images)', 'backbone': 'resnet18', 'input': inp, **s})
        per_fold_tables[('earlier resnet18', inp)] = pf
gap = pd.DataFrame(gaps)
gap.to_csv(os.path.join(P1_DIR, 'gap_diagnostic.csv'), index=False)
print(gap.round(3).to_string(index=False))
if ('earlier resnet18', 'Ultrasound') in per_fold_tables:
    print('\\nEarlier ResNet18 ultrasound, per fold:')
    print(per_fold_tables[('earlier resnet18', 'Ultrasound')].round(3).to_string())
""")

code("""
# --- seed variance for the best model ------------------------------------------------------------
sv = results[(results.backbone == BEST_BACKBONE) & (results.input == BEST_INPUT) & (results.pooling == 'mean')]
sv = sv[['seed', 'auc', 'fold_auc_mean', 'sens', 'spec']].sort_values('seed').reset_index(drop=True)
summary_row = {'seed': 'mean ± SD'}
for c in ['auc', 'fold_auc_mean', 'sens', 'spec']:
    summary_row[c] = f'{sv[c].mean():.3f} ± {sv[c].std(ddof=1):.3f}' if len(sv) > 1 else f'{sv[c].mean():.3f}'
seed_var = pd.concat([sv.astype(object), pd.DataFrame([summary_row])], ignore_index=True)
seed_var.to_csv(os.path.join(P1_DIR, 'seed_variance.csv'), index=False)
print(f'{BEST_BACKBONE} / {BEST_INPUT}, mean pooling')
print(seed_var.to_string(index=False))
""")

code("""
# --- confounder subgroups ------------------------------------------------------------------------------
# BCMID: every patient with both breasts imaged is negative, and mammograms stored with normal polarity (not
# inverted) are enriched for positives. Report each model on the patients where neither shortcut is available.
from bcmid_prep import _background_level, MG_WORK
import cv2

def stored_inverted(p):
    g = np.asarray(Image.open(p).convert('L'))
    s = MG_WORK / max(g.shape)
    return _background_level(cv2.resize(g, (round(g.shape[1] * s), round(g.shape[0] * s)), interpolation=cv2.INTER_AREA)) > 127

mgi = images[images.modality == 'Mammogram'].copy()
with ThreadPoolExecutor(max_workers=2 * (os.cpu_count() or 2)) as ex:
    mgi['inverted'] = list(ex.map(stored_inverted, mgi['path']))
mgi['side'] = mgi['path'].map(lambda p: os.path.basename(p).split('_')[1])
pinfo = mgi.groupby('pid').agg(one_breast=('side', lambda s: s.nunique() == 1), all_inverted=('inverted', 'all'))
pinfo = pinfo.join(folds.set_index('pid')['y'])

conf = pd.DataFrame([
    {'confounder': 'one breast imaged', 'patients': int(pinfo.one_breast.sum()),
     'positives': int(pinfo.y[pinfo.one_breast].sum()), 'positives_otherwise': int(pinfo.y[~pinfo.one_breast].sum()),
     'auc_of_flag_alone': roc_auc_score(pinfo.y, pinfo.one_breast)},
    {'confounder': 'normal polarity (not inverted)', 'patients': int((~pinfo.all_inverted).sum()),
     'positives': int(pinfo.y[~pinfo.all_inverted].sum()), 'positives_otherwise': int(pinfo.y[pinfo.all_inverted].sum()),
     'auc_of_flag_alone': roc_auc_score(pinfo.y, ~pinfo.all_inverted)}])

SUBGROUPS = {'all patients': lambda d: d.y >= 0, 'one breast imaged': lambda d: d.one_breast,
             'all mammograms inverted': lambda d: d.all_inverted,
             'one breast & inverted': lambda d: d.one_breast & d.all_inverted}
c42 = calls[(calls.seed == PRIMARY_SEED) & (calls.pooling == 'mean')].join(pinfo[['one_breast', 'all_inverted']], on='pid')
rows = []
for (bb, inp), d in c42.groupby(['backbone', 'input']):
    for name, sel in SUBGROUPS.items():
        g = d[sel(d).fillna(False).astype(bool)]
        if g.y.nunique() < 2:
            continue
        ci = bootstrap_ci(g.y.values, g.prob.values, g.pred.values, n=N_BOOT, seed=PRIMARY_SEED)
        rows.append({'backbone': bb, 'input': inp, 'subgroup': name, 'patients': len(g), 'positives': int(g.y.sum()),
                     'AUC (95% CI)': f"{ci['auc']:.3f} ({ci['auc_lo']:.3f}–{ci['auc_hi']:.3f})",
                     'sensitivity': f"{ci['sens']:.3f}", 'specificity': f"{ci['spec']:.3f}"})
subgroups = pd.DataFrame(rows)
conf.to_csv(os.path.join(P1_DIR, 'confounders.csv'), index=False)
subgroups.to_csv(os.path.join(P1_DIR, 'subgroups.csv'), index=False)
print(conf.round(3).to_string(index=False)); print()
print(subgroups.pivot_table(index=['backbone', 'input'], columns='subgroup', values='AUC (95% CI)', aggfunc='first')
      [list(SUBGROUPS)].to_string())
""")

code("""
# --- written summary + ROC figure ---------------------------------------------------------------------
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

def md_table(df):
    rows = [' | '.join(map(str, df.columns)), ' | '.join('---' for _ in df.columns)]
    rows += [' | '.join(map(str, r)) for r in df.itertuples(index=False)]
    return '\\n'.join(f'| {r} |' for r in rows)

maxp = results[(results.seed == PRIMARY_SEED) & (results.pooling == 'max')]
max_table = pd.concat([maxp[['backbone', 'input']].reset_index(drop=True), maxp.apply(fmt, axis=1).reset_index(drop=True)], axis=1)
dl = delong[['backbone', 'comparison', 'patients', 'auc_fusion', 'auc_other', 'diff', 'diff_95ci', 'p', 'p_holm']].copy()
for c in ['auc_fusion', 'auc_other', 'diff']:
    dl[c] = dl[c].map(lambda v: f'{v:.3f}')
for c in ['p', 'p_holm']:
    dl[c] = dl[c].map(lambda v: f'{v:.4f}')
gp = gap[['run', 'backbone', 'input', 'fold_auc_mean', 'pooled_auc', 'pooled_auc_within_fold_ranks',
          'concordance_same_fold_pairs', 'concordance_cross_fold_pairs']].copy()
for c in gp.columns[3:]:
    gp[c] = gp[c].map(lambda v: f'{v:.3f}')
cf = conf.assign(auc_of_flag_alone=conf.auc_of_flag_alone.map(lambda v: f'{v:.3f}'))
sg = (subgroups.pivot_table(index=['backbone', 'input'], columns='subgroup', values='AUC (95% CI)', aggfunc='first')
      [list(SUBGROUPS)].reset_index())

report = f'''# BCMID Phase 1 results

Folds: `folds_v2.csv` (5-fold, grouped by person; repeat case numbers count as one person). Inputs: cleaned images (Phase 0 preprocessing).
Primary analysis: seed {PRIMARY_SEED}, patient score = mean of image scores. Fusion = mean of ultrasound and
mammogram patient scores. Thresholds: Youden-optimal on each fold's validation patients (part of the training
folds), applied unchanged to that fold's test patients. CIs: stratified patient bootstrap, {N_BOOT} resamples, on
pooled out-of-fold predictions. Fold mean ± std is secondary.

## Main results (mean pooling)

{md_table(main_table)}

## Paired DeLong: Fusion vs single modality (Holm-corrected over 6 tests)

{md_table(dl)}

## Fold mean vs pooled AUC

{md_table(gp)}

`pooled_auc_within_fold_ranks` re-scores each test patient by their percentile rank within their own fold, which
removes differences in score scale between the five fold models. Where it recovers the fold mean, the gap between
fold-mean and pooled AUC comes from score-scale shifts across folds (calibration), not weaker discrimination.
`concordance_*` are the shares of correctly ordered positive/negative pairs within one fold and across folds.

## Seed variance — {BEST_BACKBONE} / {BEST_INPUT}

{md_table(seed_var)}

## Confounders in the dataset and subgroup results

{md_table(cf)}

`auc_of_flag_alone` is how well the flag by itself separates positive from negative patients. Models score each image
separately and average, so they cannot see the number of breasts imaged; the subgroup results below check that
performance holds where neither shortcut is available (mean pooling, seed {PRIMARY_SEED}, thresholds as above).

{md_table(sg)}

## Secondary: max pooling (seed {PRIMARY_SEED})

{md_table(max_table)}
'''
with open(os.path.join(P1_DIR, 'phase1_results.md'), 'w', encoding='utf-8') as f:
    f.write(report)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, bb in zip(axes, BACKBONES):
    for inp in INPUTS:
        d = t[(t.backbone == bb) & (t.input == inp)]
        fpr, tpr, _ = roc_curve(d.y, d.prob)
        ax.plot(fpr, tpr, label=f'{inp} (AUC {roc_auc_score(d.y, d.prob):.3f})')
    ax.plot([0, 1], [0, 1], ls='--', c='grey', lw=1)
    ax.set(xlabel='False positive rate', ylabel='True positive rate', title=bb)
    ax.legend(loc='lower right')
fig.tight_layout()
fig.savefig(os.path.join(P1_DIR, 'roc_phase1.png'), dpi=150)
print('saved to', P1_DIR)
""")

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": []}
cells = [(k, s.replace('__EXPECTED_COUNTS__', repr(EXPECTED))) for k, s in cells]
for i, (kind, src) in enumerate(cells):
    c = {"cell_type": kind, "id": f"cell{i}", "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    nb["cells"].append(c)
pathlib.Path(out_nb).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")

py = "\n\n".join(s for k, s in cells if k == "code")
py = "\n".join(l if not l.lstrip().startswith("!") else l[:len(l) - len(l.lstrip())] + "pass" for l in py.splitlines())
pathlib.Path(out_py).write_text(py, encoding="utf-8")
print("wrote", out_nb, "and", out_py)
