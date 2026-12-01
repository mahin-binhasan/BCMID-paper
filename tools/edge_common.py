"""Shared pieces for the edge-phase notebook builders (missing modality, distillation, quantization, robustness)."""
import json, pathlib


def load_base(rep_nb):
    '''Setup cells of the repeated-CV notebook: config, mount, folds, modules, cleaning, model defs, train_one, splits.'''
    rep = json.loads(pathlib.Path(rep_nb).read_text(encoding='utf-8'))
    src = [''.join(c['source']) for c in rep['cells']]
    assert src[7].startswith('def train_one') and src[8].startswith('# --- fold splits'), 'repeated-CV notebook layout changed'
    return rep['metadata'], src


def base_cells(src, out_dir, extra_cfg, pip=None):
    '''Config (with its own output folder) + the unchanged setup cells + the fold splits of the three repeats.'''
    a = "P1_DIR     = f'{RUNS_DIR}/repeated_cv'"
    assert src[1].count(a) == 1
    cfg = src[1].replace(a, f"P1_DIR     = f'{{RUNS_DIR}}/{out_dir}'").split('# --- repeated CV + feature fusion')[0].rstrip()
    cfg += """

# --- shared settings of the edge-phase notebooks -----------------------------------
FOLD_SEEDS = [42, 101, 202]          # the repeated-CV splits; repeat 1 = folds_v2 (Phase 1)
REPEATS    = list(range(1, len(FOLD_SEEDS) + 1))
TRAIN_SEED = PRIMARY_SEED
BASE_PRED_DIR = f'{RUNS_DIR}/repeated_cv/preds'      # read only: finished unimodal models, all 3 splits
P1_CKPT_DIR   = f'{RUNS_DIR}/phase1_v2/checkpoints'  # read only: unimodal checkpoints of split 1
SPEC_TARGET = 0.90                   # 'sensitivity at fixed specificity': threshold set on validation patients
TRAIN_HOURS = None                   # stop training after this many hours, then analyse; None = no limit, 0 = analysis only
""" + extra_cfg
    mount = src[2]
    if pip:
        mods = ', '.join(pip)
        mount = mount.replace('import glob, shutil', f'import glob, shutil\ntry:\n    import {mods}\nexcept ImportError:\n    !pip install -q {" ".join(pip)}\n    import {mods}', 1)
    head = src[8].split('os.makedirs(FF_DIR, exist_ok=True)')[0].rstrip()
    return [cfg, mount] + src[3:8] + [head]


EVAL = """
# --- metrics shared by all edge-phase notebooks: every threshold comes from validation patients ---------------
import json, platform
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from bcmid_stats import delong_paired, holm, youden_threshold, bootstrap_ci

PAIRED = set(images.groupby('pid')['modality'].nunique().loc[lambda s: s == 2].index)   # records with both modalities
LABELS = folds[['pid', 'y']]
rep_of = lambda f: int(os.path.basename(f).split('_')[0][1:])
T_START = time.time()
out_of_time = lambda: TRAIN_HOURS is not None and time.time() - T_START >= TRAIN_HOURS * 3600

def thr_at_spec(y, p, spec=SPEC_TARGET):
    '''Lowest threshold whose specificity on these (validation) patients is at least `spec`; positive = p >= threshold.'''
    neg = np.sort(np.asarray(p, float)[np.asarray(y) == 0])
    if len(neg) == 0:
        return 0.5
    return float(neg[int(np.ceil(spec * len(neg))) - 1] + 1e-9)

def binary_metrics(te, val):
    '''One model, one input, one split. te/val need fold, y, prob. Thresholds are chosen per fold on `val`
    (validation patients from the training folds) and applied unchanged to that fold's test patients.'''
    parts = []
    for k, t in te.groupby('fold'):
        v, t = val[val.fold == k], t.copy()
        t['pred'] = (t.prob >= youden_threshold(v.y, v.prob)).astype(int)
        t['pred_spec'] = (t.prob >= thr_at_spec(v.y.values, v.prob.values)).astype(int)
        parts.append(t)
    t = pd.concat(parts)
    y, pred, ps = t.y.values, t.pred.values, t.pred_spec.values
    ci = bootstrap_ci(y, t.prob.values, pred, n=N_BOOT, seed=PRIMARY_SEED)
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    fold_aucs = [roc_auc_score(g.y, g.prob) for _, g in t.groupby('fold') if g.y.nunique() > 1]
    return {'n': len(t), 'n_pos': int(y.sum()), 'auc': ci['auc'], 'auc_lo': ci['auc_lo'], 'auc_hi': ci['auc_hi'],
            'fold_auc_mean': float(np.mean(fold_aucs)) if fold_aucs else float('nan'),
            'sens': ci['sens'], 'sens_lo': ci['sens_lo'], 'sens_hi': ci['sens_hi'],
            'spec': ci['spec'], 'spec_lo': ci['spec_lo'], 'spec_hi': ci['spec_hi'],
            'accuracy': (tp + tn) / len(t), 'f1': 2 * tp / max(2 * tp + fp + fn, 1),
            'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
            f'sens_at_spec{int(SPEC_TARGET * 100)}': float(ps[y == 1].mean()) if (y == 1).any() else float('nan'),
            'spec_achieved': float(1 - ps[y == 0].mean()) if (y == 0).any() else float('nan')}, t

METRICS = ['auc', 'fold_auc_mean', 'sens', 'spec', 'accuracy', 'f1', f'sens_at_spec{int(SPEC_TARGET * 100)}', 'spec_achieved']

def over_splits(res, keys, cols):
    '''Mean and SD over the fold splits (repeats) for each group.'''
    g = res.groupby(keys)
    out = g[cols].mean().add_suffix('_mean').join(g[cols].std(ddof=1).add_suffix('_sd')).join(g['repeat'].nunique().rename('splits'))
    return out.reset_index()

def patient_table(files, models=None, img=None):
    '''Unimodal image predictions -> one row per record: Ultrasound, Mammogram and their late fusion
    (mean of the two; records without a usable ultrasound keep the mammogram score).'''
    if img is None:
        img = pd.concat([pd.read_csv(f, dtype={'pid': str}).assign(repeat=rep_of(f)) for f in files])
    if models is not None:
        img = img[img.backbone.isin(models)]
    img = img.drop_duplicates(['repeat', 'backbone', 'modality', 'fold', 'split', 'pid', 'image'], keep='last')
    keys = ['repeat', 'backbone', 'fold', 'split', 'pid']
    w = img.groupby(keys + ['modality'])['prob'].mean().unstack('modality').reset_index()
    for m in MODALITIES:
        if m not in w:
            w[m] = np.nan
    both = img.groupby(['repeat', 'backbone', 'fold'])['modality'].nunique().eq(2).rename('both_models').reset_index()
    w = w.merge(both, on=['repeat', 'backbone', 'fold'])
    w['Late fusion'] = w[MODALITIES].mean(axis=1).where(w['both_models'])
    return w.merge(LABELS, on='pid')

def save_environment(extra):
    '''Software versions, hardware and settings of this run, next to the results.'''
    import sklearn, torchvision
    env = {'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'platform': platform.platform(), 'python': platform.python_version(),
           'torch': torch.__version__, 'torchvision': torchvision.__version__, 'numpy': np.__version__, 'pandas': pd.__version__,
           'sklearn': sklearn.__version__, 'device': DEVICE,
           'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'cpu_count': os.cpu_count(),
           'where': 'colab' if IN_COLAB else 'kaggle' if IN_KAGGLE else 'local', 'smoke_test': SMOKE,
           'settings': {'fold_seeds': FOLD_SEEDS, 'train_seed': TRAIN_SEED, 'img_size': IMG_SIZE, 'epochs': EPOCHS, 'patience': PATIENCE,
                        'lr': LR, 'weight_decay': WEIGHT_DECAY, 'spec_target': SPEC_TARGET, 'n_boot': N_BOOT, **extra}}
    with open(os.path.join(P1_DIR, 'environment.json'), 'w') as f:
        json.dump(env, f, indent=1, default=str)

def archive_outputs(names):
    '''Copy result files that are about to be rewritten into archive/<time>/, so earlier results are never lost.'''
    old = [n for n in names if os.path.isfile(os.path.join(P1_DIR, n))]
    if old:
        d = os.path.join(P1_DIR, 'archive', time.strftime('%Y%m%d_%H%M%S'))
        os.makedirs(d, exist_ok=True)
        for n in old:
            shutil.copy2(os.path.join(P1_DIR, n), d)
        print('previous result files copied to', d)

def across_splits(res, keys, cols=('auc', 'sens', 'spec')):
    '''Mean, SD, min and max over the fold splits (each split = all patients once in a test fold).'''
    g = res.groupby(list(keys))
    out = g['repeat'].nunique().rename('splits').to_frame()
    for c in cols:
        out = out.join(g[c].agg(['mean', 'std', 'min', 'max']).add_prefix(f'{c}_'))
    return out.reset_index()
"""


def write(out_nb, out_py, metadata, cells):
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": metadata, "cells": []}
    for i, (kind, s) in enumerate(cells):
        s = s.strip('\n')
        c = {"cell_type": kind, "id": f"cell{i}", "metadata": {}, "source": s.splitlines(keepends=True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        nb["cells"].append(c)
    pathlib.Path(out_nb).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    py = "\n\n".join(s.strip('\n') for k, s in cells if k == "code")
    py = "\n".join(l if not l.lstrip().startswith("!") else l[:len(l) - len(l.lstrip())] + "pass" for l in py.splitlines())
    pathlib.Path(out_py).write_text(py, encoding="utf-8")
    print("wrote", out_nb, "and", out_py)
