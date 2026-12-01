"""Builds BCMID_EncDec_Improve_B0.ipynb: improving EfficientNet-B0 with the encoder-decoder (paper only, not thesis).

One Kaggle run, starting from the encoder-decoder notebook that ran on Kaggle (fold-check fix included):
  1. encoder-decoder pretraining per fold and modality (unchanged), then two fine-tunings of the same encoder:
     - efficientnet_b0_mae        the unchanged B0 recipe (as before)
     - efficientnet_b0_mae_gbn8   the same, with BatchNorm statistics over groups of 8 images (ghost batch norm)
  2. two hybrids with plain B0 (equal-weight mean of record scores, fixed in advance):
     - hybrid_b0_mae       = (plain B0 + efficientnet_b0_mae) / 2
     - hybrid_b0_mae_gbn8  = (plain B0 + efficientnet_b0_mae_gbn8) / 2
  3. all four vs plain B0 on the same patients: paired DeLong per split, late fusion Holm over the four within a split.

usage: build_encdec_plus.py KAGGLE_RUN.ipynb OUT.ipynb OUT_smoke.py
"""
import json, sys
from edge_common import write

src_nb, out_nb, out_py = sys.argv[1:4]
nb = json.load(open(src_nb, encoding='utf-8'))
src = [''.join(c['source']) for c in nb['cells']]
assert len(src) == 14 and 'SAME_SKLEARN' in src[8], 'unexpected notebook layout / fold-check fix missing'
assert 'def run_unit_mae' in src[10] and src[12].lstrip().startswith('# --- training: split by split')
assert 'results: pretrained vs plain' in src[13]

INTRO = """
# BCMID — improving EfficientNet-B0 with the encoder–decoder (research paper)

**Encoder–decoder.** Random 32×32 patches (60%) of each image are hidden; the EfficientNet-B0 encoder (ImageNet start)
and a small decoder learn to rebuild them, using only the fold's training + validation images, without labels (test
patients never seen). The decoder is then discarded and the encoder is fine-tuned on the labels.

**What this run compares with plain B0** (late-fusion AUC 0.812 ± 0.028; taken from `repeated_cv/preds`, not retrained):

| model | how it is built |
| --- | --- |
| `efficientnet_b0_mae` | encoder–decoder encoder, fine-tuned with the unchanged B0 recipe |
| `efficientnet_b0_mae_gbn8` | the same encoder, fine-tuned with BatchNorm statistics over groups of 8 images (ghost batch norm); batch 24, loss and update unchanged |
| `hybrid_b0_mae` | equal-weight mean of plain B0 and `efficientnet_b0_mae` record scores |
| `hybrid_b0_mae_gbn8` | equal-weight mean of plain B0 and `efficientnet_b0_mae_gbn8` record scores |

Both fine-tunings use the same pretrained encoder, folds, seed, augmentation, optimiser, epochs and early stopping.

**Analysis fixed in advance.** Primary: late-fusion pooled test AUC of each of the four vs plain B0 on the same
patients, paired DeLong per split, Holm over the four within each split. Also reported: sensitivity, specificity,
sensitivity at 90% specificity (thresholds from validation patients only) and the single modalities (unadjusted p).
Every model is reported, whatever its result.

**Run on Kaggle (must be a saved version, so the outputs are kept):**
1. Inputs: the BCMID dataset and the `b0preds` dataset (folder `repeated_cv/preds` with the plain B0 files).
2. Settings: Accelerator **GPU T4 x2**, Internet **on**.
3. **Save Version → Save & Run All (Commit)**. Expected time: about 8.5–9 h. Do not use the interactive editor for the
   long run: its files are deleted when the session stops.
4. When it has finished: Output tab → download the `BCMID_runs/encoder_decoder` folder.

If it stops early (12-hour limit), attach this version's output as an extra input and commit again: finished encoders
and models are carried over and skipped.
"""

GBN = r"""

# --- second fine-tuning of the same encoder: ghost batch norm (BatchNorm over groups of 8 images) -------------------
MAE_GBN_BACKBONE = 'efficientnet_b0_mae_gbn8'
GBN_GROUP = 8
BATCH[MAE_GBN_BACKBONE] = BATCH['efficientnet_b0']
_build_model_mae = build_model
def build_model(backbone):
    '''The ghost-BN model has the same network and the same pretrained encoder as efficientnet_b0_mae.'''
    return _build_model_mae(MAE_BACKBONE if backbone == MAE_GBN_BACKBONE else backbone)

def run_unit_mae_gbn(rep, mod, k):
    global ENC_PATH, MICRO_BATCH
    tag = f'r{rep}_s{TRAIN_SEED}_{MAE_GBN_BACKBONE}_{mod.lower()}_fold{k}'
    out = os.path.join(PRED_DIR, f'{tag}.csv')
    if os.path.exists(out):
        return
    pretrain(rep, mod, k)                       # normally done already by run_unit_mae: the SAME encoder is reused
    t0 = time.time()
    print(f'  fine-tune {tag} (BatchNorm over groups of {GBN_GROUP})', flush=True)
    ENC_PATH = enc_path(rep, mod, k)
    seed_all(TRAIN_SEED * 100 + k)              # = the seed of the standard fine-tuning
    f = REPEAT_FOLDS[rep]
    te_p = f.loc[f.fold == k, 'pid']
    va_p = f.loc[(f.fold != k) & (f[f'val_when_test_fold{k}'] == 1), 'pid']
    tr_p = f.loc[(f.fold != k) & (f[f'val_when_test_fold{k}'] == 0), 'pid']
    mi = images[images.modality == mod]
    saved, MICRO_BATCH = MICRO_BATCH, GBN_GROUP   # train_one passes each batch in groups of GBN_GROUP, gradients summed
    try:
        model = train_one(mi[mi.pid.isin(tr_p)], mi[mi.pid.isin(va_p)], mod, MAE_GBN_BACKBONE, tag, False)
    finally:
        MICRO_BATCH = saved
    parts = []
    for split, pids in (('val', va_p), ('test', te_p)):
        d = mi[mi.pid.isin(pids)]
        parts.append(pd.DataFrame({'seed': TRAIN_SEED, 'backbone': MAE_GBN_BACKBONE, 'modality': mod, 'fold': k, 'split': split,
                                   'pid': d['pid'].values, 'image': d['cached'].map(os.path.basename).values,
                                   'prob': predict_images(model, d, mod, BATCH[MAE_GBN_BACKBONE])}))
    pd.concat(parts).to_csv(out + '.tmp', index=False)
    os.replace(out + '.tmp', out)
    del model; torch.cuda.empty_cache()
    print(f'    done in {(time.time() - t0) / 60:.1f} min')
"""

LOOP = r"""
# --- training: split by split; per fold: pretrain once, then both fine-tunings of that encoder ------------------
for rep in REPEATS:
    for mod in MODALITIES:
        for k in range(1, N_FOLDS + 1):
            if not out_of_time():
                run_unit_mae(rep, mod, k)
            if not out_of_time():
                run_unit_mae_gbn(rep, mod, k)
print('training time this session:', f'{(time.time() - T_START) / 3600:.2f} h', '| stopped early' if out_of_time() else '')
"""

RESULTS = r"""
# --- results: encoder-decoder models and hybrids vs plain EfficientNet-B0 on the same patients ---------------------
INPUTS3 = ['Ultrasound', 'Mammogram', 'Late fusion']
B0 = 'efficientnet_b0'
TRAINED = [MAE_BACKBONE, MAE_GBN_BACKBONE]
HYBRIDS = {'hybrid_b0_mae': MAE_BACKBONE, 'hybrid_b0_mae_gbn8': MAE_GBN_BACKBONE}   # hybrid = (B0 + model) / 2
read = lambda fs: pd.concat([pd.read_csv(f, dtype={'pid': str}).assign(repeat=rep_of(f)) for f in fs]) if fs else pd.DataFrame()
base_files = sorted(glob.glob(os.path.join(BASE_PRED_DIR, f'r*_s{TRAIN_SEED}_{B0}_*.csv')))
img = read(base_files)
img = img[img.pid.isin(folds.pid)]              # all 327 records (the smoke test uses a subset)
new_files = sorted(glob.glob(os.path.join(PRED_DIR, f'r*_s{TRAIN_SEED}_{MAE_BACKBONE}*.csv')))
complete = {}
for m in TRAINED:
    fs = [f for f in new_files if os.path.basename(f).split(f'_s{TRAIN_SEED}_')[1].startswith(m + '_')
          and not (m == MAE_BACKBONE and MAE_GBN_BACKBONE in f)]
    complete[m] = [r for r in REPEATS if sum(rep_of(f) == r for f in fs) == len(MODALITIES) * N_FOLDS]
    if fs:
        img = pd.concat([img, read(fs)], ignore_index=True)
for h, m in HYBRIDS.items():
    complete[h] = complete[m]
print('splits complete:', complete)
w = patient_table(None, img=img)

KEYS = ['repeat', 'fold', 'split', 'pid']
a = w[w.backbone == B0].set_index(KEYS)
for h, m in HYBRIDS.items():
    if not complete[m]:
        continue
    b = w[w.backbone == m].set_index(KEYS)
    common = a.index.intersection(b.index)
    hy = a.loc[common, ['y']].copy()
    for inp in INPUTS3:
        hy[inp] = (a.loc[common, inp] + b.loc[common, inp]) / 2
    hy = hy.reset_index().assign(backbone=h)
    for rep in complete[m]:   # same folds for both models, otherwise the hybrid would cover only some patients
        n_b0 = a.loc[rep].xs('test', level='split').index.get_level_values('pid').nunique()
        n_h = hy[(hy.repeat == rep) & (hy.split == 'test')].pid.nunique()
        assert n_h == n_b0, f'{h} split {rep}: covers {n_h} of {n_b0} test patients (folds differ)'
    w = pd.concat([w, hy], ignore_index=True)

METHODS = TRAINED + list(HYBRIDS)
rows, tests = [], []
for rep in REPEATS:
    done_m = [m for m in METHODS if rep in complete[m]]
    if not done_m:
        continue
    scores = {}
    for bb in [B0] + done_m:
        for inp in INPUTS3:
            d = w[(w.repeat == rep) & (w.backbone == bb)].dropna(subset=[inp]).rename(columns={inp: 'prob'})
            m_, t = binary_metrics(d[d.split == 'test'], d[d.split == 'val'])
            rows.append({'repeat': rep, 'fold_seed': FOLD_SEEDS[rep - 1], 'model': bb, 'input': inp, **m_})
            scores[bb, inp] = t.set_index('pid')
    split_tests = []
    for m in done_m:
        for inp in INPUTS3:
            j = scores[B0, inp][['y', 'prob']].join(scores[m, inp]['prob'].rename('new'), how='inner')
            assert len(j) == len(scores[B0, inp]), f'{m} split {rep}: not all test records covered'
            r = delong_paired(j.y.values, j.new.values, j.prob.values)
            split_tests.append({'repeat': rep, 'model': m, 'input': inp, 'patients': len(j),
                                'auc_b0': roc_auc_score(j.y, j.prob), 'auc_model': roc_auc_score(j.y, j.new), 'p': r['p']})
    lf = [t_ for t_ in split_tests if t_['input'] == 'Late fusion']          # primary: Holm over the four, per split
    for t_, ph in zip(lf, holm([t_['p'] for t_ in lf])):
        t_['p_holm'] = ph
    tests += split_tests
res = pd.DataFrame(rows); dl_ = pd.DataFrame(tests)
if len(dl_):
    dl_['diff'] = dl_.auc_model - dl_.auc_b0
    res.to_csv(os.path.join(P1_DIR, 'per_split.csv'), index=False)
    s90 = f'sens_at_spec{int(SPEC_TARGET * 100)}'
    cols = ['auc', 'sens', 'spec', s90]
    summ = over_splits(res.rename(columns={'model': 'backbone'}), ['backbone', 'input'], cols)
    summ.to_csv(os.path.join(P1_DIR, 'summary.csv'), index=False)
    dl_.to_csv(os.path.join(P1_DIR, 'delong.csv'), index=False)
    lines = ['# BCMID — improving EfficientNet-B0 with the encoder–decoder', '',
             f'Encoder–decoder: {MAE_EPOCHS} epochs of masked-image reconstruction ({int(MASK_RATIO * 100)}% of {PATCH}-px '
             'patches hidden) on each fold\'s training + validation images, no labels. Ghost BN: BatchNorm over groups of '
             f'{GBN_GROUP} images during fine-tuning. Hybrid: equal-weight mean of plain B0 and the encoder–decoder model. '
             f'Splits complete: {complete}. Thresholds from validation patients only.', '',
             '## Mean ± SD over splits', '',
             '| model | input | splits | pooled AUC | sensitivity | specificity | sens. at 90% spec. |',
             '| --- | --- | --- | --- | --- | --- | --- |']
    for r_ in summ.itertuples():
        lines.append(f'| {r_.backbone} | {r_.input} | {r_.splits} | {r_.auc_mean:.3f} ± {np.nan_to_num(r_.auc_sd):.3f} | '
                     f'{r_.sens_mean:.3f} ± {np.nan_to_num(r_.sens_sd):.3f} | {r_.spec_mean:.3f} ± {np.nan_to_num(r_.spec_sd):.3f} | '
                     f'{getattr(r_, s90 + "_mean"):.3f} ± {np.nan_to_num(getattr(r_, s90 + "_sd")):.3f} |')
    lines += ['', '## Paired DeLong vs plain B0 per split (late fusion: Holm over the four models within a split; '
              'single modalities: unadjusted)', '',
              '| model | input | split | patients | B0 | model | difference | p | p (Holm) |',
              '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for r_ in dl_.itertuples():
        ph = getattr(r_, 'p_holm', np.nan)
        lines.append(f'| {r_.model} | {r_.input} | {r_.repeat} | {r_.patients} | {r_.auc_b0:.3f} | {r_.auc_model:.3f} | '
                     f'{r_.diff:+.3f} | {r_.p:.4f} | {"" if pd.isna(ph) else f"{ph:.4f}"} |')
    open(os.path.join(P1_DIR, 'encdec_improve_results.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    pd.set_option('display.width', 250)
    print(summ[['backbone', 'input', 'splits', 'auc_mean', 'auc_sd', 'sens_mean', 'spec_mean', s90 + '_mean']]
          .round(3).to_string(index=False))
    print(); print(dl_.round(4).to_string(index=False))
save_environment({'mae_epochs': MAE_EPOCHS, 'mae_lr': MAE_LR, 'mae_batch': MAE_BATCH, 'mask_ratio': MASK_RATIO, 'patch': PATCH,
                  'ghost_bn_group': GBN_GROUP, 'hybrids': HYBRIDS,
                  'pretrain_data': 'training + validation patients of each fold, no labels, no test patients'})
print('saved to', P1_DIR)
"""

cells = [('markdown', INTRO)] + [('code', s) for s in src[1:10]] + \
        [('code', src[10].rstrip() + GBN), ('code', src[11]), ('code', LOOP), ('code', RESULTS)]
write(out_nb, out_py, nb['metadata'], cells)
