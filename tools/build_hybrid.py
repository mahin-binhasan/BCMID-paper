"""Builds BCMID_Hybrid_B0_EncDec.ipynb from the encoder-decoder notebook that ran on Kaggle (fold-check fix included).

The training cells are unchanged: plain EfficientNet-B0 comes from the attached repeated_cv/preds, the encoder-decoder
B0 (masked-image pretraining, then the unchanged B0 fine-tuning) is trained again. Only the results cell is new: it also
evaluates the HYBRID, the equal-weight mean of the plain-B0 and encoder-decoder-B0 scores of each record, fixed before
any result is seen, and compares both the encoder-decoder model and the hybrid with plain B0 (paired DeLong, Holm).

usage: build_hybrid.py KAGGLE_RUN.ipynb OUT.ipynb
"""
import json, sys

src_nb, out_nb = sys.argv[1:3]
nb = json.load(open(src_nb, encoding='utf-8'))
cells = nb['cells']
assert len(cells) == 14 and 'results: pretrained vs plain' in ''.join(cells[13]['source']), 'unexpected notebook layout'
assert 'SAME_SKLEARN' in ''.join(cells[8]['source']), 'fold-check fix missing from cell 8'

INTRO = """# BCMID — hybrid EfficientNet-B0: plain B0 + encoder–decoder B0

**Hybrid.** Two EfficientNet-B0 models are trained on the same folds with the same fine-tuning recipe and differ only in
how the encoder starts:

| model | encoder initialisation |
| --- | --- |
| plain B0 | ImageNet (taken from the finished `repeated_cv/preds`, not retrained) |
| encoder–decoder B0 | ImageNet, then 30 epochs of masked-image reconstruction on the fold's training + validation images (60% of 32×32 patches hidden, no labels, test patients never seen); the decoder is then discarded |

The **hybrid** score of a record is the **equal-weight mean** of the two models' scores, for ultrasound, mammography and
late fusion alike. The weights are fixed in advance (no tuning on any data), and every threshold is still chosen on
validation patients only. The hybrid and the encoder–decoder model are both compared with plain B0 on the same test
patients: pooled AUC, sensitivity, specificity, sensitivity at 90% specificity per split; paired DeLong with Holm over the
3 inputs within each split. Whatever the result, it is reported.

**Run on Kaggle (must be a saved version, so the outputs are kept):**
1. Inputs: the BCMID dataset and the `b0preds` dataset (folder `repeated_cv/preds` with the plain B0 files).
2. Settings: Accelerator **GPU T4 x2**, Internet **on**.
3. **Save Version → Save & Run All (Commit)**. Do not use the interactive editor for the long run: its files are deleted
   when the session stops. Expected time: about 7 h on a T4.
4. When it has finished: Output tab → **Download** (the whole `BCMID_runs/encoder_decoder` folder).

Outputs in `/kaggle/working/BCMID_runs/encoder_decoder/`: `hybrid_results.md`, `per_split.csv`, `summary.csv`,
`delong.csv`, `hybrid_records.csv`, `preds/`, `encoders/`, `pretrain_log.csv`, `environment.json`.
"""

RESULTS = r"""# --- results: plain B0, encoder-decoder B0 and their HYBRID on the same patients ---------------------------------
INPUTS3 = ['Ultrasound', 'Mammogram', 'Late fusion']
HYBRID = 'hybrid_b0_encdec'        # equal-weight mean of the two B0 models' record scores (fixed in advance)
base = sorted(glob.glob(os.path.join(BASE_PRED_DIR, 'r*_s*_efficientnet_b0_*.csv')))
new = sorted(glob.glob(os.path.join(PRED_DIR, f'r*_s*_{MAE_BACKBONE}_*.csv')))
w = patient_table(base + new, ['efficientnet_b0', MAE_BACKBONE])
done = pd.concat([pd.read_csv(f, usecols=['fold', 'split']).assign(file=os.path.basename(f), repeat=rep_of(f)) for f in new]) \
    if new else pd.DataFrame(columns=['fold', 'split', 'file', 'repeat'])
complete = [r for r in REPEATS if len(set(done[done.repeat == r].file)) == len(MODALITIES) * N_FOLDS]
b0_files = lambda r: {os.path.basename(f) for f in base if rep_of(f) == r}
complete = [r for r in complete if len(b0_files(r)) == len(MODALITIES) * N_FOLDS]
print('splits with both models complete:', complete or 'none yet')

# the hybrid: per record and input, the mean of the two models' scores (both must exist for that record and input)
KEYS = ['repeat', 'fold', 'split', 'pid']
a = w[w.backbone == 'efficientnet_b0'].set_index(KEYS)
b = w[w.backbone == MAE_BACKBONE].set_index(KEYS)
common = a.index.intersection(b.index)
h = a.loc[common, ['y']].copy()
for inp in INPUTS3:
    h[inp] = (a.loc[common, inp] + b.loc[common, inp]) / 2          # NaN if either model lacks this input
h = h.reset_index().assign(backbone=HYBRID)
for rep in complete:   # both models must use the same folds, otherwise the hybrid would silently cover only some patients
    n_b0 = w[(w.repeat == rep) & (w.backbone == 'efficientnet_b0') & (w.split == 'test')].pid.nunique()
    n_h = h[(h.repeat == rep) & (h.split == 'test')].pid.nunique()
    assert n_h == n_b0, (f'split {rep}: the two models do not share their folds (hybrid covers {n_h} of {n_b0} test '
                         'patients); the encoder-decoder model must be trained on the folds of the B0 predictions')
w = pd.concat([w, h], ignore_index=True)
h.to_csv(os.path.join(P1_DIR, 'hybrid_records.csv'), index=False)

MODELS = ['efficientnet_b0', MAE_BACKBONE, HYBRID]
rows, tests = [], []
for rep in complete:
    for inp in INPUTS3:
        scores = {}
        for bb in MODELS:
            d = w[(w.repeat == rep) & (w.backbone == bb)].dropna(subset=[inp]).rename(columns={inp: 'prob'})
            m, t = binary_metrics(d[d.split == 'test'], d[d.split == 'val'])
            rows.append({'repeat': rep, 'fold_seed': FOLD_SEEDS[rep - 1], 'model': bb, 'input': inp, **m})
            scores[bb] = t.set_index('pid')
        for bb in (MAE_BACKBONE, HYBRID):
            j = scores['efficientnet_b0'][['y', 'prob']].join(scores[bb]['prob'].rename('prob_new'), how='inner')
            r = delong_paired(j.y.values, j.prob_new.values, j.prob.values)
            tests.append({'comparison': f'{bb} vs efficientnet_b0', 'repeat': rep, 'input': inp, 'patients': len(j),
                          'auc_b0': roc_auc_score(j.y, j.prob), 'auc_new': roc_auc_score(j.y, j.prob_new),
                          'diff': roc_auc_score(j.y, j.prob_new) - roc_auc_score(j.y, j.prob), 'p': r['p']})
res = pd.DataFrame(rows); dl_ = pd.DataFrame(tests)
if len(res):
    res.to_csv(os.path.join(P1_DIR, 'per_split.csv'), index=False)
    cols = ['auc', 'sens', 'spec', f'sens_at_spec{int(SPEC_TARGET * 100)}']
    summ = over_splits(res.rename(columns={'model': 'backbone'}), ['backbone', 'input'], cols)
    summ.to_csv(os.path.join(P1_DIR, 'summary.csv'), index=False)
    dl_['p_holm'] = np.nan
    for _, g in dl_.groupby(['comparison', 'repeat']):          # Holm over the 3 inputs, per comparison and split
        dl_.loc[g.index, 'p_holm'] = holm(g.p.values)
    dl_.to_csv(os.path.join(P1_DIR, 'delong.csv'), index=False)
    s90 = cols[-1]
    lines = ['# BCMID — hybrid EfficientNet-B0 (plain + encoder–decoder) vs plain EfficientNet-B0', '',
             f'Splits: {complete}. Hybrid = equal-weight mean of the plain-B0 and encoder–decoder-B0 record scores, fixed '
             'in advance; thresholds from validation patients only.', '',
             '## Mean ± SD over splits', '',
             '| model | input | splits | pooled AUC | sensitivity | specificity | sens. at 90% spec. |',
             '| --- | --- | --- | --- | --- | --- | --- |']
    for r_ in summ.itertuples():
        lines.append(f'| {r_.backbone} | {r_.input} | {r_.splits} | {r_.auc_mean:.3f} ± {np.nan_to_num(r_.auc_sd):.3f} | '
                     f'{r_.sens_mean:.3f} ± {np.nan_to_num(r_.sens_sd):.3f} | {r_.spec_mean:.3f} ± {np.nan_to_num(r_.spec_sd):.3f} | '
                     f'{getattr(r_, s90 + "_mean"):.3f} ± {np.nan_to_num(getattr(r_, s90 + "_sd")):.3f} |')
    lines += ['', '## Per split, paired DeLong vs plain B0 (Holm over the 3 inputs within a split)', '',
              '| comparison | input | split | patients | B0 | new | new − B0 | p | p (Holm) |',
              '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for r_ in dl_.itertuples():
        lines.append(f'| {r_.comparison} | {r_.input} | {r_.repeat} | {r_.patients} | {r_.auc_b0:.3f} | {r_.auc_new:.3f} | '
                     f'{r_.diff:+.3f} | {r_.p:.4f} | {r_.p_holm:.4f} |')
    open(os.path.join(P1_DIR, 'hybrid_results.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    pd.set_option('display.width', 250)
    print(summ[['backbone', 'input', 'splits', 'auc_mean', 'auc_sd', 'sens_mean', 'spec_mean', s90 + '_mean']]
          .round(3).to_string(index=False))
    print(); print(dl_.round(4).to_string(index=False))
save_environment({'mae_epochs': MAE_EPOCHS, 'mae_lr': MAE_LR, 'mae_batch': MAE_BATCH, 'mask_ratio': MASK_RATIO, 'patch': PATCH,
                  'micro_batch': MICRO_BATCH, 'hybrid': 'equal-weight mean of plain B0 and encoder-decoder B0 record scores',
                  'pretrain_data': 'training + validation patients of each fold, no labels, no test patients'})
print('saved to', P1_DIR)
"""

cells[0]['source'] = INTRO.splitlines(keepends=True)
cells[13]['source'] = RESULTS.lstrip('\n').splitlines(keepends=True)
for c in cells:                       # clean copy: no outputs from the earlier run
    if c['cell_type'] == 'code':
        c['outputs'], c['execution_count'] = [], None
json.dump(nb, open(out_nb, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('wrote', out_nb)
