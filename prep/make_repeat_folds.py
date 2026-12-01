"""Extra fold splits for repeated cross-validation: make_repeat_folds.py FOLDS.csv OUT.csv SEED [SEED ...]

Re-runs the fold assignment of make_folds_report.py (StratifiedGroupKFold on the label, grouped by person, inner 15%
validation split per fold) with other seeds. Repeat 1 is the existing fold file (seed 42) and is checked to come out
identical, so every repeat is made by the same procedure. Writes one long table: repeat, fold_seed, pid, group, y,
fold, val_when_test_fold1..5.
"""
import sys
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

N_FOLDS, VAL_FRAC, BASE_SEED = 5, 0.15, 42
folds_path, out_path, *seeds = sys.argv[1:]
base = pd.read_csv(folds_path, dtype={'pid': str, 'group': str})
VAL_COLS = [f'val_when_test_fold{k}' for k in range(1, N_FOLDS + 1)]

def split(pat, seed):
    pat = pat[['pid', 'group', 'y']].reset_index(drop=True).copy()
    skf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    pat['fold'] = 0
    for k, (tr, te) in enumerate(skf.split(pat['pid'], pat['y'], pat['group']), start=1):
        pat.loc[te, 'fold'] = k
        inner = StratifiedGroupKFold(n_splits=round(1 / VAL_FRAC), shuffle=True, random_state=seed)
        _, va = next(inner.split(tr, pat.loc[tr, 'y'], pat.loc[tr, 'group']))
        pat[f'val_when_test_fold{k}'] = 0
        pat.loc[tr[va], f'val_when_test_fold{k}'] = 1
    assert pat.groupby('group')['fold'].nunique().max() == 1, 'a person spans two folds'
    return pat

check = split(base, BASE_SEED)
assert (check[['pid', 'fold'] + VAL_COLS].values == base[['pid', 'fold'] + VAL_COLS].values).all(), \
    'seed 42 does not reproduce the fold file: sklearn version or input order differs'

parts = [base[['pid', 'group', 'y', 'fold'] + VAL_COLS].assign(repeat=1, fold_seed=BASE_SEED)]
for r, s in enumerate(map(int, seeds), start=2):
    parts.append(split(base, s).assign(repeat=r, fold_seed=s))
out = pd.concat(parts)[['repeat', 'fold_seed', 'pid', 'group', 'y', 'fold'] + VAL_COLS]
out.to_csv(out_path, index=False)

w = out.pivot(index='pid', columns='repeat', values='fold')
for r in w.columns[1:]:
    # same-fold pairs: share of patient pairs that sit together in repeat 1 and also in repeat r
    together = lambda c: (w[c].values[:, None] == w[c].values[None, :])
    t1, tr = together(1), together(r)
    print(f'repeat {r}: pairs together in repeat 1 that stay together {(t1 & tr).sum() / t1.sum():.2f} (chance ~0.20)')
print(out.groupby(['repeat', 'fold'])['y'].agg(['size', 'sum']).unstack(0).to_string())
print('wrote', out_path, len(out), 'rows')
