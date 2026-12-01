'''Sanity checks for bcmid_stats against independent computations.'''
import os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bcmid_stats import delong_paired, holm, youden_threshold, bootstrap_ci, gap_diagnostic, _delong_components

rng = np.random.default_rng(1)
n_pos, n_neg = 63, 264
y = np.r_[np.ones(n_pos), np.zeros(n_neg)].astype(int)
latent = rng.normal(size=len(y)) + 1.2 * y
a = latent + rng.normal(scale=0.6, size=len(y))
b = latent + rng.normal(scale=1.2, size=len(y))
b[:5] = b[5]  # ties

# 1. DeLong AUC equals sklearn AUC (ties included)
aucs, cov = _delong_components(y, np.vstack([a, b]))
assert np.allclose(aucs, [roc_auc_score(y, a), roc_auc_score(y, b)]), aucs

# 2. DeLong variance of the difference ~ bootstrap variance of the difference
r = delong_paired(y, a, b)
boot = []
for _ in range(3000):
    i = np.concatenate([rng.choice(np.flatnonzero(y == 1), n_pos), rng.choice(np.flatnonzero(y == 0), n_neg)])
    boot.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
se_delong = (r['diff_ci_hi'] - r['diff_ci_lo']) / 3.92
print(f"diff {r['diff']:.4f}  SE DeLong {se_delong:.4f}  SE bootstrap {np.std(boot):.4f}  p {r['p']:.4g}")
assert abs(se_delong - np.std(boot)) / np.std(boot) < 0.15

# 3. Identical scores -> p = 1; null simulation keeps type-I error near 5%
assert delong_paired(y, a, a)['p'] == 1.0
rej = 0
for _ in range(400):
    lat = rng.normal(size=len(y)) + 1.0 * y
    rej += delong_paired(y, lat + rng.normal(size=len(y)), lat + rng.normal(size=len(y)))['p'] < 0.05
print('type-I error', rej / 400)
assert 0.02 < rej / 400 < 0.09

# 4. Holm matches hand computation
assert np.allclose(holm([0.01, 0.04, 0.03, 0.2]), [0.04, 0.09, 0.09, 0.2])

# 5. Youden threshold separates perfectly separable data
assert 0.3 < youden_threshold([0, 0, 1, 1], [0.1, 0.3, 0.6, 0.9]) <= 0.6

# 6. Bootstrap CI brackets the point estimates
ci = bootstrap_ci(y, a, (a > 0.6).astype(int), n=500)
assert ci['auc_lo'] < ci['auc'] < ci['auc_hi'] and ci['sens_lo'] <= ci['sens'] <= ci['sens_hi']

# 7. Gap diagnostic: a pure per-fold scale shift lowers pooled AUC but not within-fold ranks
fold = np.tile(np.arange(1, 6), len(y) // 5 + 1)[:len(y)]
shifted = 1 / (1 + np.exp(-(a + (fold - 3) * 1.5)))
summ, _ = gap_diagnostic(pd.DataFrame({'fold': fold, 'y': y, 'prob': shifted}))
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summ.items()})
assert summ['pooled_auc'] < summ['fold_auc_mean'] - 0.03
assert abs(summ['pooled_auc_within_fold_ranks'] - summ['fold_auc_mean']) < 0.03
print('all checks passed')
