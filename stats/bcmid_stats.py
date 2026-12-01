'''Phase 1 statistics for BCMID out-of-fold (OOF) predictions.

All functions work on patient-level scores. Conventions: y = 1 positive, higher score = more likely positive.
'''
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve


# --- DeLong (fast algorithm, Sun & Xu 2014) ------------------------------------------------------
def _midrank(x):
    order = np.argsort(x, kind='mergesort')
    xs = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def _delong_components(y, scores):
    '''scores: (k, n) array of k models on the same n cases. Returns AUCs (k,) and covariance (k, k).'''
    y = np.asarray(y).astype(bool)
    pos, neg = scores[:, y], scores[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    k = scores.shape[0]
    tx, ty, tz = np.empty((k, m)), np.empty((k, n)), np.empty((k, m + n))
    for r in range(k):
        tx[r], ty[r] = _midrank(pos[r]), _midrank(neg[r])
        tz[r] = _midrank(np.concatenate([pos[r], neg[r]]))
    aucs = tz[:, :m].sum(1) / (m * n) - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def delong_paired(y, score_a, score_b):
    '''Two-sided paired DeLong test of AUC(a) vs AUC(b) on the same cases.'''
    aucs, cov = _delong_components(y, np.vstack([score_a, score_b]))
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = diff / np.sqrt(var) if var > 0 else 0.0
    se = np.sqrt(max(var, 0))
    return {'auc_a': aucs[0], 'auc_b': aucs[1], 'diff': diff, 'diff_ci_lo': diff - 1.96 * se,
            'diff_ci_hi': diff + 1.96 * se, 'z': z, 'p': 2 * stats.norm.sf(abs(z))}


def holm(pvals):
    '''Holm-Bonferroni adjusted p-values (same order as input).'''
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


# --- thresholds and binary metrics -----------------------------------------------------------------
def youden_threshold(y, p):
    '''Threshold maximising sensitivity + specificity - 1 on (training-side) validation patients.'''
    y, p = np.asarray(y), np.asarray(p)
    if len(set(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    best = np.flatnonzero(j == j.max())
    return float(np.median(thr[best][np.isfinite(thr[best])]))


def sens_spec(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return (pred[y == 1] == 1).mean(), (pred[y == 0] == 0).mean()


def bootstrap_ci(y, p, pred, n=2000, seed=0, alpha=0.05):
    '''Stratified patient bootstrap: 95% CIs for AUC, sensitivity, specificity (pred = fixed-threshold calls).'''
    y, p, pred = np.asarray(y), np.asarray(p), np.asarray(pred)
    rng = np.random.default_rng(seed)
    pi, ni = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    out = np.empty((n, 3))
    for b in range(n):
        i = np.concatenate([rng.choice(pi, len(pi)), rng.choice(ni, len(ni))])
        out[b] = roc_auc_score(y[i], p[i]), *sens_spec(y[i], pred[i])
    lo, hi = np.percentile(out, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    se, sp = sens_spec(y, pred)
    return {'auc': roc_auc_score(y, p), 'auc_lo': lo[0], 'auc_hi': hi[0],
            'sens': se, 'sens_lo': lo[1], 'sens_hi': hi[1],
            'spec': sp, 'spec_lo': lo[2], 'spec_hi': hi[2]}


# --- fold-mean vs pooled AUC -------------------------------------------------------------------------
def gap_diagnostic(df, score='prob'):
    '''Why pooled OOF AUC differs from the mean of per-fold AUCs.

    df: one row per test patient with columns fold, y, <score>.
    Pooled AUC also ranks patients across folds, i.e. across five separately trained models. If the folds'
    score scales differ (calibration shift), cross-fold pairs are mis-ranked even when each fold ranks well.
    Converting scores to within-fold percentile ranks removes the scale differences: if the pooled AUC of the
    ranks moves back to the fold mean, the gap is scale shift, not poor discrimination.
    '''
    d = df.dropna(subset=[score]).copy()
    per_fold = d.groupby('fold').apply(
        lambda g: pd.Series({'auc': roc_auc_score(g.y, g[score]) if g.y.nunique() > 1 else np.nan,
                             'n': len(g), 'pos': int(g.y.sum()),
                             'median_neg': g.loc[g.y == 0, score].median(),
                             'median_pos': g.loc[g.y == 1, score].median()}))
    d['rank_in_fold'] = d.groupby('fold')[score].rank(pct=True)
    # within-fold vs cross-fold pair concordance
    y, s, f = d.y.values, d[score].values, d.fold.values
    P, N = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    conc = (s[P][:, None] > s[N][None, :]) + 0.5 * (s[P][:, None] == s[N][None, :])
    same = f[P][:, None] == f[N][None, :]
    summary = {
        'fold_auc_mean': per_fold.auc.mean(), 'fold_auc_std': per_fold.auc.std(ddof=0),
        'pooled_auc': roc_auc_score(d.y, d[score]),
        'pooled_auc_within_fold_ranks': roc_auc_score(d.y, d.rank_in_fold),
        'concordance_same_fold_pairs': conc[same].mean(),
        'concordance_cross_fold_pairs': conc[~same].mean(),
        'share_cross_fold_pairs': (~same).mean(),
        'neg_median_range': f'{per_fold.median_neg.min():.3f}-{per_fold.median_neg.max():.3f}',
    }
    return summary, per_fold
