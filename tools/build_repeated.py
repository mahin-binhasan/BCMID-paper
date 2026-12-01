"""Builds BCMID_RepeatedCV_FeatureFusion.ipynb from the Phase 1 notebook's setup/training cells.

Repeated 5-fold CV (3 fold seeds) of the Phase 1 late-fusion models, plus feature-level fusion trained on the same
splits, so both fusion strategies are compared on identical patients.

usage: build_repeated.py PHASE1.ipynb OUT.ipynb OUT_smoke.py
"""
import json, sys, pathlib

p1_nb, out_nb, out_py = sys.argv[1:4]
p1 = json.loads(pathlib.Path(p1_nb).read_text(encoding='utf-8'))
src = [''.join(c['source']) for c in p1['cells']]
assert src[7].startswith('def train_one') and src[8].startswith('# --- Stage A'), 'Phase 1 notebook layout changed'

def swap(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)

cells = []
def md(s): cells.append(("markdown", s.strip("\n")))
def code(s): cells.append(("code", s.strip("\n")))

md("""
# BCMID — repeated cross-validation and feature-level fusion

Phase 1 showed that one 5-fold split gives unstable numbers: re-splitting moved single AUCs by up to 0.13. This notebook

1. **Repeated CV.** Runs the Phase 1 models (3 backbones × ultrasound / mammogram, late fusion = mean of the two
   patient scores) on **3 fold splits**: repeat 1 is `folds_v2` (seed 42; its 30 models are copied from
   `phase1_v2/preds`, not retrained), repeats 2–3 re-split the same patients with fold seeds 101 and 202 by the same
   procedure (stratified on the label, grouped by person, 15% inner validation split).
2. **Feature-level fusion.** For each backbone, one model with two encoders (ultrasound, mammogram): each image is
   encoded, image features are averaged per patient and modality, the two patient vectors are concatenated and a
   single linear head predicts the label. It's trained end to end on the same training/validation patients, seed, epochs,
   early stopping and augmentation as the late-fusion models, on all 3 splits. Patients without a usable
   ultrasound get a zero ultrasound vector.

Both fusion strategies are then compared on identical patients: per-split AUC, mean ± SD over the 3 splits, and paired
DeLong tests on scores averaged over the splits. Feature fusion is not assumed to be better; the test is two-sided.

Training order: late-fusion units for repeats 2–3 (60 units, about 3.5 h on a T4), then feature fusion (45 units, about 5 h).
Every unit is saved when it finishes and skipped on re-run: after a disconnect, reconnect and **Run all** again.
The analysis at the end uses whatever is complete and lists what is missing.

Outputs: `My Drive/BCMID_runs/repeated_cv/` (Kaggle: `/kaggle/working/BCMID_runs/repeated_cv/`):
`repeated_cv_results.md`, `per_repeat.csv`, `summary.csv`, `delong.csv`, `oof_repeats.csv`, `folds_repeats.csv`.

*Kaggle:* attach the BCMID dataset; optionally attach the `phase1_v2` output (its `preds/` folder) so repeat 1
isn't retrained, and the output of a previous version of this notebook to resume.
""")

cfg = swap(src[1], "P1_DIR     = f'{RUNS_DIR}/phase1_v2'", "P1_DIR     = f'{RUNS_DIR}/repeated_cv'")
code(cfg + """

# --- repeated CV + feature fusion ----------------------------------------------
FOLD_SEEDS = [42, 101, 202]          # repeat 1 = folds_v2 (Phase 1); repeats 2-3 are new splits of the same patients
REPEATS    = list(range(1, len(FOLD_SEEDS) + 1))
TRAIN_SEED = PRIMARY_SEED
P1V2_PREDS = f'{RUNS_DIR}/phase1_v2/preds'   # Phase 1 seed-42 units = repeat 1
FF_DIR     = f'{P1_DIR}/preds_feature_fusion'
FF_BACKBONES = BACKBONES
PATIENT_BATCH = {'mobilenet_v3_large': 6, 'efficientnet_b0': 4, 'resnet18': 6}
MAX_TRAIN_IMAGES = 4                  # per patient and modality per training step (random subset, redrawn each epoch)
FEAT_DIM = {'resnet18': 512, 'efficientnet_b0': 1280, 'mobilenet_v3_large': 960}
""")
for s in src[2:8]:
    code(s)

code("""
# --- fold splits for the repeats + repeat 1 predictions carried over from Phase 1 -------------------
from sklearn.model_selection import StratifiedGroupKFold
VAL_COLS = [f'val_when_test_fold{k}' for k in range(1, N_FOLDS + 1)]

def make_split(base, seed):
    '''The fold procedure of prep/make_folds_report.py, with another seed.'''
    pat = base[['pid', 'group', 'y']].reset_index(drop=True).copy()
    skf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    pat['fold'] = 0
    for k, (tr, te) in enumerate(skf.split(pat['pid'], pat['y'], pat['group']), start=1):
        pat.loc[te, 'fold'] = k
        inner = StratifiedGroupKFold(n_splits=round(1 / 0.15), shuffle=True, random_state=seed)
        _, va = next(inner.split(tr, pat.loc[tr, 'y'], pat.loc[tr, 'group']))
        pat[f'val_when_test_fold{k}'] = 0
        pat.loc[tr[va], f'val_when_test_fold{k}'] = 1
    assert pat.groupby('group')['fold'].nunique().max() == 1, 'a person spans two folds'
    return pat

base = pd.read_csv(FOLDS_PATH, dtype={'pid': str, 'group': str})
check = make_split(base, FOLD_SEEDS[0])
assert (check[['pid', 'fold'] + VAL_COLS].values == base[['pid', 'fold'] + VAL_COLS].values).all(), \\
    'fold seed 42 does not reproduce folds_v2.csv (different scikit-learn behaviour): the new splits would not be comparable'
REPEAT_FOLDS = {1: base[['pid', 'group', 'y', 'fold'] + VAL_COLS].copy()}
for r, s in zip(REPEATS[1:], FOLD_SEEDS[1:]):
    REPEAT_FOLDS[r] = make_split(base, s)
for r in REPEATS:
    REPEAT_FOLDS[r] = REPEAT_FOLDS[r][REPEAT_FOLDS[r].pid.isin(folds.pid)].reset_index(drop=True)  # smoke subset
pd.concat([f.assign(repeat=r, fold_seed=s) for (r, f), s in zip(REPEAT_FOLDS.items(), FOLD_SEEDS)]).to_csv(
    os.path.join(P1_DIR, 'folds_repeats.csv'), index=False)
for r in REPEATS[1:]:
    same = (REPEAT_FOLDS[r].set_index('pid').fold != REPEAT_FOLDS[1].set_index('pid').fold).mean()
    print(f'repeat {r} (fold seed {FOLD_SEEDS[r - 1]}): positives per fold',
          REPEAT_FOLDS[r].groupby('fold').y.sum().tolist(), f'| fold label differs from repeat 1 for {same:.0%} of patients')

os.makedirs(FF_DIR, exist_ok=True)
sources = [P1V2_PREDS] + glob.glob(os.path.join(KAGGLE_IN if IN_KAGGLE else '/nonexistent', '**', 'phase1_v2', 'preds'), recursive=True)
n_copied = 0
for d in sources:
    for f in glob.glob(os.path.join(d, f's{TRAIN_SEED}_*.csv')):
        dst = os.path.join(PRED_DIR, 'r1_' + os.path.basename(f))
        if not os.path.exists(dst):
            shutil.copy(f, dst); n_copied += 1
if IN_KAGGLE:   # resume feature-fusion units from a previous version's output
    for f in glob.glob(os.path.join(KAGGLE_IN, '**', os.path.basename(P1_DIR), 'preds_feature_fusion', '*.csv'), recursive=True):
        if not os.path.exists(os.path.join(FF_DIR, os.path.basename(f))):
            shutil.copy(f, FF_DIR)
print(f'repeat 1 units copied from Phase 1 now: {n_copied} | late-fusion units present: '
      f"{len(glob.glob(os.path.join(PRED_DIR, 'r*.csv')))} / {len(REPEATS) * len(BACKBONES) * len(MODALITIES) * N_FOLDS}"
      f" | feature-fusion units present: {len(glob.glob(os.path.join(FF_DIR, '*.csv')))} / {len(REPEATS) * len(FF_BACKBONES) * N_FOLDS}")
""")

code("""
# --- late-fusion unit for one repeat (single-modality model, as in Phase 1, no checkpoint kept) ---------
def run_unit_rep(rep, backbone, mod, k):
    tag = f'r{rep}_s{TRAIN_SEED}_{backbone}_{mod.lower()}_fold{k}'
    out = os.path.join(PRED_DIR, f'{tag}.csv')
    if os.path.exists(out):
        return
    t0 = time.time()
    print(f'  {tag}', flush=True)
    preload(mod)
    seed_all(TRAIN_SEED * 100 + k)
    f = REPEAT_FOLDS[rep]
    te_p = f.loc[f.fold == k, 'pid']
    va_p = f.loc[(f.fold != k) & (f[f'val_when_test_fold{k}'] == 1), 'pid']
    tr_p = f.loc[(f.fold != k) & (f[f'val_when_test_fold{k}'] == 0), 'pid']
    mi = images[images.modality == mod]
    model = train_one(mi[mi.pid.isin(tr_p)], mi[mi.pid.isin(va_p)], mod, backbone, tag, False)
    parts = []
    for split, pids in (('val', va_p), ('test', te_p)):
        d = mi[mi.pid.isin(pids)]
        parts.append(pd.DataFrame({'seed': TRAIN_SEED, 'backbone': backbone, 'modality': mod, 'fold': k, 'split': split,
                                   'pid': d['pid'].values, 'image': d['cached'].map(os.path.basename).values,
                                   'prob': predict_images(model, d, mod, BATCH[backbone])}))
    pd.concat(parts).to_csv(out + '.tmp', index=False)
    os.replace(out + '.tmp', out)
    del model; torch.cuda.empty_cache()
    print(f'    done in {(time.time() - t0) / 60:.1f} min')
""")

code("""
# --- feature-level fusion model --------------------------------------------------------------------------
def build_encoder(backbone):
    '''ImageNet backbone with its classifier removed: one feature vector per image.'''
    m = build_model(backbone)
    if backbone == 'resnet18':
        m.fc = nn.Identity()
    else:
        m.classifier = nn.Identity()
    return m

class FusionNet(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.enc = nn.ModuleDict({m: build_encoder(backbone) for m in MODALITIES})
        self.dim = FEAT_DIM[backbone]
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(len(MODALITIES) * self.dim, 1))
        self.to(DEVICE)

    def pooled(self, mod, x, owner, n):
        '''Mean of image features per patient; a patient with no image of this modality gets zeros.'''
        if x is None:
            return torch.zeros(n, self.dim, device=DEVICE)
        f = self.enc[mod](x).float()
        s = torch.zeros(n, f.shape[1], device=f.device).index_add_(0, owner, f)
        c = torch.zeros(n, device=f.device).index_add_(0, owner, torch.ones(len(owner), device=f.device))
        return s / c.clamp(min=1).unsqueeze(1)

    def forward(self, batch):
        z = torch.cat([self.pooled(m, *batch[m], batch['n']) for m in MODALITIES], 1)
        return self.head(z).squeeze(1)

PAT_IMAGES = {mod: images[images.modality == mod].groupby('pid')['cached'].apply(list).to_dict() for mod in MODALITIES}
TF = {(mod, train): make_tf(IMG_SIZE[mod], train, HFLIP[mod]) for mod in MODALITIES for train in (True, False)}

def make_batch(pids, train, rng=None, flip=False):
    '''All images of these patients (training: at most MAX_TRAIN_IMAGES per modality), with their patient index.'''
    b = {'n': len(pids)}
    for mod in MODALITIES:
        xs, owner = [], []
        for i, pid in enumerate(pids):
            paths = PAT_IMAGES[mod].get(pid, [])
            if train and len(paths) > MAX_TRAIN_IMAGES:
                paths = list(rng.choice(paths, MAX_TRAIN_IMAGES, replace=False))
            for p in paths:
                x = TF[(mod, train)](RAM[p].convert('RGB'))
                xs.append(torch.flip(x, dims=[2]) if flip and HFLIP[mod] else x)
                owner.append(i)
        b[mod] = (torch.stack(xs).to(DEVICE) if xs else None, torch.tensor(owner, dtype=torch.long, device=DEVICE))
    return b

@torch.no_grad()
def predict_patients(model, pids, chunk=4):
    '''Patient probabilities; flip TTA on the modalities that allow flips (ultrasound), as in Phase 1.'''
    model.eval()
    out = []
    for i in range(0, len(pids), chunk):
        c = list(pids[i:i + chunk])
        with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
            logit = (model(make_batch(c, False)) + model(make_batch(c, False, flip=True))) / 2
        out.append(torch.sigmoid(logit.float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)

def run_feature_fusion(rep, backbone, k):
    tag = f'r{rep}_s{TRAIN_SEED}_{backbone}_featurefusion_fold{k}'
    out = os.path.join(FF_DIR, f'{tag}.csv')
    if os.path.exists(out):
        return
    t0 = time.time()
    print(f'  {tag}', flush=True)
    for mod in MODALITIES:
        preload(mod)
    seed_all(TRAIN_SEED * 100 + k)
    rng = np.random.default_rng(TRAIN_SEED * 100 + k)
    f = REPEAT_FOLDS[rep]
    y_of = f.set_index('pid')['y']
    te_p = f.loc[f.fold == k, 'pid'].values
    va_p = f.loc[(f.fold != k) & (f[f'val_when_test_fold{k}'] == 1), 'pid'].values
    tr_p = f.loc[(f.fold != k) & (f[f'val_when_test_fold{k}'] == 0), 'pid'].values
    tr_y = y_of[tr_p].values.astype(np.float32)
    model = FusionNet(backbone)
    pos = tr_y.mean()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, device=DEVICE))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler('cuda', enabled=DEVICE == 'cuda')
    bs = PATIENT_BATCH[backbone]
    best_auc, best_state, best_ep, wait = -1, None, 0, 0
    t_ep = time.time()
    for ep in range(EPOCHS):
        model.train(); total = 0
        order = rng.permutation(len(tr_p))
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            if len(idx) < 2:   # batch norm needs more than one patient's images
                continue
            batch = make_batch(tr_p[idx], True, rng)
            y = torch.tensor(tr_y[idx], device=DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
                loss = loss_fn(model(batch).float(), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            total += loss.item() * len(idx)
        sched.step()
        yv = y_of[va_p].values
        auc = roc_auc_score(yv, predict_patients(model, va_p)) if len(set(yv)) > 1 else float('nan')
        print(f'    epoch {ep + 1:2d}  loss {total / len(tr_p):.3f}  val AUC {auc:.3f}  ({time.time() - t_ep:.0f}s)', flush=True)
        t_ep = time.time()
        improved = not np.isnan(auc) and auc > best_auc
        if improved or best_state is None:
            best_auc, best_ep, wait = (auc if improved else best_auc), ep + 1, 0
            best_state = {n: v.detach().cpu().clone() for n, v in model.state_dict().items()}
        else:
            wait += 1
        if wait >= PATIENCE:
            break
    model.load_state_dict(best_state)
    print(f'    best epoch {best_ep}/{ep + 1}, val AUC {best_auc:.3f}')
    parts = [pd.DataFrame({'seed': TRAIN_SEED, 'backbone': backbone, 'fold': k, 'split': split, 'pid': pids,
                           'prob': predict_patients(model, pids)}) for split, pids in (('val', va_p), ('test', te_p))]
    pd.concat(parts).to_csv(out + '.tmp', index=False)
    os.replace(out + '.tmp', out)
    del model; torch.cuda.empty_cache()
    print(f'    done in {(time.time() - t0) / 60:.1f} min')
""")

code("""
# --- analysis functions (defined before training so the self-test below can check them) ----------------
from bcmid_stats import delong_paired, holm, youden_threshold, bootstrap_ci

LATE, FEAT = 'Late fusion', 'Feature fusion'
ALL_INPUTS = ['Ultrasound', 'Mammogram', LATE, FEAT]
rep_of = lambda f: int(os.path.basename(f).split('_')[0][1:])

def load_oof(pred_dir, ff_dir, labels):
    '''Patient-level predictions: repeat, backbone, input, fold, split, pid, y, prob (mean pooling).'''
    parts = []
    files = sorted(glob.glob(os.path.join(pred_dir, 'r*_s*.csv')))
    if files:
        img = pd.concat([pd.read_csv(f, dtype={'pid': str}).assign(repeat=rep_of(f)) for f in files])
        keys = ['repeat', 'backbone', 'fold', 'split', 'pid']
        wide = img.groupby(keys + ['modality'])['prob'].mean().unstack('modality').reset_index()
        for m in MODALITIES:
            if m not in wide:
                wide[m] = np.nan
        both = img.groupby(['repeat', 'backbone', 'fold'])['modality'].nunique().eq(2).rename('both').reset_index()
        wide = wide.merge(both, on=['repeat', 'backbone', 'fold'])
        wide[LATE] = wide[MODALITIES].mean(axis=1).where(wide['both'])   # no ultrasound -> mammogram score alone
        parts.append(wide.melt(id_vars=keys, value_vars=MODALITIES + [LATE], var_name='input', value_name='prob'))
    files = sorted(glob.glob(os.path.join(ff_dir, 'r*_s*.csv')))
    if files:
        ff = pd.concat([pd.read_csv(f, dtype={'pid': str}).assign(repeat=rep_of(f)) for f in files])
        parts.append(ff.assign(input=FEAT)[['repeat', 'backbone', 'fold', 'split', 'pid', 'input', 'prob']])
    oof = pd.concat(parts).dropna(subset=['prob']).merge(labels, on='pid')
    return oof[['repeat', 'backbone', 'input', 'fold', 'split', 'pid', 'y', 'prob']]

def complete_sets(oof):
    '''(repeat, backbone, input) sets that have test predictions from all folds.'''
    n = oof[oof.split == 'test'].groupby(['repeat', 'backbone', 'input'])['fold'].nunique()
    return n[n == N_FOLDS].index

def evaluate_repeats(oof):
    rows = []
    for (rep, bb, inp), d in oof.groupby(['repeat', 'backbone', 'input']):
        if (rep, bb, inp) not in COMPLETE:
            continue
        calls = []
        for k, dk in d.groupby('fold'):
            val, te = dk[dk.split == 'val'], dk[dk.split == 'test'].copy()
            te['pred'] = (te.prob >= youden_threshold(val.y, val.prob)).astype(int)   # threshold from training folds
            calls.append(te)
        te = pd.concat(calls)
        fold_aucs = [roc_auc_score(g.y, g.prob) for _, g in te.groupby('fold') if g.y.nunique() > 1]
        rows.append({'repeat': rep, 'fold_seed': FOLD_SEEDS[rep - 1], 'backbone': bb, 'input': inp, 'patients': len(te),
                     'pooled_auc': roc_auc_score(te.y, te.prob), 'fold_auc_mean': np.mean(fold_aucs),
                     'fold_aucs': ' '.join(f'{a:.3f}' for a in fold_aucs),
                     'sens': (te.pred[te.y == 1] == 1).mean(), 'spec': (te.pred[te.y == 0] == 0).mean()})
    return pd.DataFrame(rows)

def rank_scores(oof):
    '''Test score = percentile rank within its own fold (removes score-scale shifts between fold models),
    averaged over the repeats: one cross-validated score per patient and model.'''
    t = oof[oof.split == 'test'].copy()
    t = t[[k in COMPLETE for k in zip(t.repeat, t.backbone, t.input)]]
    t['rank'] = t.groupby(['repeat', 'backbone', 'input', 'fold'])['prob'].rank(pct=True)
    n_rep = t.groupby(['backbone', 'input'])['repeat'].transform('nunique')
    return t.assign(n_repeats=n_rep).groupby(['backbone', 'input', 'pid', 'y'], as_index=False).agg(
        score=('rank', 'mean'), n_repeats=('n_repeats', 'first'))

def summarise(per_rep, ranks):
    rows = []
    for (bb, inp), d in per_rep.groupby(['backbone', 'input']):
        r = ranks[(ranks.backbone == bb) & (ranks.input == inp)]
        ci = bootstrap_ci(r.y.values, r.score.values, np.zeros(len(r), int), n=N_BOOT, seed=PRIMARY_SEED)
        folds_all = [float(a) for s in d.fold_aucs for a in s.split()]
        sd = lambda x: np.std(x, ddof=1) if len(x) > 1 else float('nan')
        rows.append({'backbone': bb, 'input': inp, 'repeats': len(d),
                     'pooled_auc_mean': d.pooled_auc.mean(), 'pooled_auc_sd': sd(d.pooled_auc),
                     'fold_auc_mean': np.mean(folds_all), 'fold_auc_sd': sd(folds_all),
                     'sens_mean': d.sens.mean(), 'sens_sd': sd(d.sens), 'spec_mean': d.spec.mean(), 'spec_sd': sd(d.spec),
                     'avg_rank_auc': ci['auc'], 'avg_rank_auc_lo': ci['auc_lo'], 'avg_rank_auc_hi': ci['auc_hi']})
    return pd.DataFrame(rows)

def delong_tests(ranks):
    '''Paired DeLong on the repeat-averaged scores, patients with every input. Three families, Holm within each.'''
    w = ranks.pivot_table(index=['backbone', 'pid', 'y'], columns='input', values='score').reset_index()
    fams = {'feature vs late fusion': [(bb, FEAT, LATE) for bb in BACKBONES],
            'fusion vs single modality': [(bb, a, b) for bb in BACKBONES for a in (LATE, FEAT) for b in MODALITIES]}
    out = []
    for fam, pairs in fams.items():
        rows = []
        for bb, a, b in pairs:
            d = w[w.backbone == bb]
            if a not in d or b not in d:
                continue
            d = d.dropna(subset=[a, b])
            if len(d) == 0 or d.y.nunique() < 2:
                continue
            r = delong_paired(d.y.values, d[a].values, d[b].values)
            rows.append({'family': fam, 'backbone': bb, 'comparison': f'{a} vs {b}', 'patients': len(d),
                         'auc_a': r['auc_a'], 'auc_b': r['auc_b'], 'diff': r['diff'],
                         'diff_95ci': f"{r['diff_ci_lo']:.3f} to {r['diff_ci_hi']:.3f}", 'p': r['p']})
        if rows:
            df = pd.DataFrame(rows); df['p_holm'] = holm(df['p']); out.append(df)
    late = w.pivot_table(index=['pid', 'y'], columns='backbone', values=LATE).dropna().reset_index() if LATE in w else pd.DataFrame()
    rows = []
    for i, a in enumerate(BACKBONES):
        for b in BACKBONES[i + 1:]:
            if a in late and b in late and len(late):
                r = delong_paired(late.y.values, late[a].values, late[b].values)
                rows.append({'family': 'backbones (late fusion)', 'backbone': f'{a} vs {b}', 'comparison': LATE,
                             'patients': len(late), 'auc_a': r['auc_a'], 'auc_b': r['auc_b'], 'diff': r['diff'],
                             'diff_95ci': f"{r['diff_ci_lo']:.3f} to {r['diff_ci_hi']:.3f}", 'p': r['p']})
    if rows:
        df = pd.DataFrame(rows); df['p_holm'] = holm(df['p']); out.append(df)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()

QUESTIONABLE = ['02922y23', '05439y20', '3384y18']   # dataset audit: labelled negative, but the report states cancer

def sensitivity(oof):
    '''Main metrics with the questionable labels as given, left out, or counted as positive. Evaluation only: the
    models were trained with the labels as given, so this shows how much the reported numbers depend on them.'''
    q = oof.pid.isin(QUESTIONABLE)
    scenarios = {'as labelled': oof, 'left out': oof[~q], 'counted positive': oof.assign(y=np.where(q, 1, oof.y))}
    rows = []
    for name, o in scenarios.items():
        rk = rank_scores(o)
        s = summarise(evaluate_repeats(o), rk)[['backbone', 'input', 'pooled_auc_mean', 'fold_auc_mean', 'avg_rank_auc']]
        d = delong_tests(rk)
        if len(d):
            d = d[d.family == 'feature vs late fusion'][['backbone', 'diff', 'p_holm']].rename(
                columns={'diff': 'feature_minus_late', 'p_holm': 'p_holm_feature_vs_late'})
            s = s.merge(d, on='backbone', how='left')
        rows.append(s.assign(scenario=name, positives=int(o.drop_duplicates('pid').y.sum())))
    return pd.concat(rows, ignore_index=True)

def md_table(df):
    rows = [' | '.join(map(str, df.columns)), ' | '.join('---' for _ in df.columns)]
    rows += [' | '.join(map(str, r)) for r in df.itertuples(index=False)]
    return '\\n'.join(f'| {r} |' for r in rows)
""")

code("""
# --- self-test (about a minute, writes nothing to Drive): feature-fusion training step + analysis on fake data ---
import tempfile
for mod in MODALITIES:
    preload(mod)
_pids = REPEAT_FOLDS[1].groupby('y').head(3).pid.values
_m = FusionNet('resnet18')
with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
    _loss = _m(make_batch(_pids, True, np.random.default_rng(0))).float().mean()
_loss.backward()
assert predict_patients(_m, _pids).shape == (len(_pids),)
del _m, _loss; torch.cuda.empty_cache()

_rng = np.random.default_rng(1)
with tempfile.TemporaryDirectory() as tmp:
    pd_, fd_ = os.path.join(tmp, 'p'), os.path.join(tmp, 'f'); os.makedirs(pd_); os.makedirs(fd_)
    for rep in REPEATS[:2]:
        f = REPEAT_FOLDS[rep]
        for k in range(1, N_FOLDS + 1):
            va = f[(f.fold != k) & (f[f'val_when_test_fold{k}'] == 1)]; te = f[f.fold == k]
            rows = [(s, p, y) for s, d in (('val', va), ('test', te)) for p, y in zip(d.pid, d.y)]
            for bb in BACKBONES:
                for mod in MODALITIES:
                    pd.DataFrame([{'seed': 42, 'backbone': bb, 'modality': mod, 'fold': k, 'split': s, 'pid': p, 'image': 'x',
                                   'prob': _rng.random() * 0.5 + 0.4 * y} for s, p, y in rows]).to_csv(
                        os.path.join(pd_, f'r{rep}_s42_{bb}_{mod.lower()}_fold{k}.csv'), index=False)
                pd.DataFrame([{'seed': 42, 'backbone': bb, 'fold': k, 'split': s, 'pid': p, 'prob': _rng.random() * 0.5 + 0.4 * y}
                              for s, p, y in rows]).to_csv(os.path.join(fd_, f'r{rep}_s42_{bb}_featurefusion_fold{k}.csv'), index=False)
    _oof = load_oof(pd_, fd_, REPEAT_FOLDS[1][['pid', 'y']])
    COMPLETE = set(complete_sets(_oof))
    _pr = evaluate_repeats(_oof); _rk = rank_scores(_oof)
    _sm = summarise(_pr, _rk); _dl = delong_tests(_rk)
    assert len(_sm) == len(BACKBONES) * len(ALL_INPUTS) and (_sm.repeats == 2).all(), _sm
    assert len(_dl) == 3 + 12 + 3, _dl
    _sv = sensitivity(_oof)
    assert set(_sv.scenario) == {'as labelled', 'left out', 'counted positive'} and 'feature_minus_late' in _sv, _sv
    md_table(_sm)
print('self-test passed')
""")

code("""
# --- Stage 1: late-fusion models on the new splits (repeat 1 comes from Phase 1) --------------------------
for rep in REPEATS:
    for backbone in BACKBONES:
        print(f'\\n##### repeat {rep} (fold seed {FOLD_SEEDS[rep - 1]}) {backbone}')
        for k in range(1, N_FOLDS + 1):
            for mod in MODALITIES:
                run_unit_rep(rep, backbone, mod, k)
""")

code("""
# --- Stage 2: feature-level fusion on all splits --------------------------------------------------------
for rep in REPEATS:
    for backbone in FF_BACKBONES:
        print(f'\\n##### feature fusion: repeat {rep} (fold seed {FOLD_SEEDS[rep - 1]}) {backbone}')
        for k in range(1, N_FOLDS + 1):
            run_feature_fusion(rep, backbone, k)
""")

code("""
# --- results ------------------------------------------------------------------------------------------------
oof = load_oof(PRED_DIR, FF_DIR, REPEAT_FOLDS[1][['pid', 'y']])
oof.to_csv(os.path.join(P1_DIR, 'oof_repeats.csv'), index=False)
COMPLETE = set(complete_sets(oof))
expected = {(r, bb, inp) for r in REPEATS for bb in BACKBONES for inp in MODALITIES + [LATE]} | \\
           {(r, bb, FEAT) for r in REPEATS for bb in FF_BACKBONES}
missing = sorted(expected - COMPLETE)
if missing:
    print('NOT COMPLETE (left out of the analysis):', missing)

per_rep = evaluate_repeats(oof)
ranks = rank_scores(oof)
summary = summarise(per_rep, ranks)
delong = delong_tests(ranks)
per_rep.to_csv(os.path.join(P1_DIR, 'per_repeat.csv'), index=False)
summary.to_csv(os.path.join(P1_DIR, 'summary.csv'), index=False)
delong.to_csv(os.path.join(P1_DIR, 'delong.csv'), index=False)

order = {v: i for i, v in enumerate(ALL_INPUTS)}
s = summary.sort_values(['backbone', 'input'], key=lambda c: c.map(order) if c.name == 'input' else c)
pm = lambda m, sd: f'{m:.3f} ± {sd:.3f}' if not np.isnan(sd) else f'{m:.3f}'
table = pd.DataFrame({
    'backbone': s.backbone, 'input': s.input, 'splits': s.repeats,
    'pooled AUC, mean ± SD over splits': [pm(a, b) for a, b in zip(s.pooled_auc_mean, s.pooled_auc_sd)],
    'fold AUC, mean ± SD (all folds)': [pm(a, b) for a, b in zip(s.fold_auc_mean, s.fold_auc_sd)],
    'sensitivity': [pm(a, b) for a, b in zip(s.sens_mean, s.sens_sd)],
    'specificity': [pm(a, b) for a, b in zip(s.spec_mean, s.spec_sd)],
    'split-averaged score AUC, for paired tests only (95% CI)': [f'{a:.3f} ({l:.3f}–{h:.3f})' for a, l, h in
                                            zip(s.avg_rank_auc, s.avg_rank_auc_lo, s.avg_rank_auc_hi)]})
per_rep_wide = per_rep.pivot_table(index=['backbone', 'input'], columns='repeat', values='pooled_auc').apply(lambda c: c.map(lambda v: f'{v:.3f}' if v == v else ''))
per_rep_wide.columns = [f'split {c} (seed {FOLD_SEEDS[c - 1]})' for c in per_rep_wide.columns]
dl = delong.copy()
for c in ('auc_a', 'auc_b', 'diff'):
    dl[c] = dl[c].map(lambda v: f'{v:.3f}')
dl['p'] = dl['p'].map(lambda p: f'{p:.4f}'); dl['p_holm'] = dl['p_holm'].map(lambda p: f'{p:.4f}')

sens = sensitivity(oof)
sens.to_csv(os.path.join(P1_DIR, 'sensitivity_labels.csv'), index=False)
sens_auc = sens.pivot_table(index=['backbone', 'input'], columns='scenario', values='avg_rank_auc').apply(lambda c: c.map(lambda v: f'{v:.3f}' if v == v else ''))
sens_auc = sens_auc[[c for c in ('as labelled', 'left out', 'counted positive') if c in sens_auc]].reset_index()
sens_ff = sens.dropna(subset=['feature_minus_late']).drop_duplicates(['scenario', 'backbone']) if 'feature_minus_late' in sens else sens.iloc[:0]
sens_ff = sens_ff[['scenario', 'positives', 'backbone', 'feature_minus_late', 'p_holm_feature_vs_late']].round(4) if len(sens_ff) else sens_ff

report = f'''# BCMID — repeated cross-validation and feature-level fusion

Fold splits: {len(REPEATS)} × 5-fold (fold seeds {', '.join(map(str, FOLD_SEEDS))}; split 1 = `folds_v2`, the Phase 1 split),
stratified on the label and grouped by person. Training seed {TRAIN_SEED}, Phase 1 settings, mean pooling of image scores.
**Late fusion** = mean of the ultrasound and mammogram patient scores. **Feature fusion** = two encoders, image features
averaged per patient and modality, concatenated, one linear head, trained end to end on the same patients.
Sensitivity/specificity use Youden thresholds chosen on each fold's validation patients.
{"**Incomplete:** " + str(len(missing)) + " model/split sets are missing and are left out." if missing else "All sets complete."}

## Summary over splits

{md_table(table)}

*Pooled AUC* pools one split's five test folds into one ranking, so it is lowered when the five fold models put their
scores on different scales; *fold AUC* scores each fold on its own. **Report pooled or fold AUC (mean ± SD over splits) as
model performance.** *Split-averaged score*: each test prediction is converted to its percentile rank within its own
fold, then averaged over the splits. Each patient's score then combines several models (a small ensemble), so its AUC is
higher than any single split's and is **not** an estimate of one model's performance; it is used only for the paired
DeLong tests below. When pooled AUC and fold AUC rank two models differently, the models differ mainly in how comparable
their scores are across folds, not in how well they separate patients within a fold.

## Pooled AUC per split

{md_table(per_rep_wide.reset_index())}

## Paired DeLong tests on the split-averaged scores (Holm within each family)

{md_table(dl[['family', 'backbone', 'comparison', 'patients', 'auc_a', 'auc_b', 'diff', 'diff_95ci', 'p', 'p_holm']]) if len(dl) else 'not enough complete sets'}

The split-averaged score averages several cross-validated predictions per patient, so its DeLong p-values are approximate
(they treat the averaged score like one model's output). Read them together with the per-split AUCs: a real difference
should point the same way in every split.

## Sensitivity to the questionable labels

The dataset audit (`prep/out/dataset_audit.md`) found {len(QUESTIONABLE)} patients labelled negative whose report states
cancer ({', '.join(QUESTIONABLE)}: two with a BI-RADS 6 breast, one ending BI-RADS 4C). The models were trained with the
labels as given; here they are evaluated three ways: as labelled, with these patients left out, and counting them as
positive. AUC of the split-averaged score:

{md_table(sens_auc)}

Feature fusion minus late fusion (split-averaged score, Holm-corrected p over the three backbones):

{md_table(sens_ff) if len(sens_ff) else 'feature fusion not complete'}

If the conclusions hold in all three columns, they don't depend on these labels.
'''
with open(os.path.join(P1_DIR, 'repeated_cv_results.md'), 'w', encoding='utf-8') as f:
    f.write(report)
print(table.to_string(index=False)); print(); print(per_rep_wide.to_string()); print()
print(dl.to_string(index=False) if len(dl) else '')
print('\\nquestionable labels (AUC of split-averaged score):'); print(sens_auc.to_string(index=False))
print('saved to', P1_DIR)
""")

nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": p1['metadata'], "cells": []}
for i, (kind, s) in enumerate(cells):
    c = {"cell_type": kind, "id": f"cell{i}", "metadata": {}, "source": s.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    nb["cells"].append(c)
pathlib.Path(out_nb).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
py = "\n\n".join(s for k, s in cells if k == "code")
py = "\n".join(l if not l.lstrip().startswith("!") else l[:len(l) - len(l.lstrip())] + "pass" for l in py.splitlines())
pathlib.Path(out_py).write_text(py, encoding="utf-8")
print("wrote", out_nb, "and", out_py)
