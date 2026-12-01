"""Builds BCMID_Edge1_MissingModality.ipynb: missing-modality robustness of late fusion and feature fusion.

usage: build_edge1_missing.py REPEATED_CV.ipynb OUT.ipynb OUT_smoke.py
"""
import sys
from edge_common import load_base, base_cells, EVAL, write

rep_nb, out_nb, out_py = sys.argv[1:4]
meta, src = load_base(rep_nb)
cells = []
def md(s): cells.append(("markdown", s))
def code(s): cells.append(("code", s))

md("""
# BCMID — missing-modality robustness (Edge phase, priority 1)

The same **323 records that have both modalities** are evaluated three ways: both modalities, ultrasound only, mammogram only.

**Late fusion** (no training): the finished unimodal predictions in `repeated_cv/preds` are reused for all 3 backbones and
all 3 fold splits. Both = mean of the two patient scores; one modality missing = the other modality's score.

**Feature fusion** (trained here, `FF_BACKBONES`, default MobileNetV3-Large): three ways of handling a missing input,

| strategy | training | missing modality at test time |
| --- | --- | --- |
| `base` | both modalities, as in the repeated-CV run | feature vector replaced by zeros |
| `moddrop` | modality dropout: one modality is dropped for 30% of patients per step | zeros |
| `moddrop_mask` | modality dropout + two availability flags given to the classifier (masking) | zeros + flag = 0 |

The strategy is **selected on validation patients** (mean validation AUC over the three conditions), never on test patients.
Checkpoints are selected on validation AUC (`base`: both modalities; the others: mean over the three conditions).

Thresholds (Youden, and specificity ≥ 0.90) are chosen on each fold's validation patients and applied to its test fold.

Order: split 1 for all strategies, then split 2, then split 3 (about 1.75 h per split for MobileNetV3-Large on a T4).
Every model is saved when finished and skipped on re-run; `TRAIN_HOURS` stops training early and still writes results.

Outputs in `BCMID_runs/missing_modality/`: `missing_modality_results.csv`, `fusion_comparison.csv`,
`missing_modality_auc.png`, `missing_modality_drop.png`, `preds_feature_fusion/`, `checkpoints/` (split 1), `environment.json`.
""")

for c in base_cells(src, 'missing_modality', """
# --- missing-modality experiment -----------------------------------------------------
FF_BACKBONES = ['mobilenet_v3_large']     # add 'efficientnet_b0' to repeat the feature-fusion part for it (about 3 h per split)
FF_VARIANTS  = {'base': {'p_drop': 0.0, 'flags': False},
                'moddrop': {'p_drop': 0.3, 'flags': False},
                'moddrop_mask': {'p_drop': 0.3, 'flags': True}}
FF_REPEATS   = REPEATS
FF_DIR       = f'{P1_DIR}/preds_feature_fusion'
CONDS        = {'both': MODALITIES, 'us_only': ['Ultrasound'], 'mg_only': ['Mammogram']}
PATIENT_BATCH = {'mobilenet_v3_large': 6, 'efficientnet_b0': 4, 'resnet18': 6}
MAX_TRAIN_IMAGES = 4                      # per patient and modality per training step
FEAT_DIM = {'resnet18': 512, 'efficientnet_b0': 1280, 'mobilenet_v3_large': 960}
if SMOKE:
    FF_REPEATS = [1]
"""):
    code(c)
code(EVAL)

code("""
# --- feature-fusion model with missing-modality handling -----------------------------------------------------
os.makedirs(FF_DIR, exist_ok=True)

def build_encoder(backbone):
    '''ImageNet backbone with its classifier removed: one feature vector per image.'''
    m = build_model(backbone)
    if backbone == 'resnet18':
        m.fc = nn.Identity()
    else:
        m.classifier = nn.Identity()
    return m

class FusionNetMM(nn.Module):
    '''Two encoders; image features averaged per patient and modality; a missing or dropped modality becomes a zero
    vector; with flags=True the classifier also receives which modalities are present.'''
    def __init__(self, backbone, flags):
        super().__init__()
        self.enc = nn.ModuleDict({m: build_encoder(backbone) for m in MODALITIES})
        self.dim, self.flags = FEAT_DIM[backbone], flags
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(len(MODALITIES) * self.dim + (len(MODALITIES) if flags else 0), 1))
        self.to(DEVICE)

    def pooled(self, mod, x, owner, n):
        if x is None:
            return torch.zeros(n, self.dim, device=DEVICE)
        f = self.enc[mod](x).float()
        s = torch.zeros(n, f.shape[1], device=f.device).index_add_(0, owner, f)
        c = torch.zeros(n, device=f.device).index_add_(0, owner, torch.ones(len(owner), device=f.device))
        return s / c.clamp(min=1).unsqueeze(1)

    def forward(self, batch, keep=None):
        keep = batch['has'] if keep is None else keep      # [patients, modalities], 1 = modality used
        z = [self.pooled(m, *batch[m], batch['n']) * keep[:, j:j + 1] for j, m in enumerate(MODALITIES)]
        if self.flags:
            z.append(keep)
        return self.head(torch.cat(z, 1)).squeeze(1)

PAT_IMAGES = {mod: images[images.modality == mod].groupby('pid')['cached'].apply(list).to_dict() for mod in MODALITIES}
TF = {(mod, train): make_tf(IMG_SIZE[mod], train, HFLIP[mod]) for mod in MODALITIES for train in (True, False)}

def make_batch(pids, train, rng=None, flip=False, use=MODALITIES):
    '''Images of these patients for the modalities in `use` (training: at most MAX_TRAIN_IMAGES each).'''
    b = {'n': len(pids)}
    has = torch.zeros(len(pids), len(MODALITIES), device=DEVICE)
    for j, mod in enumerate(MODALITIES):
        xs, owner = [], []
        for i, pid in enumerate(pids):
            paths = PAT_IMAGES[mod].get(pid, []) if mod in use else []
            if train and len(paths) > MAX_TRAIN_IMAGES:
                paths = list(rng.choice(paths, MAX_TRAIN_IMAGES, replace=False))
            for p in paths:
                x = TF[(mod, train)](RAM[p].convert('RGB'))
                xs.append(torch.flip(x, dims=[2]) if flip and HFLIP[mod] else x)
                owner.append(i)
            has[i, j] = float(len(paths) > 0)
        b[mod] = (torch.stack(xs).to(DEVICE) if xs else None, torch.tensor(owner, dtype=torch.long, device=DEVICE))
    b['has'] = has
    return b

@torch.no_grad()
def predict_ff(model, pids, cond, chunk=4):
    '''Patient probabilities with only the modalities of `cond` given to the model (flip TTA on ultrasound, as before).'''
    model.eval()
    out = []
    for i in range(0, len(pids), chunk):
        c = list(pids[i:i + chunk])
        with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
            logit = (model(make_batch(c, False, use=CONDS[cond])) + model(make_batch(c, False, flip=True, use=CONDS[cond]))) / 2
        out.append(torch.sigmoid(logit.float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)

def run_ff(rep, backbone, variant, k):
    tag = f'r{rep}_s{TRAIN_SEED}_{backbone}_ff-{variant}_fold{k}'
    out = os.path.join(FF_DIR, f'{tag}.csv')
    if os.path.exists(out):
        return
    cfg = FF_VARIANTS[variant]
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
    va_sel = np.array([p for p in va_p if p in PAIRED])      # checkpoint selection on validation records with both modalities
    sel_conds = ['both'] if cfg['p_drop'] == 0 else list(CONDS)
    tr_y = y_of[tr_p].values.astype(np.float32)
    model = FusionNetMM(backbone, cfg['flags'])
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
            keep = batch['has'].clone()
            for r in range(len(idx)):   # modality dropout: never drops a patient's only modality
                if cfg['p_drop'] > 0 and keep[r].sum() == len(MODALITIES) and rng.random() < cfg['p_drop']:
                    keep[r, rng.integers(len(MODALITIES))] = 0
            y = torch.tensor(tr_y[idx], device=DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
                loss = loss_fn(model(batch, keep).float(), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            total += loss.item() * len(idx)
        sched.step()
        yv = y_of[va_sel].values
        aucs = [roc_auc_score(yv, predict_ff(model, va_sel, c)) for c in sel_conds] if len(set(yv)) > 1 else [float('nan')]
        auc = float(np.mean(aucs))
        print(f'    epoch {ep + 1:2d}  loss {total / len(tr_p):.3f}  val AUC {auc:.3f} ({" / ".join(f"{a:.3f}" for a in aucs)})  ({time.time() - t_ep:.0f}s)', flush=True)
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
    if rep == 1:
        torch.save(best_state, os.path.join(CKPT_DIR, f'{tag}.pth'))
    print(f'    best epoch {best_ep}/{ep + 1}, val AUC {best_auc:.3f}')
    parts = [pd.DataFrame({'seed': TRAIN_SEED, 'backbone': backbone, 'variant': variant, 'fold': k, 'split': split, 'cond': cond,
                           'pid': pids, 'prob': predict_ff(model, pids, cond)})
             for split, pids in (('val', va_p), ('test', te_p)) for cond in CONDS]
    pd.concat(parts).to_csv(out + '.tmp', index=False)
    os.replace(out + '.tmp', out)
    del model; torch.cuda.empty_cache()
    print(f'    done in {(time.time() - t0) / 60:.1f} min')
""")

code("""
# --- self-test (under a minute, saves nothing): one training step with modality dropout and flags, all three conditions ---
if TRAIN_HOURS != 0:
    for mod in MODALITIES:
        preload(mod)
    _pids = np.array([p for p in REPEAT_FOLDS[1].groupby('y').head(3).pid if p in PAIRED])
    _m = FusionNetMM(FF_BACKBONES[0], True)
    _b = make_batch(_pids, True, np.random.default_rng(0))
    _keep = _b['has'].clone(); _keep[0, 0] = 0
    with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
        _loss = _m(_b, _keep).float().mean()
    _loss.backward()
    _p = {c: predict_ff(_m, _pids, c) for c in CONDS}
    assert all(v.shape == (len(_pids),) for v in _p.values())
    assert not np.allclose(_p['us_only'], _p['mg_only']), 'conditions give identical outputs: masking is not applied'
    del _m, _b, _loss; torch.cuda.empty_cache()
    print('self-test passed')
""")

code("""
# --- training: split by split -----------------------------------------------------------------------------------
for rep in FF_REPEATS:
    for backbone in FF_BACKBONES:
        for variant in FF_VARIANTS:
            for k in range(1, N_FOLDS + 1):
                if not out_of_time():
                    run_ff(rep, backbone, variant, k)
print('training time this session:', f'{(time.time() - T_START) / 3600:.2f} h', '| stopped early' if out_of_time() else '')
""")

code("""
# --- results: the same paired records under three conditions ------------------------------------------------------
keys = ['repeat', 'backbone', 'fold', 'split', 'pid']
parts = []
files = sorted(glob.glob(os.path.join(BASE_PRED_DIR, 'r*_s*.csv')))
if files:   # late fusion from the finished unimodal models
    w = patient_table(files, BACKBONES).dropna(subset=MODALITIES)
    w = w.assign(both=w[MODALITIES].mean(axis=1), us_only=w['Ultrasound'], mg_only=w['Mammogram'])
    parts.append(w.melt(id_vars=keys + ['y'], value_vars=list(CONDS), var_name='cond', value_name='prob').assign(method='late'))
files = sorted(glob.glob(os.path.join(FF_DIR, 'r*_s*.csv')))
if files:
    ff = pd.concat([pd.read_csv(f, dtype={'pid': str}).assign(repeat=rep_of(f)) for f in files]).merge(LABELS, on='pid')
    parts.append(ff.assign(method='feature:' + ff.variant)[keys + ['y', 'cond', 'prob', 'method']])
assert parts, f'no predictions found in {BASE_PRED_DIR} or {FF_DIR}'
allp = pd.concat(parts)
allp = allp[allp.pid.isin(PAIRED)]
n_folds = allp[allp.split == 'test'].groupby(['repeat', 'backbone', 'method'])['fold'].nunique()
COMPLETE = set(n_folds[n_folds == N_FOLDS].index)
print('complete (split, model, method) sets:', len(COMPLETE), '| incomplete, left out:', sorted(set(n_folds.index) - COMPLETE))

rows, TEST = [], {}
for (rep, bb, method, cond), d in allp.groupby(['repeat', 'backbone', 'method', 'cond']):
    if (rep, bb, method) not in COMPLETE:
        continue
    val, te = d[d.split == 'val'], d[d.split == 'test']
    m, t = binary_metrics(te, val)
    val_aucs = [roc_auc_score(g.y, g.prob) for _, g in val.groupby('fold') if g.y.nunique() > 1]
    rows.append({'level': 'split', 'repeat': rep, 'fold_seed': FOLD_SEEDS[rep - 1], 'backbone': bb, 'method': method, 'cond': cond,
                 **m, 'val_auc': float(np.mean(val_aucs)) if val_aucs else float('nan')})
    TEST[(rep, bb, method, cond)] = t.set_index('pid')
res = pd.DataFrame(rows)
both = res[res.cond == 'both'].set_index(['repeat', 'backbone', 'method'])['auc']
res['auc_drop_vs_both'] = [both[(r.repeat, r.backbone, r.method)] - r.auc for r in res.itertuples()]

# strategy selection for feature fusion: mean validation AUC over the three conditions (validation patients only)
sel = res[res.method.str.startswith('feature:')].groupby(['backbone', 'method'])['val_auc'].mean().rename('val_auc_3cond').reset_index()
SELECTED = {bb: d.sort_values('val_auc_3cond', ascending=False).method.iloc[0] for bb, d in sel.groupby('backbone')}
res = res.merge(sel, on=['backbone', 'method'], how='left')
res['selected_strategy'] = [SELECTED.get(r.backbone) == r.method for r in res.itertuples()]
print('feature-fusion strategy selected on validation patients:', SELECTED or 'none trained yet')

cols = METRICS + ['auc_drop_vs_both', 'val_auc']
summ = over_splits(res, ['backbone', 'method', 'cond'], cols).assign(level='mean_over_splits')
summ = summ.merge(res[['backbone', 'method', 'selected_strategy', 'val_auc_3cond']].drop_duplicates(), on=['backbone', 'method'], how='left')
order = {c: i for i, c in enumerate(CONDS)}
pd.concat([res, summ]).sort_values(['level', 'backbone', 'method', 'cond', 'repeat'], key=lambda c: c.map(order) if c.name == 'cond' else c) \\
    .to_csv(os.path.join(P1_DIR, 'missing_modality_results.csv'), index=False)

# late fusion vs feature fusion, per condition, on identical patients
comp = []
for (bb, fm), _ in res[res.method.str.startswith('feature:')].groupby(['backbone', 'method']):
    for cond in CONDS:
        reps = sorted(set(res[(res.backbone == bb) & (res.method == fm)].repeat) & set(res[(res.backbone == bb) & (res.method == 'late')].repeat))
        if not reps:
            continue
        a = res[(res.backbone == bb) & (res.method == 'late') & (res.cond == cond) & res.repeat.isin(reps)]
        b = res[(res.backbone == bb) & (res.method == fm) & (res.cond == cond) & res.repeat.isin(reps)]
        ps = []
        for rep in reps:
            ta, tb = TEST[(rep, bb, 'late', cond)], TEST[(rep, bb, fm, cond)]
            j = ta[['y', 'prob']].join(tb['prob'].rename('prob_ff'), how='inner')
            ps.append(delong_paired(j.y.values, j.prob_ff.values, j.prob.values)['p'])
        sd = lambda s: s.std(ddof=1) if len(s) > 1 else float('nan')
        comp.append({'backbone': bb, 'cond': cond, 'feature_strategy': fm.split(':')[1], 'selected_strategy': SELECTED.get(bb) == fm,
                     'splits': len(reps), 'late_auc_mean': a.auc.mean(), 'late_auc_sd': sd(a.auc),
                     'feature_auc_mean': b.auc.mean(), 'feature_auc_sd': sd(b.auc),
                     'feature_minus_late': b.auc.mean() - a.auc.mean(),
                     'delong_p_per_split': ' '.join(f'{p:.4f}' for p in ps),
                     'late_auc_drop_vs_both': a.auc_drop_vs_both.mean(), 'feature_auc_drop_vs_both': b.auc_drop_vs_both.mean(),
                     f'late_sens_at_spec{int(SPEC_TARGET * 100)}': a[METRICS[6]].mean(), f'feature_sens_at_spec{int(SPEC_TARGET * 100)}': b[METRICS[6]].mean()})
comp = pd.DataFrame(comp)
comp.to_csv(os.path.join(P1_DIR, 'fusion_comparison.csv'), index=False)

# charts: AUC per condition, and AUC lost when a modality is missing (mean over splits, error bars = SD)
show = summ[(summ.method == 'late') | summ.backbone.isin(FF_BACKBONES)]
for col, name, ylab in (('auc', 'missing_modality_auc.png', 'AUC'), ('auc_drop_vs_both', 'missing_modality_drop.png', 'AUC lost vs both modalities')):
    bbs = [b for b in BACKBONES if b in set(show.backbone)]
    fig, axes = plt.subplots(1, len(bbs), figsize=(5.5 * len(bbs), 4.2), squeeze=False)
    for ax, bb in zip(axes[0], bbs):
        d = show[show.backbone == bb]
        methods = sorted(d.method.unique(), key=lambda m: (m != 'late', m))
        conds = [c for c in CONDS if not (col == 'auc_drop_vs_both' and c == 'both')]
        for i, m in enumerate(methods):
            dm = d[d.method == m].set_index('cond').reindex(conds)
            ax.bar(np.arange(len(conds)) + (i - (len(methods) - 1) / 2) * 0.8 / len(methods), dm[f'{col}_mean'], 0.8 / len(methods),
                   yerr=dm[f'{col}_sd'].fillna(0), capsize=3, label=m)
        ax.set_xticks(range(len(conds))); ax.set_xticklabels(conds); ax.set_title(bb); ax.set_ylabel(ylab)
        if col == 'auc':
            ax.set_ylim(0.5, 1.0)
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(P1_DIR, name), dpi=150); plt.close(fig)

save_environment({'ff_backbones': FF_BACKBONES, 'ff_variants': FF_VARIANTS, 'ff_repeats': FF_REPEATS, 'paired_records': len(PAIRED),
                  'selected_strategy': SELECTED})
pd.set_option('display.width', 250)
print(f'paired records: {len(PAIRED)}'); print()
print(summ[['backbone', 'method', 'cond', 'splits', 'auc_mean', 'auc_sd', 'auc_drop_vs_both_mean', METRICS[6] + '_mean', 'sens_mean', 'spec_mean', 'f1_mean']].round(3).to_string(index=False))
print(); print(comp.round(4).to_string(index=False) if len(comp) else 'feature fusion not trained yet: late-fusion results only')
print('saved to', P1_DIR)
""")

write(out_nb, out_py, meta, cells)
