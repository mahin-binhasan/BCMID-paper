"""Builds BCMID_B0_Variants.ipynb: three EfficientNet-B0 variants, each changing ONE thing in the plain B0 recipe,
trained on the same folds and compared with the finished plain-B0 predictions (paired DeLong, Holm).

  gbn8   BatchNorm statistics over groups of 8 images ("ghost batch norm"); batch 24, loss and update unchanged
  ns     Noisy Student starting weights (timm tf_efficientnet_b0.ns_jft_in1k) instead of torchvision ImageNet weights
  mg768  mammograms at 768 px instead of 512 px (ultrasound = plain B0's model, unchanged)

The setup cells (config, data, cleaning, models, folds incl. the scikit-learn fold fix, metrics) are taken from the
hybrid notebook, which is the version that ran on Kaggle.

usage: build_b0_variants.py BCMID_Hybrid_B0_EncDec.ipynb OUT.ipynb OUT_smoke.py
"""
import json, sys
from edge_common import write

src_nb, out_nb, out_py = sys.argv[1:4]
nb = json.load(open(src_nb, encoding='utf-8'))
src = [''.join(c['source']) for c in nb['cells']]
assert 'SAME_SKLEARN' in src[8] and src[9].lstrip().startswith('# --- metrics shared'), 'unexpected notebook layout'

cfg = src[1]
a = "P1_DIR     = f'{RUNS_DIR}/encoder_decoder'"
assert cfg.count(a) == 1 and '# --- encoder-decoder pretraining' in cfg
cfg = cfg.replace(a, "P1_DIR     = f'{RUNS_DIR}/b0_variants'").split('# --- encoder-decoder pretraining')[0].rstrip()
cfg += """

# --- EfficientNet-B0 variants -----------------------------------------------------------------------------------
# name -> the ONE thing that differs from the plain B0 recipe (training order = this order)
VARIANTS = {
    'efficientnet_b0_gbn8':  {'modalities': ['Ultrasound', 'Mammogram'], 'ghost_bn': 8,
                              'what': 'BatchNorm statistics over groups of 8 images (ghost batch norm); batch of 24, loss and update unchanged'},
    'efficientnet_b0_ns':    {'modalities': ['Ultrasound', 'Mammogram'], 'weights': 'noisy_student',
                              'what': 'Noisy Student starting weights (timm tf_efficientnet_b0.ns_jft_in1k) instead of torchvision ImageNet weights'},
    'efficientnet_b0_mg768': {'modalities': ['Mammogram'], 'mg_size': 768,
                              'what': 'mammograms at 768 px instead of 512 px; the ultrasound model is plain B0, unchanged'},
}
RUN_VARIANTS = list(VARIANTS)      # e.g. ['efficientnet_b0_gbn8'] to train one variant only
for _v in VARIANTS:
    BATCH[_v] = BATCH['efficientnet_b0']
if os.environ.get('BCMID_TRAIN_HOURS'):
    TRAIN_HOURS = float(os.environ['BCMID_TRAIN_HOURS'])
if IN_KAGGLE and TRAIN_HOURS is None:
    TRAIN_HOURS = 11.0                 # Kaggle stops a session at 12 h: leave time to write the results
if SMOKE:
    REPEATS = [1]
    VARIANTS['efficientnet_b0_mg768']['mg_size'] = 96
"""

mount = src[2].replace('import glob, shutil', """import glob, shutil
try:
    import timm
except ImportError:
    !pip install -q timm
    import timm""", 1)
assert mount != src[2]

INTRO = """
# BCMID — improving EfficientNet-B0: three variants, one change each

Plain EfficientNet-B0 (late-fusion pooled AUC 0.812 ± 0.028 over 3 splits) is the reference. Each variant below changes
**one** thing in its recipe; everything else is identical (same patients, folds, validation sets, seed, augmentation,
optimiser, learning rate, epochs, early stopping, ultrasound flip TTA, late fusion):

| variant | the one change |
| --- | --- |
| `efficientnet_b0_gbn8` | BatchNorm statistics over groups of 8 images ("ghost batch norm"); batch 24, loss and update unchanged |
| `efficientnet_b0_ns` | Noisy Student starting weights (`timm` `tf_efficientnet_b0.ns_jft_in1k`) instead of torchvision ImageNet weights |
| `efficientnet_b0_mg768` | mammograms at 768 px instead of 512 px; ultrasound = plain B0's model |

**Analysis fixed in advance.** Primary: late-fusion pooled test AUC of each variant vs plain B0 on the same patients,
paired DeLong per split, Holm over the variants within each split. Also reported: sensitivity, specificity and
sensitivity at 90% specificity (thresholds from validation patients only), and the single modalities (unadjusted p).
Every variant is reported, whatever its result.

**Run on Kaggle (must be a saved version, so the outputs are kept):**
1. Inputs: the BCMID dataset and the `b0preds` dataset (folder `repeated_cv/preds` with the plain B0 files).
2. Settings: Accelerator **GPU T4 x2**, Internet **on** (pretrained weights and `timm`).
3. **Save Version → Save & Run All (Commit)**. Expected time: about 6–7 h. Do not use the interactive editor for the
   long run: its files are deleted when the session stops.
4. When it has finished: Output tab → download the `BCMID_runs/b0_variants` folder.

If it stops early (12-hour limit), attach this version's output as an extra input and commit again: finished models are
carried over and skipped. Outputs: `variants_results.md`, `summary.csv`, `per_split.csv`, `delong.csv`, `preds/`,
`environment.json`.
"""

TRAIN = r"""
# --- variants: model, training (with optional ghost batch norm) and one unit per (split, variant, modality, fold) ----
if IN_KAGGLE:
    hits = [h for h in glob.glob(os.path.join(KAGGLE_IN, '**', 'repeated_cv', 'preds'), recursive=True)
            if glob.glob(os.path.join(h, 'r*_s*_efficientnet_b0_*.csv'))]
    BASE_PRED_DIR = hits[0] if hits else BASE_PRED_DIR
n_b0 = sum(os.path.exists(os.path.join(BASE_PRED_DIR, f'r{r}_s{TRAIN_SEED}_efficientnet_b0_{m.lower()}_fold{k}.csv'))
           for r in REPEATS for m in MODALITIES for k in range(1, N_FOLDS + 1))
print(f'plain B0 predictions found: {n_b0} / {len(REPEATS) * len(MODALITIES) * N_FOLDS} in {BASE_PRED_DIR}')
assert n_b0 == len(REPEATS) * len(MODALITIES) * N_FOLDS, 'attach the b0preds dataset (repeated_cv/preds): nothing to compare against'

def build_variant(v):
    if VARIANTS[v].get('weights') == 'noisy_student':
        # drop_rate / drop_path_rate 0.2 = torchvision B0's dropout and stochastic depth, so only the weights differ
        m = timm.create_model('tf_efficientnet_b0.ns_jft_in1k', pretrained=not SMOKE, num_classes=1,
                              drop_rate=0.2, drop_path_rate=0.2)
        cfg_ = m.pretrained_cfg
        assert np.allclose(cfg_['mean'], MEAN) and np.allclose(cfg_['std'], STD), \
            f'Noisy Student weights expect other normalisation: {cfg_["mean"]} {cfg_["std"]}'
        return m.to(DEVICE)
    return build_model('efficientnet_b0')

def set_mg_size(v):
    '''Mammogram size for this variant; cached mammograms are reloaded when the size changes.'''
    size = VARIANTS[v].get('mg_size', 512 if not SMOKE else 64)
    if IMG_SIZE['Mammogram'] != size:
        IMG_SIZE['Mammogram'] = size
        for p in images.loc[images.modality == 'Mammogram', 'cached']:
            RAM.pop(p, None)

CHUNK = {}   # variant -> images per forward pass during training (None = whole batch, as plain B0)
def chunk_for(v):
    '''Ghost BN: fixed groups. 768 px mammograms: whole batch if it fits the GPU, otherwise the largest half that does
    (recorded in the results, because BatchNorm then sees the smaller group).'''
    if v in CHUNK:
        return CHUNK[v]
    c = VARIANTS[v].get('ghost_bn')
    if c is None and 'mg_size' in VARIANTS[v] and DEVICE == 'cuda':
        bs, size = BATCH[v], IMG_SIZE['Mammogram']
        for c_try in (None, bs // 2, bs // 4):
            n, m = c_try or bs, None
            try:
                m = build_variant(v); m.train()
                with torch.autocast(DEVICE):
                    m(torch.randn(n, 3, size, size, device=DEVICE)).float().sum().backward()
                c = c_try; break
            except torch.cuda.OutOfMemoryError:
                pass
            finally:
                del m; torch.cuda.empty_cache()
        print(f'{v}: {"whole batch fits" if c is None else f"batch of {bs} passed in groups of {c} (GPU memory)"}')
    CHUNK[v] = c
    return c

def train_variant(train_df, val_df, mod, v):
    '''The plain B0 training loop. With a chunk size, each batch is passed in groups and the gradients are summed:
    same batch, loss and update; BatchNorm statistics come from each group.'''
    model = build_variant(v)
    chunk = chunk_for(v)
    pos = train_df['y'].mean()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, device=DEVICE), reduction='sum')
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler('cuda', enabled=DEVICE == 'cuda')
    bs = BATCH[v]
    dl = DataLoader(ImgDS(train_df, make_tf(IMG_SIZE[mod], True, HFLIP[mod])), batch_size=bs, shuffle=True,
                    num_workers=NUM_WORKERS, drop_last=len(train_df) > bs)
    best_auc, best_state, best_ep, wait = -1, None, 0, 0
    t_ep = time.time()
    for ep in range(EPOCHS):
        model.train(); total = 0
        for x, y, _ in dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            for xc, yc in zip(x.split(chunk or len(x)), y.split(chunk or len(x))):
                with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
                    lc = loss_fn(model(xc).squeeze(1), yc) / len(y)        # = mean over the whole batch
                scaler.scale(lc).backward()
                total += lc.item() * len(y)
            scaler.step(opt); scaler.update()
        sched.step()
        auc = patient_auc(val_df, predict_images(model, val_df, mod, bs))
        print(f'    epoch {ep + 1:2d}  loss {total / len(train_df):.3f}  val AUC {auc:.3f}  ({time.time() - t_ep:.0f}s)', flush=True)
        t_ep = time.time()
        improved = not np.isnan(auc) and auc > best_auc
        if improved or best_state is None:
            best_auc, best_ep, wait = (auc if improved else best_auc), ep + 1, 0
            best_state = {k_: t_.detach().cpu().clone() for k_, t_ in model.state_dict().items()}
        else:
            wait += 1
        if wait >= PATIENCE:
            break
    model.load_state_dict(best_state)
    print(f'    best epoch {best_ep}/{ep + 1}, val AUC {best_auc:.3f}')
    return model

def run_unit_variant(rep, v, mod, k):
    tag = f'r{rep}_s{TRAIN_SEED}_{v}_{mod.lower()}_fold{k}'
    out = os.path.join(PRED_DIR, f'{tag}.csv')
    if os.path.exists(out):
        return
    t0 = time.time()
    print(f'  {tag}', flush=True)
    set_mg_size(v); preload(mod)
    seed_all(TRAIN_SEED * 100 + k)                     # = plain B0's seed for this fold
    f = REPEAT_FOLDS[rep]
    te_p = f.loc[f.fold == k, 'pid']
    va_p = f.loc[(f.fold != k) & (f[f'val_when_test_fold{k}'] == 1), 'pid']
    tr_p = f.loc[(f.fold != k) & (f[f'val_when_test_fold{k}'] == 0), 'pid']
    mi = images[images.modality == mod]
    model = train_variant(mi[mi.pid.isin(tr_p)], mi[mi.pid.isin(va_p)], mod, v)
    parts = []
    for split, pids in (('val', va_p), ('test', te_p)):
        d = mi[mi.pid.isin(pids)]
        parts.append(pd.DataFrame({'seed': TRAIN_SEED, 'backbone': v, 'modality': mod, 'fold': k, 'split': split,
                                   'pid': d['pid'].values, 'image': d['cached'].map(os.path.basename).values,
                                   'prob': predict_images(model, d, mod, BATCH[v])}))
    pd.concat(parts).to_csv(out + '.tmp', index=False)
    os.replace(out + '.tmp', out)
    del model; torch.cuda.empty_cache()
    print(f'    done in {(time.time() - t0) / 60:.1f} min')
"""

SELFTEST = r"""
# --- self-test (a minute, saves nothing): every variant builds, trains one step and predicts ----------------------
if TRAIN_HOURS != 0:
    for v in RUN_VARIANTS:
        set_mg_size(v)
        mod = VARIANTS[v]['modalities'][-1]
        preload(mod)
        _df = images[images.modality == mod].head(BATCH[v])
        _m = build_variant(v); _m.train()
        _x, _y, _ = next(iter(DataLoader(ImgDS(_df, make_tf(IMG_SIZE[mod], True, HFLIP[mod])), batch_size=len(_df))))
        _c = chunk_for(v)
        for _xc in _x.to(DEVICE).split(_c or len(_x)):
            with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
                _m(_xc).float().sum().backward()
        _p = predict_images(_m, _df, mod, BATCH[v])
        assert _p.shape == (len(_df),) and np.isfinite(_p).all()
        print(f'self-test {v}: ok ({mod}, {IMG_SIZE[mod]} px, training groups: {_c or "whole batch"})')
        del _m; torch.cuda.empty_cache()
    set_mg_size(RUN_VARIANTS[0])
"""

LOOP = r"""
# --- training: variant by variant, split by split ------------------------------------------------------------------
for v in RUN_VARIANTS:
    for rep in REPEATS:
        for mod in VARIANTS[v]['modalities']:
            for k in range(1, N_FOLDS + 1):
                if not out_of_time():
                    run_unit_variant(rep, v, mod, k)
print('training time this session:', f'{(time.time() - T_START) / 3600:.2f} h', '| stopped early' if out_of_time() else '')
"""

RESULTS = r"""
# --- results: every variant vs plain EfficientNet-B0 on the same patients -------------------------------------------
INPUTS3 = ['Ultrasound', 'Mammogram', 'Late fusion']
read = lambda fs: pd.concat([pd.read_csv(f, dtype={'pid': str}).assign(repeat=rep_of(f)) for f in fs]) if fs else pd.DataFrame()
base = read(sorted(glob.glob(os.path.join(BASE_PRED_DIR, f'r*_s{TRAIN_SEED}_efficientnet_b0_*.csv'))))
base = base[base.pid.isin(folds.pid)]          # all 327 records (the smoke test uses a subset)
new_files = sorted(glob.glob(os.path.join(PRED_DIR, f'r*_s{TRAIN_SEED}_efficientnet_b0_*.csv')))
new = read(new_files)
complete = {}
for v in VARIANTS:
    n_need = len(VARIANTS[v]['modalities']) * N_FOLDS
    have = {r: sum(f'_{v}_' in os.path.basename(f) and rep_of(f) == r for f in new_files) for r in REPEATS}
    complete[v] = [r for r in REPEATS if have[r] == n_need]
print('splits complete per variant:', complete)
parts = [base]
for v in VARIANTS:
    if not complete[v]:
        continue
    parts.append(new[new.backbone == v])
    if 'Ultrasound' not in VARIANTS[v]['modalities']:          # e.g. mg768: ultrasound = plain B0's model
        parts.append(base[base.modality == 'Ultrasound'].assign(backbone=v))
img = pd.concat(parts, ignore_index=True)
w = patient_table(None, img=img)
rows, tests = [], []
for rep in REPEATS:
    done_v = [v for v in VARIANTS if rep in complete[v]]
    if not done_v:
        continue
    scores = {}
    for bb in ['efficientnet_b0'] + done_v:
        for inp in INPUTS3:
            d = w[(w.repeat == rep) & (w.backbone == bb)].dropna(subset=[inp]).rename(columns={inp: 'prob'})
            m, t = binary_metrics(d[d.split == 'test'], d[d.split == 'val'])
            rows.append({'repeat': rep, 'fold_seed': FOLD_SEEDS[rep - 1], 'model': bb, 'input': inp, **m})
            scores[bb, inp] = t.set_index('pid')
    split_tests = []
    for v in done_v:
        for inp in INPUTS3:
            j = scores['efficientnet_b0', inp][['y', 'prob']].join(scores[v, inp]['prob'].rename('new'), how='inner')
            assert len(j) == len(scores['efficientnet_b0', inp]), f'{v} split {rep}: not all test records covered'
            r = delong_paired(j.y.values, j.new.values, j.prob.values)
            split_tests.append({'repeat': rep, 'variant': v, 'input': inp, 'patients': len(j),
                                'auc_b0': roc_auc_score(j.y, j.prob), 'auc_variant': roc_auc_score(j.y, j.new), 'p': r['p']})
    lf = [t_ for t_ in split_tests if t_['input'] == 'Late fusion']           # primary: Holm over variants, per split
    for t_, ph in zip(lf, holm([t_['p'] for t_ in lf])):
        t_['p_holm'] = ph
    tests += split_tests
res = pd.DataFrame(rows); dl_ = pd.DataFrame(tests)
if len(dl_):
    dl_['diff'] = dl_.auc_variant - dl_.auc_b0
    res.to_csv(os.path.join(P1_DIR, 'per_split.csv'), index=False)
    s90 = f'sens_at_spec{int(SPEC_TARGET * 100)}'
    cols = ['auc', 'sens', 'spec', s90]
    summ = over_splits(res.rename(columns={'model': 'backbone'}), ['backbone', 'input'], cols)
    summ.to_csv(os.path.join(P1_DIR, 'summary.csv'), index=False)
    dl_.to_csv(os.path.join(P1_DIR, 'delong.csv'), index=False)
    lines = ['# BCMID — EfficientNet-B0 variants vs plain EfficientNet-B0', '',
             'Each variant changes one thing in the plain B0 recipe; same patients, folds, validation sets and seed. '
             'Thresholds from validation patients only.', '']
    lines += [f'- `{v}`: {VARIANTS[v]["what"]}' + (f' (training groups of {CHUNK[v]} images: GPU memory)' if CHUNK.get(v) and
              not VARIANTS[v].get('ghost_bn') else '') + f'; splits complete: {complete[v]}' for v in VARIANTS]
    lines += ['', '## Mean ± SD over splits', '',
              '| model | input | splits | pooled AUC | sensitivity | specificity | sens. at 90% spec. |',
              '| --- | --- | --- | --- | --- | --- | --- |']
    for r_ in summ.itertuples():
        lines.append(f'| {r_.backbone} | {r_.input} | {r_.splits} | {r_.auc_mean:.3f} ± {np.nan_to_num(r_.auc_sd):.3f} | '
                     f'{r_.sens_mean:.3f} | {r_.spec_mean:.3f} | {getattr(r_, s90 + "_mean"):.3f} |')
    lines += ['', '## Paired DeLong vs plain B0 per split (late fusion: Holm over the variants within a split; '
              'single modalities: unadjusted)', '',
              '| variant | input | split | B0 | variant | difference | p | p (Holm) |', '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r_ in dl_.itertuples():
        ph = getattr(r_, 'p_holm', np.nan)
        lines.append(f'| {r_.variant} | {r_.input} | {r_.repeat} | {r_.auc_b0:.3f} | {r_.auc_variant:.3f} | {r_.diff:+.3f} | '
                     f'{r_.p:.4f} | {"" if pd.isna(ph) else f"{ph:.4f}"} |')
    open(os.path.join(P1_DIR, 'variants_results.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    pd.set_option('display.width', 250)
    print(summ[['backbone', 'input', 'splits', 'auc_mean', 'auc_sd', 'sens_mean', 'spec_mean', s90 + '_mean']]
          .round(3).to_string(index=False))
    print(); print(dl_.round(4).to_string(index=False))
save_environment({'variants': {v: VARIANTS[v]['what'] for v in VARIANTS}, 'training_groups': CHUNK,
                  'timm': timm.__version__})
print('saved to', P1_DIR)
"""

cells = [('markdown', INTRO), ('code', cfg), ('code', mount)] + [('code', s) for s in src[3:10]] + \
        [('code', TRAIN), ('code', SELFTEST), ('code', LOOP), ('code', RESULTS)]
write(out_nb, out_py, nb['metadata'], cells)
