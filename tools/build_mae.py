"""Builds BCMID_EncoderDecoder_Pretraining.ipynb: masked-image encoder-decoder (autoencoder) pretraining of the
EfficientNet-B0 encoder on BCMID's own images, then fine-tuning with the unchanged B0 recipe, compared with plain B0.

usage: build_mae.py REPEATED_CV.ipynb OUT.ipynb OUT_smoke.py
"""
import sys
from edge_common import load_base, base_cells, EVAL, write

rep_nb, out_nb, out_py = sys.argv[1:4]
meta, src = load_base(rep_nb)
cells = []
def md(s): cells.append(("markdown", s))
def code(s): cells.append(("code", s))

md("""
# BCMID — encoder–decoder (masked autoencoder) pretraining for EfficientNet-B0

**Idea.** Only 63 records are positive, but BCMID has about 2,000 images. An encoder–decoder can learn from every image
*without labels*: random 32×32 patches of an image are hidden, the **encoder** (EfficientNet-B0, starting from ImageNet)
turns the masked image into features, and a small **decoder** rebuilds the hidden patches. The encoder thereby learns what
BCMID's breast tissue, scanners and artefacts look like. The decoder is then thrown away and the encoder is fine-tuned on the
labels with **exactly the B0 recipe** of the repeated cross-validation (same splits, sizes, augmentation, optimiser,
learning rate, epochs, early stopping, ultrasound flip TTA, late fusion).

| stage | data | what is trained | details |
| --- | --- | --- | --- |
| 1. pretraining (per fold, per modality) | images of the fold's **training and validation patients only**; labels not used; test patients never seen | encoder + decoder | mask 60% of 32×32 patches; loss = mean squared error on the hidden pixels; `MAE_EPOCHS` epochs, AdamW, cosine schedule |
| 2. fine-tuning | the fold's training patients, labels | encoder + new one-logit head (as B0) | identical to B0: lr 3e-4, 25 epochs, patience 7 on validation patient AUC |
| 3. comparison | test patients | – | pooled AUC, sensitivity, sensitivity at 90% specificity per split; paired DeLong vs plain B0 on the same patients, Holm over the 3 inputs |

The comparison partner, plain EfficientNet-B0, comes from the finished `repeated_cv/preds` and is not retrained.
Whatever the result, it is reported: the pretrained model is not kept only if it wins.

Order: split 1 (both modalities, 5 folds), then split 2, then split 3. Every pretrained encoder and every fine-tuned
model is saved when it finishes and skipped on re-run; after a disconnect, reconnect and **Run all**. Set
`REPEATS = [1]` in the first code cell to run split 1 only first. `TRAIN_HOURS` stops training cleanly and still
writes results for whatever is complete (`0` = analysis only).

Rough time on a T4: about 1.5–2.5 h per split (the self-test prints an estimate).

Outputs in `My Drive/BCMID_runs/encoder_decoder/` (Kaggle: `/kaggle/working/BCMID_runs/encoder_decoder/`, Output tab):
`mae_vs_b0_results.md`, `per_split.csv`, `summary.csv`, `delong.csv`, `pretrain_log.csv`, `reconstruction_*.png`,
`preds/`, `encoders/`, `environment.json`.

**Runs on Colab or Kaggle** (detected automatically).

*Kaggle:*
1. **Add Input** → the BCMID dataset (the uploaded `BCMID.zip`, extracted or not).
2. **Add Input** → a dataset holding the plain B0 predictions: upload the Drive folder `BCMID_runs/repeated_cv/preds`
   (the `r*_s42_efficientnet_b0_*.csv` files are enough) as a private dataset, keeping a folder named `repeated_cv/preds`
   inside it. Without it there is nothing to compare against.
3. Settings: Accelerator **GPU T4 x2 or P100**, Internet **on**, Persistence **Files**.
4. **Save Version → Save & Run All (Commit)**: it runs in the background, up to Kaggle's 12-hour limit.
   `TRAIN_HOURS` is set to 11 on Kaggle, so training stops in time to write the results.
5. If it did not finish all 3 splits: add this notebook's previous version output as an extra input and commit again.
   Finished models and pretrained encoders are carried over and skipped.
""")

for c in base_cells(src, 'encoder_decoder', """
# --- encoder-decoder pretraining ------------------------------------------------------------------------
MAE_BACKBONE = 'efficientnet_b0_mae'      # name of the pretrained-then-fine-tuned model in the prediction files
MAE_EPOCHS   = 30                         # pretraining epochs per fold and modality
MAE_LR       = 3e-4
MAE_BATCH    = {'Ultrasound': 16, 'Mammogram': 12}
MASK_RATIO   = 0.60                       # share of 32x32 patches hidden
PATCH        = 32
ENC_DIR      = f'{P1_DIR}/encoders'
BATCH['efficientnet_b0_mae'] = BATCH['efficientnet_b0']    # fine-tuning batch = B0's
MICRO_BATCH  = int(os.environ.get('BCMID_MICRO_BATCH', '0')) or None
# None = whole batch on the GPU at once (Colab / Kaggle, 16 GB). A small GPU (e.g. a 4 GB laptop) sets e.g. 4: the batch
# and the loss stay the same and gradients are summed over chunks of MICRO_BATCH images (gradient accumulation).
# Only BatchNorm then sees chunks instead of the full batch, so a laptop run is close to, not identical to, the B0 recipe.
if os.environ.get('BCMID_TRAIN_HOURS'):
    TRAIN_HOURS = float(os.environ['BCMID_TRAIN_HOURS'])
if IN_KAGGLE and TRAIN_HOURS is None:
    TRAIN_HOURS = 11.0                    # Kaggle stops a session at 12 h: leave time to write the results
if SMOKE:
    MAE_EPOCHS, REPEATS = 1, [1]
    MAE_BATCH = {'Ultrasound': 4, 'Mammogram': 4}
"""):
    code(c)
code(EVAL)

code("""
# --- the encoder-decoder -----------------------------------------------------------------------------------
import torch.nn.functional as F
os.makedirs(PRED_DIR, exist_ok=True); os.makedirs(ENC_DIR, exist_ok=True)
_build_base = build_model

if IN_KAGGLE:
    # plain B0 predictions to compare against, from an attached repeated_cv/preds folder
    hits = [h for h in glob.glob(os.path.join(KAGGLE_IN, '**', 'repeated_cv', 'preds'), recursive=True)
            if glob.glob(os.path.join(h, 'r*_s*_efficientnet_b0_*.csv'))]
    BASE_PRED_DIR = hits[0] if hits else BASE_PRED_DIR
    # resume: pretrained encoders from a previous version's output (finished predictions are copied by the setup cell)
    for f in glob.glob(os.path.join(KAGGLE_IN, '**', 'encoder_decoder', 'encoders', '*.pth'), recursive=True):
        if not os.path.exists(os.path.join(ENC_DIR, os.path.basename(f))):
            shutil.copy(f, ENC_DIR)
    for f in glob.glob(os.path.join(KAGGLE_IN, '**', 'encoder_decoder', 'pretrain_log.csv'), recursive=True)[:1]:
        if not os.path.exists(os.path.join(P1_DIR, 'pretrain_log.csv')):
            shutil.copy(f, P1_DIR)
    print('pretrained encoders carried over:', len(glob.glob(os.path.join(ENC_DIR, '*.pth'))))
n_b0 = sum(os.path.exists(os.path.join(BASE_PRED_DIR, f'r{r}_s{TRAIN_SEED}_efficientnet_b0_{m.lower()}_fold{k}.csv'))
           for r in REPEATS for m in MODALITIES for k in range(1, N_FOLDS + 1))
print(f'plain B0 predictions found: {n_b0} / {len(REPEATS) * len(MODALITIES) * N_FOLDS} in {BASE_PRED_DIR}')
if n_b0 < len(REPEATS) * len(MODALITIES) * N_FOLDS:
    print('WARNING: plain B0 predictions missing: attach repeated_cv/preds (Kaggle) or check Drive, '
          'otherwise the results cell has nothing to compare against')

class MaskedAE(nn.Module):
    '''Encoder: EfficientNet-B0 feature extractor (ImageNet weights, output stride 32, 1280 channels).
    Decoder: 1x1 conv to 256 channels, then five (upsample x2, 3x3 conv, batch norm, ReLU) blocks and a 1-channel output,
    so the reconstruction has the input size. Target: the (normalised) grey image.'''
    def __init__(self):
        super().__init__()
        self.enc = _build_base('efficientnet_b0').features
        ch, layers = [256, 128, 64, 32, 16], [nn.Conv2d(1280, 256, 1)]
        for a, b in zip([256] + ch[:-1], ch):
            layers += [nn.Upsample(scale_factor=2, mode='nearest'), nn.Conv2d(a, b, 3, padding=1, bias=False),
                       nn.BatchNorm2d(b), nn.ReLU(inplace=True)]
        layers.append(nn.Conv2d(ch[-1], 1, 3, padding=1))
        self.dec = nn.Sequential(*layers)
        self.to(DEVICE)
    def forward(self, x):
        return self.dec(self.enc(x))

def random_mask(x, rng):
    '''1 = hidden. One random patch grid per image; at least one patch hidden.'''
    b, _, h, w = x.shape
    m = torch.from_numpy(rng.random((b, 1, h // PATCH, w // PATCH)) < MASK_RATIO).float()
    m[m.flatten(1).sum(1) == 0, 0, 0, 0] = 1
    return F.interpolate(m, scale_factor=PATCH, mode='nearest').to(x.device)

def enc_path(rep, mod, k):
    return os.path.join(ENC_DIR, f'r{rep}_s{TRAIN_SEED}_mae_encoder_{mod.lower()}_fold{k}.pth')

PRE_LOG = []
def pretrain(rep, mod, k):
    '''Masked-reconstruction pretraining on the training + validation patients of this fold (no labels, no test patients).'''
    out = enc_path(rep, mod, k)
    if os.path.exists(out):
        return
    t0 = time.time()
    preload(mod)
    seed_all(TRAIN_SEED * 100 + k + 7)
    rng = np.random.default_rng(TRAIN_SEED * 100 + k)
    f = REPEAT_FOLDS[rep]
    pids = f.loc[f.fold != k, 'pid']                       # training + validation patients of this fold
    df = images[(images.modality == mod) & images.pid.isin(pids)]
    assert not df.pid.isin(f.loc[f.fold == k, 'pid']).any(), 'test patient in pretraining data'
    dl = DataLoader(ImgDS(df, make_tf(IMG_SIZE[mod], True, HFLIP[mod])), batch_size=MAE_BATCH[mod], shuffle=True,
                    num_workers=NUM_WORKERS, drop_last=len(df) > MAE_BATCH[mod])
    model = MaskedAE()
    opt = torch.optim.AdamW(model.parameters(), lr=MAE_LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAE_EPOCHS)
    scaler = torch.amp.GradScaler('cuda', enabled=DEVICE == 'cuda')
    for ep in range(MAE_EPOCHS):
        model.train(); tot, n = 0.0, 0
        for x, _, _ in dl:
            x = x.to(DEVICE)
            m = random_mask(x, rng)
            denom = m.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss = 0.0
            # MICRO_BATCH (small GPUs): same batch and same loss, gradients summed over smaller chunks
            for xc, mc in zip(x.split(MICRO_BATCH or len(x)), m.split(MICRO_BATCH or len(x))):
                with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
                    rec = model(xc * (1 - mc))
                lc = (((rec.float() - xc[:, :1]) ** 2) * mc).sum() / denom
                scaler.scale(lc).backward(); loss += lc.item()
            scaler.step(opt); scaler.update()
            tot += loss * len(x); n += len(x)
        sched.step()
        PRE_LOG.append({'repeat': rep, 'modality': mod, 'fold': k, 'epoch': ep + 1, 'masked_mse': tot / max(n, 1)})
        if ep in (0, MAE_EPOCHS - 1) or (ep + 1) % 10 == 0:
            print(f'    pretrain {mod} fold {k} epoch {ep + 1:2d}/{MAE_EPOCHS}  masked MSE {tot / max(n, 1):.4f}', flush=True)
    torch.save(model.enc.state_dict(), out + '.tmp'); os.replace(out + '.tmp', out)
    if rep == REPEATS[0] and k == 1:   # one reconstruction picture per modality, for the report
        model.eval()
        x, _, _ = next(iter(DataLoader(ImgDS(df.head(4), make_tf(IMG_SIZE[mod], False, False)), batch_size=4)))
        x = x.to(DEVICE); m = random_mask(x, np.random.default_rng(0))
        with torch.no_grad():
            rec = model(x * (1 - m)).float()
        rows = []
        for i in range(len(x)):
            a = x[i, 0].cpu().numpy(); b = (x[i, 0] * (1 - m[i, 0])).cpu().numpy(); c = rec[i, 0].cpu().numpy()
            rows.append(np.concatenate([a, b, np.where(m[i, 0].cpu().numpy() > 0, c, a)], 1))
        img = np.concatenate(rows, 0)
        img = ((img - img.min()) / (img.max() - img.min() + 1e-8) * 255).astype(np.uint8)
        Image.fromarray(img).save(os.path.join(P1_DIR, f'reconstruction_{mod.lower()}.png'))
    del model; torch.cuda.empty_cache()
    pd.DataFrame(PRE_LOG).to_csv(os.path.join(P1_DIR, 'pretrain_log.csv'), index=False)
    print(f'    encoder saved ({(time.time() - t0) / 60:.1f} min)')

ENC_PATH = None
def build_model(backbone):
    '''As before, except the MAE model: B0 with its feature extractor replaced by the pretrained encoder.'''
    if backbone == MAE_BACKBONE:
        m = _build_base('efficientnet_b0')
        m.features.load_state_dict(torch.load(ENC_PATH, map_location=DEVICE))
        return m
    return _build_base(backbone)

_train_one_base = train_one
def train_one(train_df, val_df, mod, backbone, tag, save_ckpt):
    '''Unchanged B0 recipe. With MICRO_BATCH set (small GPU), each batch of BATCH images is passed in chunks and the
    gradients are summed, so the loss and the update are those of the full batch (except BatchNorm statistics).'''
    if not MICRO_BATCH:
        return _train_one_base(train_df, val_df, mod, backbone, tag, save_ckpt)
    model = build_model(backbone)
    pos = train_df['y'].mean()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, device=DEVICE), reduction='sum')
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
            for xc, yc in zip(x.split(MICRO_BATCH), y.split(MICRO_BATCH)):
                with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
                    lc = loss_fn(model(xc).squeeze(1), yc) / len(y)      # = mean over the full batch
                scaler.scale(lc).backward()
                total += lc.item() * len(y)
            scaler.step(opt); scaler.update()
        sched.step()
        auc = patient_auc(val_df, predict_images(model, val_df, mod, MICRO_BATCH))
        print(f'    epoch {ep + 1:2d}  loss {total / len(train_df):.3f}  val AUC {auc:.3f}  ({time.time() - t_ep:.0f}s)', flush=True)
        t_ep = time.time()
        improved = not np.isnan(auc) and auc > best_auc
        if improved or best_state is None:
            best_auc, best_ep, wait = (auc if improved else best_auc), ep + 1, 0
            best_state = {k_: v.detach().cpu().clone() for k_, v in model.state_dict().items()}
        else:
            wait += 1
        if wait >= PATIENCE:
            break
    model.load_state_dict(best_state)
    print(f'    best epoch {best_ep}/{ep + 1}, val AUC {best_auc:.3f}')
    return model

def run_unit_mae(rep, mod, k):
    global ENC_PATH
    tag = f'r{rep}_s{TRAIN_SEED}_{MAE_BACKBONE}_{mod.lower()}_fold{k}'
    out = os.path.join(PRED_DIR, f'{tag}.csv')
    if os.path.exists(out):
        return
    pretrain(rep, mod, k)
    t0 = time.time()
    print(f'  fine-tune {tag}', flush=True)
    ENC_PATH = enc_path(rep, mod, k)
    seed_all(TRAIN_SEED * 100 + k)
    f = REPEAT_FOLDS[rep]
    te_p = f.loc[f.fold == k, 'pid']
    va_p = f.loc[(f.fold != k) & (f[f'val_when_test_fold{k}'] == 1), 'pid']
    tr_p = f.loc[(f.fold != k) & (f[f'val_when_test_fold{k}'] == 0), 'pid']
    mi = images[images.modality == mod]
    model = train_one(mi[mi.pid.isin(tr_p)], mi[mi.pid.isin(va_p)], mod, MAE_BACKBONE, tag, False)
    parts = []
    for split, pids in (('val', va_p), ('test', te_p)):
        d = mi[mi.pid.isin(pids)]
        parts.append(pd.DataFrame({'seed': TRAIN_SEED, 'backbone': MAE_BACKBONE, 'modality': mod, 'fold': k, 'split': split,
                                   'pid': d['pid'].values, 'image': d['cached'].map(os.path.basename).values,
                                   'prob': predict_images(model, d, mod, MICRO_BATCH or BATCH[MAE_BACKBONE])}))
    pd.concat(parts).to_csv(out + '.tmp', index=False)
    os.replace(out + '.tmp', out)
    del model; torch.cuda.empty_cache()
    print(f'    done in {(time.time() - t0) / 60:.1f} min')
""")

code("""
# --- self-test (about a minute, saves nothing): one masked-reconstruction step and the encoder hand-over ---------
if TRAIN_HOURS != 0:
    preload('Mammogram')
    _df = images[images.modality == 'Mammogram'].head(MICRO_BATCH or MAE_BATCH['Mammogram'])
    _x, _, _ = next(iter(DataLoader(ImgDS(_df, make_tf(IMG_SIZE['Mammogram'], True, False)), batch_size=len(_df))))
    _x = _x.to(DEVICE); _m = MaskedAE()
    _mask = random_mask(_x, np.random.default_rng(0))
    for _i in range(3):                 # pass 1 warms up the GPU; passes 2-3 are timed
        if _i == 1:
            torch.cuda.synchronize() if DEVICE == 'cuda' else None; _t = time.time()
        with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
            _rec = _m(_x * (1 - _mask))
        assert _rec.shape == (_x.shape[0], 1) + _x.shape[2:], f'reconstruction has the wrong size: {tuple(_rec.shape)}'
        (((_rec.float() - _x[:, :1]) ** 2) * _mask).sum().backward()
    torch.cuda.synchronize() if DEVICE == 'cuda' else None
    _s = (time.time() - _t) / 2
    _p = os.path.join(ENC_DIR, '_selftest.pth'); torch.save(_m.enc.state_dict(), _p)
    ENC_PATH = _p; _b = build_model(MAE_BACKBONE)
    assert torch.allclose(next(_b.features.parameters()).cpu(), next(_m.enc.parameters()).cpu()), 'encoder not handed over'
    os.remove(_p); del _m, _b, _rec; torch.cuda.empty_cache()
    n_img = images.modality.value_counts()
    est = sum(n_img[m] * 0.8 * MAE_EPOCHS for m in MODALITIES) * _s / len(_df) * 5 / 3600
    print(f'self-test passed | rough pretraining time per split: {est:.1f} h (+ fine-tuning, about as long as B0)')
""")

code("""
# --- training: split by split -----------------------------------------------------------------------------------
for rep in REPEATS:
    for mod in MODALITIES:
        for k in range(1, N_FOLDS + 1):
            if not out_of_time():
                run_unit_mae(rep, mod, k)
print('training time this session:', f'{(time.time() - T_START) / 3600:.2f} h', '| stopped early' if out_of_time() else '')
""")

code("""
# --- results: pretrained vs plain EfficientNet-B0 on the same patients ---------------------------------------------
INPUTS3 = ['Ultrasound', 'Mammogram', 'Late fusion']
base = sorted(glob.glob(os.path.join(BASE_PRED_DIR, 'r*_s*_efficientnet_b0_*.csv')))
new = sorted(glob.glob(os.path.join(PRED_DIR, f'r*_s*_{MAE_BACKBONE}_*.csv')))
w = patient_table(base + new, ['efficientnet_b0', MAE_BACKBONE])
done = pd.concat([pd.read_csv(f, usecols=['fold', 'split']).assign(file=os.path.basename(f), repeat=rep_of(f)) for f in new]) \\
    if new else pd.DataFrame(columns=['fold', 'split', 'file', 'repeat'])
complete = [r for r in REPEATS if len(set(done[done.repeat == r].file)) == len(MODALITIES) * N_FOLDS]
print('splits complete for the pretrained model:', complete or 'none yet')
b0_files = lambda r: {os.path.basename(f) for f in base if rep_of(f) == r}
no_b0 = [r for r in complete if len(b0_files(r)) < len(MODALITIES) * N_FOLDS]
for rep in no_b0:
    print(f'split {rep}: plain B0 predictions missing ({len(b0_files(rep))} / {len(MODALITIES) * N_FOLDS} in {BASE_PRED_DIR}); '
          'no comparison for this split. Encoder-decoder model alone, pooled test patients:')
    for inp in INPUTS3:
        d = w[(w.repeat == rep) & (w.backbone == MAE_BACKBONE)].dropna(subset=[inp]).rename(columns={inp: 'prob'})
        m, _ = binary_metrics(d[d.split == 'test'], d[d.split == 'val'])
        print(f'    {inp:12s} AUC {m["auc"]:.3f} [{m["auc_lo"]:.3f}, {m["auc_hi"]:.3f}]  sens {m["sens"]:.3f}  spec {m["spec"]:.3f}  n {m["n"]}')
complete = [r for r in complete if r not in no_b0]
rows, tests = [], []
for rep in complete:
    for inp in INPUTS3:
        test_scores = {}
        for bb in ['efficientnet_b0', MAE_BACKBONE]:
            d = w[(w.repeat == rep) & (w.backbone == bb)].dropna(subset=[inp]).rename(columns={inp: 'prob'})
            m, t = binary_metrics(d[d.split == 'test'], d[d.split == 'val'])
            rows.append({'repeat': rep, 'fold_seed': FOLD_SEEDS[rep - 1], 'model': bb, 'input': inp, **m})
            test_scores[bb] = t.set_index('pid')
        j = test_scores['efficientnet_b0'][['y', 'prob']].join(test_scores[MAE_BACKBONE]['prob'].rename('prob_mae'), how='inner')
        r = delong_paired(j.y.values, j.prob_mae.values, j.prob.values)
        tests.append({'repeat': rep, 'input': inp, 'patients': len(j), 'auc_b0': roc_auc_score(j.y, j.prob),
                      'auc_mae': roc_auc_score(j.y, j.prob_mae), 'diff': r.get('diff', np.nan), 'p': r['p']})
res = pd.DataFrame(rows); dl_ = pd.DataFrame(tests)
if len(res):
    res.to_csv(os.path.join(P1_DIR, 'per_split.csv'), index=False)
    cols = ['auc', 'sens', 'spec', f'sens_at_spec{int(SPEC_TARGET * 100)}']
    summ = over_splits(res.rename(columns={'model': 'backbone'}), ['backbone', 'input'], cols)
    summ.to_csv(os.path.join(P1_DIR, 'summary.csv'), index=False)
    dl_['p_holm'] = np.nan
    for rep, g in dl_.groupby('repeat'):
        dl_.loc[g.index, 'p_holm'] = holm(g.p.values)
    dl_.to_csv(os.path.join(P1_DIR, 'delong.csv'), index=False)
    piv = res.pivot_table(index=['input', 'repeat'], columns='model', values='auc').reset_index()
    piv['MAE - B0'] = piv[MAE_BACKBONE] - piv['efficientnet_b0']
    lines = ['# BCMID — encoder–decoder pretraining vs plain EfficientNet-B0', '',
             f'Splits: {complete}. Same patients, folds and fine-tuning recipe; only the encoder initialisation differs '
             f'(ImageNet vs ImageNet + {MAE_EPOCHS} epochs of masked-image reconstruction on the fold\\'s training and validation images, '
             f'{int(MASK_RATIO * 100)}% of {PATCH}-px patches hidden).', '',
             *( [f'**Hardware note:** trained with gradient accumulation (chunks of {MICRO_BATCH} images per GPU pass, same batch '
                 f'size and loss as B0), so BatchNorm saw chunks of {MICRO_BATCH} instead of the full batch; plain B0 was trained '
                 f'with whole batches on a 16 GB GPU.', ''] if MICRO_BATCH else []),
             '## Mean ± SD over splits', '',
             '| model | input | splits | pooled AUC | sensitivity | specificity | sens. at 90% spec. |', '| --- | --- | --- | --- | --- | --- | --- |']
    for r_ in summ.itertuples():
        lines.append(f'| {r_.backbone} | {r_.input} | {r_.splits} | {r_.auc_mean:.3f} ± {np.nan_to_num(r_.auc_sd):.3f} | '
                     f'{r_.sens_mean:.3f} | {r_.spec_mean:.3f} | {getattr(r_, cols[-1] + "_mean"):.3f} |')
    lines += ['', '## Per split and paired DeLong (Holm over the 3 inputs within a split)', '',
              '| input | split | B0 | MAE | MAE − B0 | p | p (Holm) |', '| --- | --- | --- | --- | --- | --- | --- |']
    for r_ in dl_.itertuples():
        lines.append(f'| {r_.input} | {r_.repeat} | {r_.auc_b0:.3f} | {r_.auc_mae:.3f} | {r_.auc_mae - r_.auc_b0:+.3f} | {r_.p:.4f} | {r_.p_holm:.4f} |')
    open(os.path.join(P1_DIR, 'mae_vs_b0_results.md'), 'w', encoding='utf-8').write('\\n'.join(lines) + '\\n')
    pd.set_option('display.width', 250)
    print(summ[['backbone', 'input', 'splits', 'auc_mean', 'auc_sd', 'sens_mean', cols[-1] + '_mean']].round(3).to_string(index=False))
    print(); print(dl_.round(4).to_string(index=False))
save_environment({'mae_epochs': MAE_EPOCHS, 'mae_lr': MAE_LR, 'mae_batch': MAE_BATCH, 'mask_ratio': MASK_RATIO, 'patch': PATCH,
                  'micro_batch': MICRO_BATCH,
                  'pretrain_data': 'training + validation patients of each fold, no labels, no test patients'})
print('saved to', P1_DIR)
""")

write(out_nb, out_py, meta, cells)
