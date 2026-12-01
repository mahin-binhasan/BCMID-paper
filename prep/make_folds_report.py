"""Fold file + dataset report: make_folds_report.py ANNOTATIONS.tsv CLEAN_DIR OUT_DIR

Writes folds.csv (one row per patient, fixed for every experiment), images.csv (every usable cleaned
image), excluded.csv (every dropped patient/image with its reason) and data_report.md.
"""
import os, sys, re
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED, N_FOLDS, VAL_FRAC = 42, 5, 0.15
POSITIVE, NEGATIVE = {'4', '5', '6'}, {'1', '2', '3'}

ann_path, clean_dir, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
ann = pd.read_csv(ann_path, sep='\t', dtype=str, keep_default_na=False)
log = pd.read_csv(os.path.join(clean_dir, 'prep_log.csv'))
for c in ('inverted', 'flipped', 'blank', 'review'):  # mixed with NaN for the other modality -> object dtype
    log[c] = log[c].astype(str).eq('True')
log['pid'] = log['file'].map(lambda p: os.path.basename(os.path.dirname(os.path.dirname(p))))

# --- label rule (checked against the Binary Label column, must agree exactly) ----------------
ann['label_from_rule'] = ann['BI-RADS Label'].map(lambda b: 'Positive' if b in POSITIVE else 'Negative' if b in NEGATIVE else '')
assert (ann['label_from_rule'] == ann['Binary Label']).all(), 'rule disagrees with Binary Label'
excluded = [{'level': 'patient', 'id': r['Patient ID'], 'reason': f"BI-RADS {r['BI-RADS Label']}: incomplete assessment, no label"}
            for _, r in ann[ann['label_from_rule'] == ''].iterrows()]
pat = ann[ann['label_from_rule'] != ''].copy()
pat['y'] = (pat['label_from_rule'] == 'Positive').astype(int)

# --- images: drop empty and blank frames ------------------------------------------------------
for _, r in log[log['status'] != 'ok'].iterrows():
    excluded.append({'level': 'image', 'id': r['file'], 'reason': r['status'].replace('excluded: ', '')})
blank = log[(log['status'] == 'ok') & (log['blank'] == True)]
for _, r in blank.iterrows():
    excluded.append({'level': 'image', 'id': r['file'], 'reason': 'blank ultrasound frame (probe off skin: reverberation only, no tissue speckle)'})
img = log[(log['status'] == 'ok') & (log['blank'] != True)].copy()
dropped_unlabelled = img[~img['pid'].isin(pat['Patient ID'])]
for _, r in dropped_unlabelled.iterrows():
    excluded.append({'level': 'image', 'id': r['file'], 'reason': 'patient excluded (no label)'})
img = img[img['pid'].isin(pat['Patient ID'])]
img['view'] = img['file'].map(lambda p: (re.search(r'_(CC|MLO)[_.]', os.path.basename(p)) or [None, 'untagged'])[1])
img['side'] = img['file'].map(lambda p: (re.search(r'_(L|R|UNK)_', os.path.basename(p)) or [None, ''])[1])
img['file_prefix'] = img['file'].map(lambda p: os.path.basename(p).split('_')[0])
img = img.merge(pat[['Patient ID', 'y']].rename(columns={'Patient ID': 'pid'}), on='pid')
img['clean_path'] = img['out'].map(lambda p: os.path.relpath(p, clean_dir).replace('\\', '/'))
img[['pid', 'modality', 'side', 'view', 'y', 'clean_path']].to_csv(os.path.join(out, 'images.csv'), index=False)

# --- person groups: some IDs are one breast of a person whose other breast has its own ID ---------
# (e.g. folder 01566y211 holds the left side, with mammogram files named 01566y21_*, and 01566y21 is the right side).
# The person ID is the prefix on that folder's mammogram filenames.
prefix = img[img.modality == 'Mammogram'].groupby('pid')['file_prefix'].agg(lambda s: s.mode()[0])
pat['group'] = pat['Patient ID'].map(prefix).fillna(pat['Patient ID'])
# IDs are <case number>y<year>. A case number seen in two years may be the same woman on a follow-up visit
# (1000y16 bilateral cancer -> 1000y17 "post right mastectomy, follow up"), so conservatively treat a case
# number as one person across years.
case_no = lambda s: re.match(r'0*(\d+)y', s).group(1)
pat['group'] = 'case' + pat['group'].map(case_no)
repeat = (pat.assign(year=pat['Patient ID'].str.extract(r'y(\d\d)')[0])
          .groupby('group').filter(lambda d: d['year'].nunique() > 1)
          .sort_values(['group', 'Patient ID'])[['group', 'Patient ID', 'BI-RADS Label']])

# --- folds: stratified on label, grouped by person; inner validation split fixed per fold -------
pat = pat.reset_index(drop=True)
skf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
pat['fold'] = 0
for k, (tr, te) in enumerate(skf.split(pat['Patient ID'], pat['y'], pat['group']), start=1):
    pat.loc[te, 'fold'] = k
    inner = StratifiedGroupKFold(n_splits=round(1 / VAL_FRAC), shuffle=True, random_state=SEED)
    _, va = next(inner.split(tr, pat.loc[tr, 'y'], pat.loc[tr, 'group']))
    pat[f'val_when_test_fold{k}'] = 0
    pat.loc[tr[va], f'val_when_test_fold{k}'] = 1
assert pat.groupby('group')['fold'].nunique().max() == 1, 'a person spans two folds'
cnt = img.groupby(['pid', 'modality']).size().unstack(fill_value=0)
pat = pat.merge(cnt, left_on='Patient ID', right_index=True, how='left').fillna({'Mammogram': 0, 'Ultrasound': 0})
folds = pat.rename(columns={'Patient ID': 'pid', 'BI-RADS Label': 'birads', 'Pathology Label': 'pathology',
                            'Mammogram': 'n_mammogram', 'Ultrasound': 'n_ultrasound'})
cols = ['pid', 'group', 'birads', 'pathology', 'y', 'fold'] + [f'val_when_test_fold{k}' for k in range(1, N_FOLDS + 1)] + ['n_mammogram', 'n_ultrasound']
folds[cols].astype({'n_mammogram': int, 'n_ultrasound': int}).to_csv(os.path.join(out, 'folds.csv'), index=False)
exc = pd.DataFrame(excluded)
exc['id'] = exc['id'].map(lambda p: os.path.relpath(p, os.path.dirname(os.path.dirname(os.path.dirname(p)))).replace('\\', '/') if os.sep in str(p) or '/' in str(p) else p)
exc.to_csv(os.path.join(out, 'excluded.csv'), index=False)

# --- report ---------------------------------------------------------------------------------
def md_table(df):
    df = df.reset_index() if df.index.name or isinstance(df.index, pd.MultiIndex) else df
    rows = [' | '.join(map(str, df.columns)), ' | '.join('---' for _ in df.columns)]
    rows += [' | '.join(map(str, r)) for r in df.itertuples(index=False)]
    return '\n'.join(f'| {r} |' for r in rows)

mg = log[log['modality'] == 'Mammogram']
mismatch = img[img['file_prefix'] != img['pid']][['pid', 'file_prefix']].drop_duplicates()
birads = ann.groupby('BI-RADS Label').agg(patients=('Patient ID', 'size'), pathology=('Pathology Label', 'first'),
                                          binary=('Binary Label', 'first')).reset_index()
fold_bal = folds.groupby('fold').agg(patients=('pid', 'size'), positive=('y', 'sum'))
fold_bal['negative'] = fold_bal['patients'] - fold_bal['positive']
fold_bal['% positive'] = (100 * fold_bal['positive'] / fold_bal['patients']).round(1)
per_mod = img.groupby('modality').agg(images=('pid', 'size'), patients=('pid', 'nunique'))
per_mod['images / patient (median)'] = img.groupby(['modality', 'pid']).size().groupby('modality').median()
per_mod['images / patient (max)'] = img.groupby(['modality', 'pid']).size().groupby('modality').max()
by_class = img.groupby(['modality', 'y']).agg(images=('pid', 'size'), patients=('pid', 'nunique')).reset_index()
by_class['class'] = by_class['y'].map({0: 'Negative', 1: 'Positive'})
views = img[img.modality == 'Mammogram'].groupby(['side', 'view']).size().rename('images').reset_index()
exc_summary = exc.groupby(['level', 'reason']).size().rename('count').reset_index()
n_pos, n_neg = int(folds['y'].sum()), int((1 - folds['y']).sum())

report = f"""# BCMID — data preparation report

Generated by `prep/make_folds_report.py` from `BCMID_annotations.tsv` and `prep_log.csv`.

## 1. Label rule — **to confirm with supervisor**

| BI-RADS | Meaning | Pathology Label in file | Binary label used |
|---|---|---|---|
| 0 | Incomplete — needs additional imaging | (blank) | **excluded** |
| 1 | Negative | Normal | Negative (0) |
| 2 | Benign | Benign | Negative (0) |
| 3 | Probably benign | Benign | Negative (0) |
| 4 | Suspicious | Malignant | **Positive (1)** |
| 5 | Highly suggestive of malignancy | Malignant | **Positive (1)** |
| 6 | Biopsy-proven malignancy | Malignant | **Positive (1)** |

**Rule:** Positive = BI-RADS 4–6, Negative = BI-RADS 1–3, BI-RADS 0 excluded. This reproduces the file's
`Binary Label` column exactly (checked for all {len(ann)} rows).

Counts per BI-RADS category:

{md_table(birads.rename(columns={'BI-RADS Label': 'BI-RADS'}))}

**Questions for the supervisor:**
- `Pathology Label` is a pure function of BI-RADS (every BI-RADS 4 and 5 case is "Malignant"). It looks derived from
  the radiologist's category, not from histopathology. Were BI-RADS 4/5 cases biopsy-confirmed? If not, the target
  is "suspicious on imaging", not "malignant", and 39 of the {n_pos} positives (BI-RADS 4–5) are unverified.
- Should BI-RADS 3 (probably benign, short-interval follow-up) stay Negative?

## 2. Class balance (after exclusions)

**{len(folds)} patients: {n_pos} Positive ({100*n_pos/len(folds):.1f}%), {n_neg} Negative ({100*n_neg/len(folds):.1f}%).**

"Patients" in this report means **records** (patient IDs / folders). The {len(folds)} records come from {folds.group.nunique()} people after grouping
(section 7); see `dataset_audit.md` section 2 for the full reconciliation of 332 / 327 / 323 / 318.

## 3. Image counts per modality (usable, after exclusions)

{md_table(per_mod.astype(int))}

By class:

{md_table(by_class[['modality', 'class', 'images', 'patients']])}

Mammogram side × view:

{md_table(views)}

Every included patient has at least one mammogram. {(folds['n_ultrasound'] == 0).sum()} patients have no usable
ultrasound after blank frames are removed ({', '.join(folds.loc[folds.n_ultrasound == 0, 'pid'])}); they are kept,
and their Fusion score is the mammogram score alone. Untagged mammogram views (no CC/MLO in the filename):
{', '.join(img.loc[(img.modality == 'Mammogram') & (img.view == 'untagged'), 'clean_path'].str.split('/').str[-1]) or 'none'}.

## 4. Exclusions, with reasons

{md_table(exc_summary)}

Full list: `excluded.csv`.

## 5. Image cleaning (`prep/bcmid_prep.py`)

**Mammogram polarity.** Background grey level is measured in a band just inside the film frame (background fills
three of four sides). Background > 127 → image is inverted (white background, dark tissue) and is flipped to
standard polarity. **{int(mg['inverted'].sum())} of {len(mg)} mammograms ({100*mg['inverted'].mean():.0f}%) were inverted**;
{int((~mg['inverted']).sum())} were already standard. Background levels are bimodal (inverted: median
{mg[mg.inverted].background.median():.0f}; standard: median {mg[~mg.inverted].background.median():.0f}); no image fell in the
ambiguous 60–180 range.

**Frames and markers.** A {int(100*0.02)}% edge band is treated as film frame. The breast is the largest connected region
above background; burned-in markers ("R-mlo", "L", "R-CC") are separate small regions and are blanked. The image
is cropped to the breast and mirrored so the chest wall is on the left ({int(mg['flipped'].sum())} mirrored). Saved at
1024 px on the long side.

**Ultrasound.** All screenshots are 960×670. The scan area is the union of large non-black regions inside the scan
window (x 100–870, y 30–540); the depth ruler, settings panel, measurement box and scale bar fall outside and are
removed. Coloured overlays inside the scan (calipers, yellow/cyan typed notes; {int((log[log.modality=='Ultrasound'].overlay_px > 0).sum())}
images) are inpainted. **Typed annotations in white/grey are not removed** — they cannot be separated from tissue
by colour.

**Blank ultrasound frames.** Frames captured with the probe off the skin show only horizontal reverberation bands. They
are detected by texture: the 80th percentile of per-row standard deviation in the central scan columns. Blank frames
score ≤ {log.loc[log.blank, 'texture'].max():.1f}; the faintest real scan scores
{log.loc[(log.modality == 'Ultrasound') & (log.status == 'ok') & ~log.blank, 'texture'].min():.1f}; the cutoff is 5.
All {int(log.blank.sum())} excluded frames were checked by eye.

## 6. Folds

`folds.csv` (version 2: groups also merge repeat case numbers, see section 7; `folds_v1.csv` is the first version):
one row per patient, `fold` 1–{N_FOLDS} (StratifiedGroupKFold on the binary label, shuffle, seed {SEED}),
grouped by **person** (`group` column, see section 7) so no person's images appear in two folds. `val_when_test_foldK = 1` marks the
{int(VAL_FRAC*100)}% of training patients held out for checkpoint selection when fold K is the test fold.
**Every experiment must read this file rather than re-splitting.**

{md_table(fold_bal)}

## 7. Patient ID issues

{('Folders whose image filenames carry a different ID:' + chr(10) + chr(10) + md_table(mismatch.rename(columns={'pid': 'folder / annotation ID', 'file_prefix': 'ID in filenames'}))) if len(mismatch) else 'None found.'}

{'''Three of these folders hold **one breast of a person whose other breast has its own annotation row** (`01566y211`
has the left-side images, `01566y21` the right; likewise `03128y211`/`03128y21` and `04412y221`/`04412y22`). No image is
shared between the two IDs of a pair (checked by MD5), but they are the same person, so they share a `group` in
`folds.csv` and always fall in the same fold. In a plain patient-level split, `01566y21` and `01566y211` landed in
different folds (person in both train and test). The fourth, `7708y181`, has **no partner**: there is no `7708y18`
folder or annotation row. Its report gives BI-RADS 5 and 4a for the two breasts, and only the left (4a, labelled 4) is
in the dataset, so the other breast's images appear to be missing. Confirm with the supervisor whether each breast
should stay a separate case (as now) or be merged.''' if len(mismatch) else ''}

**Possible repeat visits.** IDs have the form `<case number>y<year>`. {repeat.group.nunique()} case numbers appear in more
than one year:

{md_table(repeat.rename(columns={'Patient ID': 'patient ID', 'BI-RADS Label': 'BI-RADS'}))}

The reports are mixed: 1000y16 (bilateral cancer) → 1000y17 ("post right mastectomy … follow up") reads like the same
woman a year later, while 0323y15 (right benign excision) vs 0323y18 (left mastectomy) reads like two people. To be
safe, **a case number is treated as one person across years**: these patients share a `group` and fall in the same
fold. In the first fold file (`folds_v1.csv`, used by the first Phase 1 run) 5 of these 6 pairs were split across
folds; leaving the 12 patients out changed the Phase 1 pooled AUCs by at most 0.03. Ask the data provider whether a
case number identifies a person across years.

## 8. Combining multiple images per patient — decision needed

Patients have several images (ultrasound up to {int(per_mod.loc['Ultrasound', 'images / patient (max)'])}, mammograms up to {int(per_mod.loc['Mammogram', 'images / patient (max)'])}).
Labels exist only per patient, so every image inherits the patient label during training.

| Option | Pros | Cons |
|---|---|---|
| **Mean of image scores** (current) | Stable; no extra parameters; robust with ~330 patients | A single lesion image is diluted by normal-looking images |
| Max of image scores | Matches "one suspicious image is enough"; good for small lesions | Sensitive to one noisy/false-positive image; scores grow with image count |
| Attention pooling (MIL) | Learns which images matter; gives per-image weights | More parameters, needs patient-level batching; overfits easily at this size |

Recommendation: keep **mean** as the primary method and report **max** as a sensitivity analysis — both can be computed
from the same trained models. Attention pooling only if a supervisor wants a MIL model; with {len(folds)} patients
it is likely to overfit.
"""
open(os.path.join(out, 'data_report.md'), 'w', encoding='utf-8').write(report)
print('wrote', out)
