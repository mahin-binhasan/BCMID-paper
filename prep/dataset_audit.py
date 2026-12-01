"""Dataset audit (Step 1): dataset_audit.py DATA_DIR ANNOTATIONS.tsv PREP_OUT_DIR

Reads the raw patient folders, the report PDFs and the Phase 0 outputs (folds.csv, images.csv, excluded.csv) and writes
PREP_OUT_DIR/dataset_audit_evidence.md (the generated evidence behind the curated final report dataset_audit.md) plus audit_patients.csv (one row per patient) and audit_duplicates.csv.

Reports are read only for the clinical fields needed here (clinical-data line, final BI-RADS, sides mentioned, procedure);
names and other identifiers are never written out.
"""
import os, sys, re, glob, hashlib, collections
import numpy as np, pandas as pd
from PIL import Image
import cv2
import pypdf

data_dir, ann_path, out = sys.argv[1:4]
ann = pd.read_csv(ann_path, sep='\t', dtype=str, keep_default_na=False)
folds = pd.read_csv(os.path.join(out, 'folds.csv'), dtype={'pid': str, 'group': str, 'birads': str})
usable = pd.read_csv(os.path.join(out, 'images.csv'), dtype={'pid': str})
excluded = pd.read_csv(os.path.join(out, 'excluded.csv'))
MODS = ['Ultrasound', 'Mammogram']

# --- 1. every raw file: readable?, size, mode, bit depth, exact + near duplicates ---------------------------
rows = []
for p in sorted(glob.glob(os.path.join(data_dir, '*', '*', '*.png'))):
    pid, mod = p.split(os.sep)[-3], p.split(os.sep)[-2]
    r = {'pid': pid, 'modality': mod, 'file': os.path.basename(p), 'bytes': os.path.getsize(p)}
    try:
        with Image.open(p) as im:
            im.load()
            r.update(w=im.width, h=im.height, mode=im.mode)
        r['md5'] = hashlib.md5(open(p, 'rb').read()).hexdigest()
        r['readable'] = True
    except Exception as e:
        r.update(readable=False, error=str(e)[:80])
    rows.append(r)
files = pd.DataFrame(rows)
files['usable'] = files.apply(lambda r: f"{r.pid}/{r.modality}/{r.file}" in set(usable.clean_path), axis=1)
other = [f for f in glob.glob(os.path.join(data_dir, '*', '**', '*'), recursive=True)
         if os.path.isfile(f) and not f.endswith('.png') and not f.endswith('_US_MG_Report.pdf')]

# exact copies (same MD5) anywhere; near copies between different people, on the cleaned images the models see:
# screening by correlation of 32 px thumbnails, then confirming with the correlation of the 128 px high-pass image
# (fine texture: a copy of the same image scores ~1, different breasts with a similar outline stay well below)
dups = []
ok = files[files.readable]
for md5, d in ok.groupby('md5'):
    if len(d) > 1:
        dups.append({'kind': 'exact (same MD5)', 'modality': d.modality.iloc[0], 'files': ', '.join(d.pid + '/' + d.file),
                     'people': d.pid.map(folds.set_index('pid').group).nunique(), 'similarity': 1.0})
use = usable.merge(folds[['pid', 'group']], on='pid')
clean_dir = os.path.join(os.path.dirname(os.path.abspath(data_dir)), 'clean')

def zimg(p, s, highpass=False):
    g = np.asarray(Image.open(os.path.join(clean_dir, p)).convert('L').resize((s, s), Image.BILINEAR), np.float32)
    if highpass:
        g = g - cv2.GaussianBlur(g, (0, 0), 3)
    g = g.ravel()
    return (g - g.mean()) / (g.std() + 1e-6)

near_max = {}
for mod, screen in (('Ultrasound', 0.85), ('Mammogram', 0.93)):
    d = use[use.modality == mod].reset_index(drop=True)
    X = np.stack([zimg(p, 32) for p in d.clean_path])
    C = X @ X.T / X.shape[1]
    g = np.asarray(d.group, dtype=object)
    I, J = np.where(np.triu(C >= screen, 1) & (g[:, None] != g[None, :]))
    H = {}
    best = 0.0
    for i, j in zip(I, J):
        for k in (i, j):
            if k not in H:
                H[k] = zimg(d.clean_path[k], 128, highpass=True)
        hp = float(H[i] @ H[j] / H[i].size)
        best = max(best, hp)
        if hp >= 0.9:
            dups.append({'kind': 'near copy (cleaned image)', 'modality': mod, 'files': f'{d.clean_path[i]}, {d.clean_path[j]}',
                         'people': 2, 'similarity': round(hp, 3)})
    near_max[mod] = (len(I), best)
dups = pd.DataFrame(dups, columns=['kind', 'modality', 'files', 'people', 'similarity'])
dups.to_csv(os.path.join(out, 'audit_duplicates.csv'), index=False)

# --- 2. reports: clinical data line, final BI-RADS, sides, procedure ------------------------------------------
BIRADS_RE = re.compile(r'B\W{0,2}I\W{0,2}RADS?\s*[:(\-]?\s*\(?\s*([0-6])\s*\)?\s*([abc])?', re.I)
LEGEND_RE = re.compile(r'Category\s+Breast imaging|Breast imaging reporting and data system|'
                       r'B\W{0,2}I\W{0,2}RADS?\s*\(?\s*0\s*\)?\s*incomplete', re.I)
def side_words(t):
    t = t.lower()
    s = {'L' for _ in re.finditer(r'\bleft\b', t)} | {'R' for _ in re.finditer(r'\bright\b', t)}
    if re.search(r'\b(bilateral|both breasts?)\b', t) and 'bilateral axillary' not in t:
        s |= {'both'}
    return s

def read_report(pid):
    f = glob.glob(os.path.join(data_dir, pid, '*_US_MG_Report.pdf'))
    if not f:
        return {'report': False}
    t = '\n'.join(p.extract_text() or '' for p in pypdf.PdfReader(f[0]).pages)
    t = LEGEND_RE.split(t)[0]          # drop the BI-RADS legend printed under many reports (two layouts)
    clin = re.search(r'Clinical\s*Data\s*[:;]?\s*(.*)', t, re.I)
    clin = clin.group(1).strip() if clin else ''
    proc = re.search(r'Procedure\s*[:;]?\s*(.*?)(?:Ref|Study|Date|$)', t, re.I | re.M)
    opinion = re.split(r'\bOPINION\b|\bIMPRESSION\b|\bCONCLUSION\b', t, flags=re.I)
    op = opinion[-1] if len(opinion) > 1 else t
    b = BIRADS_RE.findall(op) or BIRADS_RE.findall(t)   # several when each breast gets its own category
    hist = re.search(r'known case|post[- ]?operative|mastectomy|lumpectomy|neoadjuvant|follow[- ]?up status', t, re.I)
    return {'report': True, 'clinical_data': clin[:60],
            'clinical_cancer': bool(re.search(r'cancer|carcinoma|malignan|\bca\b|mass', clin, re.I)),
            'clinical_side': '/'.join(sorted(side_words(clin))) or '',
            'report_birads': (b[-1][0] + b[-1][1].lower()) if b else '',
            'report_birads_all': ' '.join(x[0] + x[1].lower() for x in b),
            'opinion_sides': '/'.join(sorted(side_words(op))) or '',
            'treated_cancer_history': bool(hist),
            'procedure': (proc.group(1).strip()[:40] if proc else '')}

pat = folds[['pid', 'group', 'birads', 'y']].copy()
excl_p = ann[~ann['Patient ID'].isin(pat.pid)].rename(columns={'Patient ID': 'pid', 'BI-RADS Label': 'birads'})
pat = pd.concat([pat, excl_p[['pid', 'birads']].assign(y=np.nan, group='')], ignore_index=True)
rep = pd.DataFrame([{'pid': p, **read_report(p)} for p in pat.pid])
pat = pat.merge(rep, on='pid')
for mod in MODS:
    raw = files[files.modality == mod].groupby('pid').size()
    use = usable[usable.modality == mod].groupby('pid').size()
    pat[f'raw_{mod[:2].lower()}'] = pat.pid.map(raw).fillna(0).astype(int)
    pat[f'usable_{mod[:2].lower()}'] = pat.pid.map(use).fillna(0).astype(int)
    sides = usable[usable.modality == mod].groupby('pid')['side'].agg(lambda s: '/'.join(sorted(set(s) - {'UNK', ''})))
    pat[f'{mod[:2].lower()}_sides'] = pat.pid.map(sides).fillna('')
cats = lambda s: [int(x[0]) for x in str(s).split()] if isinstance(s, str) and s else []
pat['birads_match'] = pat.apply(lambda r: (int(r.birads) in cats(r.report_birads_all)) if cats(r.report_birads_all) else np.nan, axis=1)
pat['report_max_birads'] = pat.report_birads_all.map(lambda s: max(cats(s)) if cats(s) else np.nan)
pat['label_flag'] = np.select(
    [(pat.y == 0) & (pat.report_max_birads >= 4), (pat.y == 1) & (pat.report_max_birads <= 3)],
    ['negative label, report has BI-RADS >= 4', 'positive label, report has only BI-RADS <= 3'], '')
pat['us_mg_side_agree'] = pat.apply(lambda r: (set(r.ul_sides.split('/')) <= set(r.ma_sides.split('/'))) if r.ul_sides and r.ma_sides else np.nan, axis=1)
pat.drop(columns=['clinical_data']).to_csv(os.path.join(out, 'audit_patients.csv'), index=False)

# --- 3. report ------------------------------------------------------------------------------------------------
def md_table(df):
    df = df.astype(str)
    return '\n'.join(['| ' + ' | '.join(df.columns) + ' |', '| ' + ' | '.join(['---'] * df.shape[1]) + ' |'] +
                     ['| ' + ' | '.join(r) + ' |' for r in df.values])

lab = pat[pat.y.notna()].copy()
lab['class'] = lab.y.map({1: 'Positive (BI-RADS 4–6)', 0: 'Negative (BI-RADS 1–3)'})
n_raw = files.groupby('modality').size()
n_use = usable.groupby('modality').size()
per_pat = pd.DataFrame({m: lab[f'usable_{m[:2].lower()}'].describe()[['min', '50%', 'mean', 'max']] for m in MODS}).T.round(1)
per_pat.columns = ['min', 'median', 'mean', 'max']
pairing = lab.assign(both=(lab.usable_ul > 0) & (lab.usable_ma > 0), us_only=(lab.usable_ul > 0) & (lab.usable_ma == 0),
                     mg_only=(lab.usable_ul == 0) & (lab.usable_ma > 0)).groupby('class')[['both', 'us_only', 'mg_only']].sum()
pairing.loc['total'] = pairing.sum()
pairing = pairing.rename(columns={'both': 'both modalities', 'us_only': 'ultrasound only', 'mg_only': 'mammogram only'})
dist = lab.groupby(['birads', 'class']).size().rename('patients').reset_index()
missing_raw = pat[(pat.raw_ul == 0) | (pat.raw_ma == 0)][['pid', 'raw_ul', 'raw_ma']]
missing_use = lab[(lab.usable_ul == 0) | (lab.usable_ma == 0)][['pid', 'class', 'raw_ul', 'usable_ul', 'raw_ma', 'usable_ma']]
grp = lab.groupby('group').filter(lambda d: len(d) > 1)[['group', 'pid', 'birads']].sort_values(['group', 'pid'])
people = lab.groupby('group')
multi_g = [(g, d) for g, d in people if len(d) > 1]
pair_g = [g for g, d in multi_g if d.pid.str.contains(r'y\d{3}$').any()]   # one breast stored under its own ID
visit_g = [g for g, _ in multi_g if g not in pair_g]                        # same case number in two years
n_people, n_multi_records = people.ngroups, sum(len(d) for _, d in multi_g)
pos_people = int(people.y.max().sum())
mixed_people = sorted(g for g, d in people if d.y.nunique() > 1)

side_tab = lab.assign(mg_breasts=lab.ma_sides.map(lambda s: 'both' if s == 'L/R' else ('one' if s else 'none'))) \
    .groupby(['class', 'mg_breasts']).size().unstack(fill_value=0)
pos = lab[lab.y == 1]
pos_side = pos.assign(report=pos.opinion_sides.replace('', 'not stated'), imaged=pos.ma_sides.replace('', 'none')) \
    .groupby(['report', 'imaged']).size().rename('positives').reset_index()
single = pos[pos.opinion_sides.isin(['L', 'R']) & pos.ma_sides.isin(['L', 'R'])]
side_match = (single.opinion_sides == single.ma_sides)
hist = lab.groupby('class')['treated_cancer_history'].agg(['sum', 'size']).rename(columns={'sum': 'treated cancer in report', 'size': 'patients'})
bm = lab[lab.birads_match.notna()]
bmis = bm[bm.birads_match == False][['pid', 'birads', 'report_birads_all', 'ma_sides']].rename(
    columns={'birads': 'annotation', 'report_birads_all': 'BI-RADS in report', 'ma_sides': 'breasts imaged'})
flags = lab[lab.label_flag != ''][['pid', 'birads', 'report_birads_all', 'ma_sides', 'label_flag']].rename(
    columns={'birads': 'annotation', 'report_birads_all': 'BI-RADS in report', 'ma_sides': 'breasts imaged', 'label_flag': 'flag'})
n_last = int((lab.report_birads.str[:1] == lab.birads).sum())
multi = lab[lab.report_birads_all.fillna('').map(lambda s: len({x[0] for x in s.split()}) > 1)]
n_multi, n_multi_one = len(multi), int(multi.ma_sides.isin(['L', 'R']).sum())   # side of each category checked by hand
neg_one = lab[(lab.y == 0) & lab.ma_sides.isin(['L', 'R'])]
n_neg_one, n_neg_one_treated = len(neg_one), int(neg_one.treated_cancer_history.sum())

quality = pd.DataFrame({
    'raw files': files.groupby('modality').size(),
    'unreadable': files[~files.readable].groupby('modality').size(),
    'zero bytes': files[files.bytes == 0].groupby('modality').size(),
    'usable': n_use}).fillna(0).astype(int)
excl_counts = excluded.groupby(['level', 'reason']).size().rename('count').reset_index()
sizes = files[files.readable].groupby('modality').agg(
    width=('w', lambda s: f'{int(s.min())}–{int(s.max())} (median {int(s.median())})'),
    height=('h', lambda s: f'{int(s.min())}–{int(s.max())} (median {int(s.median())})'),
    modes=('mode', lambda s: ', '.join(f'{k}: {v}' for k, v in s.value_counts().items())))

report = f"""# BCMID — dataset audit: generated evidence

Generated by `prep/dataset_audit.py` from the raw patient folders in `data/`, the annotation file, the 321 report PDFs and
the Phase 0 outputs (`folds.csv`, `images.csv`, `excluded.csv`). Per-patient table: `audit_patients.csv`. Reports were read
only for the fields used below; no names or other identifiers are written out.

## 1. Records, patients and people

When describing the dataset, write **"{len(lab)} examinations (records) from {n_people} individuals"**. The counts mean different things:

| step | records | positive | negative |
| --- | --- | --- | --- |
| annotation rows = patient folders | {len(ann)} | | |
| BI-RADS 0 (incomplete assessment, no label): excluded | −{len(ann) - len(lab)} | | |
| **labelled records** (one patient ID each) | **{len(lab)}** | {int(lab.y.sum())} ({lab.y.mean():.1%}) | {int((lab.y == 0).sum())} |

| step | people |
| --- | --- |
| labelled records | {len(lab)} |
| one breast stored under its own ID ({len(pair_g)} pairs, e.g. `01566y21` + `01566y211`): counted once | −{len(pair_g)} |
| same case number in two different years ({len(visit_g)} case numbers, e.g. `1000y16` + `1000y17`): counted once | −{len(visit_g)} |
| **people** (`group` column of `folds.csv`) | **{n_people}** |

- A **record** is one patient ID: one folder, one annotation row, one label, one set of ultrasound and mammogram images.
  The models are trained and evaluated per record, and every result table counts records: "patients" in the Phase 1 and
  repeated-CV reports means records ({len(lab)}; {int((lab.usable_ul > 0).sum())} for ultrasound results, because {int((lab.usable_ul == 0).sum())} records have no usable ultrasound).
- A **person** is a `group` in `folds.csv`. {n_people - len(multi_g)} people have one record and {len(multi_g)} have two ({n_multi_records} records). Folds are
  assigned per person, so no one's images are in training and test at the same time.
- Counted by person, {pos_people} people have at least one positive record and {n_people - pos_people} only negative records. {len(mixed_people)} people have one
  positive and one negative record ({', '.join(f'`{g}`' for g in mixed_people)}): a visit in another year with a different finding.
- Both merges are deliberately cautious. The one-breast pairs are certain (the images carry the other ID). The repeat
  case numbers are an assumption: if a case number does **not** identify the same woman across years, there are
  {n_people + len(visit_g)} people. One case argues against it: for `case3384` the 2016 report describes a right **mastectomy**, the 2018
  report a right **lumpectomy** with both breasts imaged. This is a question for the data provider.
- The statistics (bootstrap CIs, DeLong tests) treat the {len(lab)} records as independent although {len(multi_g)} people contribute two
  records each ({n_multi_records / len(lab):.1%} of records). CIs and p-values are therefore slightly too narrow; the effect should be small at this
  proportion but has not been quantified. Mention it in the methods.

{int(pat.report.sum())} records have a report PDF.

## 2–3. Images per modality

| modality | raw files | usable | patients with ≥1 usable |
| --- | --- | --- | --- |
""" + '\n'.join(f"| {m} | {n_raw.get(m, 0)} | {n_use.get(m, 0)} | {int((lab[f'usable_{m[:2].lower()}'] > 0).sum())} |" for m in MODS) + f"""

Usable images per labelled patient:

{md_table(per_pat.reset_index().rename(columns={'index': 'modality'}))}

## 4. Paired patients (both modalities)

{md_table(pairing.reset_index())}

Ultrasound and mammogram images are matched by the patient folder they sit in; the ID in every image filename agrees with its
folder except 4 folders (three one-breast IDs whose other breast has its own ID, and `7708y181`, whose partner is not in the
dataset; see section 7 and `data_report.md`). Laterality check: for {int(lab.us_mg_side_agree.notna().sum())} patients
whose ultrasound files carry a side (L/R), the ultrasound side is one of the imaged mammogram sides for
**{int(lab.us_mg_side_agree.sum())}** of them{'' if lab.us_mg_side_agree.dropna().all() else ' (exception: ' + ', '.join(lab[lab.us_mg_side_agree == False].pid + ' — ultrasound ' + lab[lab.us_mg_side_agree == False].ul_sides + ', mammogram ' + lab[lab.us_mg_side_agree == False].ma_sides) + ')'}.

## 5. Label distribution

{md_table(dist)}

`Pathology Label` is a pure function of BI-RADS (every BI-RADS 4 and 5 is "Malignant"), so it adds no histology
information.

**Annotation vs report.** BI-RADS categories were read from the report's opinion (the printed BI-RADS legend is ignored).
Many reports give each breast its own category. A category was found for {len(bm)} of {int(lab.report.sum())} labelled
patients with a report: the annotation equals one of the report's categories for **{int(bm.birads_match.sum())}**
(the last category stated for {n_last}). {n_multi} reports give the two breasts different categories; in all
{n_multi_one} of them where only one breast was imaged, the annotation is that breast's category (the other
{n_multi - n_multi_one} are the two possible label errors below, with both breasts imaged). Not matching:

{md_table(bmis) if len(bmis) else 'none'}

**Possible label errors** — the binary label disagrees with every category in the report:

{md_table(flags) if len(flags) else 'none'}

Reading these reports: `02922y23` (labelled 1) has a pathology-proven invasive ductal carcinoma in the left breast
(BI-RADS 6) with a normal right breast (BI-RADS 1); `05439y20` (labelled 3) has left breast cancer under neoadjuvant
chemotherapy (BI-RADS 6) and a probably benign right lesion (BI-RADS 3); `3384y18` (labelled 3) ends with a suspicious left
lesion, BI-RADS 4C. In the first two the annotation took the *other* breast's category although both breasts were
imaged, so the label belongs to one breast while the images cover both. `03191y21` (labelled 5) describes a BI-RADS 5
lesion in the findings but writes "BIRAD 2" in the opinion, which looks like a typing error in the report; the label is
probably right. **These labels need to be confirmed with the data provider.** If the first three are positive, two
positives have both breasts imaged, so "both breasts imaged → negative" (section 8) is partly a labelling artefact.
""" + f"""
## 6. Missing modalities

Patients with no raw files of a modality: {len(missing_raw)}{'' if len(missing_raw) == 0 else chr(10) + chr(10) + md_table(missing_raw)}

Labelled patients with no *usable* image of a modality (after removing blank/empty files):

{md_table(missing_use) if len(missing_use) else 'none'}

These patients are kept; their late-fusion score is the mammogram score alone, and feature fusion gives them a zero
ultrasound vector.

## 7. Repeat visits and one-breast IDs

Patients sharing a person group (same case number across years, or one breast stored under its own ID):

{md_table(grp)}

`7708y181` is not listed: its filenames say `7708y18`, but no such patient exists, so it is a group of one.
All patients in a group are always in the same fold (`folds.csv`, `group` column). Whether a case number identifies the same
woman across years is still to be confirmed with the data provider.

## 8. Affected breast

The dataset has no structured "affected side" field. What can be established:

**Breasts imaged on mammography** (from the L/R in filenames):

{md_table(side_tab.reset_index())}

Every patient with both breasts imaged is negative, so "both breasts imaged" alone separates the classes well
(AUC 0.769, `phase1/confounders.csv`). Image-level models never see this, but the subgroup results in Phase 1 are
reported on one-breast patients for that reason. This holds for the labels as given; if the two both-breast patients in
section 5 are positive, it no longer holds strictly.

**Side named in the report opinion vs the breast imaged (positives):**

{md_table(pos_side)}

For the {len(single)} positives where the opinion names one side and one breast is imaged, the side agrees for
**{int(side_match.sum())}**. The side keyword is taken from the opinion text, so a mismatch can also be a report that
mentions the other breast (e.g. a previous mastectomy), not necessarily a wrong image.

**Treated-cancer history:** many reports describe follow-up after earlier breast-cancer treatment (mastectomy,
lumpectomy, neoadjuvant chemotherapy, "known case of …"):

{md_table(hist.reset_index())}

So most *negatives* are women with a previous cancer and post-treatment changes (scars, clips, edema). Of the
{n_neg_one} negatives with only one breast imaged, {n_neg_one_treated} have this history (typically after a mastectomy):
this is where the "one breast imaged" confounder comes from, and it should be described in the methods. The negatives
are not a screening population.

## 9. Image quality and corrupted files

{md_table(quality.reset_index().rename(columns={'index': 'modality'}))}

Image size and colour mode of the raw files:

{md_table(sizes.reset_index())}

Exclusions (Phase 0):

{md_table(excl_counts)}

Other issues handled in Phase 0: 92% of mammograms were stored inverted (fixed), burned-in markers and ultrasound
overlays removed, 1 mammogram with no view tag. Other files in the patient folders besides PNGs and the report:
{len(other)}.

**Duplicates.** The same image under two different people would put it in training and test at once. Exact copies were
searched by MD5 over all raw files. Near copies (resized, re-saved or re-cropped) were searched on the cleaned images between
different people: pairs whose 32 px thumbnails correlate highly were compared again on 128 px high-pass images, where a
copy scores about 1.0 and different breasts with a similar outline stay low.

""" + '\n'.join(f"- {m}: {n} candidate pairs from different people, highest high-pass similarity **{b:.2f}**" for m, (n, b) in near_max.items()) + f"""

{md_table(dups) if len(dups) else 'none found'}

{'No image appears under two different people.' if (dups.people > 1).sum() == 0 else 'Cross-person duplicates found: see the rows with people = 2.'}
Exact copies within one patient ({int((dups.people == 1).sum())}: the same ultrasound frame saved twice) do not leak, since a
patient is always in one fold; they only give that frame double weight in the patient's mean score. The top mammogram
candidates were checked by eye and are different breasts with a similar MLO outline.
"""

with open(os.path.join(out, 'dataset_audit_evidence.md'), 'w', encoding='utf-8') as f:
    f.write(report)
print(report)
