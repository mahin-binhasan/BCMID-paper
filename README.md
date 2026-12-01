# Multimodal Deep Learning for Breast Cancer Detection (BCMID) — research paper

Code and paper for classifying BCMID examinations as suspicious (BI-RADS 4–6) or non-suspicious (BI-RADS 1–3) from
mammography (MG) and ultrasound (US), with EfficientNet-B0, MobileNetV3-Large and ResNet-18, late and feature-level
fusion, missing-modality tests, and masked-image encoder–decoder pretraining of EfficientNet-B0.

Authors: Bibhu Dhar, Mahin Bin Hasan. Supervisor: Antu Chowdhury.

The dataset is **not** included. BCMID v3 is available on Zenodo (doi:10.5281/zenodo.19402690).

## Contents

| Folder / file | What it is |
| --- | --- |
| `paper/main.tex`, `paper/BCMID_Multimodal_Paper.pdf` | The paper (IEEE conference format; compiles with `pdflatex`, two passes) |
| `notebooks/BCMID_Phase1_Colab.ipynb`, `BCMID_Phase1_Kaggle.ipynb` | Unimodal training of the three backbones on the first patient-level split |
| `notebooks/BCMID_RepeatedCV_FeatureFusion.ipynb` | Repeated cross-validation (3 splits × 5 folds), late and feature-level fusion (Tables V, VI, VIII) |
| `notebooks/BCMID_Edge1_MissingModality.ipynb` | Missing-modality tests and modality dropout (Table VII, RQ2). The "Edge1" name is historical; it contains no compression or deployment code |
| `notebooks/BCMID_EncoderDecoder_Pretraining.ipynb` | Encoder–decoder (masked-image) pretraining of EfficientNet-B0, then the unchanged B0 fine-tuning |
| `notebooks/BCMID_Hybrid_B0_EncDec.ipynb` | Encoder–decoder B0 and the hybrid (equal-weight mean of plain and encoder–decoder B0) vs plain B0 (RQ4, Tables IX–X) |
| `results/encoder_decoder/encdeclast-py.ipynb` | The Kaggle run (notebook `encdeclast.py`) of the hybrid notebook with its printed results: the record of the RQ4 numbers |
| `notebooks/BCMID_EncDec_Improve_B0.ipynb` | Planned, not yet run: encoder–decoder B0 with ghost batch norm, and its hybrid |
| `notebooks/BCMID_B0_Variants.ipynb` | Planned, not yet run: EfficientNet-B0 with ghost batch norm, Noisy Student weights, 768 px mammograms |
| `tools/build_*.py`, `tools/edge_common.py` | Scripts that generate the notebooks (`edge_common.py` holds shared setup and metric cells) |
| `prep/` | Image cleaning (`bcmid_prep.py`), dataset audit and the patient-level fold files (`prep/out/folds.csv`) |
| `stats/` | DeLong test, Holm correction, bootstrap confidence intervals, Youden threshold, and their tests |

## Protocol in brief

- Patient-level StratifiedGroupKFold, 5 folds × 3 fold seeds (42, 101, 202); repeat case numbers of one person grouped.
- Every threshold and model choice is made on validation patients only; test folds are used once for reporting.
- Pooled test AUC per split, sensitivity/specificity at the validation Youden threshold and at 90% validation
  specificity; paired DeLong tests with Holm correction.

## Running

The notebooks run on Kaggle or Colab (GPU T4). On Kaggle, attach the BCMID dataset (and, for the encoder–decoder
notebooks, the plain-B0 predictions as a dataset with a `repeated_cv/preds` folder), then use
**Save Version → Save & Run All** so that the outputs are kept.
