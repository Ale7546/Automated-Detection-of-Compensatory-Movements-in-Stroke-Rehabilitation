# TRSP ST-GCN with spatial attention (journal paper code)

Code for *Spatio-Temporal Graph Neural Networks with Explainable LLM Feedback for
Automated Stroke Rehabilitation Assessment*. It is separate from the older
UI-PRMD Bi-LSTM system at the repo root.

## Layout
| Path | What it is |
|---|---|
| `src/stgcn.py` | 4-block ST-GCN, optional `SpatialAttention` after blocks 1 and 2 |
| `src/utils.py` | Kinect v2 joints, skeleton graph, labels, feature helpers |
| `src/preprocess.py`, `src/preprocess_9d.py` | TRSP CSVs → 64-frame windows (stride 16), 6-D or 9-D node features |
| `src/augment.py` | minority-class augmentation (V6) |
| `src/baselines.py` | RBF-SVM and Bi-LSTM baselines |
| `src/feedback_engine.py` | joint-angle diagnostics + Gemini feedback (`GEMINI_API_KEY`, falls back to rules) |
| `src/train*.py`, `src/ablation.py` | original single-run training scripts, kept as they were used for the draft |
| `run_loso.py` | **reproducible** LOSO runner: fixed seeds, configs, per-subject predictions, metrics |
| `configs/*.json` | one file per variant (V1–V6) |
| `app.py` | Streamlit demo |

## Setup
```bash
pip install -r trsp_stgcn/requirements.txt
```
Put the TRSP data at `trsp_stgcn/archive/data_new/<Subject>/<Exercise>/{Joint_Positions,Labels}.csv`
(or set `TRSP_WORKSPACE` to a folder that contains `archive/data_new`). Then:
```bash
python trsp_stgcn/src/preprocess.py      # writes data/processed/X.npy (6-D), y.npy, subjects.npy
python trsp_stgcn/src/preprocess_9d.py   # writes data/processed/X_9d.npy
```
Expected: 3,909 windows from 19 subjects (H01–H10, P01–P09).

## Running experiments
```bash
python trsp_stgcn/run_loso.py --config trsp_stgcn/configs/v5_attention.json
```
* LOSO: each of the 19 subjects is held out once; 5 seeds (0–4) → 95 trainings per variant.
* Every (seed, fold) has its own fixed seed (`seed*1000 + fold_index`), and cuDNN is set
  to deterministic, so any fold can be re-run alone and match.
* Finished folds are skipped on re-run, so an interrupted run resumes with the same command.
* `--epochs 2 --subjects H01 P01 --seeds 0 --out /tmp/smoke` for a quick smoke test.

Outputs in `trsp_stgcn/results/<name>/`: `summary.md`/`summary.json` (mean ± std across seeds
of accuracy and macro-F1, fold-averaged and pooled, plus per-class precision/recall/F1),
`confusion_all_seeds.csv/.png`, and per seed `predictions.csv` (every test window with its
subject, true label, prediction and class probabilities), `fold_metrics.csv`,
`per_class.csv`, `confusion.csv`, and `folds/<subject>.npz` (incl. attention weights).

## Two fixes vs the draft's scripts (read before comparing numbers)
**1. Checkpoint selection.** The original scripts evaluated the *held-out test subject* every
10 epochs and kept the checkpoint with the best test macro-F1, so test data chose the model and
the draft's numbers (V5: acc 0.731, macro-F1 0.484) are optimistic. `run_loso.py` now holds out
two *training* subjects per fold (one healthy, one patient, picked with the fold's seed) as a
validation set, checks validation macro-F1 every 5 epochs and keeps the best checkpoint. The test
subject is used once, at the end. Chosen epochs and validation subjects are saved per fold.
`"model_selection": "last"` (final epoch) is also available.

**2. Focal loss.** The original computed `pt = exp(-weighted_CE)`, which equals `p_t ** w_t`
instead of `p_t`. With class weights up to 12.7 this pushes `pt` towards 0 for minority classes,
so the focal term barely acts on them. The new loss takes `pt` from the unweighted CE and applies
the class weight as an alpha factor (normalised like PyTorch's weighted CE; with gamma=0 it is
exactly weighted CE).

`configs/v5_attention_legacy_selection.json` turns both old behaviours back on
(`test_f1_legacy` + `focal_legacy`) only to show how far the draft numbers move. Don't report it
as a result.

Also: in the draft, V1–V4 (ablation) trained for 60 epochs and V5/V6 for 100. All configs here
use 100 epochs so the ablation is like-for-like. The original `src/train*.py` and
`src/ablation.py` are kept unchanged apart from paths, for reference.
