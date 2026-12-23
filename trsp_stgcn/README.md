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
| `src/msgcn.py` | step-2 multi-stream ST-GCN: joint/bone/motion streams, spatial + adaptive graph, input BN, MIB/early/late fusion, class-specific attention head, GPU augmentation |
| `pretrain_ntu.py` | NTU RGB+D pretraining for `msgcn` (same Kinect v2 skeleton) |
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

## Step 2: model improvements (`"model": "msgcn"`)
Goal: beat the leak-free RBF-SVM (pooled macro-F1 0.530). V5 is 0.427 ± 0.023.
The new model reads joint **positions** only (from `X_9d.npy`) and builds every stream itself,
so TRSP and NTU go through identical code. New config keys are listed in `DEFAULTS` in
`run_loso.py`; V1–V6 configs behave exactly as before.

Screening configs (1 seed, ~2 h each on an RTX 4050). Each adds one thing to the previous:

| Config | Adds |
|---|---|
| `s1_mstream` | 4 streams (joint, bone, joint motion, bone motion), multi-input-branch fusion, 3-partition graph + learnable adjacency, input BatchNorm, body-size scaling. Same focal loss + sampler as V5. |
| `s2_balance_aug` | on-the-fly augmentation (rotation, scale, jitter, temporal crop; every minority window, half of Correct), a single rebalancing (sampler only, CE + label smoothing), per-class thresholds tuned on the 2 validation subjects |
| `s3_class_attn` | class-specific joint attention head: one joint-importance map per class (saved as `class_attn` in each fold's npz) |
| `s4_ntu_pretrained` | `s3` initialised from NTU RGB+D 60 pretraining |

```bash
python trsp_stgcn/run_loso.py --config trsp_stgcn/configs/s1_mstream.json --data-dir <processed> --out results_screen
# NTU pretraining: official ROSE Lab .skeleton files -> pickle (once), ~30 epochs, then fine-tune
python trsp_stgcn/ntu_skeletons_to_pkl.py --skeleton-dir <nturgb+d_skeletons folder> --out ntu60_skeletons.pkl
python trsp_stgcn/pretrain_ntu.py --pkl ntu60_skeletons.pkl --config trsp_stgcn/configs/s1_mstream.json --out ntu_pretrain
python trsp_stgcn/run_loso.py --config trsp_stgcn/configs/s4_ntu_s1.json --pretrained ntu_pretrain/msgcn_ntu60.pt --data-dir <processed> --out results_screen
```
`summary.md` now also reports `pooled_macro_f1_argmax` (plain argmax, i.e. without the
validation-tuned thresholds), so the effect of threshold tuning is visible from one run.
Validation probabilities are saved per fold (`val_probs`, `val_y`, `bias`).
Only configs that beat V5's seed-0 result should get the full 5-seed run (`--seeds 0 1 2 3 4`).

### Significance tests

`significance.py` compares LOSO runs with the RBF-SVM (6d) by test subject: a Wilcoxon
signed-rank test on per-subject macro-F1 (all / healthy / patients) and a subject-level
paired bootstrap of the pooled macro-F1 difference, both Holm-corrected. CPU only.

    python trsp_stgcn/significance.py --data-dir ws/data/processed \
        --run s4=results_screen/s4_ntu_s1 --run s1=results_screen/s1_mstream \
        --out results_significance

`ensemble_seeds.py` averages the saved class probabilities of all seeds of a run
(equal weights, nothing tuned on test subjects) and writes a run dir that
`significance.py` can test:

    python trsp_stgcn/ensemble_seeds.py --run results_screen/s4_ntu_s1 --out results_screen/s4_ntu_s1_ens5
