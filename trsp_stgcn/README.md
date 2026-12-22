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

## External validation data: KIMORE and IRDS (`prepare_external.py`)
Both are Kinect v2 recordings with the same 25 joints in the same order as TRSP. Neither has
compensation labels, so they are for **external validation of the model's compensation score**
(e.g. `1 - P(Correct)`), not for training the 4-class head.

| | KIMORE (Capecci et al., IEEE TNSRE 2019) | IRDS / IntelliRehabDS (Miron et al., Data 2021) |
|---|---|---|
| Subjects | 44 healthy (12 expert, 32 non-expert) + 34 patients (10 stroke, 16 Parkinson, 8 back pain) | 14 healthy + 15 patients (5 stroke, 5 spinal cord injury, 5 other) |
| Exercises | 5 (lift arms, lateral trunk tilt, trunk rotation, pelvis rotation, squat) | 9 upper-limb gestures (elbow/shoulder flexion, shoulder abduction, forward elevation, side tap) |
| Labels | clinical scores per subject and exercise: TS 0-50, PO 0-15, CF 0-35 (TS is not PO+CF); group | correct / incorrect per repetition (2 physiotherapists, 88% agreement) |
| Stroke subset | yes (`group == "Stroke"`) | **no**: the paper doesn't say which 5 patients had a stroke |
| Use in the paper | Spearman rho of compensation score vs TS/PO/CF; patient vs healthy AUC; stroke-only subset. Es2 (lateral tilt) and Es3 (trunk rotation) are the closest to TrunkLean / TrunkRotation | AUC of compensation score for incorrect vs correct repetitions, patients (2xx) vs healthy |
| Access | free, SharePoint folder linked from https://vrai.dii.univpm.it/node/204704 (RGB video only on request) | CC BY 4.0, https://zenodo.org/records/4610859 → `SkeletonData.zip` (199 MB) |

TRSP's coordinates are not raw Kinect metres: every TRSP frame is scaled so that the shoulder
width is exactly 1 (+X = left→right shoulder, +Y up). The loaders apply the same per-frame
scaling, then the same 64-frame / stride-16 windows and 9-D features as `preprocess_9d.py`.
Recordings shorter than 64 frames (common for single IRDS repetitions) are edge-padded
(`--short skip` drops them instead). All-zero (untracked) frames are dropped.

```bash
python trsp_stgcn/prepare_external.py irds   --root <IRDS folder>   --inspect   # format check
python trsp_stgcn/prepare_external.py irds   --root <IRDS folder>   --out data/external/irds
python trsp_stgcn/prepare_external.py kimore --root <KIMORE folder> --out data/external/kimore
python -m pytest trsp_stgcn/tests/test_external_datasets.py
```
Output per dataset: `X_9d.npy` (N, 64, 25, 9), `subjects.npy`, `windows.csv` and
`recordings.csv` (labels / scores per window and per recording), `skipped.csv`.
IRDS subject 217 (stopped mid-recording) and label-3 files are left out, as in the IRDS paper.

**Checked on the real IRDS download (2026-12-07):** 2,516 recordings / 6,495 windows from 29 subjects
(healthy: 1,399 correct + 7 incorrect; patients: 596 correct + 514 incorrect), 0 NaN; 61 files of
subject 217 and 12 label-3 files skipped (2,516 + 61 = the paper's 2,577). Half the repetitions are
shorter than 64 frames (median 63), so 1,263 windows are edge-padded. Axes match TRSP
(+X left→right shoulder, +Y up). Body proportions don't: SpineBase→SpineShoulder is 1.43 shoulder
widths in IRDS vs 1.16 in TRSP, so TRSP's skeleton is wider relative to its spine. Keep this in mind
when reading external results (msgcn's spine-length scaling doesn't remove it).

**KIMORE Kaggle mirror (`cpm121/ex-kimore-dataset-full`) is not usable for the paper:** it is one
pickle of 5 DataFrames (one per exercise) with joint arrays and a 0-1 normalised `cTS` only, no
subject IDs or groups (so no stroke subset), and the same `cTS` list on exercises with different
row counts (75-77), so scores look misaligned. Use the original KIMORE folders.

**Checked on the original KIMORE (authors' Google Drive copy, 2026-12-22):** 78 subjects
(CG: 17 Expert + 27 NotExpert; GPP: 10 Stroke, 16 Parkinson, 8 BackPain), 396 recordings,
17,048 windows, 0 NaN, none shorter than 64 frames. What the loader handles:
- 4 `(1).csv` files are byte copies of another take and are skipped; 2 stray `Es6` folders (NE_ID1, NE_ID2) are skipped.
- 9 subject/exercise pairs were recorded more than once (NE_ID27 Es2 four times): all takes are kept, with `take` / `n_takes` columns. Use `take == 0` or average per pair.
- A few rows hold two tracked bodies (200 values): the body nearest the previous frame's SpineBase is kept.
- Not in the data: B_ID8 Es4, E_ID8 Es2, NE_ID11 Es5, NE_ID24 Es2, S_ID5 Es3. E_ID17's ClinicalAssessment sheet is empty, so its scores are NaN.
- Body proportions: SpineBase→SpineShoulder is 1.67 shoulder widths in KIMORE (IRDS 1.43, TRSP 1.16).
- Terms (authors' email): non-commercial academic research only, no redistribution of the original data, cite Capecci et al. 2019.

## Final model and external test (`train_final.py`, `eval_external.py`)
`run_loso.py` saves predictions only, so the external test needs its own model:

1. `train_final.py` trains on **all 19 TRSP subjects**, one model per seed (0-4), and saves the
   weights. The number of epochs is fixed to the median epoch the LOSO folds selected, read from
   the finished LOSO run's `summary.json` (it refuses a summary with fewer than 5 seeds).
2. `eval_external.py` averages the 5 models' probabilities, scores every KIMORE and IRDS recording
   with `1 - P(Correct)`, and tests the score against the clinical labels. Nothing is tuned.

```bash
python trsp_stgcn/train_final.py --config trsp_stgcn/configs/s4_ntu_s1.json --pretrained ntu_pretrain/msgcn_ntu60.pt \
    --data-dir <processed> --loso-summary results_screen/s4_ntu_s1/summary.json --out final_model
python trsp_stgcn/eval_external.py --model-dir final_model/s4_ntu_s1 \
    --kimore data/external/kimore --irds data/external/irds --out external_results
```
On the laptop, `run_final_external.ps1` does all of it, including `prepare_external.py`.

**Primary tests, fixed on 2026-12-22 before the final model existed** (Holm-corrected; reasons in
`src/external_stats.py`):

| | Test | Supports the model if |
|---|---|---|
| K1 | KIMORE Es1 (lifting the arms): Spearman rho of score vs clinical TS, all subjects | rho < 0 |
| K2 | KIMORE Es1: AUC stroke vs healthy | AUC > 0.5 |
| I1 | IRDS patients: AUC incorrect vs correct repetitions, within the same patient and gesture | AUC > 0.5 |

Only Es1 is primary because the trunk should stay still in it, as in TRSP's reaching. In Es2-Es5
the trunk or pelvis movement *is* the exercise, so good performance can look like a compensation.
Those exercises, PO/CF, patients-only and stroke-only results are secondary. Es2 and Es3 also show
whether P(TrunkLean) and P(TrunkRotation) rise when the exercise asks for that movement.
IRDS compares within patient and gesture because patients differ widely in how many repetitions
were judged incorrect, so a pooled AUC would partly measure who the patient is.

`summary.md` also lists each test for movement speed alone (is the model better than "moves
slowly"?), the range over single seeds, and the predicted class shares (did the model collapse to
one class?). The per-person CSVs are derived from KIMORE: don't commit them.
