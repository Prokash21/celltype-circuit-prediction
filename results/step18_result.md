# Step 18: Learned neuron features instead of hand-made ones (calcium only)
Date: 2026-12-14

## Verdict

**With the full recording, learned features do not beat hand-made ones.**
- Learned features clearly help over no feature, in both datasets.
- The help comes from the neuron's own history: with another neuron's history the gain is about zero, wherever that control is clean.
- But hand features help a little more, in both datasets.
- Adding learned to hand gives only a small extra gain (+0.001 Bugeon, +0.003 Allen).

**With short history, learned features win clearly.**
- With 3–10 min of the held-out neuron's recording, the hand features hurt the forecast. The learned ones keep about 65–80 % of their full-history gain.
- At 30 min the two are level.
- This test favours learned by design: the encoder was trained on ~2–3 min of history, the hand model on full-history features (see caveats).

**Cell type is about as readable from the learned features as from the hand-made ones (linear probe, held-out mice).**
- Bugeon: balanced accuracy 0.31 learned vs 0.32 hand S and 0.36 hand after the 16-dim layer (chance 0.17).
- Bugeon, inhibitory only: 0.44 learned vs 0.45 / 0.47 hand (chance 0.20).
- So the learned code carries some type information without ever seeing labels, but no more than the hand features.

Full history, held-out units (mean score difference; units up; two-sided Wilcoxon p):

| Comparison | Bugeon, 17 sessions | Bugeon, 4 mice | Allen, all 46 mice | Allen, Cux2 13 mice |
|---|---|---|---|---|
| hand − none | +0.016, 17/17, 2e-5 | 4/4 | +0.068, 45/46, 6e-11 | +0.023, 13/13, 2e-4 |
| learned − none | +0.013, 17/17, 2e-5 | 4/4 | +0.062, 43/46, 9e-11 | +0.017, 13/13, 2e-4 |
| control (other neuron) − none | +0.001, 12/17, 0.004 | 3/4 | +0.027, 32/46, 0.001 † | +0.000, 7/13, 0.95 |
| hand + learned − none | +0.018, 17/17, 2e-5 | 4/4 | +0.071, 45/46, 5e-11 | +0.024, 13/13, 2e-4 |
| **learned − hand** | **−0.003, 1/17, 5e-5** | **0/4** | **−0.006, 13/46, 0.001** | **−0.006, 3/13, 0.013** |
| learned − control | +0.012, 17/17, 2e-5 | 4/4 | +0.035, 44/46, 1e-10 | +0.017, 13/13, 2e-4 |
| hand + learned − hand | +0.001, 17/17, 2e-5 | 4/4 | +0.003, 33/46, 4e-4 | +0.002, 10/13, 0.005 |
| hand + learned − learned | +0.005, 17/17, 2e-5 | 4/4 | +0.010, 37/46, 1e-6 | +0.008, 12/13, 0.001 |

- Score = 1 − SSE / SSE of copy-last, pooled over the unit's neurons. These are the same units, folds, seeds (0–2) and tests as step 17.
- Bugeon mice: signs only. With 4 mice the smallest possible p is 0.125.
- † **The Allen control is not clean.** Each Allen session images a single Cre line, so the "other neuron" has the same type, depth and indicator. The control gain comes from Pvalb (+0.11, 9/9) and Vip (+0.02); within Cux2 it is zero. Bugeon sessions mix all types, so there the control is clean, and it is ~0.
- Figures: `plots/step18_gains.png`, `step18_history.png`, `step18_types.png`, `step18_probe.png`, `step18_val.png` (each also as PDF).

## Task 1: build and one Bugeon fold (`scripts/step18_learned.py bugeon fit 0`)
- **Model:**
  - Step 17 MLP forecaster (2 × 256 hidden units) with zero-initialised FiLM.
  - History encoder: input chunks with 1 + n_stim channels (the neuron's own z trace and the forecaster's stimulus features; Bugeon 17, Allen 12).
    - 3 × Conv1d (kernel 5, dilation 1 / 2 / 4, 16 channels, ReLU)
    - average over time and over chunks
    - linear layer → 16 dims
  - Trained jointly with the forecaster on the forecasting loss. No cell type label is used.
- **Variants:**

  | Variant | FiLM input |
  |---|---|
  | none | no FiLM |
  | hand | step 13 S vector |
  | learned | history encoder |
  | learned, other neuron | the same encoder reads another neuron's history: a fixed single-cycle permutation inside each session, so the session, stimulus and brain state are kept |
  | hand + learned | both, concatenated |

- **Sampling (uniform over (neuron, window) in expectation):** each batch is 64 neurons × 16 fit windows = 1,024 rows.
  - Neurons are drawn in proportion to their number of windows; windows are uniform within a neuron.
  - Rows and history chunks come from two random streams seeded by (fold, seed) only. So all 5 variants see the same batches and start from the same forecaster weights.
- **No leakage:**
  - **Training history:** 16 chunks of 48 frames (11 s) from the fit part, none within ~10 s of the neuron's 16 windows. The control uses the same time positions.
  - **Val history:** from the fit part only.
  - **Held-out neurons:** only the train part of their own recording.
- **Seeds:** 0–2. Nothing was tuned; val windows are used only for early stopping.
- **Wall time:** fold 0 took 1,708 s, 15 fits in 4 workers on 4 CPU cores. For the first ~10 min the cores were shared with the Allen data extraction.

| Variant | Epochs (seeds 0/1/2) | Best val loss, mean (min–max) | s per fit (training only) | Parameters |
|---|---|---|---|---|
| none | 31 / 16 / 18 | 0.7612 (0.7602–0.7619) | 107 (97) | 144,388 |
| hand | 31 / 15 / 18 | **0.7406** (0.7388–0.7416) | 232 (143) | 162,436 |
| learned | 24 / 16 / 39 | **0.7483** (0.7451–0.7514) | 670 (532) | 166,116 |
| learned, other neuron | 31 / 16 / 29 | 0.7604 (0.7598–0.7615) | 625 (511) | 166,116 |
| hand + learned | 31 / 15 / 34 | **0.7394** (0.7376–0.7417) | 617 (481) | 183,140 |

- Val = 120,000 rows of the training mice's val windows, drawn uniformly as in step 17. This val sample is not the same as step 17's, so the values are only comparable within this table.
- **On validation, learned features help** (−0.013 vs none), **but less than the hand-made ones** (−0.021). Combining them adds little to hand (−0.001).
- **The other-neuron control is at the level of none.** So the learned gain is specific to the neuron's own history.

Fold-0 test, a first look (mouse SB025, 6 sessions; mean score over sessions):

| Comparison | Gain | Sessions up |
|---|---|---|
| hand − none | +0.024 | 6/6 |
| learned − none | +0.017 | 6/6 |
| control − none | +0.002 | 6/6 |
| learned − hand | −0.007 | 0/6 |
| hand + learned − hand | +0.0007 | 6/6 |

- **Sampler check:** none here vs step 17 uniform m1 differs by −0.00003 (3/6 sessions), and hand vs step 17 cont by +0.0004. Batching by neuron does not change the baseline.
- **History length, gain over none:**

  | History | Learned | Hand |
  |---|---|---|
  | 3 min | +0.011 | −0.025 |
  | 10 min | +0.014 | +0.006 |
  | 30 min | +0.016 | +0.017 |
  | full | +0.017 | +0.024 |

  The learned summary needs far less history. The hand summary is worse than none at 3 min.
- Full analysis over all folds: Task 4.

## Task 2: all Bugeon folds

60 fits in total (4 folds × 5 variants × 3 seeds). Wall time for folds 1–3 was 5,066 s with 4 workers. Mean time per fit: none 147 s, hand 256 s, learned 672 s, control 538 s, hand + learned 608 s.

Validation, best val minus none (mean of 3 seeds):

| Fold | hand | learned | control | hand + learned |
|---|---|---|---|---|
| 0 | −0.021 | −0.013 | −0.001 | −0.022 |
| 1 | −0.023 | −0.016 | −0.002 | −0.023 |
| 2 | −0.024 | −0.018 | −0.002 | −0.026 |
| 3 | −0.029 | −0.021 | −0.003 | −0.031 |

Test with full history (17 sessions; 4 mice):

| Comparison | Gain | Sessions up | p | Mice up |
|---|---|---|---|---|
| hand − none | +0.016 | 17/17 | 2e-5 | 4/4 |
| learned − none | +0.013 | 17/17 | 2e-5 | 4/4 |
| control − none | +0.001 | 12/17 | 0.004 | 3/4 |
| learned − hand | −0.003 | 1/17 | 5e-5 | 0/4 |
| hand + learned − hand | +0.001 | 17/17 | 2e-5 | 4/4 |

With short history, learned beats hand: at 3 min, +0.068 (17/17); at 10 min, +0.019 (16/17). At 30 min they are about equal (+0.003, 11/17, p 0.08).

## Task 3: all Allen folds

75 fits (5 folds × 5 variants × 3 seeds) in 5,478 s with 4 workers. Mean time per fit: none 97 s, hand 149 s, learned 389 s, control 399 s, hand + learned 418 s. On validation, every fold has the same order as Bugeon: hand + learned < hand < learned < control < none.

Best val minus none, by fold (mean of 3 seeds):

| Fold | hand | learned | control | hand + learned |
|---|---|---|---|---|
| 0 | −0.060 | −0.045 | −0.007 | −0.065 |
| 1 | −0.046 | −0.034 | −0.004 | −0.049 |
| 2 | −0.056 | −0.052 | −0.008 | −0.063 |
| 3 | −0.046 | −0.040 | −0.005 | −0.046 |
| 4 | −0.045 | −0.034 | −0.009 | −0.047 |

## Task 4: comparison (`scripts/step18_learned.py both analyse`, `scripts/step18_plots.py`)

### How much history is needed (same fitted models; only the test history is shortened)

Gain over none, mean over units (median in brackets); units up:

| History | Bugeon hand | Bugeon learned | Allen hand | Allen learned | Cux2 hand | Cux2 learned |
|---|---|---|---|---|---|---|
| 3 min | −0.060 (−0.044), 1/17 | +0.008, 17/17 | −11.1 (−0.46), 1/46 | +0.049 (+0.024), 39/46 | −1.35 (−0.74), 0/13 | +0.013, 11/13 |
| 10 min | −0.009, 6/17 | +0.010, 17/17 | −0.22 (−0.05), 7/46 | +0.052 (+0.027), 40/46 | −0.054, 0/13 | +0.015, 13/13 |
| 30 min | +0.009, 14/17 | +0.012, 17/17 | +0.052, 44/46 | +0.061, 43/46 | +0.016, 12/13 | +0.016, 13/13 |
| full (Bugeon ~92 min, Allen ~51 min) | +0.016, 17/17 | +0.013, 17/17 | +0.068, 45/46 | +0.062, 43/46 | +0.023, 13/13 | +0.017, 13/13 |

Learned − hand, units up: Bugeon 17/17 (3 min), 16/17 (10 min), 11/17 (30 min, p 0.08), 1/17 (full). Allen 46/46, 44/46, 26/46 (p 0.35), 13/46.

- **With short history, the hand features are worse than no feature.**
  - Spectra, rates and stimulus tuning estimated from 3 min are far from the full-recording values the model was trained on.
  - On Allen a few mice lose far more than 1 in score (worst −285 and −144 at 3 min), so the 3-min means are dominated by them. Read the medians; the plot shows medians and IQR.
- **The learned features degrade gently.** Bugeon keeps 65 % of the full-history gain at 3 min, Allen 80 %.
- hand + learned behaves like hand at short history: the bad hand input dominates.

### Within each true type (full history; type labels used only to split the score)

- **Bugeon:** in all 6 types, learned − none > 0 and learned − hand < 0.
  - Learned − none, sessions up: EC 17/17, Lamp5 16/17, Pvalb 15/16, Sncg 14/14, Sst 14/15, Vip 17/17.
  - Learned − hand: from −0.002 (Sncg, p 0.36) to −0.004 (Vip, p 0.004).
- **Allen (mice):**
  - Sst: hand +0.030, learned +0.014 (learned − hand 1/12, p 0.001).
  - Vip: +0.069 vs +0.067 (5/12, p 0.47).
  - Pvalb: +0.183 vs +0.184 (4/9, p 1.0).
  - Cux2: +0.023 vs +0.017 (3/13, p 0.013).
  - So learned matches hand for Vip and Pvalb but falls behind for Sst and Cux2.

### Can cell type be read from the learned features? (analysis only)

- **Probe:** logistic regression with balanced class weights. C ∈ {0.01, 0.1, 1, 10} is chosen by GroupKFold over the training mice; the probe is then tested on the held-out mice of each fold and the results are pooled over folds.
- **Inputs:** the held-out neurons' features from the train part only (full history). The hand S vector has one value, because it does not depend on the seed; the learned features have one value per seed (mean of 3).

| Features | Bugeon, all 6 types | Bugeon, 5 inhibitory types | Allen, 4 lines † |
|---|---|---|---|
| hand S vector (all step 13 features) | 0.318 | 0.446 | 0.856 |
| hand, after the FiLM model's 16-dim layer | 0.356 | 0.470 | 0.835 |
| **learned (16)** | **0.308** | **0.442** | **0.823** |
| learned part of hand + learned | 0.237 | 0.318 | 0.733 |
| chance | 0.167 | 0.200 | 0.250 |

(Balanced accuracy; macro F1 is in `results/step18/probe.csv`.)

- **The learned code holds about as much type information as the hand features.** Bugeon learned 0.31 vs hand S 0.32; inhibitory only, 0.44 vs 0.45. No labels were used to get it.
- **When the encoder sits next to the hand features, it learns a residual.** That residual is much less type-like (0.24 / 0.32).
- † **Allen probe accuracy is inflated.** Type is confounded with session and mouse: one Cre line per mouse, and lines differ in depth and indicator expression. A probe can read session-level properties, so the Allen numbers are not a clean measure of cell-type information. Bugeon (types mixed within a session) is the clean test.

### Checks
- **Sampler:** none here vs step 17 uniform m1 (same seeds) differs by +0.00005 on Bugeon (9/17 sessions, p 0.71) and +0.003 on Allen (23/46, p 0.49). Hand vs step 17 cont: −0.0001 (p 0.55) and −0.004 (14/46, p 0.057). Batching by neuron (uniform in expectation) reproduces step 17.
- **Inputs:** copy-last SSE equals step 17 (max rel. diff 5e-7, both datasets). Hand features equal step 13's (max abs diff 0).
- **Leakage:** a synthetic chunk_starts test showed 0 overlaps between history chunks and the target ±10 s guard.
- **Validation:** averaged over seeds, every fold (4 Bugeon + 5 Allen) has the order hand + learned < hand < learned < control < none, as on the test.
  - Per fit, 23 of 27 (fold, seed) pairs keep that order.
  - In 3 exceptions, hand + learned and hand tie (within 0.0013).
  - In Allen fold 2 seed 0, hand stopped early (epoch 10) above learned, and the control was 0.001 above none.

### Caveats
- **The history test is not symmetric.**
  - The learned encoder was trained on 16 random chunks (Bugeon 16 × 11.2 s ≈ 3 min, Allen 16 × 6.4 s ≈ 1.7 min). So short test histories are close to its training condition.
  - The hand model was trained only with features from the whole train part.
  - A hand model trained on short-history features might do much better at 3–10 min. This was not run.
- **Hand features of the training neurons include their training targets.** Their S vector spans the whole train part. The learned history of a training neuron excludes ±10 s around its target windows.
  - This can only favour hand during training (and on validation).
  - At test both read only the held-out neuron's train part, so the test comparison is fair.
- **Nothing was tuned.**
  - The encoder size (16 channels, 16-dim output), chunk length, K = 16, guard and learning rate were set once, before any fit.
  - Validation windows were used only for early stopping.
  - A better-tuned encoder might close the 0.003–0.006 gap to hand. That is not shown here.
- **Cost:** learned variants train 3–4× slower than hand (Bugeon 672 s vs 256 s per fit; Allen 389 s vs 149 s, on CPU).

### Runtime
- Bugeon: 60 fits; fold 0 took 1,708 s, folds 1–3 took 5,066 s.
- Allen: 75 fits in 5,478 s.
- All with 4 workers on 4 CPU cores.

### Reproduce

```bash
.venv/bin/python scripts/step18_learned.py bugeon prep
```

```bash
.venv/bin/python scripts/step18_learned.py allen prep
```

```bash
N_WORKERS=4 .venv/bin/python scripts/step18_learned.py bugeon fit
```

```bash
N_WORKERS=4 .venv/bin/python scripts/step18_learned.py allen fit
```

```bash
.venv/bin/python scripts/step18_learned.py both analyse
```

```bash
.venv/bin/python scripts/step18_plots.py
```

- The fit phase is resumable: finished (variant, fold, seed) jobs are skipped.
- It needs the step 12 / step 10–11 extracted data, step 13 features and clusters (`data/step13/<ds>/`), and step 17's `sse.csv` for the reference comparisons.

### Files
- `results/step18/gains.csv`: all comparisons, by unit level, subset and history.
- `history.csv`, `unit_scores.csv`, `neuron_sse.csv`.
- `fits.csv`: epochs, best val and time for every fit.
- `probe.csv` and `probe_inner_cv.csv`.
- `task1_bugeon_fold0_fits.csv`: the Task 1 snapshot.
