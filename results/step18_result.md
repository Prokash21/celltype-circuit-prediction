# Step 18: Learned neuron features instead of hand-made ones (calcium only)
Date: 2026-12-14

*Draft: Task 1 only. Tasks 2–4 will complete this file.*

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
- Full analysis over all folds follows in tasks 2–4.
