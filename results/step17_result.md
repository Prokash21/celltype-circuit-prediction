# Step 17: Do the gains of steps 11–13 survive without type balancing? (Allen and Bugeon, calcium)
Date: 2026-12-12

## Verdict (plain)
- **The activity-summary gains survive.** Per-cluster ridge and the MLP with the continuous activity features keep their gain with equal row weights / uniform sampling. This holds in both datasets, against both no label and the shuffled control, in every Bugeon session, all 4 Bugeon mice and 45/46 Allen mice. They also still beat the true label.
- **Most of the genetic-label gain depends on the weighting.**
  - **Bugeon, label gain gone:**
    - Ridge, true type vs none: +0.0014 (9/17) → **+0.0001 (10/17, p 0.89)**
    - MLP, true type vs none: +0.0018 (14/17, p 2e-4) → **+0.0005 (11/17, p 0.38)**
  - **Bugeon, what is left:** a small MLP gain over the shuffled-label control, +0.0007 (15/17 sessions, p 0.006; 4/4 mice, but p ≥ 0.125 with 4 mice). In EC neurons (82% of the data) the label gain is gone with both models.
  - **Allen, larger on average:** the mean label gain over mice goes up (MLP +0.024 → +0.051, ridge +0.025 → +0.047). This happens because the unweighted no-label model fits Cux2 (88% of the neurons) and gets much worse on the other lines (Pvalb MLP score 0.272 → 0.153). The label then "repairs" the under-weighted lines.
  - **Allen, gone within Cux2:** ridge +0.014 → **+0.0001 (8/13 mice)**, MLP +0.013 → **+0.002 (11/13)**.
  - So in Allen the label gain is a gain for whichever lines the shared model under-weights. It is not a gain that holds whatever the weighting.
- **Gains that disappear or nearly disappear without balancing:**
  1. Bugeon ridge true-label gain
  2. Bugeon MLP true-label gain over no label
  3. Allen within-Cux2 true-label gain (ridge and MLP)
  4. Bugeon within-EC true-label gain (ridge and MLP)
  5. Bugeon within-Vip MLP true-label gain
  6. The ridge "shuffled-clusters" effect of step 13 (Allen −0.022, Bugeon +0.001 vs b). It was purely the weighting and is ~0 against the equal-weight baseline
- **Gains that shrink but survive:**
  - Bugeon MLP features: +0.0174 → +0.0165, still 17/17. The drop is small but consistent (change −0.0010, p 0.006)
  - Allen within-Cux2 activity summaries: ridge clusters +0.041 → +0.027; MLP features +0.029 → +0.023; 13/13 mice in both
- **Absolute scores depend on the metric, not on the label question.** Averaged over Allen mice (33 of 46 are not Cux2), balanced training scores higher. Pooled over neurons, uniform scores slightly higher (MLP none 0.427 → 0.432). The best Allen model by mean mouse score is still the balanced continuous-feature MLP (0.4475 vs 0.4403 uniform).

## What was run
- **Scripts:** `scripts/step17_uniform.py <dataset> <phase>` for `bugeon` and `allen`, phases `check` (task 1), `ridge` (task 2) and `mlp` (task 3). Then `scripts/step17_uniform.py both analyse` (task 4), which writes `results/step17/`. Then `scripts/step17_plots.py`, which remakes every plot from those CSV files only, as PNG and PDF.
- **Resumable:** ridge writes one file per fold, and the MLP appends each finished fit to `mlp_fits.csv` / `mlp_sse.csv`. The Allen MLP run was stopped once and resumed from 65/100 fits to change the number of workers; the 2 fits in flight were simply rerun.
- **Before step 17:** the step 13 data phases were run unchanged: `scripts/step13_dynamics.py <ds> prep | features | cluster`, plus step 11 `extract` for Allen.
- **Environment:** Python 3.11 `.venv`, PyTorch 2.14.1 (CPU), scikit-learn 1.7.2, numpy 1.23.5, pandas 1.5.3, scipy 1.10.1, allensdk 2.16.2; the same versions as step 13.
  - `setuptools<70` was installed after torch, since torch 2.14.1 asks for ≥ 77 but allensdk needs `pkg_resources`.
  - The resolver first picked boto3 0.0.3, which cannot import on Python 3.11, so boto3 1.44 was pinned.
- **Data, rebuilt as in step 13 (nothing under `data/` is committed):**
  - **Bugeon:** https://ndownloader.figshare.com/files/38046633, MD5 4556ed80ce98ca13f909129e25f60f3a (matches). Step 12 `extract` re-run; `neurons.csv`, `sessions.csv` and `blocks.csv` are byte-identical to `results/step12/`.
  - **Allen:** `ophys_experiments.json` and the 46 NWB files from the Allen S3 mirror, extracted with step 10's `extract` (called by step 11 `extract`), unchanged. To save time the NWB files were prefetched in parallel and the unchanged extract was run in 3 processes on disjoint sets of sessions. The S features match `results/step10/neuron_features.csv` to ≤ 5e-5 relative.
- **Only the row weighting / sampling changed.** Folds, windows, inputs, architecture, optimiser, batch size, epochs, early stopping, seeding formula and seeds are those of steps 9–13.
  - Allen: 46 mice, 5 leave-mice-out folds, 10 Hz, past 30 → next 10 bins
  - Bugeon: 17 sessions of 4 mice, leave one mouse out, 4.3 Hz, past 13 → next 4 frames, 6 types
- **Wall time (4 CPU cores):**

  | Phase | Bugeon | Allen |
  |---|---|---|
  | data | ~3 min | ~35 min (parallel prefetch + 3 extract processes) |
  | step 13 prep / features / cluster | 2 min / 20 s / 40 s | 3 min / 20 s / 30 s |
  | task 1 check (ridge b + 3 MLP fits) | 3 min | 6 min |
  | task 2 ridge | 3 min | 6 min |
  | task 3 MLP | 155 min (80 fits, 3 workers, CPU shared with the Allen jobs) | ~2 h (100 fits; 2 then 4 workers) |

### Task 1: data rebuild and fold-0 check (`results/step17/task1_check.csv`)
Fold 0 of the balanced "none" models was refit with this step's code. The balanced MLP goes through this script's own `run_job` in balanced mode, so the same code path is used later for the uniform fits.

| Dataset | Model, fold 0 | Compared with | Max abs. diff. in unit score | Mean unit score here / stored |
|---|---|---|---|---|
| Bugeon | ridge b | step 13 `sse_r_none` (= step 12 b) | 1.2e-8 | 0.4943 / 0.4943 |
| Bugeon | MLP m1, 3 seeds | step 12 m1 (stored in step 13) | 4.5e-9 | 0.5069 / 0.5069; epochs 22 / 24 / 28 = stored |
| Allen | ridge b | step 13 `sse_r_none` (= step 11 b) | 5.3e-8 | 0.3061 / 0.3061 |
| Allen | MLP m1, 3 seeds | step 11 m1 (stored in step 13) | 6.2e-8 | 0.4176 / 0.4176; epochs 30 / 40 / 14 = stored |

- Pass rule: max abs. unit-score difference < 1e-6 and max relative neuron-SSE difference < 1e-5 (the stored CSV files have 7 significant digits)
- The script stops (exit 1) on a mismatch. **Both datasets passed**, so the rerun went ahead

### Task 2 reproduction (`results/step17/ridge_reproduction.csv`)
Every ridge model that already existed was recomputed in all folds and equals the stored version (max abs. unit-score difference ≤ 1.8e-7), in both datasets:
- b (balanced none)
- k1 (one model, equal weights)
- d (true type)
- e (balanced shuffled label, steps 11 / 12)
- clusters at the chosen k
- shuffled clusters
- kmbal (balanced rows inside each cluster)

The val-chosen k is 16 in every fold, as in step 13.

## Methods
### Ridge (task 2)
Step 12 / 13 closed form from summed per-neuron statistics. Alpha is picked by the weighted val MSE with the same row weights, then the model is refit on train + val. Only the row weights differ between old and new:

| Comparison | Old (as reported in steps 11–13) | New (equal row weights) |
|---|---|---|
| none | b: class-balanced (each type the same total weight) | k1: one model on all training neurons |
| true label | d: one model per type, equal weights | d (same model) |
| shuffled label | e: fake groups (Allen: step 8 session groups that mix lines; Bugeon: types permuted over the training and, separately, the held-out neurons), 5 seeds, balanced over the true types inside each fake group | e_eq: the same fake groups, equal weights |
| activity clusters | step 13 k-means at the val-chosen k (16), one model per cluster, equal weights | same models |
| shuffled clusters | step 13 permuted cluster ids, 5 seeds, equal weights | same models |

- The label and cluster models were already unweighted, so for ridge the new run mainly replaces the balanced baseline.
- The choice of k already used equal weights and is unchanged.
- `kmbal` (balanced rows inside each cluster, step 13 sensitivity) is kept in the CSV files as a fully balanced old reference.

### MLP (task 3)
Step 9 / 12 / 13 FiLM network (2 × 256 hidden units, zero-initialised FiLM), Adam with lr 1e-3, 400 batches per epoch, at most 40 epochs, early stopping with patience 5.

**Uniform sampling** (step 16's `Sampler(uniform=True)`):
- Every batch draws rows uniformly over (neuron, window) of all training neurons.
- Batch size is unchanged: Allen 4 × 256 = 1024, Bugeon 6 × 170 = 1020.
- Val rows are drawn uniformly, with the same total size as before (Allen 4 × 20,000; Bugeon 6 × 20,000). The val loss is the mean over rows, not the mean of per-type means.

**Seeds:** the seeding formula is as before, rng(1000·fold + seed + 10·off), with off = 0 for m1, 1 for m2 / cont / contsh and 2 for m3. So every uniform fit starts from the same initial weights as its balanced counterpart; only the batches differ.

| Variant | Seeds | FiLM input |
|---|---|---|
| m1 | 3 | none |
| m2 | 3 | true type embedding |
| m3 | 5 | shuffled labels, exactly those of steps 9 / 11 (Allen session groups) and 12 (Bugeon permutation) |
| cont | 3 | step 13 standardised S vector of the train part, through a linear layer |
| contsh | 3 | S vectors permuted across neurons, separately over the training and the held-out neurons (rng(seed), as step 13's shuffled clusters) |

- **Old values:** stored per-neuron SSE.
  - m1 / m2 / m3: steps 11 / 12
  - cont: step 13
- **Added:** contsh with **balanced** sampling (3 seeds; not in step 13), so the old continuous-feature model also has a matched shuffled control.
- Step 13's own shuffled-cluster MLP (`m_clsh`) is kept in `neuron_sse.csv` for reference.

**Units and tests:**
- Unit score = 1 − ΣSSE / ΣSSE_copylast over the unit's neurons. Units are Allen mice (46, one session each), and Bugeon sessions (17) and mice (4).
- Two-sided Wilcoxon signed-rank test over units. "Up" = units where a beats b.
- "Change" = a paired test of (new gain − old gain) over units.
- With 4 Bugeon mice the smallest possible p is 0.125. Session-level tests treat the sessions of one mouse as independent, which they are not.

## Results

### Old (balanced) vs new (uniform): all neurons (`results/step17/side_by_side.csv`)
Format: gain, units up / units, p. In the ridge rows for true label and clusters only the baseline changes, so gains over shuffled clusters and clusters vs true are identical in old and new.

**Bugeon, 17 sessions:**

| Model | Comparison | Old (balanced) | New (uniform) | Change (new − old) |
|---|---|---|---|---|
| ridge | true − none | +0.0014, 9/17, p 0.26 | **+0.0001, 10/17, p 0.89** | −0.0013, p 0.82 |
| ridge | shuffled label − none | −0.0001, 3/17, p 5e-4 | −0.0000, 4/17, p 0.008 | |
| ridge | true − shuffled label | +0.0015, 9/17, p 0.21 | +0.0001, 9/17, p 0.78 | |
| ridge | clusters − none | +0.0133, 17/17, p 1.5e-5 | **+0.0119, 17/17, p 1.5e-5** | −0.0013 |
| ridge | shuffled clusters − none | +0.0012, 8/17, p 0.89 | −0.0001, 0/17, p 1.5e-5 | |
| ridge | clusters − shuffled clusters | +0.0121, 17/17 | +0.0121, 17/17 (same models) | 0 |
| ridge | clusters − true | +0.0119, 17/17 | +0.0119, 17/17 (same models) | 0 |
| MLP | true − none | +0.0018, 14/17, p 2e-4 | **+0.0005, 11/17, p 0.38** | −0.0013, 4/17 up, p 0.004 |
| MLP | shuffled label − none | +0.0000, 10/17, p 0.75 | −0.0002, 5/17, p 0.43 | |
| MLP | true − shuffled label | +0.0017, 14/17, p 2e-4 | +0.0007, 15/17, p 0.006 | −0.0011, p 0.004 |
| MLP | features − none | +0.0174, 17/17, p 1.5e-5 | **+0.0165, 17/17, p 1.5e-5** | −0.0010, p 0.006 |
| MLP | shuffled features − none | −0.0005, 5/17, p 0.013 | −0.0001, 8/17, p 0.85 | |
| MLP | features − shuffled features | +0.0179, 17/17 | **+0.0165, 17/17** | −0.0014, p 8e-4 |
| MLP | features − true | +0.0157, 17/17 | +0.0160, 17/17 | +0.0003, p 0.08 |

Scores (mean over sessions), old → new:
- Ridge none 0.4960 → 0.4973
- MLP none 0.5085 → 0.5103
- MLP true 0.5103 → 0.5108
- MLP features 0.5260 → 0.5268

In Bugeon uniform sampling is slightly better in absolute terms, and the gap the label closed is mostly gone.

**Bugeon, 4 mice (signs; `bugeon_per_mouse.csv`; SB025 / SB026 / SB028 / SB030):**
- MLP true − none:
  - old +0.0027 / +0.0016 / +0.0020 / −0.0004 (3/4)
  - **new +0.0024 / −0.0002 / −0.0008 / +0.0003 (2/4)**
- MLP true − shuffled label: new +0.0014 / +0.0001 / +0.0008 / +0.0001 (4/4, p 0.125)
- Ridge true − none: new −0.0001 / +0.0012 / +0.0005 / −0.0003 (2/4)
- MLP features − none:
  - old +0.024 / +0.014 / +0.017 / +0.009
  - new +0.024 / +0.013 / +0.015 / +0.010 (4/4 both)
- Ridge clusters − none, new: +0.013 / +0.010 / +0.013 / +0.012 (4/4)

**Allen, 46 mice:**

| Model | Comparison | Old (balanced) | New (uniform) | Change (new − old) |
|---|---|---|---|---|
| ridge | true − none | +0.0253, 40/46, p 1.3e-7 | +0.0466, 38/46, p 1.5e-7 | +0.021, p 0.013 |
| ridge | shuffled label − none | −0.0059, 7/46, p 2.5e-8 | −0.0010, 20/46, p 0.32 | |
| ridge | true − shuffled label | +0.0311, 39/46, p 1.1e-8 | +0.0475, 42/46, p 6.9e-9 | |
| ridge | clusters − none | +0.0473, 43/46, p 1.6e-12 | **+0.0687, 45/46, p 8.5e-14** | +0.021 |
| ridge | shuffled clusters − none | −0.0221, 17/46, p 0.007 | −0.0008, 9/46, p 6e-5 | |
| ridge | clusters − shuffled clusters | +0.0695, 45/46 | +0.0695, 45/46 (same models) | 0 |
| ridge | clusters − true | +0.0221, 39/46, p 4e-7 | +0.0221, 39/46 (same models) | 0 |
| MLP | true − none | +0.0240, 43/46, p 1.9e-7 | +0.0510, 44/46, p 3e-12 | +0.027, p 9e-4 |
| MLP | shuffled label − none | +0.0022, 20/46, p 0.75 | +0.0064, 26/46, p 0.17 | |
| MLP | true − shuffled label | +0.0217, 43/46, p 4e-7 | +0.0447, 43/46, p 1e-11 | |
| MLP | features − none | +0.0436, 44/46, p 3.7e-10 | **+0.0745, 45/46, p 1.2e-10** | +0.031, p 5e-4 |
| MLP | shuffled features − none | −0.0051, 22/46, p 0.36 | −0.0016, 22/46, p 0.84 | |
| MLP | features − shuffled features | +0.0487, 44/46, p 3e-10 | **+0.0761, 45/46, p 6e-11** | +0.027, p 0.005 |
| MLP | features − true | +0.0197, 42/46, p 4e-8 | **+0.0235, 45/46, p 5e-10** | +0.004, p 0.32 |

Scores (mean over mice), old → new:

| Model | Old | New |
|---|---|---|
| ridge none | 0.2997 | 0.2784 |
| MLP none | 0.4039 | 0.3658 |
| MLP true | 0.4279 | 0.4169 |
| MLP features | 0.4475 | 0.4403 |

Mean MLP score per Cre line (over mice), old → new:

| Line | none | true label | features |
|---|---|---|---|
| Cux2 (13 mice, 2,905 neurons) | 0.428 → 0.438 | 0.441 → 0.440 | 0.457 → 0.461 |
| Sst (12, 122) | 0.520 → 0.498 | 0.521 → 0.512 | 0.543 → 0.526 |
| Vip (12, 153) | 0.361 → 0.315 | 0.384 → 0.368 | 0.404 → 0.397 |
| Pvalb (9, 116) | 0.272 → **0.153** | 0.343 → 0.321 | 0.365 → 0.354 |

- Without balancing, the no-label model improves on Cux2 and collapses on Pvalb, the GCaMP6s line.
- The labelled and feature models lose much less, so their gain over none grows. That growth comes from the minority lines.

### Within each true type (`results/step17/type_side_by_side.csv`, plot `step17_types.png`)
Gain over no label, pooled over the type's neurons in each unit; units up; Wilcoxon over the units that hold the type.

| Type | n | Ridge true, old → new | MLP true, old → new | MLP true − shuffled, new | Ridge clusters, old → new | MLP features, old → new |
|---|---|---|---|---|---|---|
| Bugeon EC | 6,684 | +0.0020 (8/17) → **−0.0003 (7/17)** | +0.0019 (16/17) → **+0.0003 (8/17, p 0.96)** | +0.0005 (14/17, p 0.004) | +0.0147 → +0.0124 (17/17) | +0.0178 → +0.0166 (17/17) |
| Bugeon Lamp5 | 543 | +0.0024 (16/17) → +0.0043 (13/17, p 0.15) | +0.0018 (15/17) → +0.0011 (12/17, p 0.06) | +0.0009 (13/17) | +0.0091 → +0.0110 (17/17) | +0.0141 → +0.0135 (16/17) |
| Bugeon Pvalb | 436 | +0.0048 (11/16) → +0.0090 (13/16, p 0.03) | +0.0030 (12/16) → +0.0022 (13/16, p 0.01) | +0.0023 (13/16) | +0.0096 → +0.0138 (16/16) | +0.0128 → +0.0121 (16/16) |
| Bugeon Sncg | 53 | +0.0057 (11/14) → +0.0079 (10/14, p 0.05) | +0.0031 (9/14) → +0.0039 (12/14, p 0.007) | +0.0039 (12/14) | +0.0092 → +0.0113 (12/14) | +0.0155 → +0.0154 (13/14) |
| Bugeon Sst | 113 | +0.0002 (6/15) → +0.0018 (8/15) | +0.0016 (10/15) → +0.0009 (7/15) | +0.0008 (8/15) | +0.0017 → +0.0032 (9/15) | +0.0106 → +0.0107 (13/15) |
| Bugeon Vip | 370 | −0.0020 (2/17) → +0.0003 (11/17) | +0.0004 (13/17) → **−0.0000 (9/17)** | −0.0001 (10/17) | +0.0113 → +0.0136 (16/17) | +0.0141 → +0.0136 (16/17) |
| Allen Cux2 | 2,905 | +0.0140 (12/13) → **+0.0001 (8/13, p 0.27)** | +0.0131 (13/13) → **+0.0021 (11/13, p 0.01)** | +0.0028 (11/13, p 0.003) | +0.0408 → +0.0269 (13/13) | +0.0292 → +0.0225 (13/13) |
| Allen Sst | 122 | +0.0169 (9/12) → +0.0386 (11/12) | +0.0004 (9/12) → +0.0149 (12/12) | +0.0146 (11/12) | +0.0291 → +0.0508 (12/12) | +0.0223 → +0.0284 (11/12) |
| Allen Vip | 153 | +0.0228 (10/12) → +0.0367 (10/12) | +0.0234 (12/12) → +0.0525 (12/12) | +0.0447 (12/12) | +0.0388 → +0.0526 (11/12) | +0.0432 → +0.0821 (12/12) |
| Allen Pvalb | 116 | +0.0558 (9/9) → +0.1375 (9/9) | +0.0718 (9/9) → +0.1680 (9/9) | +0.1450 (9/9) | +0.0925 → +0.1741 (9/9) | +0.0933 → +0.2008 (9/9) |

**Main readings:**
- **The label gain moves to the under-weighted groups.**
  - With balanced rows the majority types (Allen Cux2, Bugeon EC) carried a clear label gain.
  - With uniform rows that gain is about zero, and the minority types gain more instead.
  - So the label mostly tells a shared model which group it is on, and the size of that gain depends on how the groups were weighted.
- **The activity summaries help in every type under both weightings**, including the majority types: Allen Cux2 +0.023 to +0.027 (13/13 mice), Bugeon EC +0.012 to +0.018 (17/17 sessions).
  - The only weak spot is Bugeon Sst (n = 113) for clusters, as in step 13.
- **Bugeon Pvalb and Sncg keep a small label gain** under uniform sampling (MLP +0.002 / +0.004, ridge +0.009 / +0.008). This is the only type-specific label effect that does not depend on the weighting, and it is 4–8× smaller than the feature gain in those types.

### Training (`results/step17/mlp_fits.csv`)
Median epochs and fits that reached the 40-epoch cap:

| Dataset | Variant | Median epochs | Fits at the cap |
|---|---|---|---|
| Allen | uniform m1 / m2 / m3 | 21 / 23 / 23 | 0 |
| Allen | uniform cont / contsh | 24 / 23 | 1 / 1 |
| Allen | balanced contsh | 27 | 1 |
| Bugeon | uniform m1 | 30 | 4 of 12 |
| Bugeon | uniform m2 | 25.5 | 0 |
| Bugeon | uniform m3 | 31 | 4 of 20 |
| Bugeon | uniform cont | 20.5 | 0 |
| Bugeon | uniform contsh | 29.5 | 1 |
| Bugeon | balanced contsh | 28.5 | 3 |

The cap was hit about as often as in steps 9–13.

## Plots (PNG and PDF, from `results/step17/*.csv` only)
- `plots/step17_uniform`: gain over no label and over the shuffled control.
  - Old (blue) vs new (orange), one dot per unit, mean ± sem, units up and Wilcoxon p
  - Ridge and MLP, for Bugeon sessions and Allen mice
- `plots/step17_scores`: score of every variant, old vs new, mean ± sem over units
- `plots/step17_types`: gain over no label within each true type (true label; clusters / features), old vs new
- `plots/step17_change`: per unit, new gain vs old gain for the main comparisons

## Files (`results/step17/`, 2.8 MB)
| File | Contents |
|---|---|
| `task1_check.csv` | task 1 fold-0 comparison with the stored scores |
| `ridge_reproduction.csv` | recomputed ridge models vs steps 11–13, all folds |
| `neuron_sse.csv` | per neuron: test SSE of every old and new variant (ridge `r_*`, MLP `m_*_bal` / `m_*_uni`), copy-last, type, chosen k |
| `unit_scores.csv` | per unit (Allen mice; Bugeon sessions and mice): score of every variant |
| `gains.csv` | every comparison × sampling, all neurons and per type: gain, sem, units up, Wilcoxon p, and the new − old change test |
| `side_by_side.csv`, `type_side_by_side.csv` | the tables above in wide form |
| `bugeon_per_mouse.csv` | Bugeon per-mouse gains |
| `mlp_fits.csv` | MLP epochs, best val loss, batch size, val size, seconds and val-loss history per fit |
| `ridge_alphas.csv`, `val_k.csv` | alphas per model and fold; val score per k (choice of k) |

## Problems / notes
- **Allen download:** while the extract was being parallelised, an orphaned `curl` of the first extract process kept writing to `502205092.nwb` while a new one resumed it, and that file was corrupt (h5py "message not aligned"). It was deleted and downloaded again. The extract runs only from complete files, all 46 sessions were rebuilt, and tasks 1 and 2 reproduce the stored values, so no number is affected.
- **Step 13 write-up slip:** `results/step13_result.md` says Allen kept "13–14 PCs". The unchanged step 13 code gives 18 PCs in every Allen fold. The cluster assignments are identical to step 13's: same cluster × Cre-line tables in all 5 folds, and the same per-neuron `r_sel` / `r_selshuf` SSE. So that line of step 13 is wrong, but its numbers are not. Bugeon keeps 14 PCs, as reported.
- **Not rerun:** step 13's cluster-id MLP (`m_cl`, `m_clnt`), the continuous + true-type MLP (`m_contT`) and the S-classifier-label variants. The ridge cluster rows and the continuous-feature MLP carry the activity-summary question here.
- **Uniform vs balanced draws:** the uniform fits use the same seeds, so they start from the same weights as their balanced counterparts, but their batch and val draws differ by construction.
- **Balanced contsh is new in step 17.** Step 13 had no matched shuffled control for its continuous-feature model; its shuffled-cluster MLP is kept for reference only.
- **Statistics:**
  - Bugeon has 4 mice, so animal-level claims are signs only (smallest p 0.125).
  - The 17-session tests treat sessions of one mouse as independent.
  - Allen within-line tests have 9–13 mice.
- **Weighting matters for the headline numbers:** the step 11–13 result files compare a class-balanced baseline with equal-weight label and cluster models in ridge. This step shows that for the true label in Bugeon and within Allen Cux2 that difference was most of the reported gain. For the activity summaries it was not.

### Code and ideas from other work
- This repo: step 9 / 12 / 13 MLP, samplers and `run_job` (seeding, early stopping); step 12 / 13 ridge from per-neuron statistics, `balanced_weights`, `fake_labels`, `fake_clusters` and `wil`; step 8 shuffled session groups; step 16 `Sampler(uniform=True)` (uniform rows, val of the same total size, mean val loss over rows).
- No outside code was used.

## What I noticed
- Balancing the training rows over the true types is itself a form of label information: it tells the no-label model how much each type should count.
- Once that is removed, the genetic label has almost nothing left to add for the majority types. In Allen it becomes a switch that repairs whichever lines the shared model under-weights.
- The label-free activity summary does not have this problem. It helps majority and minority types alike, under both weightings, and stays ahead of the true label.
