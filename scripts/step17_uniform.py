"""Step 17: do the gains of steps 11-13 survive without type balancing?

Steps 11-13 trained the no-label models with rows balanced over the true types:
ridge b gives every type the same total row weight, and the MLP draws the same
number of rows from every type in each batch (and its val loss is the mean of the
per-type losses). The label / cluster models (ridge d, per-cluster ridge) used equal
row weights. So part of a "gain over no label" could come from the weighting, not
from the label. This step refits the calcium-data models (Allen Visual Coding 2P
and Bugeon et al. 2022) with equal row weights / uniform row sampling and changes
nothing else: same data, folds, windows, inputs, architecture, optimiser, batch
size, epochs, early stopping, seeding formula and seeds.

Run `python scripts/step17_uniform.py <dataset> <phase>` (dataset bugeon / allen),
then `python scripts/step17_uniform.py both analyse`. Every phase is resumable.
Before: the Step 13 data phases `prep`, `features`, `cluster` (scripts/step13_
dynamics.py, unchanged) for the dataset; Allen also needs step 11 `extract`.
Intermediate files go to data/step17/<dataset>/ (not committed).

- `check` (task 1): fold 0 of the balanced "none" models, refit here:
  ridge b (all of fold 0's held-out neurons) and MLP m1 (3 seeds) with this
  script's run_job in balanced mode, against the stored per-neuron SSE of steps
  11 / 12 / 13 (results/step13/neuron_scores.csv). Stops (exit 1) on a mismatch.
- `ridge` (task 2): step 12 / 13 closed-form ridge from summed per-neuron
  statistics, alpha picked on the val windows with the same row weights, refit on
  train + val. Equal row weights (new):
    k1     no label: one model on all training neurons
    d      true label: one model per true type (already equal weights before)
    e_eq   shuffled label: one model per fake group, the fake groups of steps 11 /
           12 (Allen: step 8 session groups mixing lines, held-out mouse in a random
           group; Bugeon: true types permuted over the training neurons and,
           separately, over the held-out neurons), 5 seeds
    sel    activity clusters: k-means at the k chosen on val (step 13, recomputed)
    selsh  shuffled clusters: step 13 permutation of the cluster ids, 5 seeds
  Balanced references (old, recomputed and checked against the stored values):
    b      no label, class-balanced; e_bal shuffled label, balanced over the true
           types inside each fake group; kmbal clusters with balanced rows inside
           each cluster
- `mlp` (task 3): step 9 / 12 / 13 FiLM MLP, uniform row sampling: every batch
  draws rows uniformly over (neuron, window) of all training neurons (step 16
  `Sampler(uniform=True)`), batch size as before (Allen 4 x 256 = 1024, Bugeon
  6 x 170 = 1020); val = the same total number of rows drawn uniformly (Allen
  80,000, Bugeon 120,000), val loss = mean over rows. Variants:
    m1    no label                       (3 seeds)
    m2    true-label FiLM                (3 seeds)
    m3    shuffled-label FiLM, the labels of steps 9 / 11 / 12 m3 (5 seeds)
    cont  continuous S summary FiLM (step 13)      (3 seeds)
    contsh  cont with the S vectors permuted across neurons, separately over the
          training and the held-out neurons (rng(seed), as step 13's shuffled
          clusters)                       (3 seeds)
  Seeding formula as before (rng(1000 fold + seed + 10 off), off m1 0, m2 / cont /
  contsh 1, m3 2): every uniform fit starts from the same weights as its balanced
  counterpart. Also contsh with balanced sampling (3 seeds; not in step 13), so the
  old cont has a matched shuffled control.
- `analyse` (task 4, both datasets): results/step17/*.csv. Old (balanced) and new
  (uniform) side by side: score, gain over no label, gain over the shuffled
  control, units improved, Wilcoxon signed-rank over units (Allen 46 mice;
  Bugeon 17 sessions, and 4 mice), and per true type.
"""
import os
import pickle
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step12_bugeon as s12
import step13_dynamics as s13
import step9_mlp as s9
from step3_linear import ROOT
from step8_medium import N_FOLDS, pick_sessions, shuffled_groups

warnings.filterwarnings("ignore")

WORK = ROOT / "data/step17"
OUT = ROOT / "results/step17"
N_WORKERS = int(os.environ.get("N_WORKERS", 4))
KS = s13.KS
N_SHUF = 5                     # ridge shuffled labels / clusters (steps 8, 12, 13)
N_SEEDS = {"m1": 3, "m2": 3, "m3": 5, "cont": 3, "contsh": 3}
SEED_OFF = {"m1": 0, "m2": 1, "m3": 2, "cont": 1, "contsh": 1}
UNIFORM_JOBS = ["m1", "m2", "m3", "cont", "contsh"]
BALANCED_EXTRA = ["contsh"]    # balanced fits added here (no step 13 counterpart)
TOL_UNIT = 1e-6                # task 1 / reproduction: max abs. difference in a unit score
TOL_REL = 1e-5                 # and max relative difference in a neuron's SSE
DSN = None
RIDGE_ONLY = sys.argv[3:4] == ["ridge"]   # `both analyse ridge`: task 2 tables before the MLP fits


def configure(ds):
    global DSN
    DSN = ds
    s13.configure(ds)          # step 13 constants and its data/step13/<ds> intermediates
    (WORK / ds).mkdir(parents=True, exist_ok=True)


def wd():
    return WORK / DSN


def stored():
    """Step 13 per-neuron table of this dataset (SSE of the step 11 / 12 / 13 models)."""
    ns = pd.read_csv(ROOT / "results/step13/neuron_scores.csv", low_memory=False)
    ns = ns[ns.dataset == DSN].copy()
    ns["session"] = ns.session.astype(str)
    return ns


def old_e_m3():
    """Steps 11 / 12 per-neuron SSE of ridge e and MLP m3 (balanced shuffled-label controls)."""
    if DSN == "bugeon":
        o = pd.read_csv(ROOT / "results/step12/neuron_scores_all_labels.csv")
    else:
        o = pd.read_csv(ROOT / "results/step11/neuron_scores_all_labels.csv").assign(session=lambda d: d.id)
    o["session"] = o.session.astype(str)
    return o[["session", "neuron", "sse_e", "sse_m3"]]


def compare(neu_rows, new, ref, copy):
    """Max abs. unit-score difference and max relative neuron-SSE difference."""
    u = pd.DataFrame(dict(u=neu_rows, a=np.asarray(new, float), b=np.asarray(ref, float),
                          c=np.asarray(copy, float))).groupby("u").sum()
    return dict(max_abs_unit_score_diff=float(np.abs(u.a / u.c - u.b / u.c).max()),
                max_rel_neuron_sse_diff=float(np.nanmax(np.abs(np.asarray(new) - np.asarray(ref)) / np.asarray(ref))),
                mean_score_new=float((1 - u.a / u.c).mean()), mean_score_ref=float((1 - u.b / u.c).mean()),
                n_neurons=len(new))


# ---------------------------------------------------------------- ridge (tasks 1, 2)
def fake_labels_allen(neu, k, seed):
    """Step 8 / 10 / 11 ridge e groups for fold k: training sessions in 4 random equal
    groups that each mix lines, then one random group per held-out session."""
    infos = pick_sessions()
    train = [dict(info=i) for i in infos if i["fold"] != k]
    rng = np.random.default_rng(seed)
    lab = shuffled_groups(train, rng)
    for i in infos:
        if i["fold"] == k:
            lab[i["id"]] = int(rng.integers(len(s13.TYPES)))
    return neu.id.map(lab).to_numpy()


def fake_labels(neu, k, seed):
    return s12.fake_labels(neu, seed, k) if DSN == "bugeon" else fake_labels_allen(neu, k, seed)


def test_sse(neu, held, models):
    """Per-neuron test SSE of held-out neurons. models: name -> function(rows) ->
    list of (mask over rows, (W, b)) assigning a model to each neuron."""
    out = []
    for s in neu[held].session.unique():
        X, Y, S = s13.test_data(s)
        rr = np.where((neu.session == s).to_numpy())[0]
        err = lambda Pr: ((Pr - Y) ** 2).sum(axis=(0, 2))
        cache = {}

        def sse(assign):
            o = np.full(len(rr), np.nan)
            for key, mask, (W, b) in assign:
                if key not in cache:
                    cache[key] = err(s12.predict(W, b, X, S))
                o[mask] = cache[key][mask]
            assert np.isfinite(o).all()
            return o

        r = dict(copy=err(np.repeat(X[:, :, -1:], s13.F, axis=2)))
        for name, f in models.items():
            r[name] = f(rr, sse)
        out.append(pd.DataFrame(dict(session=s, neuron=neu.neuron.to_numpy()[rr], **{f"sse_{m}": v for m, v in r.items()})))
    return pd.concat(out)


def by_label(lab, fits, fallback=None):
    """Model assignment: neuron i -> fits[lab[i]] (fallback if the group has no model)."""
    def f(rr, sse):
        L = lab[rr]
        return sse([((id(fits), c), L == c, fits[c][:2] if c in fits else fallback) for c in np.unique(L)])
    return f


def by_seed(fakes, fit_sets, fallback):
    """Mean over seeds of by_label(fake labels of seed, models of seed)."""
    def f(rr, sse):
        return np.mean([by_label(fk, ms, fallback)(rr, sse) for fk, ms in zip(fakes, fit_sets)], axis=0)
    return f


def ridge_fold(neu, G, cl, k):
    si, t_arr = neu.si.to_numpy(), neu.t.to_numpy()
    held = (neu.fold == k).to_numpy()
    tr = ~held
    nt = len(s13.TYPES)
    t0 = time.time()
    b = s12.fit_weighted(G, si, s12.balanced_weights(neu, tr))
    k1 = s12.fit_weighted(G, si, tr.astype(float))
    d = {c: s12.fit_weighted(G, si, (tr & (t_arr == c)).astype(float)) for c in range(nt)}
    fakes = [fake_labels(neu, k, seed) for seed in range(N_SHUF)]
    e_bal = [{g: s12.fit_weighted(G, si, s12.balanced_weights(neu, tr & (fk == g))) for g in range(nt)
              if (tr & (fk == g)).any()} for fk in fakes]
    e_eq = [{g: s12.fit_weighted(G, si, (tr & (fk == g)).astype(float)) for g in range(nt)
             if (tr & (fk == g)).any()} for fk in fakes]
    # k chosen on val (step 13: fit-part per-cluster models, equal weights, mean val score of training sessions)
    itr = np.where(tr)[0]
    cp = s13.val_copy_sse(G, itr)
    val_rows, cm = [], {}
    for kk in KS:
        lab = cl[k]["lab"]["km", kk]
        ms = s13.fit_clusters(G, si, neu, lab, tr)
        cm[kk] = ms
        sse = np.zeros(len(itr))
        for c, mod in ms.items():
            sel = lab[itr] == c
            sse[sel] = s13.val_sse(G, si, itr[sel], mod["Wf"], mod["bf"])
        val_rows.append(dict(fold=k, k=kk, val_score=s13.unit_val_score(neu, itr, sse, cp)))
    k_sel = max(val_rows, key=lambda r: r["val_score"])["k"]
    lab = cl[k]["lab"]["km", k_sel]
    sel = {c: (m["W"], m["b"]) for c, m in cm[k_sel].items()}
    kmbal = {c: (m["W"], m["b"]) for c, m in s13.fit_clusters(G, si, neu, lab, tr, balanced=True).items()}
    cfakes = [s13.fake_clusters(lab, held, seed) for seed in range(N_SHUF)]
    csh = [{c: (m["W"], m["b"]) for c, m in s13.fit_clusters(G, si, neu, fk, tr).items()} for fk in cfakes]
    one = lambda W_b: (lambda rr, sse: sse([((id(W_b),), np.ones(len(rr), bool), W_b[:2])]))
    models = {"b": one(b), "k1": one(k1), "d": by_label(t_arr, d), "e_bal": by_seed(fakes, e_bal, b[:2]),
              "e_eq": by_seed(fakes, e_eq, k1[:2]), "sel": by_label(lab, sel, b[:2]),
              "kmbal": by_label(lab, kmbal, b[:2]), "selsh": by_seed(cfakes, csh, b[:2])}
    out = test_sse(neu, held, models)
    out["fold"], out["k_sel"] = k, k_sel
    alphas = dict(fold=k, k_sel=k_sel, b=b[2], k1=k1[2], **{f"d_{s13.TYPES[c]}": m[2] for c, m in d.items()},
                  e_bal=";".join(f"{m[2]:g}" for ms in e_bal for m in ms.values()),
                  e_eq=";".join(f"{m[2]:g}" for ms in e_eq for m in ms.values()),
                  sel=";".join(f"{cm[k_sel][c]['alpha']:g}" for c in sorted(cm[k_sel])))
    print(f"{DSN} fold {k}: alpha b {b[2]:g}, k1 {k1[2]:g}; k chosen {k_sel} ({time.time() - t0:.0f} s)", flush=True)
    return out, pd.DataFrame(val_rows), alphas


def ridge_setup():
    neu = s13.neurons()
    G = s13.load_grams(neu)
    si = neu.si.to_numpy()
    neu["rows"] = G["f_n"][si] + G["v_n"][si]
    return neu, G


def ridge():
    neu, G = ridge_setup()
    cl = s13.load_clusters()
    for k in sorted(neu.fold.unique()):
        f = wd() / f"ridge_sse_fold{k}.csv"
        if f.exists():
            print(f"fold {k}: done, skip")
            continue
        out, vr, al = ridge_fold(neu, G, cl, k)
        vr.to_csv(wd() / f"val_k_fold{k}.csv", index=False, float_format="%.7g")
        pd.DataFrame([al]).to_csv(wd() / f"ridge_alphas_fold{k}.csv", index=False)
        out.to_csv(f.with_suffix(".tmp"), index=False, float_format="%.10g")
        f.with_suffix(".tmp").rename(f)
    ridge_check(neu)


def ridge_table():
    return pd.concat([pd.read_csv(wd() / f"ridge_sse_fold{k}.csv") for k in range(n_folds())]) \
        .astype({"session": str})


def n_folds():
    return 4 if DSN == "bugeon" else N_FOLDS


def ridge_check(neu):
    """Recomputed models that also exist in steps 11-13 must equal the stored ones."""
    r = ridge_table()
    st = stored().merge(old_e_m3(), on=["session", "neuron"], how="left", validate="1:1")
    m = st.merge(r, on=["session", "neuron"], how="inner", suffixes=("_old", ""), validate="1:1")
    assert len(m) == len(st) == len(neu), (len(m), len(st), len(neu))
    rows = []
    ck = pd.read_csv(ROOT / "results/step13/chosen_k.csv")
    ck = ck[(ck.dataset == DSN) & (ck.method == "km")].set_index("fold").k
    rows.append(dict(dataset=DSN, model="chosen k (k-means)", compared_with="step 13",
                     same=bool((m.groupby("fold").k_sel.first() == ck).all()),
                     detail=str(m.groupby("fold").k_sel.first().to_dict())))
    for new, old, src in [("b", "sse_r_none", "step 11/12 b (via step 13)"), ("k1", "sse_r_k1", "step 13 k1"),
                          ("d", "sse_r_true", "step 11/12 d (via step 13)"), ("sel", "sse_r_sel", "step 13 sel"),
                          ("selsh", "sse_r_selshuf", "step 13 selshuf"),
                          ("kmbal", None, "step 13 kmbal at chosen k"), ("e_bal", "sse_e", "step 11/12 e"),
                          ("copy", "sse_copy_old", "step 13 copy-last")]:
        ref = m[old] if old else m.apply(lambda x: x[f"sse_r_kmbal{int(x.k_sel)}"], axis=1)
        c = compare(m.session.to_numpy(), m[f"sse_{new}"], ref, m.sse_copy)
        rows.append(dict(dataset=DSN, model=new, compared_with=src,
                         same=c["max_abs_unit_score_diff"] < TOL_UNIT and c["max_rel_neuron_sse_diff"] < TOL_REL,
                         **c))
    rc = pd.DataFrame(rows)
    rc.to_csv(wd() / "ridge_reproduction.csv", index=False, float_format="%.6g")
    print(rc.to_string(index=False))
    if not rc.same.all():
        print("RIDGE REPRODUCTION FAILED", flush=True)
        sys.exit(1)


# ---------------------------------------------------------------- MLP (tasks 1, 3)
M3_LAB = {}


class UniformBugeon(s12.Sampler):
    """step12_bugeon.Sampler with one group: rows uniform over (neuron, window) of all
    the given neurons (step 16 Sampler(uniform=True))."""

    def __init__(self, rows, part, rng):
        self.rng, self.part = rng, part
        r = s12.NEU.iloc[rows]
        w = np.array([len(s12.SESS[si][part]) for si in r.si], float)
        self.by_type = {None: (r.si.to_numpy(), r.neuron.to_numpy(), r.index.to_numpy(), w / w.sum())}


class UniformAllen(s13.AllenSampler):
    """step 13 AllenSampler with one group: session in proportion to neurons x windows,
    then neuron and window uniform, i.e. rows uniform over (neuron, window)."""

    def __init__(self, sess_idx, part, rng):
        self.rng, self.part = rng, part
        ids = np.array(sess_idx)
        w = np.array([s9.SESS[i]["n"] * (s9.SESS[i][part][1] - s9.SESS[i][part][0]) for i in ids], float)
        self.lines, self.by_line = [None], {None: (ids, w / w.sum())}


def load_mlp():
    """step13_dynamics.load_mlp_data with the chosen k of this step's ridge phase (or
    step 13's stored one before it has run), plus the m3 labels of steps 9 / 12."""
    if DSN == "bugeon":
        s12.load_sess()
        s13.NEU = s12.NEU
    else:
        s9.load()
        s13.NEU = s13.neurons()
        assert [str(s["info"]["id"]) for s in s9.SESS] == list(s13.NEU.session.unique())
        s13.OFFS = np.cumsum([0] + [s["n"] for s in s9.SESS])[:-1]
        for j in s9.make_jobs():
            if j["kind"] == "m3":
                M3_LAB[j["fold"], j["seed"]] = np.array([j["labels"][i] for i in range(len(s9.SESS))])[s13.NEU.si]
    s13.T = s13.NEU.t.to_numpy()
    cl = s13.load_clusters()
    ck = pd.read_csv(ROOT / "results/step13/chosen_k.csv")
    ck = ck[(ck.dataset == DSN) & (ck.method == "km")].set_index("fold").k.to_dict()
    for k, C in cl.items():
        f = wd() / f"ridge_sse_fold{k}.csv"
        ks = int(pd.read_csv(f, usecols=["k_sel"]).k_sel.iloc[0]) if f.exists() else int(ck[k])
        s13.COND[k] = dict(k_sel=ks, lab_sel=C["lab"]["km", ks], Z=C["Z"]["full"])


def inputs(kind, fold, seed):
    """Per-neuron FiLM inputs (rows of NEU): labels, continuous vector, number of labels."""
    held = s13.NEU.fold.to_numpy() == fold
    nt = len(s13.TYPES)
    Z = s13.COND[fold]["Z"]
    if kind == "m1":
        return None, None, 0
    if kind == "m2":
        return s13.T, None, nt
    if kind == "m3":
        return (s12.fake_labels(s13.NEU, seed, fold) if DSN == "bugeon" else M3_LAB[fold, seed]), None, nt
    if kind == "cont":
        return None, Z, 0
    if kind == "contsh":
        rng = np.random.default_rng(seed)
        idx = np.arange(len(Z))
        for m in [~held, held]:
            idx[m] = rng.permutation(idx[m])
        return None, np.ascontiguousarray(Z[idx]), 0
    raise ValueError(kind)


def run_job(job):
    """step13_dynamics.run_job (same model, optimiser, epochs, early stopping, seeding
    formula), with balanced (as before) or uniform row sampling for training and val."""
    torch.set_num_threads(1)
    t0 = time.time()
    fold, kind, seed, uni = job["fold"], job["kind"], job["seed"], job["sampling"] == "uniform"
    rng = np.random.default_rng(1000 * fold + seed + SEED_OFF[kind] * 10)
    torch.manual_seed(int(rng.integers(2 ** 31)))
    lab, cont, n_lab = inputs(kind, fold, seed)
    model = s13.make_model(n_lab, cont)
    opt = torch.optim.Adam(model.parameters(), lr=s9.LR)
    NEU, T = s13.NEU, s13.T
    if DSN == "bugeon":
        tr = np.where(NEU.fold.to_numpy() != fold)[0]
        n_t = NEU.iloc[tr].t.nunique()
        n_val = s12.N_VAL
        if uni:
            smp, vs = UniformBugeon(tr, "fit", rng), UniformBugeon(tr, "val", np.random.default_rng(fold))
        else:
            smp, vs = s12.Sampler(tr, "fit", rng), s12.Sampler(tr, "val", np.random.default_rng(fold))
    else:
        train = [i for i, s in enumerate(s9.SESS) if s["info"]["fold"] != fold]
        n_t = len({s9.SESS[i]["line"] for i in train})
        n_val = s9.N_VAL
        if uni:
            smp, vs = UniformAllen(train, "tr", rng), UniformAllen(train, "va", np.random.default_rng(fold))
        else:
            smp, vs = s13.AllenSampler(train, "tr", rng), s13.AllenSampler(train, "va", np.random.default_rng(fold))
    per_draw = s9.BATCH // n_t * (n_t if uni else 1)      # same batch size as the balanced fits
    xv, yv, rv = vs.draw(n_val * (n_t if uni else 1))     # same total val size
    xv, yv = torch.from_numpy(xv), torch.from_numpy(yv)
    v_type = np.zeros(len(rv), int) if uni else T[rv]

    def val_loss():
        model.eval()
        with torch.no_grad():
            err = ((s13.call(model, xv, lab, cont, rv) - yv) ** 2).mean(1).numpy()
        model.train()
        return float(np.mean([err[v_type == t].mean() for t in np.unique(v_type)]))

    best, best_state, bad, hist = val_loss(), None, 0, []
    for ep in range(s9.MAX_EPOCHS):
        for _ in range(s9.EPOCH_BATCHES):
            x, y, r = smp.draw(per_draw)
            loss = ((s13.call(model, torch.from_numpy(x), lab, cont, r) - torch.from_numpy(y)) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        v = val_loss()
        hist.append(v)
        if v < best - 1e-5:
            best, best_state, bad = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= s9.PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    out = []
    for si in sorted(NEU[NEU.fold == fold].si.unique()):
        rows = np.where(NEU.si.to_numpy() == si)[0]
        out.append(pd.DataFrame(dict(session=NEU.session.to_numpy()[rows], neuron=NEU.neuron.to_numpy()[rows],
                                     sse=s13.forecast(model, si, lab, cont))))
    out = pd.concat(out)
    for c in ["seed", "kind", "sampling", "fold"]:
        out.insert(0, c, job[c])
    return dict(job=job, out=out, epochs=len(hist), best_val=best, hist=hist, secs=time.time() - t0,
                batch=len(x), n_val=len(rv))


def run_pool(jobs, sse_path, fits_path):
    """Runs jobs not yet in fits_path; appends each finished fit (resumable)."""
    have = set()
    if fits_path.exists():
        fd = pd.read_csv(fits_path)
        have = set(zip(fd.sampling, fd.kind, fd.fold, fd.seed))
    if sse_path.exists() and have:  # drop SSE rows of fits that never reached the fits file
        sd = pd.read_csv(sse_path)
        keep = [t in have for t in zip(sd.sampling, sd.kind, sd.fold, sd.seed)]
        if not all(keep):
            sd[keep].to_csv(sse_path, index=False, float_format="%.10g")
    elif sse_path.exists():
        sse_path.unlink()
    jobs = [j for j in jobs if (j["sampling"], j["kind"], j["fold"], j["seed"]) not in have]
    print(f"{DSN}: {len(jobs)} MLP fits to run ({len(have)} done) in {N_WORKERS} workers", flush=True)
    if not jobs:
        return
    with Pool(N_WORKERS) as pool:
        for i, r in enumerate(pool.imap_unordered(run_job, jobs)):
            j = r["job"]
            r["out"].to_csv(sse_path, mode="a", header=not sse_path.exists(), index=False, float_format="%.10g")
            pd.DataFrame([dict(**j, epochs=r["epochs"], best_val=r["best_val"], secs=r["secs"], batch=r["batch"],
                               n_val=r["n_val"], hist=";".join(f"{h:.6f}" for h in r["hist"]))]) \
                .to_csv(fits_path, mode="a", header=not fits_path.exists(), index=False)
            print(f"[{i + 1}/{len(jobs)}] {j['sampling']} {j['kind']} fold {j['fold']} seed {j['seed']}:"
                  f" {r['epochs']} epochs, best val {r['best_val']:.5f}, batch {r['batch']}, {r['secs']:.0f} s",
                  flush=True)


def check():
    """Task 1: fold 0 balanced 'none' (ridge b and MLP m1, 3 seeds) vs the stored scores."""
    neu, G = ridge_setup()
    st = stored()
    rows = []
    held = (neu.fold == 0).to_numpy()
    b = s12.fit_weighted(G, neu.si.to_numpy(), s12.balanced_weights(neu, ~held))
    one = lambda rr, sse: sse([(("b",), np.ones(len(rr), bool), b[:2])])
    r = test_sse(neu, held, {"b": one}).astype({"session": str})
    m = st.merge(r, on=["session", "neuron"], how="inner", suffixes=("_old", ""), validate="1:1")
    assert len(m) == held.sum()
    rows.append(dict(dataset=DSN, model="ridge b (balanced none)", fold=0, compared_with="step 13 sse_r_none",
                     alpha=b[2], **compare(m.session.to_numpy(), m.sse_b, m.sse_r_none, m.sse_copy)))
    rows.append(dict(dataset=DSN, model="copy-last", fold=0, compared_with="step 13 sse_copy",
                     **compare(m.session.to_numpy(), m.sse_copy, m.sse_copy_old, m.sse_copy)))
    # MLP m1, balanced, fold 0, 3 seeds
    load_mlp()
    jobs = [dict(sampling="balanced", kind="m1", fold=0, seed=s) for s in range(N_SEEDS["m1"])]
    run_pool(jobs, wd() / "check_mlp_sse.csv", wd() / "check_mlp_fits.csv")
    sd = pd.read_csv(wd() / "check_mlp_sse.csv").astype({"session": str})
    mean = sd.groupby(["session", "neuron"], sort=False).sse.agg(["mean", "size"]).reset_index()
    assert (mean["size"] == 3).all()
    m = st.merge(mean, on=["session", "neuron"], how="inner", validate="1:1")
    assert len(m) == held.sum()
    for ref, src in [("sse_m_none", "step 11/12 m1 (stored in step 13)"), ("sse_m_none_rerun", "step 13 fold-0 rerun")]:
        rows.append(dict(dataset=DSN, model="MLP m1 (balanced none), 3 seeds", fold=0, compared_with=src,
                         **compare(m.session.to_numpy(), m["mean"], m[ref], m.sse_copy)))
    fits = pd.read_csv(wd() / "check_mlp_fits.csv")
    ref_fits = pd.read_csv(ROOT / "results/step13/mlp_fits.csv")
    ref_fits = ref_fits[(ref_fits.dataset == DSN) & (ref_fits.kind == "m1") & (ref_fits.fold == 0)]
    fm = fits.merge(ref_fits, on=["fold", "kind", "seed"], suffixes=("", "_step13"))
    rows.append(dict(dataset=DSN, model="MLP m1 epochs / best val", fold=0, compared_with="step 13 mlp_fits.csv",
                     max_abs_unit_score_diff=float(np.abs(fm.best_val - fm.best_val_step13).max()),
                     detail=f"epochs {fm.epochs.tolist()} vs {fm.epochs_step13.tolist()}"))
    rc = pd.DataFrame(rows)
    rc["same"] = [(r.max_abs_unit_score_diff < TOL_UNIT and (pd.isna(r.max_rel_neuron_sse_diff)
                                                              or r.max_rel_neuron_sse_diff < TOL_REL))
                  for r in rc.itertuples()]
    rc.loc[rc.model.str.contains("epochs"), "same"] = bool((fm.epochs == fm.epochs_step13).all()
                                                           and (np.abs(fm.best_val - fm.best_val_step13) < 1e-4).all())
    rc.to_csv(wd() / "check.csv", index=False, float_format="%.6g")
    print(rc.to_string(index=False))
    if not rc.same.all():
        print("TASK 1 CHECK FAILED: stop", flush=True)
        sys.exit(1)
    print("TASK 1 CHECK PASSED", flush=True)


def mlp():
    load_mlp()
    folds = range(n_folds())
    jobs = [dict(sampling="uniform", kind=kd, fold=k, seed=s) for k in folds for kd in UNIFORM_JOBS
            for s in range(N_SEEDS[kd])]
    jobs += [dict(sampling="balanced", kind=kd, fold=k, seed=s) for k in folds for kd in BALANCED_EXTRA
             for s in range(N_SEEDS[kd])]
    # longest first (5-seed m3), balanced extras last
    jobs.sort(key=lambda j: (j["sampling"] == "balanced", j["kind"] != "m3"))
    run_pool(jobs, wd() / "mlp_sse.csv", wd() / "mlp_fits.csv")


# ---------------------------------------------------------------- analyse (task 4)
# (family, comparison name, old a, old b, new a, new b)
VARIANTS = {
    "ridge": {"none": ("r_b", "r_k1"), "true label": ("r_d", "r_d"), "shuffled label": ("r_e_bal", "r_e_eq"),
              "activity clusters": ("r_sel", "r_sel"), "shuffled clusters": ("r_selsh", "r_selsh"),
              "activity clusters, balanced in cluster": ("r_kmbal", None)},
    "MLP": {"none": ("m_m1_bal", "m_m1_uni"), "true label": ("m_m2_bal", "m_m2_uni"),
            "shuffled label": ("m_m3_bal", "m_m3_uni"), "activity features": ("m_cont_bal", "m_cont_uni"),
            "shuffled features": ("m_contsh_bal", "m_contsh_uni"), "shuffled clusters (step 13)": ("m_clsh_bal", None)},
}
COMPARISONS = [  # (family, a, b, what)
    ("ridge", "true label", "none", "gain over no label"),
    ("ridge", "shuffled label", "none", "gain over no label"),
    ("ridge", "true label", "shuffled label", "gain over shuffled control"),
    ("ridge", "activity clusters", "none", "gain over no label"),
    ("ridge", "shuffled clusters", "none", "gain over no label"),
    ("ridge", "activity clusters", "shuffled clusters", "gain over shuffled control"),
    ("ridge", "activity clusters", "true label", "clusters vs true label"),
    ("MLP", "true label", "none", "gain over no label"),
    ("MLP", "shuffled label", "none", "gain over no label"),
    ("MLP", "true label", "shuffled label", "gain over shuffled control"),
    ("MLP", "activity features", "none", "gain over no label"),
    ("MLP", "shuffled features", "none", "gain over no label"),
    ("MLP", "activity features", "shuffled features", "gain over shuffled control"),
    ("MLP", "activity features", "true label", "features vs true label"),
]


def dataset_table(ds):
    """Per-neuron SSE of every old and new variant (rows in step 13 order)."""
    configure(ds)
    st = stored()
    ns = st[["dataset", "session", "mouse", "fold", "neuron", "type", "sse_copy", "sse_r_none", "sse_r_true",
             "sse_r_sel", "sse_r_selshuf", "sse_m_none", "sse_m_true", "sse_m_cont", "sse_m_clsh", "k_sel"]].copy()
    ns = ns.merge(old_e_m3(), on=["session", "neuron"], how="left", validate="1:1")
    r = ridge_table()
    ns = ns.merge(r.drop(columns=["fold", "k_sel"]), on=["session", "neuron"], how="left", suffixes=("", "_new"),
                  validate="1:1")
    if RIDGE_ONLY or not (wd() / "mlp_fits.csv").exists():   # ridge only (task 2, before the MLP fits)
        sd, fits = pd.DataFrame(columns=["sampling", "kind"]), pd.DataFrame()
    else:
        sd = pd.read_csv(wd() / "mlp_sse.csv").astype({"session": str})
        fits = pd.read_csv(wd() / "mlp_fits.csv")
    for (smp, kind), g in sd.groupby(["sampling", "kind"]):
        n = N_SEEDS[kind]
        cnt = g.groupby(["session", "neuron"]).size()
        assert (cnt == n).all() and len(cnt) == len(ns), (smp, kind, cnt.min(), len(cnt))
        m = g.groupby(["session", "neuron"]).sse.mean().rename(f"sse_m_{kind}_{smp[:3]}").reset_index()
        ns = ns.merge(m, on=["session", "neuron"], how="left", validate="1:1")
    ns = ns.rename(columns={"sse_r_none": "sse_r_b_old", "sse_r_true": "sse_r_d_old", "sse_r_sel": "sse_r_sel_old",
                            "sse_r_selshuf": "sse_r_selsh_old", "sse_e": "sse_r_e_bal_old",
                            "sse_m_none": "sse_m_m1_bal", "sse_m_true": "sse_m_m2_bal", "sse_m_cont": "sse_m_cont_bal",
                            "sse_m_clsh": "sse_m_clsh_bal", "sse_m3": "sse_m_m3_bal"})
    for c in ["b", "k1", "d", "e_bal", "e_eq", "sel", "selsh", "kmbal"]:
        ns = ns.rename(columns={f"sse_{c}": f"sse_r_{c}"})
    return ns, fits.assign(dataset=ds)


def unit_scores(ns, by):
    g = ns.groupby(by, sort=False)
    cols = [c for c in ns.columns if c.startswith("sse_") and c != "sse_copy" and not c.endswith("_old")
            and c != "sse_copy_new"]
    cp = g.sse_copy.sum()
    u = pd.DataFrame({c[4:]: 1 - g[c].sum() / cp for c in cols})
    u["n_neurons"] = g.size()
    u["mouse"] = g.mouse.first()
    return u


def gain_rows(U, ds, level, typ="all"):
    rows = []
    for fam, a, b, what in COMPARISONS:
        for smp, j in [("balanced (old)", 0), ("uniform (new)", 1)]:
            ca, cb = VARIANTS[fam][a][j], VARIANTS[fam][b][j]
            if ca is None or cb is None or ca not in U or cb not in U:
                continue
            w = s12.wil(U[ca], U[cb])
            rows.append(dict(dataset=ds, unit=level, type=typ, family=fam, a=a, b=b, what=what, sampling=smp,
                             col_a=ca, col_b=cb, score_a=U[ca].mean(), score_b=U[cb].mean(),
                             gain=(U[ca] - U[cb]).mean(), gain_sem=(U[ca] - U[cb]).std(ddof=1) / np.sqrt(len(U)),
                             units_up=w["a_beats_b"], n_units=w["n"], median_gain=w["median_diff"], p=w["p"]))
        # did the gain change? paired over units: (new gain) - (old gain)
        oa, ob = VARIANTS[fam][a][0], VARIANTS[fam][b][0]
        na, nb = VARIANTS[fam][a][1], VARIANTS[fam][b][1]
        if None not in (oa, ob, na, nb) and all(c in U for c in (oa, ob, na, nb)):
            gn, go = U[na] - U[nb], U[oa] - U[ob]
            w = s12.wil(gn, go)
            rows.append(dict(dataset=ds, unit=level, type=typ, family=fam, a=a, b=b, what=what,
                             sampling="new - old gain", col_a=f"{na}-{nb}", col_b=f"{oa}-{ob}", gain=(gn - go).mean(),
                             gain_sem=(gn - go).std(ddof=1) / np.sqrt(len(U)), units_up=w["a_beats_b"],
                             n_units=w["n"], median_gain=w["median_diff"], p=w["p"]))
    return rows


def analyse():
    OUT.mkdir(parents=True, exist_ok=True)
    tabs, fits, units, gains, per_unit = [], [], [], [], []
    for ds in ["bugeon", "allen"]:
        if not (WORK / ds / "ridge_sse_fold0.csv").exists():
            print(f"{ds}: no ridge fits, skipped")
            continue
        ns, f = dataset_table(ds)
        tabs.append(ns)
        fits.append(f)
        levels = [("session", "session"), ("mouse", "mouse")] if ds == "bugeon" else [("mouse", "session")]
        for level, by in levels:
            U = unit_scores(ns, by)
            units.append(U.reset_index(names="unit").assign(dataset=ds, level=level))
            gains += gain_rows(U, ds, level)
            for t in s13.TYPES:
                sub = ns[ns.type == t]
                if level == "mouse" and ds == "bugeon":
                    continue
                gains += gain_rows(unit_scores(sub, by), ds, level, t)
    ns = pd.concat(tabs, ignore_index=True)
    keep = [c for c in ns.columns if not c.endswith("_old") and c != "sse_copy_new"]
    ns[keep].to_csv(OUT / "neuron_sse.csv", index=False, float_format="%.8g")
    pd.concat(units, ignore_index=True).to_csv(OUT / "unit_scores.csv", index=False, float_format="%.6g")
    g = pd.DataFrame(gains)
    g.to_csv(OUT / "gains.csv", index=False, float_format="%.5g")
    fits = pd.concat(fits, ignore_index=True)
    if len(fits):
        fits.to_csv(OUT / "mlp_fits.csv", index=False, float_format="%.6g")
    # val score per k (k choice, recomputed) of both datasets
    vk = []
    for ds in ["bugeon", "allen"]:
        configure(ds)
        vk += [pd.read_csv(wd() / f"val_k_fold{k}.csv").assign(dataset=ds) for k in range(n_folds())]
    pd.concat(vk).to_csv(OUT / "val_k.csv", index=False, float_format="%.7g")
    # side-by-side summary (all types; Allen mice, Bugeon sessions and mice)
    side = []
    for (ds, unit, fam, a, b, what), d in g[g.type == "all"].groupby(["dataset", "unit", "family", "a", "b", "what"],
                                                                      sort=False):
        r = dict(dataset=ds, unit=unit, family=fam, comparison=f"{a} vs {b}", what=what)
        for smp, tag in [("balanced (old)", "old"), ("uniform (new)", "new"), ("new - old gain", "change")]:
            x = d[d.sampling == smp]
            if len(x):
                x = x.iloc[0]
                r.update({f"{tag}_gain": x.gain, f"{tag}_up": f"{x.units_up}/{x.n_units}", f"{tag}_p": x.p})
                if tag != "change":
                    r[f"{tag}_score_a"], r[f"{tag}_score_b"] = x.score_a, x.score_b
        side.append(r)
    side = pd.DataFrame(side)
    side.to_csv(OUT / "side_by_side.csv", index=False, float_format="%.5g")
    # per-type side by side
    tt = []
    for (ds, unit, t, fam, a, b), d in g[(g.type != "all")].groupby(["dataset", "unit", "type", "family", "a", "b"],
                                                                    sort=False):
        r = dict(dataset=ds, unit=unit, type=t, family=fam, comparison=f"{a} vs {b}",
                 n_neurons=int((ns[(ns.dataset == ds)].type == t).sum()))
        for smp, tag in [("balanced (old)", "old"), ("uniform (new)", "new"), ("new - old gain", "change")]:
            x = d[d.sampling == smp]
            if len(x):
                x = x.iloc[0]
                r.update({f"{tag}_gain": x.gain, f"{tag}_up": f"{x.units_up}/{x.n_units}", f"{tag}_p": x.p})
        tt.append(r)
    pd.DataFrame(tt).to_csv(OUT / "type_side_by_side.csv", index=False, float_format="%.5g")
    # Bugeon per-mouse gains (4 mice: signs)
    U = pd.concat(units, ignore_index=True)
    pm = []
    for _, u in U[(U.dataset == "bugeon") & (U.level == "mouse")].iterrows():
        for fam, a, b, what in COMPARISONS:
            for smp, j in [("old", 0), ("new", 1)]:
                ca, cb = VARIANTS[fam][a][j], VARIANTS[fam][b][j]
                if ca and cb and ca in u and cb in u:
                    pm.append(dict(mouse=u.unit, family=fam, comparison=f"{a} vs {b}", sampling=smp,
                                   gain=u[ca] - u[cb]))
    pd.DataFrame(pm).to_csv(OUT / "bugeon_per_mouse.csv", index=False, float_format="%.5g")
    # reproduction / check tables of tasks 1 and 2
    pd.concat([pd.read_csv(WORK / ds / "check.csv") for ds in ["bugeon", "allen"] if (WORK / ds / "check.csv").exists()]) \
        .to_csv(OUT / "task1_check.csv", index=False, float_format="%.6g")
    pd.concat([pd.read_csv(WORK / ds / "ridge_reproduction.csv") for ds in ["bugeon", "allen"]
               if (WORK / ds / "ridge_reproduction.csv").exists()]) \
        .to_csv(OUT / "ridge_reproduction.csv", index=False, float_format="%.6g")
    al = []
    for ds in ["bugeon", "allen"]:
        configure(ds)
        al += [pd.read_csv(wd() / f"ridge_alphas_fold{k}.csv").assign(dataset=ds) for k in range(n_folds())]
    pd.concat(al).to_csv(OUT / "ridge_alphas.csv", index=False)
    pd.set_option("display.width", 250)
    print(side.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


# ---------------------------------------------------------------- main
def main():
    ds, phase = sys.argv[1], sys.argv[2]
    if ds == "both":
        assert phase == "analyse"
        return analyse()
    configure(ds)
    t0 = time.time()
    {"check": check, "ridge": ridge, "mlp": mlp}[phase]()
    print(f"{ds} phase {phase} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
