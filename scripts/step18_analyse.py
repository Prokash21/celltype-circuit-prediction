"""Step 18 analysis (task 4): `python scripts/step18_learned.py both analyse`.

Reads data/step18/<dataset>/{copy.csv, sse.csv, fits.csv, emb/*.npz} and writes
results/step18/*.csv:
- neuron_sse.csv      per neuron: copy-last SSE and the test SSE (mean over 3 seeds)
                      of every variant x history length; step 17 references
- unit_scores.csv     score per unit (Bugeon sessions and mice, Allen mice)
- gains.csv           every comparison, all neurons, Allen Cux2 only, and per true
                      type: gain, sem, units up, two-sided Wilcoxon over units
- history.csv         gain over none vs history length, per variant
- probe.csv           linear probe of cell type from the features (held-out mice)
- fits.csv            epochs, best val loss, runtime per fit
Units and tests as step 17: unit score = 1 - sum SSE / sum SSE_copylast over the
unit's neurons; Allen 46 mice (one session each), Bugeon 17 sessions and 4 mice.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step12_bugeon as s12
import step13_dynamics as s13
import step18_learned as s18
from step3_linear import ROOT

OUT = ROOT / "results/step18"
HTAG = {"3 min": "h3", "10 min": "h10", "30 min": "h30", "full": "full"}
NAMES = {"none": "none", "hand": "hand (step 13 S)", "learned": "learned", "learned_other": "learned, other neuron",
         "hand_learned": "hand + learned", "m1_s17": "none, step 17 (row-uniform)",
         "cont_s17": "hand, step 17 (row-uniform)"}
COMPARISONS = [  # (a, b, what)
    ("hand", "none", "gain over no feature"),
    ("learned", "none", "gain over no feature"),
    ("learned_other", "none", "gain over no feature"),
    ("hand_learned", "none", "gain over no feature"),
    ("learned", "hand", "learned vs hand"),
    ("learned", "learned_other", "learned vs control"),
    ("hand_learned", "hand", "adding learned to hand"),
    ("hand_learned", "learned", "adding hand to learned"),
    ("none", "m1_s17", "neuron-batched vs row-uniform sampling"),
    ("hand", "cont_s17", "neuron-batched vs row-uniform sampling"),
]


def dataset_table(ds):
    s18.configure(ds)
    neu = s13.neurons()
    ns = neu[["session", "mouse", "fold", "neuron", "type"]].copy()
    ns.insert(0, "dataset", ds)
    ns = ns.merge(pd.read_csv(s18.wd() / "copy.csv").astype({"session": str}), on=["session", "neuron"],
                  how="left", validate="1:1")
    sd = pd.read_csv(s18.wd() / "sse.csv").astype({"session": str})
    for (v, h), g in sd.groupby(["variant", "history"]):
        cnt = g.groupby(["session", "neuron"]).size()
        assert (cnt == s18.N_SEEDS).all(), (ds, v, h, cnt.min())
        m = g.groupby(["session", "neuron"]).sse.mean().rename(f"sse_{v}_{HTAG[h]}").reset_index()
        ns = ns.merge(m, on=["session", "neuron"], how="left", validate="1:1")
    for h in HTAG.values():   # no history in the "none" model
        ns[f"sse_none_{h}"] = ns["sse_none_full"]
    s17 = pd.read_csv(ROOT / "results/step17/neuron_sse.csv", low_memory=False)
    s17 = s17[s17.dataset == ds].astype({"session": str})[["session", "neuron", "sse_copy", "sse_m_m1_uni",
                                                           "sse_m_cont_uni"]]
    ns = ns.merge(s17.rename(columns={"sse_copy": "sse_copy_s17", "sse_m_m1_uni": "sse_m1_s17_full",
                                      "sse_m_cont_uni": "sse_cont_s17_full"}),
                  on=["session", "neuron"], how="left", validate="1:1")
    assert (np.abs(ns.sse_copy - ns.sse_copy_s17) / ns.sse_copy_s17).max() < 1e-5
    fits = pd.read_csv(s18.wd() / "fits.csv").assign(dataset=ds)
    return ns.drop(columns=["sse_copy_s17"]), fits


def unit_scores(ns, by):
    g = ns.groupby(by, sort=False)
    cols = [c for c in ns.columns if c.startswith("sse_") and c != "sse_copy"]
    cp = g.sse_copy.sum()
    u = pd.DataFrame({c[4:]: 1 - g[c].sum(min_count=1) / cp for c in cols})
    # a history length is scored only where every neuron of the unit has it
    for c in cols:
        u.loc[g[c].apply(lambda x: x.isna().any()), c[4:]] = np.nan
    u["n_neurons"] = g.size()
    u["mouse"] = g.mouse.first()
    return u


def gain_rows(U, ds, level, subset, h="full"):
    rows = []
    for a, b, what in COMPARISONS:
        ca, cb = f"{a}_{h}", f"{b}_{h}"
        if ca not in U or cb not in U:
            continue
        ok = U[ca].notna() & U[cb].notna()
        if ok.sum() < 2:
            continue
        x, y = U.loc[ok, ca], U.loc[ok, cb]
        w = s12.wil(x, y)
        rows.append(dict(dataset=ds, unit=level, subset=subset, history=h, a=a, b=b, what=what, score_a=x.mean(),
                         score_b=y.mean(), gain=(x - y).mean(), gain_sem=(x - y).std(ddof=1) / np.sqrt(len(x)),
                         units_up=w["a_beats_b"], n_units=w["n"], median_gain=w["median_diff"], p=w["p"]))
    return rows


def probe(ds):
    """Linear probe (multinomial logistic regression, balanced class weights) of the
    true type from per-neuron features: trained on the training mice of a fold,
    tested on its held-out mouse / mice. C chosen by inner cross-validation over the
    training mice (balanced accuracy). Analysis only: the forecasting models never
    see the labels."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, f1_score
    from sklearn.model_selection import GroupKFold
    s18.configure(ds)
    neu = s13.neurons()
    hand = __import__("pickle").load(open(s18.wd() / "hand.pkl", "rb"))["Z"]
    y_all, mouse, fold = neu.type.to_numpy(), neu.mouse.to_numpy(), neu.fold.to_numpy()
    tasks = [("all types", np.ones(len(neu), bool))]
    if ds == "bugeon":
        tasks.append(("inhibitory only (5 types)", y_all != "EC"))
    rows, preds = [], []
    for k in range(s18.n_folds()):
        for seed in range(s18.N_SEEDS):
            feats = {}
            f = s18.wd() / "emb" / f"learned_f{k}_s{seed}.npz"
            if f.exists():
                feats["learned (16)"] = np.load(f)["learned"]
            f = s18.wd() / "emb" / f"hand_learned_f{k}_s{seed}.npz"
            if f.exists():
                feats["learned part of hand + learned (16)"] = np.load(f)["learned"]
            f = s18.wd() / "emb" / f"hand_f{k}_s{seed}.npz"
            if f.exists():
                feats["hand, after the 16-dim layer"] = np.load(f)["hand16"]
            if seed == 0:
                feats["hand S vector (all features)"] = hand[k]["full"]
            for task, sel in tasks:
                tr, te = sel & (fold != k), sel & (fold == k)
                for name, X in feats.items():
                    mu, sd = X[tr].mean(0), X[tr].std(0)
                    sd[sd == 0] = 1
                    Xs = (X - mu) / sd
                    n_in = min(5, len(np.unique(mouse[tr])))
                    best, bestC = -1, None
                    for C in [0.01, 0.1, 1.0, 10.0]:
                        sc = []
                        for a, b in GroupKFold(n_in).split(Xs[tr], y_all[tr], mouse[tr]):
                            m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
                            m.fit(Xs[tr][a], y_all[tr][a])
                            sc.append(balanced_accuracy_score(y_all[tr][b], m.predict(Xs[tr][b])))
                        if np.mean(sc) > best:
                            best, bestC = np.mean(sc), C
                    m = LogisticRegression(C=bestC, class_weight="balanced", max_iter=3000).fit(Xs[tr], y_all[tr])
                    p = m.predict(Xs[te])
                    preds.append(pd.DataFrame(dict(dataset=ds, task=task, features=name, fold=k, seed=seed,
                                                   session=neu.session.to_numpy()[te], neuron=neu.neuron.to_numpy()[te],
                                                   true=y_all[te], pred=p)))
                    rows.append(dict(dataset=ds, task=task, features=name, fold=k, seed=seed, C=bestC, inner_bacc=best))
    P = pd.concat(preds)
    out = []
    for (task, name, seed), g in P.groupby(["task", "features", "seed"]):
        classes = sorted(g.true.unique())
        out.append(dict(dataset=ds, task=task, features=name, seed=seed, n_neurons=len(g),
                        balanced_accuracy=balanced_accuracy_score(g.true, g.pred),
                        macro_f1=f1_score(g.true, g.pred, average="macro"), chance=1 / len(classes),
                        **{f"recall {c}": float((g[g.true == c].pred == c).mean()) for c in classes}))
    return pd.DataFrame(out), pd.DataFrame(rows)


def analyse():
    OUT.mkdir(parents=True, exist_ok=True)
    tabs, fits, units, gains, hist, probes, probe_c = [], [], [], [], [], [], []
    for ds in ["bugeon", "allen"]:
        if not (s18.WORK / ds / "fits.csv").exists():
            print(f"{ds}: no fits, skipped")
            continue
        ns, f = dataset_table(ds)
        done = set(f.fold)
        if len(done) < s18.n_folds() or len(f) < s18.n_folds() * len(s18.VARIANTS) * s18.N_SEEDS:
            print(f"{ds}: folds {sorted(done)} only ({len(f)} fits); scoring the finished folds")
            ns = ns[ns.fold.isin(done)]
        tabs.append(ns)
        fits.append(f)
        levels = [("session", "session", "all"), ("mouse", "mouse", "all")] if ds == "bugeon" else \
            [("mouse", "session", "all"), ("mouse", "session", "Cux2")]
        for level, by, subset in levels:
            sub = ns if subset == "all" else ns[ns.type == subset]
            U = unit_scores(sub, by)
            units.append(U.reset_index(names="unit").assign(dataset=ds, level=level, subset=subset))
            for h in HTAG.values():
                gains += gain_rows(U, ds, level, subset, h)
            for v in ["hand", "learned", "learned_other", "hand_learned"]:
                for h, ht in HTAG.items():
                    c = f"{v}_{ht}"
                    if c not in U:
                        continue
                    ok = U[c].notna()
                    g = U.loc[ok, c] - U.loc[ok, "none_full"]
                    gf = U.loc[ok, c] - U.loc[ok, f"{v}_full"]
                    hist.append(dict(dataset=ds, unit=level, subset=subset, variant=v, history=h, n_units=int(ok.sum()),
                                     gain_mean=g.mean(), gain_sem=g.std(ddof=1) / np.sqrt(len(g)),
                                     units_up=int((g > 0).sum()), p_vs_none=s12.wil(U.loc[ok, c], U.loc[ok, "none_full"])["p"],
                                     vs_full_mean=gf.mean(),
                                     p_vs_full=s12.wil(U.loc[ok, c], U.loc[ok, f"{v}_full"])["p"] if ht != "full" else np.nan))
            if subset == "all" and not (ds == "bugeon" and level == "mouse"):   # per true type
                for t in s13.TYPES:
                    sub = ns[ns.type == t]
                    if len(sub) == 0 or (ds == "allen" and t == "Cux2"):
                        continue
                    gains += gain_rows(unit_scores(sub, by), ds, level, f"type {t}")
        if (s18.WORK / ds / "emb").exists() and any((s18.WORK / ds / "emb").iterdir()):
            p, c = probe(ds)
            probes.append(p)
            probe_c.append(c)
    ns = pd.concat(tabs, ignore_index=True)
    ns.to_csv(OUT / "neuron_sse.csv", index=False, float_format="%.8g")
    pd.concat(units, ignore_index=True).to_csv(OUT / "unit_scores.csv", index=False, float_format="%.6g")
    g = pd.DataFrame(gains)
    g.to_csv(OUT / "gains.csv", index=False, float_format="%.5g")
    pd.DataFrame(hist).to_csv(OUT / "history.csv", index=False, float_format="%.5g")
    pd.concat(fits, ignore_index=True).to_csv(OUT / "fits.csv", index=False, float_format="%.6g")
    if probes:
        pr = pd.concat(probes, ignore_index=True)
        pr.to_csv(OUT / "probe.csv", index=False, float_format="%.4g")
        pd.concat(probe_c, ignore_index=True).to_csv(OUT / "probe_inner_cv.csv", index=False, float_format="%.4g")
        print(pr.groupby(["dataset", "task", "features"])[["balanced_accuracy", "macro_f1", "chance"]].mean()
              .to_string(float_format=lambda v: f"{v:.3f}"))
    pd.set_option("display.width", 250)
    show = g[(g.history == "full") & g.subset.isin(["all", "Cux2"])]
    print(show[["dataset", "unit", "subset", "a", "b", "score_a", "score_b", "gain", "units_up", "n_units", "p"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(pd.DataFrame(hist).query("subset == 'all'")[["dataset", "unit", "variant", "history", "n_units", "gain_mean",
                                                       "units_up", "p_vs_none", "vs_full_mean"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4g}"))
