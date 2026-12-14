"""Step 18: learned neuron features in place of hand-made ones (calcium only).

Step 13 / 17: a hand-made summary of a neuron's own activity (the S vector, 37 / 39
features) fed to the forecaster through FiLM beats the genetic label, also with
uniform row sampling. Here the summary is learned: a small history encoder reads
chunks of the neuron's own earlier activity plus the stimulus channels the
forecaster uses, and is trained jointly with the forecaster on the forecasting
loss. No cell type label is used anywhere in training or model selection.

Data, folds, windows, inputs and forecaster are those of step 17 (uniform):
Allen Visual Coding 2P (46 VISp mice, 4 Cre lines, 5 leave-mice-out folds, 10 Hz,
past 30 -> next 10 bins) and Bugeon et al. 2022 (17 sessions of 4 mice, leave one
mouse out, 4.3 Hz, past 13 -> next 4 frames, 6 types). No Neuropixels.

Model: step 9 / 12 / 13 MLP forecaster (2 x 256 hidden) with zero-initialised FiLM
(step 13 CondMixin). Variants (FiLM input):
  none           no FiLM (step 17 m1)
  hand           step 13 standardised S vector of the train part -> linear -> 16 (step 17 cont)
  learned        history encoder -> 16
  learned_other  the same encoder fed another neuron's history (control): a fixed
                 random single-cycle permutation of the neurons inside each session
                 (rng(seed)), so the history keeps the session, its stimulus and its
                 brain state but is not the neuron's own
  hand_learned   both, concatenated (32 -> FiLM), as step 13 contT
History encoder: input chunk (1 + n_stim channels: the neuron's z trace and the
forecaster's stimulus features) of L bins; Conv1d(k 5) x 3 (dilation 1, 2, 4, ENC_H
channels, ReLU); average over time and over the chunks; linear -> 16.

Sampling (uniform over (neuron, window) in expectation, batched by neuron): every
batch draws NB neurons of the training mice with probability proportional to
their number of fit windows (with replacement) and W fit windows uniformly for
each, so each (neuron, window) row has the same expected count (NB x W = 1024
rows; step 17: 1024 Allen, 1020 Bugeon). The row draws come from one rng and the
history draws from a second rng, both seeded by (fold, seed) only, so every
variant sees exactly the same batches; and the forecaster is built first from the
same torch seed, so every variant starts from the same forecaster weights.
Seeds 0-2, seeding formula of step 17 with one offset (1) for all variants.

No leakage:
- Training: a neuron draw gets K history chunks from the fit part of its own
  recording (Bugeon: inside one block's fit part), none of which comes within GUARD
  bins (~10 s) of any of its W windows (input or target). The control uses the
  same time positions on the other neuron, so it never sees the target times either.
- Val (early stopping): rows from the val part (last 10% of the train part) of
  the training mice, uniform, the same total size as step 17 (Allen 80,000,
  Bugeon 120,000), mean loss over rows; their history chunks come from the fit
  part only (fixed draw), so a val target is never in the history.
- Test (held-out mice): history = the train part (first 80%) of the neuron's own
  recording only, cut into consecutive chunks; test targets are in the last 20%.
  History lengths 3, 10, 30 min and full (first N minutes of the train part; Bugeon:
  the first part of every block in proportion to its length, >= 128 frames, as
  step 13), without retraining; a length is scored only for sessions whose train
  part is at least that long. The hand variant gets the S vector of the same span.
- The hand variant's S vector of a training neuron spans its whole train part
  (the step 13 definition, kept unchanged), which contains its training targets;
  the learned variants never see their training targets.

Run `python scripts/step18_learned.py <dataset> <phase>`:
  prep   copy-last SSE per neuron and hand-made features at 3 / 10 / 30 min and the
         full train part, standardised per fold with step 13's training-neuron
         mean / sd (checked against step 13's stored ones). Needs step 13 `prep`,
         `features`, `cluster` (and step 11 `extract` for Allen).
  fit [folds]  model fits (resumable: one appended row per finished fit).
  then `python scripts/step18_learned.py both analyse` (results/step18/*.csv) and
  scripts/step18_plots.py.
Intermediate files: data/step18/<dataset>/ (not committed).

Ideas from other work (no code copied): NeuPRINT (Mi et al. 2023) and NuCLR (Arora
et al. 2025) learn a per-neuron representation from the neuron's own activity and
read cell type from it with a linear probe; POCO's zero-initialised FiLM (via step 9).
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
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step12_bugeon as s12
import step13_dynamics as s13
import step9_mlp as s9
from step3_linear import ROOT
from step8_medium import NPZ

warnings.filterwarnings("ignore")

WORK = ROOT / "data/step18"
OUT = ROOT / "results/step18"
N_WORKERS = int(os.environ.get("N_WORKERS", 4))
VARIANTS = ["none", "hand", "learned", "learned_other", "hand_learned"]
ENC_VARIANTS = ["learned", "learned_other", "hand_learned"]
HAND_VARIANTS = ["hand", "hand_learned"]
N_SEEDS = 3
SEED_OFF = 1                     # step 17 formula rng(1000 fold + seed + 10 off); one off for all variants
NB, W = 64, 16                   # neurons per batch x windows per neuron = 1024 rows
K = 16                           # history chunks per neuron draw (training and val)
ENC_H = int(os.environ.get("ENC_H", 16))   # encoder channels
HISTS = [("3 min", 3.0), ("10 min", 10.0), ("30 min", 30.0), ("full", None)]
N_VAL_ROWS = {"bugeon": 120000, "allen": 80000}           # step 17 uniform val size
CHUNK = {"bugeon": 48, "allen": 64}                      # L: 11.2 s / 6.4 s
GUARD = {"bugeon": 43, "allen": 100}                     # ~10 s
DSN = None
D, HAND, OTHER = [], {}, {}
NEU = OFFS = None


def configure(ds):
    global DSN
    DSN = ds
    s13.configure(ds)
    (WORK / ds / "emb").mkdir(parents=True, exist_ok=True)


def wd():
    return WORK / DSN


def n_folds():
    return 4 if DSN == "bugeon" else 5


# ---------------------------------------------------------------- data
def load():
    """Per session: z (n, T) train part, stimulus (C, T), fit / val window starts,
    train-part regions (Bugeon: one per block) and fit-part regions, sampling rate."""
    global NEU, OFFS
    D.clear()
    if DSN == "bugeon":
        s12.load_sess()
        NEU = s12.NEU
        for si, s in enumerate(NEU.session.unique()):
            z = np.load(s12.WORK / f"{s}.npz")
            ss = s12.SESS[si]
            blk = z["blk"]
            regs, fregs = [], []
            for b in np.unique(blk):
                idx = np.where(blk == b)[0]
                a, e = int(idx[0]), int(idx[-1]) + 1
                assert (idx == np.arange(a, e)).all()
                f = ss["fit"][(ss["fit"] >= a) & (ss["fit"] < e)]
                regs.append((a, e))
                fregs.append((a, int(f.max()) + s12.FUTURE))
            D.append(dict(Z=ss["Ztr"], S=ss["Str"], fit=ss["fit"], val=ss["val"], regions=regs, fit_regions=fregs,
                          hz=float(z["hz"]), n=ss["Ztr"].shape[0]))
    else:
        s9.load()
        NEU = s13.neurons()
        assert [str(s["info"]["id"]) for s in s9.SESS] == list(NEU.session.unique())
        for s in s9.SESS:
            T = s["ztr"].shape[1]
            fr = float(np.load(NPZ / f"{s['info']['id']}.npz")["fr"])
            D.append(dict(Z=s["ztr"], S=s["Str"], fit=np.arange(*s["tr"]), val=np.arange(*s["va"]),
                          regions=[(0, T)], fit_regions=[(0, s["n_fit"])], hz=fr / 3, n=s["n"]))
    OFFS = np.array([np.where(NEU.si.to_numpy() == si)[0][0] for si in range(len(D))])
    for si, d in enumerate(D):
        rows = np.where(NEU.si.to_numpy() == si)[0]
        assert (rows == OFFS[si] + np.arange(d["n"])).all() and (NEU.neuron.to_numpy()[rows] == np.arange(d["n"])).all()
        L = CHUNK[DSN]
        d["chunk_ok"] = np.concatenate([np.arange(a, e - L + 1) for a, e in d["fit_regions"]])
        d["train_minutes"] = sum(e - a for a, e in d["regions"]) / d["hz"] / 60
    s13.NEU = NEU
    s13.OFFS = OFFS


def load_hand():
    HAND.update(pickle.load(open(wd() / "hand.pkl", "rb"))["Z"])


def other_neuron(seed):
    """Control: global row of the neuron whose history each neuron gets; a random
    single cycle over the neurons of each session (no neuron keeps its own)."""
    rng = np.random.default_rng(seed)
    o = np.arange(len(NEU))
    for si, d in enumerate(D):
        p = rng.permutation(d["n"])
        o[OFFS[si] + p] = OFFS[si] + np.roll(p, -1)
    assert (o != np.arange(len(NEU))).all()
    return o


def hist_regions(si, minutes):
    """Train-part span used as history: all of it, or its first `minutes` (step 13
    features: Allen the first N minutes; Bugeon the first part of every block in
    proportion to the block's length, at least MIN_BLOCK frames)."""
    d = D[si]
    if minutes is None:
        return d["regions"]
    if DSN == "allen":
        return [(0, min(int(round(minutes * 60 * d["hz"])), d["regions"][0][1]))]
    tot = sum(e - a for a, e in d["regions"])
    out = []
    for a, e in d["regions"]:
        m = int(round(minutes * 60 * d["hz"] * (e - a) / tot))
        out.append((a, a + min(e - a, max(s13.MIN_BLOCK, m))))
    return out


# ---------------------------------------------------------------- sampler
def gather_rows(si, neur, t):
    return (s12.gather if DSN == "bugeon" else s9.gather)(si, neur, t)


class Grouped:
    """Neuron draws (probability proportional to the neuron's number of windows in
    `part`), then W windows uniform within the neuron: uniform over (neuron, window)
    in expectation. Rows are ordered draw by draw (W consecutive rows per draw)."""

    def __init__(self, rows, part, rng):
        self.rng, self.part = rng, part
        self.rows = np.asarray(rows)
        si = NEU.si.to_numpy()[self.rows]
        w = np.array([len(D[s][part]) for s in si], float)
        self.p = w / w.sum()

    def draw(self, nb):
        g = self.rows[self.rng.choice(len(self.rows), size=nb, p=self.p)]
        si = NEU.si.to_numpy()[g]
        t = np.empty((nb, W), int)
        for k in range(nb):
            st = D[si[k]][self.part]
            t[k] = st[self.rng.integers(len(st), size=W)]
        x = np.empty((nb * W, s12.N_IN if DSN == "bugeon" else s9.PAST + 12 * (s9.PAST + s9.FUTURE)), np.float32)
        y = np.empty((nb * W, s13.F), np.float32)
        for s in np.unique(si):
            ks = np.where(si == s)[0]
            pos = (ks[:, None] * W + np.arange(W)).ravel()
            xx, yy = gather_rows(s, np.repeat(g[ks] - OFFS[s], W), t[ks].ravel())
            x[pos], y[pos] = xx, yy
        return x, y, np.repeat(g, W), dict(g=g, si=si, t=t)


def chunk_starts(dr, rng):
    """K history chunk starts per neuron draw, in the fit part of the draw's session,
    none within GUARD bins of any of the draw's windows [t - P, t + F)."""
    L, G, P, F = CHUNK[DSN], GUARD[DSN], s13.P, s13.F
    nb = len(dr["g"])
    out = np.empty((nb, K), int)
    for k in range(nb):
        ok = D[dr["si"][k]]["chunk_ok"]
        lo, hi = dr["t"][k] - P - G, dr["t"][k] + F + G
        got = []
        while len(got) < K:
            c = ok[rng.integers(len(ok), size=4 * K)]
            bad = ((c[:, None] < hi[None]) & (c[:, None] + L > lo[None])).any(1)
            got += list(c[~bad])
        out[k] = got[:K]
    return out


def gather_hist(si_arr, src_rows, starts):
    """History input (nb, K, 1 + C, L): the z trace of neuron src_rows (global rows)
    and the session's stimulus channels at the chunk starts."""
    L = CHUNK[DSN]
    nb, kk = starts.shape
    C = D[0]["S"].shape[0]
    x = np.empty((nb, kk, 1 + C, L), np.float32)
    for s in np.unique(si_arr):
        m = np.where(si_arr == s)[0]
        idx = starts[m][:, :, None] + np.arange(L)
        x[m, :, 0] = D[s]["Z"][(src_rows[m] - OFFS[s])[:, None, None], idx]
        x[m, :, 1:] = D[s]["S"][:, idx].transpose(1, 2, 0, 3)
    return x


# ---------------------------------------------------------------- model
class Encoder(nn.Module):
    def __init__(self, c_in, h=ENC_H):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(c_in, h, 5), nn.ReLU(), nn.Conv1d(h, h, 5, dilation=2), nn.ReLU(),
                                  nn.Conv1d(h, h, 5, dilation=4), nn.ReLU())
        self.head = nn.Linear(h, s9.EMB)

    def pooled(self, x):
        """x (B, K, C, L) -> (B, h): conv features averaged over time and chunks."""
        B, k, C, L = x.shape
        return self.conv(x.reshape(B * k, C, L)).mean(2).reshape(B, k, -1).mean(1)

    def forward(self, x):
        return self.head(self.pooled(x))


class Net(nn.Module):
    """Step 13 CondMixin forecaster: base MLP (built first, so its initial weights
    are the same in every variant), FiLM from [hand linear(S), encoder(history)]."""

    def __init__(self, variant, n_hand, c_in):
        super().__init__()
        self.base = (s12.MLP if DSN == "bugeon" else s9.MLP)(0)
        self.hand, self.learn = variant in HAND_VARIANTS, variant in ENC_VARIANTS
        n_e = 0
        if self.hand:
            self.cont = nn.Linear(n_hand, s9.EMB)
            nn.init.normal_(self.cont.weight, 0, 0.02); nn.init.zeros_(self.cont.bias)
            n_e += s9.EMB
        if self.learn:
            self.enc = Encoder(c_in)
            n_e += s9.EMB
        if n_e:
            self.gb = nn.Linear(n_e, 4 * s9.HIDDEN)
            nn.init.zeros_(self.gb.weight); nn.init.zeros_(self.gb.bias)

    def forward(self, x, s=None, e=None):
        b = self.base
        h1 = torch.relu(b.l1(x))
        if not (self.hand or self.learn):
            return b.out(torch.relu(b.l2(h1)))
        parts = ([self.cont(s)] if self.hand else []) + ([e] if self.learn else [])
        g1, b1, g2, b2 = self.gb(torch.cat(parts, 1)).chunk(4, dim=1)
        h1 = h1 * (1 + g1) + b1
        return b.out(torch.relu(b.l2(h1)) * (1 + g2) + b2)


def embed_session(model, si, src_rows, minutes, nb=8):
    """Encoder output (n, 16) for the neurons of session si from consecutive chunks
    of the history span; src_rows: global rows whose trace is read."""
    L = CHUNK[DSN]
    cs = np.concatenate([np.arange(a, e - L + 1, L) for a, e in hist_regions(si, minutes)])
    out = []
    with torch.no_grad():
        for a in range(0, len(src_rows), nb):
            r = src_rows[a:a + nb]
            x = gather_hist(np.full(len(r), si), r, np.tile(cs, (len(r), 1)))
            out.append(model.enc(torch.from_numpy(x)).numpy())
    return np.concatenate(out)


def forecast(model, si, s_vec, e_vec):
    """Per-neuron test SSE of held-out session si; s_vec / e_vec: per-neuron FiLM inputs."""
    X, Y, S = s13.held_windows(si)
    nw, n = X.shape[:2]
    Pr = np.empty_like(Y)
    sv = None if s_vec is None else torch.from_numpy(np.ascontiguousarray(s_vec, np.float32))
    ev = None if e_vec is None else torch.from_numpy(np.ascontiguousarray(e_vec, np.float32))
    with torch.no_grad():
        for a in range(0, nw, 64):
            Xc, Sc = X[a:a + 64], S[a:a + 64]
            Dm = torch.from_numpy(np.concatenate([Xc.reshape(-1, s13.P), np.repeat(Sc, n, axis=0)], axis=1))
            rep = lambda v: None if v is None else v.repeat(len(Xc), 1)
            Pr[a:a + 64] = model(Dm, rep(sv), rep(ev)).numpy().reshape(len(Xc), n, s13.F)
    return ((Pr - Y) ** 2).sum(axis=(0, 2)).astype(np.float64)


# ---------------------------------------------------------------- fit
def run_job(job):
    torch.set_num_threads(1)
    t0 = time.time()
    fold, var, seed = job["fold"], job["variant"], job["seed"]
    rng = np.random.default_rng(1000 * fold + seed + 10 * SEED_OFF)
    torch.manual_seed(int(rng.integers(2 ** 31)))
    hrng = np.random.default_rng([fold, seed, 18])
    Zh = HAND[fold]["full"]
    model = Net(var, Zh.shape[1], 1 + D[0]["S"].shape[0])
    opt = torch.optim.Adam(model.parameters(), lr=s9.LR)
    src = OTHER[seed] if var == "learned_other" else np.arange(len(NEU))
    tr_rows = np.where(NEU.fold.to_numpy() != fold)[0]
    smp = Grouped(tr_rows, "fit", rng)
    n_vd = N_VAL_ROWS[DSN] // W
    xv, yv, rv, dv = Grouped(tr_rows, "val", np.random.default_rng(fold)).draw(n_vd)
    cv = chunk_starts(dv, np.random.default_rng([fold, 18])) if model.learn else None
    xv, yv = torch.from_numpy(xv), torch.from_numpy(yv)
    sv_all = torch.from_numpy(Zh[rv]) if model.hand else None

    def val_loss():
        model.eval()
        err = []
        with torch.no_grad():
            for a in range(0, n_vd, 500):
                sl = slice(a * W, min(n_vd, a + 500) * W)
                e = None
                if model.learn:
                    k = slice(a, a + 500)
                    hx = gather_hist(dv["si"][k], src[dv["g"][k]], cv[k])
                    e = model.enc(torch.from_numpy(hx)).repeat_interleave(W, 0)
                p = model(xv[sl], None if sv_all is None else sv_all[sl], e)
                err.append(((p - yv[sl]) ** 2).mean(1).numpy())
        model.train()
        return float(np.concatenate(err).mean())

    best, best_state, bad, hist = val_loss(), None, 0, []
    for ep in range(s9.MAX_EPOCHS):
        for _ in range(s9.EPOCH_BATCHES):
            x, y, r, dr = smp.draw(NB)
            e = None
            if model.learn:
                hx = gather_hist(dr["si"], src[dr["g"]], chunk_starts(dr, hrng))
                e = model.enc(torch.from_numpy(hx)).repeat_interleave(W, 0)
            s = torch.from_numpy(Zh[r]) if model.hand else None
            loss = ((model(torch.from_numpy(x), s, e) - torch.from_numpy(y)) ** 2).mean()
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
    t_train = time.time() - t0

    # test: held-out sessions, every history length (none: no history)
    out = []
    for si in sorted(NEU[NEU.fold == fold].si.unique()):
        rows = OFFS[si] + np.arange(D[si]["n"])
        for h, mins in (HISTS if var != "none" else [("full", None)]):
            if mins is not None and D[si]["train_minutes"] < mins:
                continue
            sv = HAND[fold][h][rows] if model.hand else None
            ev = embed_session(model, si, src[rows], mins) if model.learn else None
            out.append(pd.DataFrame(dict(session=NEU.session.to_numpy()[rows], neuron=np.arange(len(rows)),
                                         history=h, sse=forecast(model, si, sv, ev))))
    out = pd.concat(out)
    for c in ["seed", "variant", "fold"]:
        out.insert(0, c, job[c])
    # features of every neuron (training and held-out) from its full train part, for the probe
    emb = {}
    with torch.no_grad():
        if model.learn and var != "learned_other":
            emb["learned"] = np.concatenate([embed_session(model, si, OFFS[si] + np.arange(D[si]["n"]), None)
                                             for si in range(len(D))])
        if model.hand:
            emb["hand16"] = model.cont(torch.from_numpy(Zh)).numpy()
    if emb:
        np.savez(wd() / "emb" / f"{var}_f{fold}_s{seed}.npz", **emb)
    return dict(job=job, out=out, epochs=len(hist), best_val=best, hist=hist, secs=time.time() - t0,
                train_secs=t_train, n_params=sum(p.numel() for p in model.parameters()))


def run_pool(jobs, sse_path, fits_path):
    """Runs the jobs not yet in fits_path; appends each finished fit (resumable)."""
    key = lambda j: (j["variant"], int(j["fold"]), int(j["seed"]))
    have = set()
    if fits_path.exists():
        fd = pd.read_csv(fits_path)
        have = {key(r) for r in fd.to_dict("records")}
    if sse_path.exists():   # drop SSE rows of fits that never reached the fits file
        sd = pd.read_csv(sse_path)
        keep = np.array([key(r) in have for r in sd[["variant", "fold", "seed"]].to_dict("records")])
        if not keep.all():
            sd[keep].to_csv(sse_path, index=False, float_format="%.10g")
    jobs = [j for j in jobs if key(j) not in have]
    print(f"{DSN}: {len(jobs)} fits to run ({len(have)} done) in {N_WORKERS} workers", flush=True)
    if not jobs:
        return
    with Pool(N_WORKERS) as pool:
        for i, r in enumerate(pool.imap_unordered(run_job, jobs)):
            j = r["job"]
            r["out"].to_csv(sse_path, mode="a", header=not sse_path.exists(), index=False, float_format="%.10g")
            pd.DataFrame([dict(**j, epochs=r["epochs"], best_val=r["best_val"], secs=r["secs"],
                               train_secs=r["train_secs"], n_params=r["n_params"], batch=NB * W, chunks=K,
                               chunk_len=CHUNK[DSN], enc_channels=ENC_H, n_val=N_VAL_ROWS[DSN],
                               hist=";".join(f"{h:.6f}" for h in r["hist"]))]) \
                .to_csv(fits_path, mode="a", header=not fits_path.exists(), index=False)
            print(f"[{i + 1}/{len(jobs)}] {j['variant']} fold {j['fold']} seed {j['seed']}: {r['epochs']} epochs,"
                  f" best val {r['best_val']:.5f}, {r['secs']:.0f} s", flush=True)


def fit(folds):
    load()
    load_hand()
    for seed in range(N_SEEDS):
        OTHER[seed] = other_neuron(seed)
    jobs = [dict(fold=k, variant=v, seed=s) for k in folds for v in VARIANTS for s in range(N_SEEDS)]
    jobs.sort(key=lambda j: (j["fold"], j["variant"] not in ENC_VARIANTS))   # longest first within a fold
    run_pool(jobs, wd() / "sse.csv", wd() / "fits.csv")


# ---------------------------------------------------------------- prep
def prep():
    """Copy-last SSE per neuron; hand-made features at every history length,
    standardised per fold with step 13's training-neuron mean / sd."""
    load()
    neu = NEU
    rows = []
    for s in neu.session.unique():
        X, Y, _ = s13.test_data(s)
        rows.append(pd.DataFrame(dict(session=s, neuron=np.arange(X.shape[1]),
                                      sse_copy=((np.repeat(X[:, :, -1:], s13.F, axis=2) - Y) ** 2).sum(axis=(0, 2)))))
    cp = pd.concat(rows)
    cp.to_csv(wd() / "copy.csv", index=False, float_format="%.10g")
    s17 = pd.read_csv(ROOT / "results/step17/neuron_sse.csv", usecols=["dataset", "session", "neuron", "sse_copy"])
    s17 = s17[s17.dataset == DSN].astype({"session": str})
    m = cp.merge(s17, on=["session", "neuron"], suffixes=("", "_17"), validate="1:1")
    assert len(m) == len(cp) == len(neu)
    dc = float((np.abs(m.sse_copy - m.sse_copy_17) / m.sse_copy_17).max())
    print(f"copy-last SSE vs step 17: max rel. diff {dc:.2g}", flush=True)
    assert dc < 1e-5
    s13.HIST = [(h, mins) for h, mins in HISTS if mins is not None]
    with Pool(N_WORKERS) as pool:
        res = dict(pool.map(s13.feats_bugeon if DSN == "bugeon" else s13.feats_allen, list(neu.session.unique())))
    names = list(res[neu.session.iloc[0]]["full"])
    Fm = {h: np.vstack([np.column_stack([res[s][h][c] for c in names]) for s in neu.session.unique()])
          for h, _ in HISTS}
    cl = s13.load_clusters()
    Z, chk = {}, []
    for k, C in cl.items():
        Z[k] = {h: np.nan_to_num((A - C["mu"]) / C["sd"], nan=0.0).astype(np.float32) for h, A in Fm.items()}
        for h in ["full", "3 min", "30 min"]:
            chk.append(dict(dataset=DSN, fold=k, history=h, max_abs_diff_vs_step13=float(np.abs(Z[k][h] - C["Z"][h]).max())))
    chk = pd.DataFrame(chk)
    print(chk.to_string(index=False), flush=True)
    assert (chk.max_abs_diff_vs_step13 < 1e-4).all()
    frames = pd.DataFrame([dict(session=s, hz=D[si]["hz"], train_minutes=D[si]["train_minutes"],
                                **{f"{h} minutes used": sum(e - a for a, e in hist_regions(si, mins)) / D[si]["hz"] / 60
                                   for h, mins in HISTS})
                           for si, s in enumerate(neu.session.unique())])
    pickle.dump(dict(Z=Z, names=names), open(wd() / "hand.pkl", "wb"))
    chk.to_csv(wd() / "hand_check.csv", index=False)
    frames.to_csv(wd() / "history_minutes.csv", index=False, float_format="%.4g")
    print(frames.describe().to_string(), flush=True)


# ---------------------------------------------------------------- main
def main():
    ds, phase = sys.argv[1], sys.argv[2]
    if ds == "both":
        import step18_analyse
        return step18_analyse.analyse()
    configure(ds)
    t0 = time.time()
    if phase == "prep":
        prep()
    elif phase == "fit":
        fit([int(a) for a in sys.argv[3:]] or list(range(n_folds())))
    else:
        raise ValueError(phase)
    print(f"{ds} phase {phase} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
