"""Step 17 plots, from results/step17/*.csv only. Each plot is saved as PNG and PDF.

- step17_uniform: gain over no label and over the shuffled control, old
  (balanced) vs new (uniform), one dot per unit (Bugeon sessions, Allen mice),
  mean +- sem, units up and Wilcoxon p
- step17_scores: score of every variant, old vs new (mean +- sem over units)
- step17_types: gain over no label within each true type, old vs new
- step17_change: per unit, new gain vs old gain
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step17_uniform import VARIANTS

ROOT = Path(__file__).resolve().parent.parent
RES, PLOTS = ROOT / "results/step17", ROOT / "plots"
OLD, NEW = "#257de0", "#f47230"          # categorical slots 1 and 2 (validated pair)
INK, INK2 = "#191919", "#666666"
DS = [("bugeon", "session", "Bugeon (17 sessions, 4 mice)"), ("allen", "mouse", "Allen (46 mice)")]
PANEL = {"ridge": [("true label", "none"), ("shuffled label", "none"), ("activity clusters", "none"),
                   ("shuffled clusters", "none"), ("true label", "shuffled label"),
                   ("activity clusters", "shuffled clusters")],
         "MLP": [("true label", "none"), ("shuffled label", "none"), ("activity features", "none"),
                 ("shuffled features", "none"), ("true label", "shuffled label"),
                 ("activity features", "shuffled features")]}
SHORT = {"true label": "true", "shuffled label": "shuf. label", "activity clusters": "clusters",
         "shuffled clusters": "shuf. clusters", "activity features": "features", "shuffled features": "shuf. feat.",
         "none": "none"}

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(PLOTS / f"{name}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plots/{name}.png / .pdf")


def fmt_p(p):
    return "p n/a" if not np.isfinite(p) else (f"p {p:.0e}".replace("e-0", "e-") if p < 1e-3 else f"p {p:.2g}")


def legend(ax, loc="upper right"):
    ax.scatter([], [], color=OLD, s=14, label="balanced (old)")
    ax.scatter([], [], color=NEW, s=14, label="uniform (new)")
    ax.legend(frameon=False, loc=loc, fontsize=7)


def uniform_plot(U, G):
    fig, axes = plt.subplots(2, 2, figsize=(16, 8.5))
    rng = np.random.default_rng(0)
    for i, (ds, level, title) in enumerate(DS):
        u = U[(U.dataset == ds) & (U.level == level)]
        g = G[(G.dataset == ds) & (G.unit == level) & (G.type == "all")]
        for j, fam in enumerate(["ridge", "MLP"]):
            ax = axes[i, j]
            lo = []
            for x, (a, b) in enumerate(PANEL[fam]):
                for dx, (col, idx, tag) in zip([-0.18, 0.18], [(OLD, 0, "balanced (old)"), (NEW, 1, "uniform (new)")]):
                    ca, cb = VARIANTS[fam][a][idx], VARIANTS[fam][b][idx]
                    d = (u[ca] - u[cb]).to_numpy()
                    ax.scatter(x + dx + rng.uniform(-0.06, 0.06, len(d)), d, s=7, color=col, alpha=0.45, lw=0)
                    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
                    ax.errorbar(x + dx, m, yerr=se, fmt="o", ms=5, color=col, mec="white", mew=1, capsize=0,
                                elinewidth=2, zorder=5)
                    r = g[(g.family == fam) & (g.a == a) & (g.b == b) & (g.sampling == tag)].iloc[0]
                    lo.append((x + dx, f"{r.units_up}/{r.n_units}\n{fmt_p(r.p)}"))
            ax.axhline(0, color=INK2, lw=0.8)
            ax.axvline(3.5, color="#dddddd", lw=0.8)
            yl = ax.get_ylim()
            for x, t in lo:
                ax.text(x, yl[0], t, ha="center", va="bottom", fontsize=5.5, color=INK2)
            ax.set_ylim(yl[0] - 0.12 * (yl[1] - yl[0]), yl[1])
            ax.set_xticks(range(len(PANEL[fam])))
            ax.set_xticklabels([f"{SHORT[a]}\n- {SHORT[b]}" for a, b in PANEL[fam]], fontsize=7)
            ax.set_ylabel(f"score gain ({'session' if level == 'session' else 'mouse'})")
            ax.set_title(f"{title}: {fam}", fontsize=9, loc="left", color=INK, pad=16)
            ax.text(1.5, 1.0, "gain over no label", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=7, color=INK2)
            ax.text(4.5, 1.0, "gain over shuffled control", transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=7, color=INK2)
            if i == 0 and j == 1:
                legend(ax)
    fig.suptitle("Step 17: gains with class-balanced (old) vs uniform (new) training rows; dots = units, "
                 "mean ± sem; counts = units where a > b, Wilcoxon p", fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, "step17_uniform")


def scores_plot(U):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=False)
    k = 0
    for ds, level, title in DS:
        u = U[(U.dataset == ds) & (U.level == level)]
        for fam in ["ridge", "MLP"]:
            ax = axes[k]
            k += 1
            names = [n for n in VARIANTS[fam] if VARIANTS[fam][n][1] is not None]
            for x, n in enumerate(names):
                for dx, (col, idx) in zip([-0.15, 0.15], [(OLD, 0), (NEW, 1)]):
                    c = VARIANTS[fam][n][idx]
                    if c is None or c not in u:
                        continue
                    v = u[c]
                    ax.errorbar(x + dx, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), fmt="o", ms=5, color=col,
                                mec="white", mew=1, elinewidth=2)
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels([SHORT.get(n, n) for n in names], rotation=35, ha="right", fontsize=7)
            ax.set_title(f"{title.split(' (')[0]}: {fam}", fontsize=9, loc="left", color=INK)
            ax.set_ylabel("score (1 - SSE / SSE copy-last)")
            ax.grid(axis="y", color="#eeeeee", lw=0.6)
    legend(axes[0], "upper left")
    fig.suptitle("Step 17: mean score per variant over units (mean ± sem); old = balanced, new = uniform",
                 fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, "step17_scores")


def types_plot(T):
    comps = {"ridge": [("true label", "none"), ("activity clusters", "none")],
             "MLP": [("true label", "none"), ("activity features", "none")]}
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
    for i, (ds, level, title) in enumerate(DS):
        t = T[(T.dataset == ds) & (T.unit == level)]
        types = list(dict.fromkeys(t.type))
        k = 0
        for fam in ["ridge", "MLP"]:
            for a, b in comps[fam]:
                ax = axes[i, k]
                k += 1
                sub = t[(t.family == fam) & (t.comparison == f"{a} vs {b}")].set_index("type").loc[types]
                x = np.arange(len(types))
                for dx, col, tag in [(-0.19, OLD, "old"), (0.19, NEW, "new")]:
                    ax.bar(x + dx, sub[f"{tag}_gain"], width=0.34, color=col)
                    for xi, (gv, up) in enumerate(zip(sub[f"{tag}_gain"], sub[f"{tag}_up"])):
                        ax.text(xi + dx, gv, up, ha="center", va="bottom" if gv >= 0 else "top", fontsize=5.5,
                                color=INK2, rotation=90)
                ax.axhline(0, color=INK2, lw=0.8)
                ax.set_xticks(x)
                ax.set_xticklabels([f"{ty}\n({n})" for ty, n in zip(types, sub.n_neurons)], fontsize=7)
                ax.set_title(f"{title.split(' (')[0]} {fam}: {SHORT[a]} - none", fontsize=9, loc="left", color=INK)
                ax.set_ylabel("gain within type (pooled per unit)")
    legend(axes[0, -1])
    fig.suptitle("Step 17: gain over no label within each true type (mean over units holding the type; "
                 "labels = units up)", fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, "step17_types")


def change_plot(U):
    comps = [("ridge", "true label", "none"), ("ridge", "activity clusters", "none"),
             ("MLP", "true label", "none"), ("MLP", "activity features", "none"),
             ("MLP", "true label", "shuffled label"), ("MLP", "activity features", "shuffled features")]
    fig, axes = plt.subplots(2, len(comps), figsize=(17, 6))
    for i, (ds, level, title) in enumerate(DS):
        u = U[(U.dataset == ds) & (U.level == level)]
        for j, (fam, a, b) in enumerate(comps):
            ax = axes[i, j]
            go = u[VARIANTS[fam][a][0]] - u[VARIANTS[fam][b][0]]
            gn = u[VARIANTS[fam][a][1]] - u[VARIANTS[fam][b][1]]
            ax.scatter(go, gn, s=12, color=NEW, alpha=0.75, lw=0)
            lim = [min(go.min(), gn.min(), 0), max(go.max(), gn.max(), 0)]
            pad = 0.05 * (lim[1] - lim[0])
            lim = [lim[0] - pad, lim[1] + pad]
            ax.plot(lim, lim, color=INK2, lw=0.8)
            ax.axhline(0, color="#cccccc", lw=0.6)
            ax.axvline(0, color="#cccccc", lw=0.6)
            ax.set_xlim(lim); ax.set_ylim(lim)
            ax.set_xlabel("old gain (balanced)")
            ax.set_ylabel("new gain (uniform)")
            ax.set_title(f"{title.split(' (')[0]} {fam}\n{SHORT[a]} - {SHORT[b]}", fontsize=8, loc="left", color=INK)
    fig.suptitle("Step 17: per unit, gain with uniform rows vs with balanced rows (diagonal = unchanged)",
                 fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, "step17_change")


def main():
    U = pd.read_csv(RES / "unit_scores.csv")
    G = pd.read_csv(RES / "gains.csv")
    T = pd.read_csv(RES / "type_side_by_side.csv")
    uniform_plot(U, G)
    scores_plot(U)
    types_plot(T)
    change_plot(U)


if __name__ == "__main__":
    main()
