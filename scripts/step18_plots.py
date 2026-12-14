"""Step 18 plots, from results/step18/*.csv only. Each plot is saved as PNG and PDF.

- step18_gains: gain over no feature (hand, learned, control, hand + learned) and the
  head-to-head comparisons, one dot per unit, mean +- sem, units up and Wilcoxon p;
  Bugeon sessions, Allen all mice, Allen Cux2 mice
- step18_history: gain over no feature vs history length of the held-out neuron
- step18_types: gain over no feature within each true type, hand vs learned
- step18_probe: linear-probe balanced accuracy of cell type (held-out mice)
- step18_val: best val loss of every fit minus that of "none" (same fold and seed)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES, PLOTS = ROOT / "results/step18", ROOT / "plots"
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
COL = {"hand": "#257de0", "learned": "#f47230", "learned_other": "#00b894", "hand_learned": "#f2a600",
       "none": INK2}                     # categorical slots 1-4 in fixed order (validated)
LAB = {"hand": "hand", "learned": "learned", "learned_other": "learned,\nother neuron", "hand_learned": "hand +\nlearned",
       "none": "none"}
PANELS = [("bugeon", "session", "all", "Bugeon"), ("allen", "mouse", "all", "Allen, all lines"),
          ("allen", "mouse", "Cux2", "Allen, Cux2 only")]
COMP = [("hand", "none"), ("learned", "none"), ("learned_other", "none"), ("hand_learned", "none"),
        ("learned", "hand"), ("learned", "learned_other"), ("hand_learned", "hand")]
PLURAL = {"session": "sessions", "mouse": "mice"}
SHORT = {"none": "none", "hand": "hand", "learned": "learned", "learned_other": "control", "hand_learned": "hand+learned"}

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(PLOTS / f"{name}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plots/{name}.png / .pdf")


def fmt_p(p):
    return "p n/a" if not np.isfinite(p) else (f"p {p:.0e}".replace("e-0", "e-") if p < 1e-3 else f"p {p:.2g}")


def gains_plot(U, G):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    rng = np.random.default_rng(0)
    for ax, (ds, unit, subset, title) in zip(axes, PANELS):
        u = U[(U.dataset == ds) & (U.level == unit) & (U.subset == subset)]
        if not len(u):
            ax.set_visible(False)
            continue
        ax.axhline(0, color=GRID, lw=1, zorder=0)
        ax.axvline(3.5, color=GRID, lw=1, ls=":", zorder=0)
        for i, (a, b) in enumerate(COMP):
            d = (u[f"{a}_full"] - u[f"{b}_full"]).dropna()
            c = COL[a]
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=9, color=c, alpha=0.55, lw=0)
            ax.errorbar(i + 0.3, d.mean(), yerr=d.std(ddof=1) / np.sqrt(len(d)), fmt="o", color=c, ms=5, capsize=2,
                        lw=1.5)
            g = G[(G.dataset == ds) & (G.unit == unit) & (G.subset == subset) & (G.history == "full") & (G.a == a)
                  & (G.b == b)]
            if len(g):
                g = g.iloc[0]
                ax.text(i, 1.0, f"{g.units_up}/{g.n_units}\n{fmt_p(g.p)}", transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=6.5, color=INK)
        ax.set_xticks(range(len(COMP)))
        ax.set_xticklabels([f"{SHORT[a]}\n− {SHORT[b]}" for a, b in COMP], fontsize=7)
        ax.set_ylabel("score difference (held-out unit)")
        ax.set_title(f"{title} ({len(u)} {PLURAL[unit]})", color=INK, pad=22)
    fig.suptitle("Step 18: learned vs hand-made neuron features (dots = units; marker = mean ± sem; "
                 "units up / Wilcoxon p; left of dotted line: gain over no feature)", fontsize=9, color=INK)
    fig.tight_layout()
    save(fig, "step18_gains")


def history_plot(U):
    """Gain over none per unit, median and interquartile range. Medians, because with 3-10 min of history
    a few Allen units have hand-feature scores far below zero (down to about -100), which swamp the mean.
    Points below the axis floor are drawn at the floor as a down triangle with their median written next to it."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    hs = [("h3", 3), ("h10", 10), ("h30", 30), ("full", None)]
    for ax, (ds, unit, subset, title) in zip(axes, PANELS):
        u = U[(U.dataset == ds) & (U.level == unit) & (U.subset == subset)]
        if not len(u):
            ax.set_visible(False)
            continue
        full_x = {"bugeon": 91.5, "allen": 51.2}[ds]
        floor = -0.1 if ds == "allen" else -0.08
        ax.axhline(0, color=GRID, lw=1, zorder=0)
        ends = []
        for v in ["hand", "learned", "learned_other", "hand_learned"]:
            rows = []
            for h, x in hs:
                d = (u[f"{v}_{h}"] - u[f"none_{h}"]).dropna()
                rows.append((x or full_x, d.median(), d.quantile(0.25), d.quantile(0.75)))
            x, med, q1, q3 = map(np.array, zip(*rows))
            shown = np.maximum(med, floor)
            ax.vlines(x, np.maximum(q1, floor), np.maximum(q3, floor), color=COL[v], lw=1.2, alpha=0.6)
            ax.plot(x, shown, color=COL[v], lw=2, zorder=3)
            ok = med >= floor
            ax.scatter(x[ok], shown[ok], color=COL[v], s=18, zorder=4)
            ax.scatter(x[~ok], shown[~ok], color=COL[v], s=36, marker="v", zorder=4)
            for xi, mi in zip(x[~ok], med[~ok]):
                ax.annotate(f"{SHORT[v]}: {mi:.2f}", (xi, floor), xytext=(9, 5 + 9 * len([e for e in ends if e[0] == "off" and e[1] == xi])),
                            textcoords="offset points", fontsize=6.5, color=INK)
                ends.append(["off", xi])
            ends.append([shown[-1], LAB[v].replace("\n", " "), x[-1]])
        lab = sorted([e for e in ends if e[0] != "off"])
        ax.set_ylim(bottom=floor * 1.08)
        lo, hi = ax.get_ylim()
        gap = 0.06 * (hi - lo)
        for i in range(1, len(lab)):
            lab[i][0] = max(lab[i][0], lab[i - 1][0] + gap)
        ax.set_ylim(lo, max(hi, lab[-1][0] + gap / 2))
        for y, name, x in lab:
            ax.annotate(name, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7, color=INK)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks([3, 10, 30, full_x])
        ax.set_xticklabels(["3", "10", "30", f"full\n(~{full_x:.0f})"])
        ax.set_xlim(2.5, full_x * 2.4)
        ax.set_xlabel("history of the held-out neuron (min of its train part)")
        ax.set_ylabel("gain over no feature (median, IQR)")
        ax.set_title(f"{title} ({len(u)} {PLURAL[unit]})", color=INK)
    fig.suptitle("Step 18: how much history the features need (same fitted models, history cut at test time; "
                 "▼ = median below the axis, value written)", fontsize=9, color=INK)
    fig.tight_layout()
    save(fig, "step18_history")


def types_plot(G):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw=dict(width_ratios=[6, 4]))
    for ax, ds in zip(axes, ["bugeon", "allen"]):
        g = G[(G.dataset == ds) & (G.history == "full") & (G.b == "none")
              & (G.subset.str.startswith("type") | (G.subset == "Cux2"))]
        if not len(g):
            ax.set_visible(False)
            continue
        types = list(dict.fromkeys(g.subset))
        ax.axhline(0, color=GRID, lw=1, zorder=0)
        for j, v in enumerate(["hand", "learned", "learned_other", "hand_learned"]):
            for i, t in enumerate(types):
                r = g[(g.subset == t) & (g.a == v)]
                if len(r):
                    r = r.iloc[0]
                    ax.bar(i + (j - 1.5) * 0.2, r.gain, 0.18, color=COL[v], yerr=r.gain_sem, capsize=1.5,
                           error_kw=dict(lw=0.8, ecolor=INK2), label=LAB[v].replace("\n", " ") if i == 0 else None)
        ax.set_xticks(range(len(types)))
        ax.set_xticklabels([t.replace("type ", "") + f"\n({int(g[g.subset == t].n_units.iloc[0])} units)"
                            for t in types])
        ax.set_ylabel("gain over no feature, within type")
        ax.set_title({"bugeon": "Bugeon (units = sessions)", "allen": "Allen (units = mice)"}[ds], color=INK)
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Step 18: gain within each true type (score pooled over the type's neurons per unit; mean ± sem)",
                 fontsize=9, color=INK)
    fig.tight_layout()
    save(fig, "step18_types")


def probe_plot(P):
    tasks = list(P.groupby(["dataset", "task"]).size().index)
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.4 * len(tasks), 3.6), squeeze=False)
    order = ["hand S vector (all features)", "hand, after the 16-dim layer", "learned (16)",
             "learned part of hand + learned (16)"]
    cols = [COL["hand"], COL["hand"], COL["learned"], COL["hand_learned"]]
    for ax, (ds, task) in zip(axes[0], tasks):
        p = P[(P.dataset == ds) & (P.task == task)]
        for i, (f, c) in enumerate(zip(order, cols)):
            d = p[p.features == f]
            if not len(d):
                continue
            ax.scatter(np.full(len(d), i), d.balanced_accuracy, color=c, s=14, alpha=0.7, lw=0)
            ax.bar(i, d.balanced_accuracy.mean(), 0.6, color=c, alpha=0.35 if i == 0 else 0.6)
            ax.text(i, d.balanced_accuracy.mean() + 0.01, f"{d.balanced_accuracy.mean():.2f}", ha="center",
                    va="bottom", fontsize=7, color=INK)
        ax.axhline(p.chance.iloc[0], color=INK2, ls="--", lw=1)
        ax.text(len(order) - 0.5, p.chance.iloc[0], "chance", ha="right", va="bottom", fontsize=7, color=INK2)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(["hand S\n(all)", "hand\n16-dim", "learned\n16-dim", "learned in\nhand+learned"], fontsize=7)
        ax.set_ylabel("balanced accuracy (held-out mice)")
        ax.set_ylim(0, None)
        ax.set_title(f"{ds.capitalize()}: {task}", color=INK)
    fig.suptitle("Step 18: can cell type be read from the features? Linear probe trained on training mice "
                 "(analysis only; dots = seeds)", fontsize=9, color=INK)
    fig.tight_layout()
    save(fig, "step18_probe")


def val_plot(F):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, ds in zip(axes, ["bugeon", "allen"]):
        f = F[F.dataset == ds]
        if not len(f):
            ax.set_visible(False)
            continue
        base = f[f.variant == "none"].set_index(["fold", "seed"]).best_val
        ax.axhline(0, color=GRID, lw=1, zorder=0)
        vs = ["hand", "learned", "learned_other", "hand_learned"]
        for i, v in enumerate(vs):
            d = f[f.variant == v].set_index(["fold", "seed"]).best_val
            d = (d - base.reindex(d.index)).dropna()
            ax.scatter(np.full(len(d), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(d)), d, color=COL[v],
                       s=14, lw=0)
            ax.text(i, 1.0, f"{len(d)} fits", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7)
        ax.set_xticks(range(len(vs)))
        ax.set_xticklabels([LAB[v] for v in vs])
        ax.set_ylabel("best val loss − none (same fold, seed)")
        ax.set_title({"bugeon": "Bugeon", "allen": "Allen"}[ds], color=INK, pad=12)
    fig.suptitle("Step 18: validation loss (val windows of the training mice; lower is better)", fontsize=9,
                 color=INK)
    fig.tight_layout()
    save(fig, "step18_val")


def main():
    U = pd.read_csv(RES / "unit_scores.csv")
    G = pd.read_csv(RES / "gains.csv")
    gains_plot(U, G)
    history_plot(U)
    types_plot(G)
    if (RES / "probe.csv").exists():
        probe_plot(pd.read_csv(RES / "probe.csv"))
    val_plot(pd.read_csv(RES / "fits.csv"))


if __name__ == "__main__":
    main()
