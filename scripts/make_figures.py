"""Generates all n32 figures at 600 dpi (plain matplotlib only).
Fig. 1 (protocol schematic) needs no data. Figs. 2-4 are drawn from the benchmark output folder:
    python make_figures.py path/to/hasil_four      (needs summary.csv)
Each fig_* function returns the figure so that a caller can check or save it."""
import sys, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
DPI = 600
SRC, TGT, GREY = "#0072B2", "#E69F00", "#555555"   # Okabe-Ito blue / orange, neutral grey
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "savefig.dpi": DPI, "axes.linewidth": 0.8, "pdf.fonttype": 42})

def box(ax, x, y, w, h, text, ec, fc="white", ls="-", fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05", ec=ec, fc=fc, lw=1.3, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

def arrow(ax, p, q, ls="-", color=GREY):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.2, color=color, ls=ls, shrinkA=0, shrinkB=0))

def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 3.1)); ax.set_xlim(0, 15); ax.set_ylim(0, 5.5); ax.axis("off")
    W, H, FS = 3.2, 1.3, 7.5
    box(ax, 0.2, 2.1, W, H, "Source-network\nbenign flows", SRC, fs=FS)
    box(ax, 4.0, 3.8, W, H, "80%: fit detector\n(6 detector types)", SRC, fs=FS)
    box(ax, 4.0, 1.7, W, H - 0.1, "20%: validation\nscores", SRC, fs=FS)
    box(ax, 7.8, 3.8, W, H, "3 preprocessing\nschemes", GREY, fs=FS)
    box(ax, 7.8, 1.7, W, H - 0.1, "4 label-free thresholds\n(p90, p95, p99,\nmean + 3 SD)", SRC, fs=FS)
    box(ax, 11.6, 3.8, W, H, "Target-network\nflows (test)", TGT, fs=FS)
    box(ax, 11.6, 1.7, W, H - 0.1, "Metrics: AUROC,\nAUPRC, FPR@TPR95,\nF1, rank stability", GREY, fs=FS)
    box(ax, 7.8, 0.15, 7.0, 0.8, "Audit only: oracle threshold from target labels", TGT, ls="--", fs=FS)
    arrow(ax, (3.4, 3.0), (4.0, 4.3)); arrow(ax, (3.4, 2.5), (4.0, 2.3))
    arrow(ax, (7.2, 4.45), (7.8, 4.45)); arrow(ax, (7.2, 2.3), (7.8, 2.3))
    arrow(ax, (11.0, 4.45), (11.6, 4.45)); arrow(ax, (11.0, 2.3), (11.6, 2.3))
    arrow(ax, (13.2, 3.8), (13.2, 2.9))
    arrow(ax, (13.2, 0.95), (13.2, 1.7), ls="--", color=TGT)
    return fig

METH = ["iforest", "pca", "knn", "ocsvm", "lof", "ae"]
MNAME = {"iforest": "Isolation Forest", "pca": "PCA", "knn": "kNN", "ocsvm": "One-class SVM", "lof": "LOF", "ae": "Autoencoder"}
MSHORT = {"iforest": "iForest", "pca": "PCA", "knn": "kNN", "ocsvm": "OCSVM", "lof": "LOF", "ae": "AE"}
PRE = ["std_src", "quantile_src", "std_tgt_unlabeled"]
PNAME = {"std_src": "Standardise (source statistics)", "quantile_src": "Quantile transform (source)", "std_tgt_unlabeled": "Standardise (target statistics, unlabelled)"}
NETS = ["CIC", "UNSW", "TON", "BOT"]
NNAME = {"CIC": "CIC-IDS-2018", "UNSW": "UNSW-NB15", "TON": "ToN-IoT", "BOT": "BoT-IoT"}
DIRS = [f"{s}->{t}" for t in NETS for s in NETS if s != t]      # ordered by target, then source
TMARK = {"CIC": "o", "UNSW": "s", "TON": "^", "BOT": "D"}
TCOL = {"CIC": "#0072B2", "UNSW": "#D55E00", "TON": "#009E73", "BOT": "#CC79A7"}

def _load(folder):
    import pandas as pd
    s = pd.read_csv(os.path.join(folder, "summary.csv"))
    s["src"] = s.direction.str.split("->").str[0]; s["tgt"] = s.direction.str.split("->").str[1]
    return s

def fig_auroc(s):
    """Fig. 2: mean AUROC, detector x transfer direction, one panel per preprocessing scheme."""
    fig, axs = plt.subplots(3, 1, figsize=(7.2, 5.2), sharex=True)
    fig.subplots_adjust(hspace=0.55)
    norm = TwoSlopeNorm(vmin=0.1, vcenter=0.5, vmax=0.9)
    for k, (ax, p) in enumerate(zip(axs, PRE)):
        A = np.array([[s[(s.direction == d) & (s.method == m) & (s.pre == p)].auroc_mean.iloc[0] for d in DIRS] for m in METH])
        im = ax.imshow(A, cmap="RdBu", norm=norm, aspect="auto")
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if abs(A[i, j] - 0.5) > 0.27 else "black")
        ax.set_yticks(range(len(METH))); ax.set_yticklabels([MSHORT[m] for m in METH])
        ax.set_title(PNAME[p], loc="left", fontsize=8)
        for x in (2.5, 5.5, 8.5): ax.axvline(x, color="white", lw=2.2)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.tick_params(length=0)
        ax.text(-0.075, 1.12, "abc"[k], transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
        if k == 0:
            for g, t in enumerate(NETS): ax.text(g * 3 + 1, 1.36, f"target: {t}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", transform=ax.get_xaxis_transform())
    axs[-1].set_xticks(range(len(DIRS))); axs[-1].set_xticklabels([d.split("->")[0] for d in DIRS], fontsize=7)
    axs[-1].set_xlabel("source network (the detector is trained on its benign flows)", fontsize=8)
    cb = fig.colorbar(im, ax=axs, orientation="vertical", fraction=0.025, pad=0.015, ticks=[0.1, 0.3, 0.5, 0.7, 0.9])
    cb.set_label("AUROC on target (0.5 = chance)", fontsize=8); cb.ax.tick_params(labelsize=7)
    return fig

def fig_threshold(s):
    """Fig. 3: observed false-positive rate of the 95th-percentile rule, and F1 gain of the oracle threshold."""
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    rng = np.random.default_rng(1)
    for ax, (col, lab, ref) in zip(axs, [("fpr_p95", "Observed false-positive rate\n(95th-percentile rule; nominal 0.05)", 0.05),
                                          ("gap_oracle_minus_src", "F1 of oracle threshold minus F1 of\n95th-percentile rule", 0.0)]):
        for i, m in enumerate(METH):
            x = s[s.method == m]
            for tg in NETS:
                y = x[x.tgt == tg][col].values
                ax.plot(i + rng.uniform(-0.3, 0.3, len(y)), y, TMARK[tg], color=TCOL[tg], ms=3.6, mfc="none", mew=0.9, alpha=0.85)
            med = x[col].median(); ax.plot([i - 0.38, i + 0.38], [med, med], color="black", lw=1.8, solid_capstyle="butt", zorder=5)
        ax.axhline(ref, color=GREY, lw=0.8, ls=":"); ax.set_xticks(range(len(METH))); ax.set_xticklabels([MSHORT[m] for m in METH])
        ax.set_ylabel(lab, fontsize=8); ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#DDDDDD", lw=0.5); ax.set_axisbelow(True)
    axs[0].set_ylim(-0.04, 1.06); axs[1].set_ylim(-1.05, 1.0)
    axs[0].text(-0.2, 1.06, "a", transform=axs[0].transAxes, fontsize=9, fontweight="bold"); axs[1].text(-0.2, 1.06, "b", transform=axs[1].transAxes, fontsize=9, fontweight="bold")
    h = [Line2D([], [], marker=TMARK[t], color=TCOL[t], ls="", ms=4.5, mfc="none", mew=1.0, label="target " + t) for t in NETS]
    h.append(Line2D([], [], color="black", lw=1.8, label="median over 36 cells"))
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02), columnspacing=1.2, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig

def fig_winner(s):
    """Fig. 4: top-ranked detector per transfer direction and preprocessing scheme; colour = its AUROC."""
    w = s.loc[s.groupby(["direction", "pre"]).auroc_mean.idxmax()]
    fig, ax = plt.subplots(figsize=(2.9, 3.7))
    A = np.array([[w[(w.direction == d) & (w.pre == p)].auroc_mean.iloc[0] for p in PRE] for d in DIRS])
    ax.imshow(A, cmap="Blues", vmin=0.3, vmax=0.95, aspect="auto")
    for i, d in enumerate(DIRS):
        for j, p in enumerate(PRE):
            r = w[(w.direction == d) & (w.pre == p)].iloc[0]
            ax.text(j, i, MSHORT[r.method] + ("$^{\\dagger}$" if r.auroc_mean < 0.5 else ""), ha="center", va="center", fontsize=7,
                    color="white" if A[i, j] > 0.7 else "black")
    ax.set_xticks(range(3)); ax.set_xticklabels(["Std.\n(source)", "Quantile\n(source)", "Std.\n(target)"], fontsize=7)
    ax.set_yticks(range(len(DIRS))); ax.set_yticklabels([d.replace("->", "\u2192") for d in DIRS], fontsize=7)
    for y in (2.5, 5.5, 8.5): ax.axhline(y, color="white", lw=2.2)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0); ax.xaxis.tick_top()
    return fig

def save(fig, path):
    fig.savefig(path, bbox_inches="tight", dpi=DPI); plt.close(fig)

if __name__ == "__main__":
    save(fig1(), "fig1_protocol.png")
    if len(sys.argv) > 1:
        s = _load(sys.argv[1])
        save(fig_auroc(s), "fig2_auroc.png"); save(fig_threshold(s), "fig3_threshold.png"); save(fig_winner(s), "fig4_rank.png")
