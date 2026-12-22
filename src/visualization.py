"""Plotting helpers (matplotlib).  Figures are saved to results/figures/.
Model identity uses the categorical palette in fixed order.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .preprocessing import PROJECT_ROOT

FIG_DIR = PROJECT_ROOT / "results" / "figures"
SINK_C, SOURCE_C, NEUTRAL_C = "#257de0", "#ec4647", "#9c9c9c"
TEXT2 = "#666666"
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
               "#6a4ce2", "#ec4647"]
SEQ_CMAP = "Blues"
DIV_CMAP = "RdBu_r"   # blue (negative) <-> red (positive), grey-white midpoint

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
    "xtick.color": TEXT2, "ytick.color": TEXT2, "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False,
})

NEE_LABEL = r"NEE (g C m$^{-2}$ d$^{-1}$)"


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")


def obs_vs_pred(pred: pd.DataFrame, title="", ax=None, lim=(-25, 18)):
    """Hexbin density of observed vs predicted with 1:1 line and sign quadrants."""
    ax = ax or plt.subplots(figsize=(4.4, 4))[1]
    hb = ax.hexbin(pred.obs, pred.pred, gridsize=70, cmap=SEQ_CMAP, mincnt=1, bins="log",
                   extent=(*lim, *lim), linewidths=0)
    ax.plot(lim, lim, color="#191919", lw=1, label="1:1")
    ax.axhline(0, color=NEUTRAL_C, lw=0.8)
    ax.axvline(0, color=NEUTRAL_C, lw=0.8)
    ax.set(xlim=lim, ylim=lim, xlabel="Observed " + NEE_LABEL,
           ylabel="Predicted " + NEE_LABEL, title=title)
    ax.text(0.03, 0.97, "sink → sink", transform=ax.transAxes, va="top", color=TEXT2, fontsize=7)
    ax.text(0.97, 0.03, "source → source", transform=ax.transAxes, ha="right", color=TEXT2,
            fontsize=7)
    ax.set_aspect("equal")
    return ax, hb


def residual_panels(pred: pd.DataFrame, title=""):
    res = pred.pred - pred.obs
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    sink = pred.obs < 0
    bins = np.linspace(-12, 12, 81)
    axes[0].hist(res[sink], bins=bins, color=SINK_C, alpha=0.75, label="obs sink (NEE<0)")
    axes[0].hist(res[~sink], bins=bins, color=SOURCE_C, alpha=0.6, label="obs source (NEE≥0)")
    axes[0].axvline(0, color="#191919", lw=0.8)
    axes[0].set(xlabel="Residual pred − obs " + NEE_LABEL, ylabel="Count",
                title=f"Residual distribution {title}")
    axes[0].legend()
    axes[1].hexbin(pred.obs, res, gridsize=70, cmap=SEQ_CMAP, mincnt=1, bins="log",
                   linewidths=0)
    # binned mean residual
    b = pd.cut(pred.obs, np.arange(-25, 19, 1.5))
    m = res.groupby(b, observed=True).mean()
    axes[1].plot([i.mid for i in m.index], m.values, color="#f47230", lw=2,
                 label="binned mean")
    axes[1].axhline(0, color="#191919", lw=0.8)
    axes[1].set(xlabel="Observed " + NEE_LABEL, ylabel="Residual",
                title="Residuals vs observed")
    axes[1].legend()
    fig.tight_layout()
    return fig


def per_site_bars(site_df: pd.DataFrame, metrics=("rmse", "r2", "balanced_accuracy", "mcc"),
                  title=""):
    d = site_df.sort_values("rmse")
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.0 * len(metrics), 9), sharey=True)
    y = np.arange(len(d))
    for ax, m in zip(axes, metrics):
        v = d[m].to_numpy(float)
        ax.barh(y, np.nan_to_num(v), color=CATEGORICAL[0], height=0.7)
        med = np.nanmedian(v)
        ax.axvline(med, color="#f47230", lw=1.5, label=f"median {med:.2f}")
        ax.set_title(m.upper() if m in ("rmse", "mae", "mcc") else m.replace("_", " "))
        ax.legend(loc="lower right", fontsize=7)
        if m == "r2":
            ax.set_xlim(max(-1.5, np.nanmin(v) - 0.1), 1)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{s} (n={n})" for s, n in zip(d.site_id, d.n)], fontsize=6.5)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def confusion_plot(cm: pd.DataFrame, title="", ax=None):
    ax = ax or plt.subplots(figsize=(3.6, 3.2))[1]
    v = cm.to_numpy()
    norm = v / v.sum(axis=1, keepdims=True)
    ax.imshow(norm, cmap=SEQ_CMAP, vmin=0, vmax=1)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            ax.text(j, i, f"{v[i, j]:,}\n{norm[i, j]:.0%}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.55 else "#191919", fontsize=8)
    ax.set_xticks(range(v.shape[1]), [c.replace("pred_", "") for c in cm.columns])
    ax.set_yticks(range(v.shape[0]), [c.replace("obs_", "") for c in cm.index])
    ax.set(xlabel="Predicted", ylabel="Observed", title=title)
    ax.grid(False)
    return ax


def model_comparison_plot(per_site: pd.DataFrame, models: list[str],
                          metrics=("rmse", "r2", "balanced_accuracy", "mcc")):
    """Box plots of per-tower metric distributions (each tower = one point)."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.3 * len(metrics), 0.35 * len(models) + 1.5),
                             sharey=True)
    for ax, m in zip(axes, metrics):
        data = [per_site.loc[per_site.model == mod, m].dropna().to_numpy() for mod in models]
        bp = ax.boxplot(data, vert=False, widths=0.6, patch_artist=True, showfliers=False,
                        medianprops=dict(color="#f47230", lw=1.8))
        for patch in bp["boxes"]:
            patch.set(facecolor="#cce3fd", edgecolor=CATEGORICAL[0])
        ax.set_title(m.upper() if m in ("rmse", "mae", "mcc") else m.replace("_", " "))
        if m == "r2":
            ax.set_xlim(-1, 1)
    axes[0].set_yticks(range(1, len(models) + 1), models)
    fig.tight_layout()
    return fig
