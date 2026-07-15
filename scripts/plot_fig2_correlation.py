#!/usr/bin/env python
# Copyright 2026 SandboxAQ. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Supporting code for "Nonequilibrium Chimeric Switching (NEX) Stabilizes
# Binding Free Energy Calculations Across Chemical Space" (SandboxAQ).
# See the LICENSE file for full terms.
"""Reproduce Figure 2: predicted vs experimental DDG correlation (nonchimeric).

Figure 2 is a 1x3 panel of predicted-vs-experimental relative binding free
energy (DDG) correlations for three congeneric series -- CDK2, TYK2, JNK1 --
computed with the *nonchimeric* (direct, one-step) NEQ ATM switch.

The input for each system is a `<SYSTEM>_collated.csv` carrying the RAW
per-edge data: three independent replicate predictions
(`calculated_DDG_0/1/2`, `error_0/1/2`), per-replicate overlap flags
(`left_isoverlapping_i`, `right_isoverlapping_i`), and the experimental value
(`experimental_ddG`). This script computes all reported statistics from that
raw data (nothing is pre-baked):

  * per-edge prediction = mean over overlapping replicates, with SEM
  * RMSE_exp = RMSE of the mean prediction, +/- the std of the per-replicate RMSEs
  * Pearson r of the mean prediction vs experiment, with a hierarchical
    bootstrap 95% CI (resampling edges)

Example:
    python scripts/plot_fig2_correlation.py \
        --data-dir data/fig2 \
        --output fig2_correlation.pdf \
        --seed 0
"""
import argparse
import math
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator
from scipy.stats import pearsonr

# --- Styling (plot appearance constants) ---
FACECOLOR = "white"
SCATTERCOLOR = plt.rcParams["axes.prop_cycle"].by_key()["color"][0]  # matplotlib C0
TEXTCOLOR = "black"
IDEALCOLOR = "black"
SHADECOLOR = "grey"
FONTSIZE_AX_LABEL = 26
FONTSIZE_TXTBOX = 22
FONTSIZE_TICKS = 26
FONTSIZE_PLOT_TITLE = 32
MARKER_SIZE = 11
LINE_WIDTH = 2.5
SPINE_WIDTH = 3.0
TICK_LEN = 16
TICK_WIDTH = 3.0

DDG_COLS = [f"calculated_DDG_{i}" for i in range(3)]
EXP_COL = "experimental_ddG"


def _overlap_mask(df, n=3):
    """(rows x n) boolean mask of overlapping replicates; all-True if no flags."""
    left = [f"left_isoverlapping_{i}" for i in range(n)]
    right = [f"right_isoverlapping_{i}" for i in range(n)]
    if all(c in df.columns for c in left + right):
        return df[left].to_numpy(dtype=bool) & df[right].to_numpy(dtype=bool)
    return np.full((len(df), n), True)


def add_mean_sem(df):
    """Add overlap-filtered mean/std/SEM of the triplicate predictions."""
    mask = _overlap_mask(df)
    ddg = np.where(mask, df[DDG_COLS].to_numpy(dtype=float), np.nan)
    ddg = pd.DataFrame(ddg, index=df.index)
    df["mean_calculated_DDG"] = ddg.mean(axis=1)
    df["std_calculated_DDG"] = ddg.std(axis=1)
    df["sem_calculated_DDG"] = df["std_calculated_DDG"] / np.sqrt(ddg.count(axis=1))
    return df


def rmse_metrics(df):
    """RMSE of the mean prediction, plus mean/std of the per-replicate RMSEs."""
    mask = _overlap_mask(df)
    per_run = []
    for i, col in enumerate(DDG_COLS):
        keep = mask[:, i]
        sub = df.loc[keep, [col, EXP_COL]].dropna()
        if len(sub):
            per_run.append(np.sqrt(np.mean((sub[col] - sub[EXP_COL]) ** 2)))
        else:
            per_run.append(np.nan)
    per_run = np.array(per_run)

    mean_pred = df[["mean_calculated_DDG", EXP_COL]].dropna()
    rmse_of_mean = (
        np.sqrt(np.mean((mean_pred["mean_calculated_DDG"] - mean_pred[EXP_COL]) ** 2))
        if len(mean_pred)
        else np.nan
    )
    return rmse_of_mean, np.nanmean(per_run), np.nanstd(per_run)


def hierarchical_bootstrap_ci(df, num_bootstraps=5000, ci_level=95):
    """Pearson r of mean prediction vs exp, with a resample-edges bootstrap CI."""
    data = df[[EXP_COL] + DDG_COLS].dropna(subset=DDG_COLS, how="all")
    n = len(data)
    if n < 2:
        return np.nan, np.nan, np.nan

    exp = data[EXP_COL].to_numpy()
    ddg = data[DDG_COLS].to_numpy()

    boot = []
    for _ in range(num_bootstraps):
        idx = np.random.choice(n, size=n, replace=True)
        mean_ddg = np.nanmean(ddg[idx], axis=1)
        valid = ~np.isnan(mean_ddg)
        if valid.sum() >= 2:
            boot.append(pearsonr(mean_ddg[valid], exp[idx][valid])[0])

    orig_mean = np.nanmean(ddg, axis=1)
    valid = ~np.isnan(orig_mean)
    r_mean = pearsonr(orig_mean[valid], exp[valid])[0]

    lo = (100 - ci_level) / 2
    return r_mean, np.percentile(boot, lo), np.percentile(boot, 100 - lo)


def plot_panel(ax, df, title, is_first):
    rmse_of_mean, _, rmse_std = rmse_metrics(df)
    r_mean, ci_lo, ci_hi = hierarchical_bootstrap_ci(df)

    exp = df[EXP_COL]
    pred = df["mean_calculated_DDG"]
    sem = df["sem_calculated_DDG"]

    x = exp.dropna()
    y = pred.loc[x.index].dropna()
    a, b = np.polyfit(x, y, 1) if len(x) > 1 else (0.0, 0.0)

    vals = pd.concat([exp, pred - sem, pred + sem]).dropna()
    lo, hi = (vals.min(), vals.max()) if not vals.empty else (-2, 2)
    span = (hi - lo) or 4
    lo, hi = lo - 0.1 * span, hi + 0.1 * span
    lo, hi = min(lo, -1.5), max(hi, 1.5)
    xseq = np.linspace(lo - 1.5, hi + 1.5, 1000)

    ax.errorbar(exp, pred, yerr=sem, fmt="o", color=SCATTERCOLOR,
                markersize=MARKER_SIZE, markeredgecolor="black", zorder=3, capsize=5)
    (fit_line,) = ax.plot(xseq, a * xseq + b, color=SCATTERCOLOR, lw=LINE_WIDTH)
    (ideal_line,) = ax.plot(xseq, xseq, color=IDEALCOLOR, lw=LINE_WIDTH,
                            alpha=0.5, linestyle="dotted")
    ax.fill_between(xseq, xseq - 1.0, xseq + 1.0, alpha=0.1, color=SHADECOLOR)

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")

    stat_text = (
        f"$RMSE_{{exp}} = {rmse_of_mean:.2f} \\pm {rmse_std:.2f}$ kcal/mol\n"
        f"$r = {r_mean:.2f}\\ (CI_{{95\\%}}: [{ci_lo:.2f}, {ci_hi:.2f}])$"
    )
    ax.text(0.02, 0.99, stat_text, transform=ax.transAxes, fontsize=FONTSIZE_TXTBOX,
            alpha=0.7, color=TEXTCOLOR, ha="left", va="top")

    ax.set_xlabel(r"$\Delta\Delta G_{exp}$ (kcal/mol)",
                  fontsize=FONTSIZE_AX_LABEL, color=TEXTCOLOR)
    if is_first:
        ax.set_ylabel(r"$\Delta\Delta G_{pred}$ (kcal/mol)",
                      fontsize=FONTSIZE_AX_LABEL, color=TEXTCOLOR)

    limit = math.ceil(ax.get_xlim()[1])
    ticks = np.unique(np.round(np.linspace(-limit, limit, 5))).astype(int)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.yaxis.set_minor_locator(MultipleLocator(1))
    ax.tick_params(axis="both", colors=TEXTCOLOR, labelsize=FONTSIZE_TICKS,
                   length=TICK_LEN, width=TICK_WIDTH)
    for spine in ax.spines.values():
        spine.set_edgecolor(TEXTCOLOR)
        spine.set_linewidth(SPINE_WIDTH)
    ax.set_facecolor(FACECOLOR)
    ax.set_title(title, fontsize=FONTSIZE_PLOT_TITLE, color=TEXTCOLOR)

    print(f"{title}: RMSE_exp = {rmse_of_mean:.2f} +/- {rmse_std:.2f} kcal/mol, "
          f"r = {r_mean:.2f} (CI95 [{ci_lo:.2f}, {ci_hi:.2f}]), n = {len(df)}")
    return fit_line, ideal_line


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=pathlib.Path,
                        default=pathlib.Path("data/fig2"),
                        help="Dir with {SYSTEM}_collated.csv files")
    parser.add_argument("--systems", nargs="+", default=["CDK2", "TYK2", "JNK1"],
                        help="Systems (panels), in order")
    parser.add_argument("--output", type=pathlib.Path,
                        default=pathlib.Path("fig2_correlation.pdf"))
    parser.add_argument("--seed", type=int, default=0,
                        help="Seed for the bootstrap CI (reproducibility)")
    args = parser.parse_args()

    np.random.seed(args.seed)

    n = len(args.systems)
    fig, axes = plt.subplots(1, n, figsize=(n * 8, 8), dpi=200, facecolor=FACECOLOR)
    axes = np.atleast_1d(axes).ravel()

    fit_line = ideal_line = None
    for i, system in enumerate(args.systems):
        df = pd.read_csv(args.data_dir / f"{system}_collated.csv")
        for c in DDG_COLS + [f"error_{j}" for j in range(3)] + [EXP_COL]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        df = add_mean_sem(df)
        fit_line, ideal_line = plot_panel(axes[i], df, system, is_first=(i == 0))

    if fit_line is not None:
        fig.legend([fit_line, ideal_line], ["fit", "ideal"], loc="lower center",
                   ncol=2, fontsize=FONTSIZE_AX_LABEL, frameon=False)
    fig.subplots_adjust(wspace=0.3, bottom=0.18, top=0.92, left=0.06, right=0.98)
    fig.savefig(str(args.output), facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigure 2 saved to {args.output}")


if __name__ == "__main__":
    main()
