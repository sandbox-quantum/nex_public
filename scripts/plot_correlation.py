#!/usr/bin/env python
# Copyright 2026 SandboxAQ. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Supporting code for "Nonequilibrium Chimeric Switching (NEX) Stabilizes
# Binding Free Energy Calculations Across Chemical Space" (SandboxAQ).
# See the LICENSE file for full terms.
"""Plot computed vs experimental DDG correlation for a congeneric series.

Example:
    python scripts/plot_correlation.py \
        --data data/tyk2_results/TYK2_collated.csv \
        --output correlation_plot.pdf
"""
import argparse
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


def compute_statistics(
    experimental: np.ndarray, computed: np.ndarray
) -> dict[str, float]:
    """Compute correlation statistics."""
    diff = computed - experimental
    rmse = np.sqrt(np.mean(diff**2))
    mue = np.mean(np.abs(diff))
    r2 = np.corrcoef(experimental, computed)[0, 1] ** 2
    tau, tau_p = stats.kendalltau(experimental, computed)
    rho, rho_p = stats.spearmanr(experimental, computed)
    return {
        "RMSE": rmse,
        "MUE": mue,
        "R²": r2,
        "Kendall τ": tau,
        "Spearman ρ": rho,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=pathlib.Path,
                        default=pathlib.Path("data/tyk2_results/TYK2_collated.csv"),
                        help="Path to CSV with calculated_DDG, error, and experimental_ddG columns")
    parser.add_argument("--output", type=pathlib.Path,
                        default=pathlib.Path("correlation_plot.pdf"),
                        help="Output figure path (PDF or PNG)")
    args = parser.parse_args()

    df = pd.read_csv(args.data)

    experimental = df["experimental_ddG"].values
    computed = df["calculated_DDG"].values
    errors = df["error"].values

    stats_dict = compute_statistics(experimental, computed)

    # Plot
    fig, ax = plt.subplots(figsize=(7, 7))

    lim_min = min(experimental.min(), computed.min()) - 1.0
    lim_max = max(experimental.max(), computed.max()) + 1.0
    lim = [lim_min, lim_max]

    ax.fill_between(lim, [lim[0] - 1, lim[1] - 1], [lim[0] + 1, lim[1] + 1],
                     alpha=0.15, color="grey", label="±1 kcal/mol")
    ax.plot(lim, lim, "k--", linewidth=1, alpha=0.5, label="y = x")

    ax.errorbar(experimental, computed, yerr=errors,
                fmt="o", color="#2166ac", markersize=6,
                ecolor="#92c5de", elinewidth=1.5, capsize=3,
                label="Edges", zorder=5)

    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel(r"Experimental $\Delta\Delta G$ (kcal/mol)", fontsize=12)
    ax.set_ylabel(r"Computed $\Delta\Delta G$ (kcal/mol)", fontsize=12)
    ax.set_title("TYK2: NEQ ATM Switching", fontsize=14)

    stats_text = "\n".join(f"{k}: {v:.2f}" for k, v in stats_dict.items())
    ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
            fontsize=10, verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8))

    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.savefig(str(args.output), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Correlation plot saved to {args.output}")
    print(f"Statistics: {stats_dict}")


if __name__ == "__main__":
    main()
