# Copyright 2026 SandboxAQ. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Supporting code for "Nonequilibrium Chimeric Switching (NEX) Stabilizes
# Binding Free Energy Calculations Across Chemical Space" (SandboxAQ).
# See the LICENSE file for full terms.
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import seaborn as sns
from pymbar import bar
from scipy.stats import kstest

COLORS = [c["color"] for c in plt.rcParams["axes.prop_cycle"]]


def bootstrap_bar(
    forward_works: npt.NDArray,
    backward_works: npt.NDArray,
    num_bootstraps: int = 1000,
) -> tuple[float, float, npt.NDArray]:
    """Bootstrap the BAR estimator.

    Returns (mean, std, array_of_estimates) in the same units as input (kT).
    """
    bar_estimates = []
    for _ in range(num_bootstraps):
        fw = np.random.choice(forward_works, size=len(forward_works), replace=True)
        bw = np.random.choice(backward_works, size=len(backward_works), replace=True)
        try:
            result = bar(fw, bw)
            bar_estimates.append(result["Delta_f"])
        except RuntimeError:
            continue

    bar_estimates = np.array(bar_estimates)
    return np.mean(bar_estimates), np.std(bar_estimates), bar_estimates


def test_bootstrap_normality(
    bar_estimates: npt.NDArray,
    confidence_level: float = 0.95,
) -> tuple[bool, float]:
    """KS test for normality of bootstrap distribution."""
    if len(bar_estimates) < 2:
        return False, 0.0

    boot_mean = np.mean(bar_estimates)
    boot_std = np.std(bar_estimates)

    if boot_std == 0:
        return False, 0.0

    _, p_value = kstest(bar_estimates, "norm", args=(boot_mean, boot_std))
    passes = p_value >= (1 - confidence_level)
    return passes, p_value


def check_overlap_heuristic(
    data1: npt.NDArray,
    data2: npt.NDArray,
    num_bins: int = 50,
) -> float:
    """Compute histogram overlap area between two distributions."""
    min_val = min(np.nanmin(data1), np.nanmin(data2))
    max_val = max(np.nanmax(data1), np.nanmax(data2))
    bins = np.linspace(min_val, max_val, num_bins)

    hist1, _ = np.histogram(data1, bins=bins, density=True)
    hist2, _ = np.histogram(data2, bins=bins, density=True)

    return float(np.sum(np.minimum(hist1, hist2)) * (bins[1] - bins[0]))


def confidence_interval(data: npt.NDArray, confidence: float = 0.95):
    """Compute empirical confidence interval using percentiles."""
    if len(data) == 0:
        return None, None
    alpha = 1.0 - confidence
    return (
        np.nanpercentile(data, 100 * alpha / 2),
        np.nanpercentile(data, 100 * (1 - alpha / 2)),
    )


def plot_single_work_distribution(
    forward_works: npt.NDArray,
    backward_works: npt.NDArray,
    bar_result: float,
    bar_error: float,
    title: str,
    forward_label: str,
    backward_label: str,
    num_bins: int = 50,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot forward and backward work distributions on a single axes."""
    if ax is None:
        _, ax = plt.subplots()

    min_val = min(np.nanmin(forward_works), np.nanmin(-backward_works))
    max_val = max(np.nanmax(forward_works), np.nanmax(-backward_works))
    bins = np.linspace(min_val, max_val, num_bins)

    sns.histplot(forward_works, bins=bins, kde=True, ax=ax, stat="density",
                 color=COLORS[0], alpha=0.6, label=forward_label)
    sns.rugplot(forward_works, ax=ax, color=COLORS[0], alpha=0.6, height=0.02)

    sns.histplot(-backward_works, bins=bins, kde=True, ax=ax, stat="density",
                 color=COLORS[1], label=backward_label)
    sns.rugplot(-backward_works, ax=ax, color=COLORS[1], height=0.02)

    fwd_ci = confidence_interval(forward_works)
    bwd_ci = confidence_interval(-backward_works)
    ax.set_xlim(min(fwd_ci[0], bwd_ci[0]), max(fwd_ci[1], bwd_ci[1]))

    ax.axvline(x=bar_result, color="black", linewidth=2, label=r"BAR $\Delta G$")
    ax.axvline(x=bar_result - bar_error, color="grey", ls=":", linewidth=2,
               label=r"BAR $\delta \Delta G$")
    ax.axvline(x=bar_result + bar_error, color="grey", ls=":", linewidth=2)
    ax.legend()
    ax.set_xlabel("work [kcal/mol]")
    ax.set_title(title)
    return ax


def plot_works(
    one_to_int_works: npt.NDArray,
    int_to_one_works: npt.NDArray,
    int_to_two_works: npt.NDArray,
    two_to_int_works: npt.NDArray,
    ddg_one_to_int: float,
    ddg_int_to_two: float,
    error_one_to_int: float,
    error_int_to_two: float,
    out_path: pathlib.Path,
    edge_1_name: str,
    edge_2_name: str,
    **subplots_kwargs,
) -> None:
    """Plot forward/backward work histograms for both legs (in kcal/mol)."""
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(14, 5), **subplots_kwargs)

    ddg = ddg_one_to_int + ddg_int_to_two
    ddg_error = np.sqrt(error_one_to_int**2 + error_int_to_two**2)
    fig.suptitle(
        f"{edge_1_name} → {edge_2_name} "
        + r"$\Delta\Delta$G"
        + f" {ddg:.2f} ± {ddg_error:.2f} kcal/mol"
    )

    plot_info = [
        (one_to_int_works, int_to_one_works, ddg_one_to_int, error_one_to_int,
         "left leg", "1 → Intermediate", "Intermediate → 1"),
        (int_to_two_works, two_to_int_works, ddg_int_to_two, error_int_to_two,
         "right leg", "Intermediate → 2", "2 → Intermediate"),
    ]

    for idx, (fw, bw, res, err, title, fl, bl) in enumerate(plot_info):
        plot_single_work_distribution(
            forward_works=fw, backward_works=bw,
            bar_result=res, bar_error=err,
            title=f"Work distributions: {title}",
            forward_label=fl, backward_label=bl,
            ax=axes[idx],
        )

    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    plt.close(fig)
