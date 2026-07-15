#!/usr/bin/env python
# Copyright 2026 SandboxAQ. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Supporting code for "Nonequilibrium Chimeric Switching (NEX) Stabilizes
# Binding Free Energy Calculations Across Chemical Space" (SandboxAQ).
# See the LICENSE file for full terms.
"""Reproduce Figure 3: forward/backward NEQ work distributions for one edge.

Figure 3 is a 3x2 grid for a single CDK2 edge (`receptor_30_31`) contrasting
chimeric and nonchimeric nonequilibrium (NEQ) switching. Left column = protocol
work vs lambda trajectories; right column = forward/backward final-work
histograms (blue = forward, orange = backward, sign-flipped so the two overlap).

  * Row 1 -- chimeric leg 1: 1 -> int (forward) and int -> 1 (backward)
  * Row 2 -- chimeric leg 2: int -> 2 (forward) and 2 -> int (backward)
  * Row 3 -- nonchimeric direct: 1 -> 2 (forward) and 2 -> 1 (backward)

Chimeric switches (through the intermediate) give tight, overlapping work
distributions (~10-100 kcal/mol); the nonchimeric direct switch gives broad,
poorly overlapping work (~+/-1000 kcal/mol) -- the motivation for the chimeric
protocol.

Input is the compact `cdk2_receptor_30_31_works.npz` in `data/fig3/` (a
distilled form of the full per-edge simulation output; see `data/README.md`
for provenance). Work is stored raw (kT); this script applies the
kT -> kcal/mol factor. Trajectories are stored flat (concatenated over
snapshots) with a per-snapshot `_len` array, since switch lengths are not
uniform.

Example:
    python scripts/plot_fig3_work_distributions.py \
        --npz data/fig3/cdk2_receptor_30_31_works.npz \
        --output fig3_work_distributions.pdf
"""
import argparse
import pathlib

import matplotlib.pyplot as plt
import numpy as np

# --- Styling (plot appearance constants) ---
FACECOLOR = "white"
TEXTCOLOR = "black"
FONTSIZE_AX_LABEL = 26 * 1.15
FONTSIZE_TICKS = 26 * 1.15
LINE_WIDTH = 2.5
SPINE_WIDTH = 3.0
TICK_LEN = 16
TICK_WIDTH = 3.0

KT_TO_KCAL_MOL = 0.596
WORK_FILTER = 1000.0  # drop trajectories whose |work| exceeds this (kcal/mol)


def split_segments(work_flat, lam_flat, lengths):
    """Reconstruct per-snapshot (lambda, work) arrays from the flat layout."""
    out = []
    offset = 0
    for n in lengths:
        out.append((lam_flat[offset:offset + n], work_flat[offset:offset + n]))
        offset += n
    return out


def finals_from_segments(segments):
    """Final cumulative work of each trajectory (kcal/mol), finite only."""
    vals = [w[-1] * KT_TO_KCAL_MOL for _, w in segments if len(w)]
    return np.array([v for v in vals if np.isfinite(v)])


def style_ax(ax):
    ax.tick_params(axis="both", colors=TEXTCOLOR, labelsize=FONTSIZE_TICKS,
                   length=TICK_LEN, width=TICK_WIDTH)
    for spine in ax.spines.values():
        spine.set_edgecolor(TEXTCOLOR)
        spine.set_linewidth(SPINE_WIDTH)
    ax.set_facecolor(FACECOLOR)


def plot_trajectories(ax, fwd_segments, bwd_segments, prepend_zero, ylim=None):
    """Left-column work-vs-lambda plot: forward (C0), backward negated (C1)."""
    for color, segments, sign in [("C0", fwd_segments, 1.0), ("C1", bwd_segments, -1.0)]:
        for lam, work in segments:
            w = sign * work * KT_TO_KCAL_MOL
            l = lam
            if prepend_zero:
                w = np.concatenate([[0.0], w])
                l = np.concatenate([[0.0], l])
            if not np.isfinite(w).all():
                continue
            if np.all(np.abs(w) < WORK_FILTER):
                ax.plot(l, w, color=color, alpha=1.0, lw=LINE_WIDTH)
    ax.set_xlim(0, 1)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_ylabel("work (kcal/mol)", fontsize=FONTSIZE_AX_LABEL, color=TEXTCOLOR)
    style_ax(ax)


def plot_histogram(ax, fwd_finals, bwd_finals, xlim, nbins, inset_bounds=None,
                   inset_pos=None):
    """Right-column normalized fwd/bwd histogram (bwd already sign-flipped)."""
    both = np.concatenate([fwd_finals, bwd_finals])
    bins = np.histogram_bin_edges(both, bins=nbins)

    def _hist(a, target, edges, hatch, color):
        if len(a):
            target.hist(a, bins=edges, weights=np.ones_like(a) / len(a),
                        facecolor="none", edgecolor=color, hatch=hatch,
                        linewidth=LINE_WIDTH)

    _hist(fwd_finals, ax, bins, "\\", "C0")
    _hist(bwd_finals, ax, bins, "//", "C1")
    ax.set_ylabel("probability", fontsize=FONTSIZE_AX_LABEL, color=TEXTCOLOR)
    ax.set_xlim(*xlim)
    style_ax(ax)

    if inset_bounds is not None:
        axin = ax.inset_axes(inset_pos)
        edges = np.linspace(inset_bounds[0], inset_bounds[1], 21)
        _hist(fwd_finals, axin, edges, "\\", "C0")
        _hist(bwd_finals, axin, edges, "//", "C1")
        axin.set_xlim(*inset_bounds)
        axin.tick_params(axis="both", labelsize=FONTSIZE_TICKS)
        for spine in axin.spines.values():
            spine.set_edgecolor(TEXTCOLOR)
        axin.set_facecolor(FACECOLOR)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--npz", type=pathlib.Path,
                        default=pathlib.Path("data/fig3/cdk2_receptor_30_31_works.npz"))
    parser.add_argument("--output", type=pathlib.Path,
                        default=pathlib.Path("fig3_work_distributions.pdf"))
    args = parser.parse_args()

    d = np.load(args.npz, allow_pickle=False)

    def segs(name):
        return split_segments(d[f"{name}_work"], d[f"{name}_lam"], d[f"{name}_len"])

    chim = {p: segs(f"chim_{p}") for p in
            ["1_to_int", "int_to_1", "2_to_int", "int_to_2"]}
    nonchim = {p: segs(f"nonchim_{p}") for p in ["1_to_2", "2_to_1"]}

    fig = plt.figure(figsize=(18.75, 18.75))
    gs = fig.add_gridspec(3, 2, width_ratios=[0.5, 1])

    # Row 1 -- chimeric leg 1 (1 <-> int)
    plot_trajectories(fig.add_subplot(gs[0, 0]), chim["1_to_int"], chim["int_to_1"],
                      prepend_zero=True)
    plot_histogram(fig.add_subplot(gs[0, 1]),
                   finals_from_segments(chim["1_to_int"]),
                   -finals_from_segments(chim["int_to_1"]),
                   xlim=(10, 100), nbins=50,
                   inset_bounds=(10, 30), inset_pos=[0.55, 0.55, 0.4, 0.4])

    # Row 2 -- chimeric leg 2 (int <-> 2)
    plot_trajectories(fig.add_subplot(gs[1, 0]), chim["int_to_2"], chim["2_to_int"],
                      prepend_zero=True)
    plot_histogram(fig.add_subplot(gs[1, 1]),
                   finals_from_segments(chim["int_to_2"]),
                   -finals_from_segments(chim["2_to_int"]),
                   xlim=(-100, -10), nbins=50,
                   inset_bounds=(-30, -10), inset_pos=[0.10, 0.55, 0.4, 0.4])

    # Row 3 -- nonchimeric direct (1 <-> 2); histogram uses the JSON final works
    ax20 = fig.add_subplot(gs[2, 0])
    plot_trajectories(ax20, nonchim["1_to_2"], nonchim["2_to_1"],
                      prepend_zero=False, ylim=(-750, 1000))
    ax20.set_xlabel(r"$\lambda$", fontsize=FONTSIZE_AX_LABEL, color=TEXTCOLOR)

    ax21 = fig.add_subplot(gs[2, 1])
    plot_histogram(ax21,
                   d["nonchim_1_to_2_final"] * KT_TO_KCAL_MOL,
                   -d["nonchim_2_to_1_final"] * KT_TO_KCAL_MOL,
                   xlim=(-750, 1000), nbins=200,
                   inset_bounds=(-100, 100), inset_pos=[0.55, 0.55, 0.4, 0.4])
    ax21.set_xlabel("work (kcal/mol)", fontsize=FONTSIZE_AX_LABEL, color=TEXTCOLOR)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(str(args.output), facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"Figure 3 saved to {args.output}")


if __name__ == "__main__":
    main()
