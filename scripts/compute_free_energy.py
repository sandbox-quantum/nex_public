#!/usr/bin/env python
# Copyright 2026 SandboxAQ. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Supporting code for "Nonequilibrium Chimeric Switching (NEX) Stabilizes
# Binding Free Energy Calculations Across Chemical Space" (SandboxAQ).
# See the LICENSE file for full terms.
"""Compute relative binding free energy from NEQ switching work data using BAR.

This script:
  1. Loads protocol work values from a pickle file (nex_switch_store.pkl)
  2. Computes DDG using pymbar BAR for left leg (1 <-> int) and right leg (int <-> 2)
  3. Performs bootstrap BAR and KS normality test
  4. Generates work distribution histograms
  5. Writes results to CSV

Example:
    python scripts/compute_free_energy.py \
        --work-pkl data/tyk2_jmc_23_ejm_55/nex_switch_store.pkl \
        --output-dir results/jmc_23_ejm_55 \
        --ligand-1 jmc_23 --ligand-2 ejm_55
"""
import argparse
import logging
import pathlib
import pickle

import numpy as np
import pandas as pd
from pymbar import bar

from nex.analysis import (
    bootstrap_bar,
    check_overlap_heuristic,
    plot_works,
    test_bootstrap_normality,
)
from nex.constants import compute_kbt

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
_LOGGER = logging.getLogger(__name__)


def _clean_works(raw: list) -> np.ndarray:
    """Filter None and non-finite values from work array."""
    arr = np.array([w for w in raw if w is not None], dtype=float)
    return arr[np.isfinite(arr)]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-pkl", type=pathlib.Path, required=True,
                        help="Path to nex_switch_store.pkl")
    parser.add_argument("--output-dir", type=pathlib.Path, required=True,
                        help="Output directory for results")
    parser.add_argument("--ligand-1", type=str, default="ligand_1",
                        help="Name of ligand 1")
    parser.add_argument("--ligand-2", type=str, default="ligand_2",
                        help="Name of ligand 2")
    parser.add_argument("--temperature", type=float, default=298.15,
                        help="Temperature in K (default: 298.15)")
    parser.add_argument("--num-bootstraps", type=int, default=1000,
                        help="Number of bootstrap iterations (default: 1000)")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    kBT = compute_kbt()
    _LOGGER.info("kBT = %.4f kcal/mol", kBT)

    # Load work data
    _LOGGER.info("Loading work data from %s", args.work_pkl)
    with open(args.work_pkl, "rb") as f:
        work_store = pickle.load(f)

    one_to_int = _clean_works(work_store["1_to_int"])
    int_to_one = _clean_works(work_store["int_to_1"])
    int_to_two = _clean_works(work_store["int_to_2"])
    two_to_int = _clean_works(work_store["2_to_int"])

    _LOGGER.info("Work counts — 1→int: %d, int→1: %d, int→2: %d, 2→int: %d",
                 len(one_to_int), len(int_to_one), len(int_to_two), len(two_to_int))

    # BAR estimation (works are in kT)
    left_result = bar(one_to_int, int_to_one)
    right_result = bar(int_to_two, two_to_int)

    ddg_kT = left_result["Delta_f"] + right_result["Delta_f"]
    ddg_err_kT = np.sqrt(left_result["dDelta_f"]**2 + right_result["dDelta_f"]**2)

    ddg_kcal = ddg_kT * kBT
    ddg_err_kcal = ddg_err_kT * kBT

    _LOGGER.info("BAR DDG = %.3f ± %.3f kcal/mol", ddg_kcal, ddg_err_kcal)

    # Bootstrap BAR + KS test
    left_boot_mean, left_boot_std, left_boot_fs = bootstrap_bar(
        one_to_int, int_to_one, args.num_bootstraps
    )
    left_pass, left_pval = test_bootstrap_normality(left_boot_fs)

    right_boot_mean, right_boot_std, right_boot_fs = bootstrap_bar(
        int_to_two, two_to_int, args.num_bootstraps
    )
    right_pass, right_pval = test_bootstrap_normality(right_boot_fs)

    # Overlap heuristic
    left_overlap = check_overlap_heuristic(one_to_int, -int_to_one)
    right_overlap = check_overlap_heuristic(int_to_two, -two_to_int)

    _LOGGER.info("Left leg: bootstrap DDG=%.3f±%.3f kT, KS pass=%s (p=%.3f), overlap=%.3f",
                 left_boot_mean, left_boot_std, left_pass, left_pval, left_overlap)
    _LOGGER.info("Right leg: bootstrap DDG=%.3f±%.3f kT, KS pass=%s (p=%.3f), overlap=%.3f",
                 right_boot_mean, right_boot_std, right_pass, right_pval, right_overlap)

    # Plot work distributions (in kcal/mol)
    plot_path = args.output_dir / f"{args.ligand_1}_{args.ligand_2}.work_plots.pdf"
    plot_works(
        one_to_int_works=one_to_int * kBT,
        int_to_one_works=int_to_one * kBT,
        int_to_two_works=int_to_two * kBT,
        two_to_int_works=two_to_int * kBT,
        ddg_one_to_int=left_result["Delta_f"] * kBT,
        ddg_int_to_two=right_result["Delta_f"] * kBT,
        error_one_to_int=left_result["dDelta_f"] * kBT,
        error_int_to_two=right_result["dDelta_f"] * kBT,
        out_path=plot_path,
        edge_1_name=args.ligand_1,
        edge_2_name=args.ligand_2,
    )
    _LOGGER.info("Work distribution plot saved to %s", plot_path)

    # Write CSV
    result = {
        "Ligand_1": args.ligand_1,
        "Ligand_2": args.ligand_2,
        "calculated_DDG": ddg_kcal,
        "error": ddg_err_kcal,
        "left_leg_bootstrap_DDG": left_boot_mean * kBT,
        "left_leg_bootstrap_error": left_boot_std * kBT,
        "left_leg_p_value": left_pval,
        "left_leg_ks_pass": left_pass,
        "right_leg_bootstrap_DDG": right_boot_mean * kBT,
        "right_leg_bootstrap_error": right_boot_std * kBT,
        "right_leg_p_value": right_pval,
        "right_leg_ks_pass": right_pass,
        "left_overlap": left_overlap,
        "right_overlap": right_overlap,
    }

    csv_path = args.output_dir / "free_energy.csv"
    pd.DataFrame([result]).to_csv(csv_path, index=False)
    _LOGGER.info("Results saved to %s", csv_path)
    _LOGGER.info("DDG(%s → %s) = %.3f ± %.3f kcal/mol",
                 args.ligand_1, args.ligand_2, ddg_kcal, ddg_err_kcal)


if __name__ == "__main__":
    main()
