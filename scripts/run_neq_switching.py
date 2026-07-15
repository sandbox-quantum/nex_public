#!/usr/bin/env python
# Copyright 2026 SandboxAQ. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Supporting code for "Nonequilibrium Chimeric Switching (NEX) Stabilizes
# Binding Free Energy Calculations Across Chemical Space" (SandboxAQ).
# See the LICENSE file for full terms.
"""Run NEQ ATM switching for a single relative binding free energy edge.

This script performs:
  1. Equilibrium warmup MD at three states (endstate 1, endstate 2, chimeric intermediate)
  2. Snapshot collection from each equilibrium state
  3. Nonequilibrium switching in all 4 directions
  4. Saves protocol work values to a pickle file

Example (demo mode — fast smoke test):
    python scripts/run_neq_switching.py \
        --system data/tyk2_jmc_23_ejm_55/atm_system.xml \
        --state data/tyk2_jmc_23_ejm_55/equilibrated.xml \
        --topology data/tyk2_jmc_23_ejm_55/equilibrated.pdb \
        --output-dir results/jmc_23_ejm_55 \
        --demo

Production runs used: warmup_steps=625000, num_snapshots=100, num_replicas=3,
num_steps_neq_switch=50000. Use these values (the defaults) for publishable results.
"""
import argparse
import logging
import pathlib

import openmm
import openmm.app

from nex.constants import TEMPERATURE
from nex.simulate import collect_snapshots, run_equilibrium_md
from nex.states import create_state_dicts
from nex.switching import run_all_switches

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
_LOGGER = logging.getLogger(__name__)

PRODUCTION_PARAMS = {
    "warmup_steps": 625_000,
    "warmup_report_interval": 125_000,
    "snapshot_interval": 125_000,
    "num_snapshots": 100,
    "num_replicas": 3,
    "num_steps_neq_switch": 50_000,
    "switching_report_interval": 1_000,
}

DEMO_PARAMS = {
    "warmup_steps": 5_000,
    "warmup_report_interval": 5_000,
    "snapshot_interval": 5_000,
    "num_snapshots": 1,
    "num_replicas": 1,
    "num_steps_neq_switch": 5_000,
    "switching_report_interval": 1_000,
}

ATM_STATES = {
    "lambda_1": [0.0, 0.0, 0.5, 0.5],
    "lambda_2": [0.0, 0.0, 0.5, 0.5],
    "direction": [1, -1, 1, -1],
    "alpha": [0.10, 0.10, 0.10, 0.10],
    "u0": [110.0, 110.0, 110.0, 110.0],
    "w0": [0.0, 0.0, 0.0, 0.0],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", type=pathlib.Path, required=True,
                        help="Path to ATM-equipped OpenMM System XML")
    parser.add_argument("--state", type=pathlib.Path, required=True,
                        help="Path to equilibrated OpenMM State XML")
    parser.add_argument("--topology", type=pathlib.Path, required=True,
                        help="Path to topology PDB file")
    parser.add_argument("--output-dir", type=pathlib.Path, required=True,
                        help="Output directory for results")
    parser.add_argument("--platform", type=str, default="CUDA",
                        choices=["CUDA", "OpenCL", "CPU", "Reference"],
                        help="OpenMM platform (default: CUDA)")
    parser.add_argument("--demo", action="store_true",
                        help="Use reduced parameters for quick smoke test")
    args = parser.parse_args()

    params = DEMO_PARAMS if args.demo else PRODUCTION_PARAMS
    if args.demo:
        _LOGGER.info("DEMO MODE: using reduced parameters for smoke test")
    else:
        _LOGGER.info("PRODUCTION MODE: this will take hours on GPU")

    _LOGGER.info("Parameters: %s", params)

    # Load inputs
    _LOGGER.info("Loading system from %s", args.system)
    system = openmm.XmlSerializer.deserialize(args.system.read_text())

    _LOGGER.info("Loading state from %s", args.state)
    initial_state = openmm.XmlSerializer.deserialize(args.state.read_text())

    _LOGGER.info("Loading topology from %s", args.topology)
    pdb = openmm.app.PDBFile(str(args.topology))
    topology = pdb.topology

    # Create output directories
    snapshot_dir = args.output_dir / "end_points"
    work_dir = args.output_dir / "sampled_works"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Create ATM state parameter dicts
    state_dicts = create_state_dicts(**ATM_STATES)

    # Phase 1: Warmup at 3 states
    warmup_tags = [
        (0, "warmup_1"),   # endstate 1: lambda=0, dir=+1
        (1, "warmup_2"),   # endstate 2: lambda=0, dir=-1
        (2, "warmup_int"), # chimeric: lambda=0.5, dir=+1
    ]

    warmup_states = {}
    for state_idx, tag in warmup_tags:
        _LOGGER.info("Warmup: %s (state %d)", tag, state_idx)
        warmup_states[tag] = run_equilibrium_md(
            system=system,
            topology=topology,
            initial_state=initial_state,
            atm_params=state_dicts[state_idx],
            n_steps=params["warmup_steps"],
            report_interval=params["warmup_report_interval"],
            temperature=TEMPERATURE,
            output_dir=snapshot_dir,
            tag=tag,
            platform_name=args.platform,
        )

    # Phase 2: Collect snapshots from each warmed state
    snapshot_configs = [
        ("warmup_1", 0, "snapshots_1"),
        ("warmup_2", 1, "snapshots_2"),
        ("warmup_int", 2, "snapshots_int"),
    ]

    all_snapshot_files = {"snapshots_1": [], "snapshots_2": [], "snapshots_int": []}

    for warmup_tag, state_idx, snap_key in snapshot_configs:
        for replica in range(params["num_replicas"]):
            tag = f"{snap_key}.{replica + 1}"
            _LOGGER.info("Collecting snapshots: %s", tag)
            paths = collect_snapshots(
                system=system,
                topology=topology,
                initial_state=warmup_states[warmup_tag],
                atm_params=state_dicts[state_idx],
                n_snapshots=params["num_snapshots"],
                snapshot_interval=params["snapshot_interval"],
                temperature=TEMPERATURE,
                output_dir=snapshot_dir,
                tag=tag,
                platform_name=args.platform,
            )
            all_snapshot_files[snap_key].extend(paths)

    _LOGGER.info("Snapshot counts: %s",
                 {k: len(v) for k, v in all_snapshot_files.items()})

    # Phase 3: Run all 4 NEQ switch directions
    _LOGGER.info("Starting NEQ switches...")
    work_store = run_all_switches(
        system=system,
        topology=topology,
        snapshot_files=all_snapshot_files,
        n_steps=params["num_steps_neq_switch"],
        temperature=TEMPERATURE,
        report_interval=params["switching_report_interval"],
        output_dir=work_dir,
        platform_name=args.platform,
    )

    # Summary
    for direction, works in work_store.items():
        valid = [w for w in works if w is not None]
        _LOGGER.info("%s: %d/%d valid switches", direction, len(valid), len(works))

    _LOGGER.info("Done. Results saved to %s", args.output_dir)


if __name__ == "__main__":
    main()
