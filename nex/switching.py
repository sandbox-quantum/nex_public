# Copyright 2026 SandboxAQ. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Supporting code for "Nonequilibrium Chimeric Switching (NEX) Stabilizes
# Binding Free Energy Calculations Across Chemical Space" (SandboxAQ).
# See the LICENSE file for full terms.
import copy
import csv
import logging
import pathlib
import pickle

import openmm
import openmm.app
import openmm.unit as unit

from nex.alchemical import (
    BACKWARD_NEGATIVE_ALCHEMICAL_FUNCTIONS,
    BACKWARD_POSITIVE_ALCHEMICAL_FUNCTIONS,
    FORWARD_NEGATIVE_ALCHEMICAL_FUNCTIONS,
    FORWARD_POSITIVE_ALCHEMICAL_FUNCTIONS,
)
from nex.constants import ENABLED_FORCE_GROUPS
from nex.integrators import create_neq_integrator
from nex.simulate import _create_simulation, assign_force_groups

_LOGGER = logging.getLogger(__name__)


class NEQReporter:
    """Lightweight reporter that writes protocol_work and lambda to a TSV."""

    def __init__(self, filepath: pathlib.Path, report_interval: int):
        self._filepath = filepath
        self._interval = report_interval
        self._file = None
        self._writer = None

    def open(self):
        self._file = open(self._filepath, "w", newline="")
        self._writer = csv.writer(self._file, delimiter="\t")
        self._writer.writerow(["step", "protocol_work", "lambda"])

    def report(self, simulation: openmm.app.Simulation, step: int):
        integrator = simulation.context.getIntegrator()
        work = integrator.get_protocol_work(dimensionless=True)
        lam = integrator.getGlobalVariableByName("lambda")
        self._writer.writerow([step, work, lam])

    def close(self):
        if self._file is not None:
            self._file.close()


def run_single_neq_switch(
    system: openmm.System,
    topology: openmm.app.Topology,
    initial_state: openmm.State,
    alchemical_functions: dict[str, str],
    n_steps: int,
    temperature: unit.Quantity,
    report_interval: int = 1000,
    output_dir: pathlib.Path | None = None,
    tag: str = "",
    platform_name: str = "CUDA",
) -> float | None:
    """Run a single nonequilibrium switch and return protocol work in kT.

    Returns None if the switch fails.
    """
    system = copy.deepcopy(system)

    integrator = create_neq_integrator(
        temperature=temperature,
        nsteps_neq=n_steps,
        alchemical_functions=alchemical_functions,
    )
    integrator.setIntegrationForceGroups(ENABLED_FORCE_GROUPS)

    simulation = _create_simulation(system, topology, integrator, platform_name)
    simulation.context.setPeriodicBoxVectors(*system.getDefaultPeriodicBoxVectors())
    simulation.context.setState(initial_state)

    reporter = None
    if output_dir is not None:
        reporter = NEQReporter(output_dir / f"nex_data_{tag}.tsv", report_interval)
        reporter.open()

    try:
        n_chunks = n_steps // report_interval
        for chunk in range(n_chunks):
            simulation.step(report_interval)
            if reporter is not None:
                reporter.report(simulation, (chunk + 1) * report_interval)

        protocol_work = integrator.get_protocol_work(dimensionless=True)
    except Exception as e:
        _LOGGER.error("NEQ switch failed for %s: %s", tag, e)
        protocol_work = None
    finally:
        if reporter is not None:
            reporter.close()

    return protocol_work


def run_all_switches(
    system: openmm.System,
    topology: openmm.app.Topology,
    snapshot_files: dict[str, list[pathlib.Path]],
    n_steps: int,
    temperature: unit.Quantity,
    report_interval: int = 1000,
    output_dir: pathlib.Path | None = None,
    platform_name: str = "CUDA",
) -> dict[str, list[float | None]]:
    """Run all 4 NEQ switch directions sequentially.

    Args:
        snapshot_files: Dict with keys "snapshots_1", "snapshots_2", "snapshots_int",
            each mapping to a list of snapshot XML file paths.
        n_steps: Number of NEQ switching steps per snapshot.

    Returns:
        Dict with keys "1_to_int", "2_to_int", "int_to_1", "int_to_2",
        each mapping to a list of protocol_work values in kT.
    """
    system = copy.deepcopy(system)
    assign_force_groups(system)

    switch_configs = [
        ("1_to_int", "snapshots_1", FORWARD_POSITIVE_ALCHEMICAL_FUNCTIONS),
        ("2_to_int", "snapshots_2", BACKWARD_NEGATIVE_ALCHEMICAL_FUNCTIONS),
        ("int_to_1", "snapshots_int", BACKWARD_POSITIVE_ALCHEMICAL_FUNCTIONS),
        ("int_to_2", "snapshots_int", FORWARD_NEGATIVE_ALCHEMICAL_FUNCTIONS),
    ]

    work_store = {}

    for direction_tag, snapshot_key, alch_funcs in switch_configs:
        snapshots = snapshot_files[snapshot_key]
        _LOGGER.info(
            "Running %s switches: %d snapshots", direction_tag, len(snapshots)
        )
        works = []

        for idx, snap_path in enumerate(snapshots):
            _LOGGER.info("  %s: snapshot %d/%d", direction_tag, idx + 1, len(snapshots))
            initial_state = openmm.XmlSerializer.deserialize(snap_path.read_text())

            work = run_single_neq_switch(
                system=system,
                topology=topology,
                initial_state=initial_state,
                alchemical_functions=alch_funcs,
                n_steps=n_steps,
                temperature=temperature,
                report_interval=report_interval,
                output_dir=output_dir,
                tag=f"{direction_tag}_snapshot_{idx}",
                platform_name=platform_name,
            )
            works.append(work)

        work_store[direction_tag] = works

    if output_dir is not None:
        pkl_path = output_dir / "nex_switch_store.pkl"
        with pkl_path.open("wb") as f:
            pickle.dump(work_store, f)
        _LOGGER.info("Saved work store to %s", pkl_path)

    return work_store
