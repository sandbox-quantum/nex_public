# Copyright 2026 SandboxAQ. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Supporting code for "Nonequilibrium Chimeric Switching (NEX) Stabilizes
# Binding Free Energy Calculations Across Chemical Space" (SandboxAQ).
# See the LICENSE file for full terms.
import copy
import logging
import pathlib

import openmm
import openmm.app
import openmm.unit as unit

from nex.constants import ENABLED_FORCE_GROUPS, OpenMMForceGroup, OpenMMForceName
from nex.integrators import create_langevin_integrator

_LOGGER = logging.getLogger(__name__)


def assign_force_groups(system: openmm.System) -> None:
    """Assign standard force groups to forces in an OpenMM system."""
    for force in system.getForces():
        name = force.getName()
        if name == OpenMMForceName.COM_RESTRAINT:
            force.setForceGroup(OpenMMForceGroup.COM_RESTRAINT)
        elif name == OpenMMForceName.ALIGNMENT_RESTRAINT:
            force.setForceGroup(OpenMMForceGroup.ALIGNMENT_RESTRAINT)
        elif name.startswith(OpenMMForceName.POSITION_RESTRAINT):
            force.setForceGroup(OpenMMForceGroup.POSITION_RESTRAINT)
        elif isinstance(force, openmm.HarmonicBondForce):
            force.setForceGroup(OpenMMForceGroup.BOND)
        elif isinstance(force, openmm.HarmonicAngleForce):
            force.setForceGroup(OpenMMForceGroup.ANGLE)
        elif isinstance(force, (openmm.PeriodicTorsionForce, openmm.CustomTorsionForce)):
            force.setForceGroup(OpenMMForceGroup.DIHEDRAL)
        elif isinstance(force, (openmm.NonbondedForce, openmm.CustomNonbondedForce)):
            force.setForceGroup(OpenMMForceGroup.NONBONDED)
        elif isinstance(force, openmm.CustomGBForce):
            force.setForceGroup(OpenMMForceGroup.GBFORCE)
        elif isinstance(force, openmm.ATMForce):
            force.setForceGroup(OpenMMForceGroup.ATM)
        elif isinstance(force, openmm.MonteCarloBarostat):
            force.setForceGroup(OpenMMForceGroup.BAROSTAT)
        else:
            force.setForceGroup(OpenMMForceGroup.OTHER)


def _create_simulation(
    system: openmm.System,
    topology: openmm.app.Topology,
    integrator: openmm.Integrator,
    platform_name: str = "CUDA",
) -> openmm.app.Simulation:
    """Create an OpenMM Simulation with platform-specific properties."""
    platform_properties = {}
    if platform_name.upper() in ("CUDA", "OPENCL"):
        platform_properties["Precision"] = "mixed"

    platform = openmm.Platform.getPlatformByName(platform_name)
    return openmm.app.Simulation(
        topology, system, integrator, platform, platform_properties
    )


def _set_atm_context_parameters(
    simulation: openmm.app.Simulation,
    atm_params: dict[str, float],
) -> None:
    """Set ATM force context parameters on a simulation."""
    has_atm = any(
        isinstance(simulation.system.getForce(i), openmm.ATMForce)
        for i in range(simulation.system.getNumForces())
    )
    if has_atm:
        for k, v in atm_params.items():
            simulation.context.setParameter(k, v)


def run_equilibrium_md(
    system: openmm.System,
    topology: openmm.app.Topology,
    initial_state: openmm.State,
    atm_params: dict[str, float],
    n_steps: int,
    report_interval: int,
    temperature: unit.Quantity,
    output_dir: pathlib.Path | None = None,
    tag: str = "",
    platform_name: str = "CUDA",
) -> openmm.State:
    """Run equilibrium MD at fixed ATM parameters and return the final state.

    Saves snapshot XMLs at each report_interval chunk.
    """
    system = copy.deepcopy(system)
    assign_force_groups(system)

    integrator = create_langevin_integrator(temperature)
    integrator.setIntegrationForceGroups(ENABLED_FORCE_GROUPS)

    simulation = _create_simulation(system, topology, integrator, platform_name)
    _set_atm_context_parameters(simulation, atm_params)

    simulation.context.setState(initial_state)

    n_chunks = n_steps // report_interval
    for chunk in range(n_chunks):
        simulation.step(report_interval)
        final_state = simulation.context.getState(
            getPositions=True, getVelocities=True, getParameters=True
        )
        if output_dir is not None:
            xml_path = output_dir / f"final_state.{tag}.{chunk}.xml"
            xml_path.write_text(openmm.XmlSerializer.serialize(final_state))

    _LOGGER.info("Completed equilibrium MD: tag=%s, steps=%d", tag, n_steps)
    return simulation.context.getState(
        getPositions=True, getVelocities=True, getParameters=True
    )


def collect_snapshots(
    system: openmm.System,
    topology: openmm.app.Topology,
    initial_state: openmm.State,
    atm_params: dict[str, float],
    n_snapshots: int,
    snapshot_interval: int,
    temperature: unit.Quantity,
    output_dir: pathlib.Path,
    tag: str,
    platform_name: str = "CUDA",
) -> list[pathlib.Path]:
    """Run equilibrium MD and save snapshots at regular intervals.

    Returns list of paths to snapshot XML files.
    """
    total_steps = n_snapshots * snapshot_interval
    state = run_equilibrium_md(
        system=system,
        topology=topology,
        initial_state=initial_state,
        atm_params=atm_params,
        n_steps=total_steps,
        report_interval=snapshot_interval,
        temperature=temperature,
        output_dir=output_dir,
        tag=tag,
        platform_name=platform_name,
    )

    snapshot_paths = sorted(
        output_dir.glob(f"final_state.{tag}.*.xml"),
        key=lambda p: int(p.stem.rsplit(".", 1)[-1]),
    )
    _LOGGER.info("Collected %d snapshots for tag=%s", len(snapshot_paths), tag)
    return snapshot_paths
