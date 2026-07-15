# Copyright 2026 SandboxAQ. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Supporting code for "Nonequilibrium Chimeric Switching (NEX) Stabilizes
# Binding Free Energy Calculations Across Chemical Space" (SandboxAQ).
# See the LICENSE file for full terms.
import openmm
import openmm.unit as unit
from openmmtools.integrators import AlchemicalNonequilibriumLangevinIntegrator


def create_langevin_integrator(
    temperature: unit.Quantity,
    timestep: unit.Quantity = 2.0 * unit.femtosecond,
    friction: unit.Quantity = 1.0 / unit.picosecond,
    constraint_tolerance: float = 1e-6,
) -> openmm.LangevinMiddleIntegrator:
    """Create a LangevinMiddleIntegrator for equilibrium MD."""
    integrator = openmm.LangevinMiddleIntegrator(temperature, friction, timestep)
    integrator.setConstraintTolerance(constraint_tolerance)
    return integrator


def create_neq_integrator(
    temperature: unit.Quantity,
    nsteps_neq: int,
    alchemical_functions: dict[str, str],
    timestep: unit.Quantity = 2.0 * unit.femtosecond,
    friction: unit.Quantity = 1.0 / unit.picosecond,
    constraint_tolerance: float = 1e-6,
    splitting: str = "V R H O R V",
) -> AlchemicalNonequilibriumLangevinIntegrator:
    """Create an AlchemicalNonequilibriumLangevinIntegrator for NEQ switching."""
    integrator = AlchemicalNonequilibriumLangevinIntegrator(
        splitting=splitting,
        alchemical_functions=alchemical_functions,
        nsteps_neq=nsteps_neq,
        temperature=temperature,
        collision_rate=friction,
        timestep=timestep,
    )
    integrator.setConstraintTolerance(constraint_tolerance)
    return integrator
