# Copyright 2026 SandboxAQ. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Supporting code for "Nonequilibrium Chimeric Switching (NEX) Stabilizes
# Binding Free Energy Calculations Across Chemical Space" (SandboxAQ).
# See the LICENSE file for full terms.
import openmm
import openmm.unit as unit


def create_state_dicts(
    lambda_1: list[float],
    lambda_2: list[float],
    direction: list[int],
    alpha: list[float],
    u0: list[float],
    w0: list[float],
) -> list[dict[str, float]]:
    """Create ATM context parameter dictionaries for each lambda state.

    Args:
        lambda_1: Lambda1 values per state.
        lambda_2: Lambda2 values per state.
        direction: Direction (+1 or -1) per state.
        alpha: Soft-core alpha in kcal/mol^-1 per state.
        u0: Soft-core u0 in kcal/mol per state.
        w0: Soft-core w0 in kcal/mol per state.

    Returns:
        List of context parameter dicts, one per state.
    """
    _kcal = unit.kilocalorie_per_mole
    _kj = unit.kilojoules_per_mole

    return [
        {
            openmm.ATMForce.Lambda1(): lambda_1[i],
            openmm.ATMForce.Lambda2(): lambda_2[i],
            openmm.ATMForce.Direction(): direction[i],
            openmm.ATMForce.Alpha(): (alpha[i] / _kcal).value_in_unit(unit.mole / unit.kilojoule),
            openmm.ATMForce.Uh(): (u0[i] * _kcal).value_in_unit(_kj),
            openmm.ATMForce.W0(): (w0[i] * _kcal).value_in_unit(_kj),
        }
        for i in range(len(lambda_1))
    ]
