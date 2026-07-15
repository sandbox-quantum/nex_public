# Copyright 2026 SandboxAQ. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Supporting code for "Nonequilibrium Chimeric Switching (NEX) Stabilizes
# Binding Free Energy Calculations Across Chemical Space" (SandboxAQ).
# See the LICENSE file for full terms.
import openmm

FORWARD_POSITIVE_ALCHEMICAL_FUNCTIONS = {
    openmm.ATMForce.Lambda1(): "select(step(lambda - 0.5), lambda - 0.5, 0)",
    openmm.ATMForce.Lambda2(): "select(step(lambda - 0.5), 0.5, lambda)",
    openmm.ATMForce.Direction(): "1.0",
}

FORWARD_NEGATIVE_ALCHEMICAL_FUNCTIONS = {
    openmm.ATMForce.Lambda1(): "select(step(lambda - 0.5), 0, 0.5 - lambda)",
    openmm.ATMForce.Lambda2(): "select(step(lambda - 0.5), -1.0 * lambda + 1.0, 0.5)",
    openmm.ATMForce.Direction(): "-1.0",
}


def transform_alchemical_functions(
    functions_dict: dict[str, str],
) -> dict[str, str]:
    """Transform alchemical functions by replacing 'lambda' with '(1 - lambda)'."""
    transformed = {}
    for key, value in functions_dict.items():
        if isinstance(value, str):
            transformed[key] = value.replace("lambda", "(1 - lambda)")
        else:
            transformed[key] = value
    return transformed


BACKWARD_POSITIVE_ALCHEMICAL_FUNCTIONS = transform_alchemical_functions(
    FORWARD_POSITIVE_ALCHEMICAL_FUNCTIONS
)

BACKWARD_NEGATIVE_ALCHEMICAL_FUNCTIONS = transform_alchemical_functions(
    FORWARD_NEGATIVE_ALCHEMICAL_FUNCTIONS
)
