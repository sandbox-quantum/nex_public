# Copyright 2026 SandboxAQ. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Supporting code for "Nonequilibrium Chimeric Switching (NEX) Stabilizes
# Binding Free Energy Calculations Across Chemical Space" (SandboxAQ).
# See the LICENSE file for full terms.
import enum

import openmm
import openmm.app
import openmm.unit as unit


class OpenMMForceGroup(enum.IntEnum):
    BOND = 0
    ANGLE = 1
    DIHEDRAL = 2
    NONBONDED = 3
    COM_RESTRAINT = 4
    POSITION_RESTRAINT = 5
    ALIGNMENT_RESTRAINT = 6
    BAROSTAT = 7
    ATM = 8
    GBFORCE = 9
    OTHER = 16
    DISABLED = 13


class OpenMMForceName(str, enum.Enum):
    COM_RESTRAINT = "com-restraint"
    POSITION_RESTRAINT = "position-restraint"
    ALIGNMENT_RESTRAINT = "alignment-restraint"


ENABLED_FORCE_GROUPS = {
    OpenMMForceGroup.BOND,
    OpenMMForceGroup.ANGLE,
    OpenMMForceGroup.DIHEDRAL,
    OpenMMForceGroup.COM_RESTRAINT,
    OpenMMForceGroup.POSITION_RESTRAINT,
    OpenMMForceGroup.ALIGNMENT_RESTRAINT,
    OpenMMForceGroup.BAROSTAT,
    OpenMMForceGroup.ATM,
    OpenMMForceGroup.OTHER,
}

TEMPERATURE = 298.15 * unit.kelvin

_KCAL_PER_MOL = unit.kilocalorie_per_mole


def compute_kbt(temperature: unit.Quantity = TEMPERATURE) -> float:
    """Return kBT in kcal/mol as a dimensionless float."""
    kbt = unit.BOLTZMANN_CONSTANT_kB * unit.AVOGADRO_CONSTANT_NA * temperature
    return kbt / _KCAL_PER_MOL
