# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Named L1 device profiles. Each module defines PROFILE_ID, SPECIES, TITLE, REFERENCES and table()."""
from oraql.physical.profiles import rb87_evered2023, rb87_bluvstein2024, cs133_radnaev2024

MODULES = [rb87_evered2023, rb87_bluvstein2024, cs133_radnaev2024]
DEFAULT = rb87_evered2023.PROFILE_ID
