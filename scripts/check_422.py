# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Noiseless checks of the css_4_2_2 memory (08): `python -m scripts.check_memory css_4_2_2`, kept under its old name."""
import sys

from scripts import check_memory

if __name__ == "__main__":
    sys.exit(check_memory.main(["css_4_2_2"]))
