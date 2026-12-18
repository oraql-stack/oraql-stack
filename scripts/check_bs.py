# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Noiseless checks of the bacon_shor memory (09): `python -m scripts.check_memory bacon_shor`, kept under its old name."""
import sys

from scripts import check_memory

if __name__ == "__main__":
    sys.exit(check_memory.main(["bacon_shor"]))
