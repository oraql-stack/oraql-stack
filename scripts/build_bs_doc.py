# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Generate design/09_bacon_shor.md: `python -m scripts.build_code_doc bacon_shor`, kept under its old name."""
import sys

from scripts import build_code_doc

if __name__ == "__main__":
    sys.exit(build_code_doc.main(["bacon_shor"]))
