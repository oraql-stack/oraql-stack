# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Noiseless checks of a registered memory experiment, L5 -> L4 -> L3, no PPVM (oraql.testing.checks).

Run: python -m scripts.check_memory <study>       (css_4_2_2, bacon_shor)
Writes design/<plan.out> (check_422.json, check_bs.json) and the example documents design/examples/<prefix>_*.json
used by the inspector and the design documents.
"""
import json
import sys

from oraql.paths import DESIGN, EXAMPLES
from oraql.testing.checks import check_memory
from oraql.testing.studies import CHECKS


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0] not in CHECKS:
        print(f"usage: python -m scripts.check_memory {{{','.join(CHECKS)}}}")
        return 2
    plan = CHECKS[argv[0]]
    out, fails, examples = check_memory(plan)
    for name, doc in examples.items():
        (EXAMPLES / name).write_text(json.dumps(doc, indent=1))
    (DESIGN / plan.out).write_text(json.dumps(out, indent=1))
    print("ALL OK" if not fails else f"{len(fails)} FAILURES")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
