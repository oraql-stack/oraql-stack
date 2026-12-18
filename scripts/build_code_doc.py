# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Generate the design document of a memory study from its template, design/<check file> and design/<memory file>.

Run: python -m scripts.build_code_doc <study>       (bacon_shor -> 09, five_qubit -> 10)
The tables and numbers are the generic sections of oraql.testing.report; the template holds the narrative.
"""
import json
import sys

from oraql.paths import DESIGN, TEMPLATES
from oraql.testing import report
from oraql.testing.studies import CHECKS, STUDIES


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    docs = [k for k, s in STUDIES.items() if s.doc]
    if len(argv) != 1 or argv[0] not in docs:
        print(f"usage: python -m scripts.build_code_doc {{{','.join(docs)}}}")
        return 2
    st = STUDIES[argv[0]]
    ck = json.loads((DESIGN / CHECKS[st.name].out).read_text())
    R = json.loads((DESIGN / st.out).read_text())
    template, out = st.doc
    (DESIGN / out).write_text(report.render((TEMPLATES / template).read_text(), report.substitutions(st, ck, R)))
    print(f"wrote design/{out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
