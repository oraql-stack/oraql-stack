#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
# Download the cited papers into third_party/papers/ and extract text (pypdf, a project dependency).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p papers
for entry in evered2023:2304.05420 bluvstein2023:2312.03982 radnaev2024:2408.08288; do
  key=${entry%%:*}; id=${entry##*:}
  pdf="papers/${key}_${id}.pdf"
  [ -f "$pdf" ] || curl -fsSL "https://arxiv.org/pdf/${id}" -o "$pdf"
  python -c "import sys, pypdf; r = pypdf.PdfReader(sys.argv[1]); print(''.join(f'=====PAGE {i+1}\n' + (p.extract_text() or '') + '\n' for i, p in enumerate(r.pages)), end='')" "$pdf" > "papers/${key}.txt"
done
