# Contributing

Thank you for your interest. Issues and pull requests are welcome; for anything large, open an issue first.

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/). PPVM, the simulator under the backend, is built from the pinned
submodule and needs Rust ([docs/ppvm.md](docs/ppvm.md)).

```bash
git clone --recurse-submodules https://github.com/oraql-stack/oraql-stack
cd oraql-stack
uv sync
scripts/install_ppvm.sh --with-patches     # optional: only the PPVM checks and sampling need it
```

Once PPVM is built, use `uv sync --inexact`: plain `uv sync` uninstalls it. Never `pip install ppvm`, which is an
unrelated package.

## Checks

```bash
uv run pytest                          # fast checks (CI runs these in the shards of tests/shards.toml); they rebuild generated files
uv run pytest -m ppvm                  # PPVM checks: they fail, not skip, without a current build; CI does not run them
uv run pytest -m slow -n 4             # every slow check, the PPVM ones included, on small sizes in a scratch copy
uv run ruff check src packages scripts tests
uv run lint-imports                    # package and layer boundaries
uv run python -m scripts.check_wheels  # each package installs and imports on its own
```

Run `-m ppvm` after any change to `oraql.backend` or the PPVM submodule, and the slow tier after any dependency change.
The fast tests rewrite tracked files under `design/`, so stage files by name. Never run the fast tests in parallel.

## Rules

- **Layers.** Each layer package imports only itself and `oraql.contracts`; data crosses packages as contract documents.
  `oraql-lab` joins the layers. import-linter (`pyproject.toml`) and `tests/test_packages.py` enforce this, and a new
  third-party import goes into its package's `pyproject.toml`. Details: [docs/modularity.md](docs/modularity.md).
- **Generated files** (design documents 01, 02, 03, 07 to 10, the inspector pages, the schemas and their examples) come
  from `design/templates/` and the code. Edit those and rerun the builder, never the output.
- **Numbers in documents come from scripts.** After a physics change, regenerate the committed results with
  `uv run python -m scripts.regenerate` and check `git diff design/`. Stored results carry no wall-clock data, so a
  clean rerun of a seeded study is byte-identical.
- **Conventions** of [design/01_architecture.md](design/01_architecture.md) section 4: units (us, um, rad, 1/us, MHz),
  the 15-entry two-qubit Pauli order, outcome codes 0/1/2.
- **PPVM** is imported only in `oraql.backend` and `scripts/`, after `oraql.backend.ppvm_env.require_ppvm()`.
- **License headers.** Every source file starts with
  ```
  # SPDX-FileCopyrightText: 2026 Jacob M. Taylor
  # SPDX-License-Identifier: Apache-2.0
  ```
  (`//` or `/* */` in TypeScript, JavaScript and CSS); `tests/test_packages.py` checks it. Contributions are accepted
  under the Apache License 2.0 (its section 5).

[CLAUDE.md](CLAUDE.md) holds the same rules in more detail, for coding agents.
