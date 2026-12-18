# Packages and releases

The library is six packages in one uv workspace under `packages/`, plus the umbrella `oraql`, which has no code and installs all six. The repository root is `oraql-stack`, the unreleased end-to-end reference (`oraql.testing`, `oraql.paths`, `scripts/`, `design/`, notebooks) that depends on all six. Background and the choices behind this layout: [modularity.md](modularity.md).

| Package | Import | Layer | Depends on |
|---|---|---|---|
| [oraql-contracts](../packages/oraql-contracts) | `oraql.contracts` | interface contracts | jsonschema, referencing |
| [oraql-atoms](../packages/oraql-atoms) | `oraql.physical`, `oraql.pulse` | L1, L2 | numpy, scipy, oraql-contracts; extra `atomic-data`: ARC, pulser-core |
| [oraql-native](../packages/oraql-native) | `oraql.native` | L3 | numpy, oraql-contracts |
| [oraql-qec](../packages/oraql-qec) | `oraql.circuit`, `oraql.logical` | L4, L5 | numpy, scipy, stim, pymatching, ldpc, oraql-contracts |
| [oraql-ppvm](../packages/oraql-ppvm) | `oraql.backend` | PPVM backend | numpy; PPVM built from source ([ppvm.md](ppvm.md)) |
| [oraql-lab](../packages/oraql-lab) | `oraql.lab` | research runner: pipeline, outside pulses, sinter sampler ([research.md](research.md)) | the other packages, sinter, stim; extras `mcp`, `pulser`, `validate` |
| [oraql](../packages/oraql) | none | umbrella: `pip install oraql` installs the whole stack | the other six at the same version; `oraql-lab`'s extras under the same names |

## Rules

- **One namespace.** All packages install into the PEP 420 namespace `oraql`, so imports stay `oraql.<subpackage>`. No package may contain `src/oraql/__init__.py` (it would hide the others); `tests/test_packages.py` checks it.
- **Boundaries.** A package imports only itself and `oraql.contracts`; data crosses packages as contract documents. import-linter enforces this (`pyproject.toml`), and `tests/test_packages.py` checks that every third-party import is declared in the package's own `pyproject.toml`.
- **Dependencies.** Packages declare ranges (lower bound: the version the reference is tested with; upper bound only where a major version is known to break). The reference pins exact versions through `uv.lock`, so the stored results stay reproducible. `oraql-ppvm` must not declare `ppvm`: that PyPI name is an unrelated package.
- **One version.** Every package has the same version, and a package that depends on another pins it exactly (`oraql-contracts==0.1.0`), as Pulser and Cirq do. `tests/test_packages.py` checks both.
- **Standalone.** `python -m scripts.check_wheels` (also in CI) builds every package and installs each one alone in a clean environment, then imports all of its modules. For the umbrella it imports every module of every package.
- **Umbrella.** `packages/oraql` holds only `pyproject.toml`, `README.md` and `LICENSE`; its wheel is metadata. It depends on every other package and forwards each `oraql-lab` extra; `tests/test_packages.py` checks both, so a new package or extra must be added there too.

## Adding to a package

- New module: put it in the package that owns its layer. If it needs another package, pass a contract document instead of importing it; wiring belongs in `oraql.testing` or `scripts/`.
- New third-party import: add it to that package's `dependencies` (a range), then `uv lock`. The reference picks it up through the workspace.
- New package: a directory under `packages/` with `pyproject.toml` (copy an existing one), `README.md` and a copy of `LICENSE`; add it to `[tool.uv.sources]` and the dependencies of the root `pyproject.toml`, to the import-linter contracts, to the umbrella's dependencies, and to the publish matrix in `release.yml` with its own environment (and register that publisher on PyPI, below).

## Releasing

1. Bump `version` in every `packages/*/pyproject.toml`, the exact pins between them, and `CITATION.cff` (`tests/test_packages.py` fails until they agree). Commit through a PR.
2. Tag the merge commit `vX.Y.Z` and push the tag. [release.yml](../.github/workflows/release.yml) checks that the tag matches the versions, runs the tests and `check_wheels`, and builds the eight distributions (never the root `oraql-stack`). Then one publish job per distribution uploads its wheel and sdist with PyPI trusted publishing. The jobs are independent (`fail-fast: false`): one that fails leaves the others alone, and **Re-run failed jobs** on the same Actions run retries it with the wheels already built, without a new tag.

Files on PyPI cannot be replaced under the same version, and PyPI is public even though the repository is private, so look at what the wheels contain (`uv build --package <name>`, then `unzip -l`) before tagging.

### PyPI trusted publishers

Each distribution has its own GitHub environment, because PyPI allows one publisher configuration (owner, repository, workflow, environment) to be pending for only one project. Register each with owner `oraql-stack`, repository `oraql-stack`, workflow `release.yml` and this environment:

| Project | Environment |
|---|---|
| `oraql` | `pypi` |
| `oraql-contracts` | `pypi-contracts` |
| `oraql-atoms` | `pypi-atoms` |
| `oraql-native` | `pypi-native` |
| `oraql-qec` | `pypi-qec` |
| `oraql-ppvm` | `pypi-ppvm` |
| `oraql-lab` | `pypi-lab` |

`tests/test_packages.py` checks that `release.yml` uses this table. A mismatch with what is registered on PyPI shows only as a failed publish job. GitHub creates an environment the first time a job uses it; add required reviewers in the repository settings if you want approvals.

### First release: rounds

PyPI allows at most three pending trusted publishers per account. A pending publisher becomes a normal one, and frees its slot, with the project's first upload. So the first release goes in rounds on one tag:

1. Register three publishers (`oraql`, `oraql-contracts`, `oraql-atoms` are registered), then push the tag. Those three publish; the other four jobs fail.
2. Register `oraql-qec`, `oraql-ppvm` and `oraql-lab`, then **Re-run failed jobs** on the same run.
3. Register `oraql-native`, then re-run once more.

Registering a publisher does not reserve the name or make anything installable. `pip install oraql` and `oraql-lab` work only once all of their dependencies are on PyPI, after round 3. Later releases need no registration.
