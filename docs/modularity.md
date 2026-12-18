# Modularity: making the layers separately releasable

Goal: each layer can be improved and released on its own. The end-to-end QEC examples ([[4,2,2]], the exact density-matrix check, [[16,1,4]], [[5,1,3]]) stay in the repo as the reference that proves the pieces still fit. Research done 2026-10-16; sources at the end.

## 1. How mature projects split a stack

| Project | Shape | Versioning | Takeaway |
|---|---|---|---|
| Pulser (Pasqal, neutral atoms) | one repo; `pulser-core` and `pulser-simulation` | one `VERSION.txt` shared by all packages; `pulser-simulation` requires `pulser-core=={version}` | lockstep versions remove compatibility matrices |
| Cirq | one repo; `cirq-core` plus vendor packages (`cirq-google`, `cirq-pasqal`, ...) | shared version; each vendor package requires `cirq-core=={version}` | core plus adapters, released together |
| Stim and sinter | one repo; sinter in `glue/sample` | sinter has the same version as Stim | a tool built on a stable format ships beside it |
| PyMatching, ldpc | separate repos | own versions | separate repos fit separate authors, not one team |
| Qiskit | grew into a metapackage (`qiskit`) over `qiskit-terra`, `-aer`, `-ibmq-provider`, ... | separate versions | 1.0 removed the metapackage and merged the core back into one `qiskit`. Upgrades in place were not possible; users needed fresh environments. |

Lessons for us:
- **Few packages, released in lockstep, from one repo.** Split where there is a separate audience; Qiskit shows the cost of splitting further.
- **No metapackage.** The unreleased reference depends on all the packages.
- **uv workspaces** fit this shape: one `uv.lock`, members depend on each other through `tool.uv.sources` (`workspace = true`), and `uv run --package` targets one member. The constraint is one shared `requires-python` and no conflicting requirements, which holds for us.

## 2. Stable interfaces between packages

- **A stable data format is the interface, not Python calls.** Stim's detector error model is the pattern: sinter, PyMatching and ldpc all work on a DEM without importing each other. Our JSON contracts already play that role: `schema_version` is semver, a consumer rejects a different major version, and `*_ref` hashes detect stale inputs. What is missing is that the layers still call each other's Python internals (section 4).
- **Schemas ship inside the package that defines them.** Pulser keeps its JSON schemas inside `pulser-core` (`pulser/json/abstract_repr/schemas/`). Ours lived in `design/schemas/`, which an installed package cannot see; they now ship in `oraql.contracts` (section 5).
- **Plugins: a small class protocol, passed by name.** sinter's `Decoder` has one method, `compile_decoder_for_dem(dem=...)`, which returns a `CompiledDecoder` with `decode_shots_bit_packed(...)`. Users hand instances in through `custom_decoders={name: decoder}`. That protocol is light enough to copy, and our decoders could implement it directly so other projects can use them under sinter. Entry-point discovery is not needed until a third party writes plugins.

## 3. Minimum release hygiene

- **License: Apache-2.0.** PPVM, Stim, PyMatching, Cirq and Pulser all use it; ldpc (MIT) and QuTiP (BSD-3-Clause) are compatible.
- **Dependencies: ranges in libraries, a lockfile for the reference.** Pulser declares ranges such as `jsonschema >= 4.17.3, < 5`. The Scientific Python guide puts dev tools in `[dependency-groups]` and asks for a lower bound on `requires-python` without an upper cap. Our exact pins and the `<3.13` cap are right for reproducing the reference and wrong for a library. Keep `uv.lock` for reproduction and declare ranges per package.
- **Support window: SPEC 0.** Support Python versions for 36 months after release and core dependencies for 24 months.
- **Build: hatchling** (already used), `src/` layout (already used), version from one file.
- **Publishing: PyPI trusted publishing.** GitHub Actions exchanges a short-lived OIDC token for a 15-minute upload token, so no API token is stored.
- **Names.** `oraql`, `oraql-contracts`, `oraql-atoms`, `oraql-native`, `oraql-qec` and `oraql-ppvm` are all free on PyPI (checked 2026-10-16).
- **Import names.** Separate distributions cannot all ship `oraql/__init__.py`. Pick either distinct top-level names (`oraql_atoms`, as Pulser and Cirq do with `pulser_simulation` and `cirq_google`) or a PEP 420 namespace `oraql.*`. Decide at the split. Distinct names are the common choice.

## 4. Where we stand

Target rule: a package depends only on `oraql-contracts` and its own third-party libraries. Data crosses packages only as contract documents. Only the reference (`oraql.testing`, `scripts/`) wires packages together.

| Package | Today | Third-party |
|---|---|---|
| `oraql-contracts` | `oraql.contracts` | jsonschema |
| `oraql-atoms` | `oraql.physical` + `oraql.pulse` (L1, L2) | numpy, scipy (ARC optional) |
| `oraql-native` | `oraql.native` (L3) | numpy |
| `oraql-qec` | `oraql.circuit` + `oraql.logical` (L4, L5) | stim, pymatching, ldpc |
| `oraql-ppvm` | `oraql.backend` | ppvm |
| reference (unreleased) | `oraql.testing`, `scripts/`, `design/`, notebooks | everything |

What breaks the rule (branch `qec-testing`, 2026-10-16):

1. **Library code reads files from the repo.** `contracts/schema.py`, `native/record.py` and `physical/atomic_data.py` read from `design/` through `oraql.paths`.
2. **Global state.** `physical.ACTIVE` and `TABLE` are switched by `active()` and mutated by `pulse.calibration`; `twirl` reads `ph.ACTIVE`.
3. **Layers call each other directly.** `native/compile.py` calls `ph.get` for geometry, `logical/memory.py` runs the L3 compiler, and `logical/full_dm.py` uses L1, L2 and L3. The import-linter `layers` contract allows all of this.
4. **One dependency list** that mixes exact pins with report-only packages (marimo, pandas, pypdf, tabulate).

## 5. Recommendations

The research confirms the package table and the target rule. Order of work:

1. **Now** (done on branch `modularity`, 2026-10-16; frozen reference outputs unchanged):
   1. ship schemas, examples and `atomic_data.json` as package data
   2. pass parameters explicitly instead of global state
   3. move the wiring (`memory_experiment`, `full_dm`) into the reference
   4. enforce the package boundaries with import-linter and a per-package third-party import list
2. **At the split** (done on branch `package-split`, 2026-10-16; see [releasing.md](releasing.md)):
   - a uv workspace under `packages/` with one shared version, as in Pulser
   - dependency ranges per package, `uv.lock` kept for the reference
   - Apache-2.0 and a `CITATION.cff`
   - trusted publishing from GitHub Actions
   - choose the import naming (distinct names recommended)
3. **Later, when someone outside wants it:** decoders that implement sinter's `Decoder` protocol, and entry-point discovery for backends and decoders.

## Sources

- Pulser: [release procedure](https://github.com/pasqal-io/Pulser/blob/develop/release.md), [schemas inside pulser-core](https://github.com/pasqal-io/Pulser/tree/develop/pulser-core/pulser/json/abstract_repr/schemas), [`pulser-core` requirements](https://github.com/pasqal-io/Pulser/blob/develop/pulser-core/requirements.txt)
- [Cirq repository](https://github.com/quantumlib/Cirq) (`cirq-google/setup.py` pins `cirq-core=={version}`)
- [Stim and sinter](https://github.com/quantumlib/Stim) (`glue/sample`), [sinter API](https://github.com/quantumlib/Stim/blob/main/doc/sinter_api.md)
- Qiskit 1.0: [installation and packaging changes](https://docs.quantum.ibm.com/migration-guides/qiskit-1.0-installation), [launch blog](https://www.ibm.com/quantum/blog/qiskit-1-launch)
- [uv workspaces](https://docs.astral.sh/uv/concepts/projects/workspaces/)
- [Scientific Python packaging guide](https://learn.scientific-python.org/development/guides/packaging-simple/), [SPEC 0](https://scientific-python.org/specs/spec-0000/)
- [PyPI trusted publishers](https://docs.pypi.org/trusted-publishers/)
- Licenses from the GitHub API: PPVM, Stim, PyMatching, Cirq and Pulser Apache-2.0; ldpc MIT; QuTiP BSD-3-Clause
