# oraql-stack

(Formerly `nqvl-sim`; the packages were `nqvl-*` and the import name was `nqvl`. Older results under `design/overnight/` keep the old names.)

Design documents and a thin prototype for a layered software stack for neutral-atom quantum computers. The lowest layer targets the error model of [PPVM](https://github.com/QuEraComputing/ppvm): Pauli channels plus atom loss.

Start with [design/01_architecture.md](design/01_architecture.md) (root design document) or the marimo notebook [notebooks/output.py](notebooks/output.py). For a tour of what the stack is for, open the [showcase](design/inspector/showcase.html): a pulse designer, an experimentalist and a decoder developer, each with the interface they would use (Python and sinter, an agent over MCP, sample files) and real results. [docs/gaps.md](docs/gaps.md) lists what is not modelled yet, and [CONTRIBUTING.md](CONTRIBUTING.md) how to run the checks and regenerate the results.

## Install

The libraries are on PyPI as seven packages that share one version (the stack's own code is pure Python; Python 3.12):

```bash
pip install oraql
```

`oraql` installs every layer; each layer is also its own package (`oraql-contracts`, `oraql-atoms`, `oraql-native`, `oraql-qec`, `oraql-ppvm`, `oraql-lab`), listed in [docs/releasing.md](docs/releasing.md). Sampling on PPVM needs PPVM built from source (below). To run your own pulses and codes from another repository, start from [examples/research-template](examples/research-template) and [docs/research.md](docs/research.md).

## Layers

| ID | Layer | Document | Package |
|---|---|---|---|
| L1 | Physical hardware and array, device profiles | [02_physical.md](design/02_physical.md) | [`oraql.physical`](packages/oraql-atoms/src/oraql/physical) |
| L2 | Pulse and calibration (Lindblad, Pauli twirl) | [03_pulse_calibration.md](design/03_pulse_calibration.md) | [`oraql.pulse`](packages/oraql-atoms/src/oraql/pulse) |
| L3 | Native gates and movement | [04_native_gates_movement.md](design/04_native_gates_movement.md) | [`oraql.native`](packages/oraql-native/src/oraql/native) |
| L4 | Circuit | [05_circuit.md](design/05_circuit.md) | [`oraql.circuit`](packages/oraql-qec/src/oraql/circuit) (Stim documents) |
| L5 | Logical and QEC | [06_logical.md](design/06_logical.md) | [`oraql.logical`](packages/oraql-qec/src/oraql/logical) |
| B | PPVM backend lowering | [07_ppvm_lowering.md](design/07_ppvm_lowering.md) | [`oraql.backend`](packages/oraql-ppvm/src/oraql/backend) |
| L2–L5 | [[5,1,3]] memory (non-CSS, flags, logical-check readout, BP+OSD), end to end | [10_five_qubit.md](design/10_five_qubit.md), [inspector](design/inspector/five_qubit.html) | `registry.five_qubit` |
| L2–L5 | [[16,1,4]] Bacon-Shor memory, end to end | [09_bacon_shor.md](design/09_bacon_shor.md), [inspector](design/inspector/bacon_shor.html) | `registry.bacon_shor` |
| L2–L5 | [[4,2,2]] memory, end to end | [08_memory_422.md](design/08_memory_422.md), [inspector](design/inspector/index.html) | `oraql.logical.memory_422`, `oraql.native.compile`, `oraql.native.feasibility` |
| - | Exact density-matrix check of small programs (≤ 11 atoms), twirled or untwirled noise | [08 section 7](design/08_memory_422.md), [technical note](docs/notes/full_dm_422.pdf) | `oraql.lab.full_dm`, `python -m scripts.full_dm` |
| - | Memory experiments of any registered code: run points, sampling, decoding, summaries, checks, reports | [research.md](docs/research.md) | [`oraql.testing`](src/oraql/testing), `oraql.logical.{codes,gadgets,memory,registry,decoders}` |
| - | Interface contracts (JSON Schema) | [01_architecture.md](design/01_architecture.md) | [`oraql.contracts`](packages/oraql-contracts/src/oraql/contracts) |

Layers talk only through the contracts. `import-linter` enforces this ([pyproject.toml](pyproject.toml)): a layer may import the layers below it, and the backend may import only the contracts. `oraql.testing` sits above everything and only `scripts/` imports it.

**Adding a code.** Define it in `oraql.logical.codes` (a `CodeSpec`: measured checks, stabilizers as check products, logicals), add a factory to `oraql.logical.registry` (the gadget and schedule that measure the checks, readout, decoder), and add a `Study` and a `CheckPlan` to `oraql.testing.studies`. Then `python -m scripts.check_memory <name>`, `python -m scripts.memory <name>`, `python -m scripts.build_code_doc <name>` (with a template holding the narrative) and an entry in `PAGES` of `scripts/build_inspector.py` give the checks, the results, the document and the inspector page.

## Repository layout

```
packages/      the released libraries (uv workspace, namespace oraql.*): docs/releasing.md
examples/      research-template: a project outside the repo that brings its own pulses (docs/research.md); 0BSD, so it can be copied freely
src/oraql/      the unreleased reference: oraql.testing (end-to-end wiring, studies) and oraql.paths
scripts/       checks, sweeps and document builders (python -m scripts.<name>); the only code that writes files
design/        design documents, JSON Schemas, examples, figures, logs; templates/ for generated documents
notebooks/     marimo notebooks
tests/         pytest wrappers around the scripts, layer and link checks
docs/          developer guides (research.md, mcp.md, leakage.md, gaps.md, ppvm.md, releasing.md, modularity.md)
third_party/   PPVM submodule; paper references in REFERENCES.md
```

## Setup

```bash
git clone --recurse-submodules https://github.com/oraql-stack/oraql-stack
```

```bash
uv sync
```

```bash
uv run pytest
```

`uv run pytest` runs the fast checks, which need no PPVM.

### PPVM

The backend checks need [PPVM](https://github.com/QuEraComputing/ppvm), built from the submodule (needs Rust):

```bash
scripts/install_ppvm.sh --with-patches
```

```bash
uv run pytest -m ppvm
```

The submodule is pinned to upstream PPVM v0.2.0, which has the repump tags (`reset_leakage`, `reset_loss`). `--with-patches` adds our one patch in [docs/notes/ppvm_upstream/patches](docs/notes/ppvm_upstream/patches), the joint tag `leak_loss_joint`; without it the runs that use that tag raise, and everything else works.

Plain `uv sync` uninstalls PPVM, so use `uv sync --inexact` once it is built. Never `pip install ppvm`, which is an unrelated package. [docs/ppvm.md](docs/ppvm.md) covers Rust setup, which code needs PPVM, updating the pinned commit and troubleshooting. CI does not run PPVM.

## Generated files

Documents 01, 02, 03, 07, 08, 09 and 10, the inspector pages (the showcase too: `python -m scripts.build_showcase`, with `--run` to resample its numbers on PPVM), the physics unit tests report (`python -m scripts.build_test_report`, from the committed check results), the schemas, the schema examples and the diagram are generated from `design/templates/` and the code. Edit the template or the code and rerun the builder (`python -m scripts.build_architecture`, `build_phys_pulse_docs`, `build_lowering_doc`). Never edit the outputs by hand. CI rebuilds them and fails if anything in `design/` except PNG images changes.

## Citing and license

If you use oraql-stack, please cite it as in [CITATION.cff](CITATION.cff). Copyright 2026 Jacob M. Taylor, under the [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE)); [examples/research-template](examples/research-template) is under 0BSD, so a copy needs no notice. Security issues: [SECURITY.md](SECURITY.md).
