# PPVM: install, use and update

[PPVM](https://github.com/QuEraComputing/ppvm) (QuEra; [docs](https://queracomputing.github.io/ppvm/)) is the error-model backend that the stack lowers to. This project builds it from source as the git submodule [third_party/ppvm](../third_party/ppvm), pinned to upstream release v0.2.0 (`57c9b135`, since 2026-12-01; before, `864fd47`), plus one patch of ours for the joint leak/loss channel.

PPVM is kept out of `pyproject.toml` and `uv.lock` on purpose. It needs a Rust toolchain, and leaving it out keeps `uv sync` and CI free of Rust.

**Never `pip install ppvm`.** The PyPI package of that name is an unrelated Windows tool. `oraql` detects it and refuses it.

## Install

```bash
git clone --recurse-submodules https://github.com/oraql-stack/oraql-stack
```

```bash
cd oraql-stack && uv sync
```

```bash
scripts/install_ppvm.sh --with-patches
```

The script does the following:

1. Initialises the submodule if needed. It never resets a commit you checked out on purpose.
2. With `--with-patches`, applies every patch in [docs/notes/ppvm_upstream/patches](notes/ppvm_upstream/patches) to a temporary worktree of the submodule at the same commit; the submodule checkout is not touched. Today that is one patch, the native tag `I_ERROR[leak_loss_joint]` (upstream PR #275, not merged). Without the option it builds the pin as it is: everything works except `ppvm_lowering`'s `native_tags`, which needs the tag.
3. Checks for Rust.
4. Removes an older build (upstream renamed the distribution from `ppvm` to `bloqade-ppvm` in v0.2.0; the import is still `ppvm`) and forces a fresh build of `ppvm-python` into `.venv`, so uv cannot reuse an old build of the same version.
5. Writes a build stamp (`.venv/ppvm-build.json`) with the commit it built and, with `--with-patches`, each patch's name and sha256.
6. Prints the status.

**A build kept outside `.venv`.** A PPVM build put first on `PYTHONPATH` is described by a `ppvm-build.json` beside its `ppvm` package folder, which `oraql.backend.ppvm_env` reads before `.venv`'s. Besides `commit` it may list `patches`, which the status line names; the `-m ppvm` tests accept such a build when its commit is the pin.

The first build compiles the Rust crates and takes several minutes. Later builds reuse `third_party/ppvm/target/` (git-ignored) and take seconds.

**Rust.** Use [rustup](https://rustup.rs). It reads `third_party/ppvm/rust-toolchain.toml` (check that file for the version at the current pin) and installs that toolchain. Other installs ignore the pin. Homebrew cargo 1.99.0 is known to work at the current pin, and the script prints a note when you build without rustup.

## Check

```bash
uv run python -m oraql.backend.ppvm_env
```

The command exits 0 and reports the commit when PPVM is importable and was built from the pinned commit. Otherwise it says what to do.

## Keeping it installed

`uv sync` makes `.venv` match `uv.lock` exactly, so it **uninstalls PPVM**. `uv run` does not.

- After a dependency change, use `uv sync --inexact`, or rerun `scripts/install_ppvm.sh` (seconds, thanks to the warm cache).
- You will notice when PPVM has gone missing: every PPVM entry point raises `PPVMNotInstalled` with the install command.

## What needs PPVM

| Code | Needs PPVM |
|---|---|
| `oraql.backend.ppvm_lowering.lower`, `lower_feed_forward` (NativeProgram to steps and Stim text) | no |
| `oraql.backend.ppvm_lowering.run_gt_api`, `run_gt_stim`, `run_ps` | yes |
| `oraql.backend.dm_reference` (independent density-matrix reference) | no, by design |
| `scripts.ppvm_smoke`, `check_ppvm_lowering`, `validate_ppvm`, `ghz_prototype`, `make_validation_figs` | yes |

New code calls `oraql.backend.ppvm_env.require_ppvm()` before importing from `ppvm`. Only `oraql.backend` and `scripts/` may use PPVM; the layer contracts in `pyproject.toml` keep it out of other layers.

Features we have asked QuEra to add (repump tags, a joint leak/loss channel) are in [ppvm_upstream.md](ppvm_upstream.md).

The facts the design relies on (backends, gate and channel tables, traps) are in [ppvm_target.md](../packages/oraql-ppvm/src/oraql/backend/ppvm_target.md). Read that before the upstream docs.

## Running the PPVM checks

```bash
uv run pytest -m ppvm
```

These tests **fail rather than skip** when PPVM is missing or stale, so a green run means PPVM really ran. On a machine without Rust, deselect them with `-m "slow and not ppvm"` or `-m "not ppvm"`.

Expected results at the current pin:

- validation: max exact diff ≤ 1.6e-15 and max about 2.1 sigma (`design/validation/validation_summary.json`)
- GHZ: 20 of 20 rows within 3 SE (`design/ghz_comparison.md`)
- smoke log: line for line except the sampled ⟨ZZ⟩ (`design/ppvm_smoke.log`)

**CI does not run PPVM.** PPVM regressions are caught only by running the command above locally. Do it before merging any change to `oraql.backend` or to the submodule.

## Updating the pin

1. Check out the new PPVM commit:

   ```bash
   git -C third_party/ppvm fetch && git -C third_party/ppvm checkout <commit>
   ```

2. Rebuild with `scripts/install_ppvm.sh --with-patches`. It warns that the build is not the pinned commit, which is expected at this point.
3. Run the checks with `uv run pytest -m ppvm`.
4. Regenerate the outputs that come from PPVM, then review `git diff design/`:

   ```bash
   uv run python -m scripts.ppvm_smoke > design/ppvm_smoke.log
   uv run python -m scripts.validate_ppvm
   uv run python -m scripts.ghz_prototype 100000
   uv run python -m scripts.build_lowering_doc
   ```

5. Recheck the conventions that depend on PPVM behaviour, and update [ppvm_target.md](../packages/oraql-ppvm/src/oraql/backend/ppvm_target.md) and [01 section 4](../design/01_architecture.md#4-conventions-shared-by-all-contracts) if they changed:
   - the 15-entry two-qubit Pauli order (the PPVM helper dropped `IY` up to `864fd47`; fixed in v0.2.0, and the stack builds the list itself)
   - outcome codes 0, 1 and 2
   - Heisenberg (reverse) order for PS and LPS
   - what the Stim parser accepts (at v0.2.0: loss, correlated loss, leakage, `rec` controls, rotations and the repump tags `I_ERROR[reset_leakage]` and `[reset_loss]`; the joint leak/loss tag only with the patch)
   - whether the patches still apply (`scripts/install_ppvm.sh --with-patches` stops if one does not). Upstream v0.3 changed `R` to also reset loss and leakage (#287), so moving past v0.2.0 changes the lowering's reset semantics
6. Commit the submodule and the regenerated files together:

   ```bash
   git add third_party/ppvm design src && git commit
   ```

   After the commit, the pin equals the build and the status check passes without another build.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `PPVMNotInstalled: PPVM is not installed` | Never built, or removed by `uv sync`. Run `scripts/install_ppvm.sh`. |
| `... is not QuEra's PPVM` | The unrelated PyPI `ppvm` is installed. Run `uv pip uninstall ppvm`, then `scripts/install_ppvm.sh`. |
| `built from X but the submodule pin is Y` | The submodule moved (pull, checkout, branch switch). Run `git submodule update third_party/ppvm` to return to the pin, or keep the new commit, then run `scripts/install_ppvm.sh`. |
| `no build stamp` | Built by hand with `uv pip install`. Rerun `scripts/install_ppvm.sh`. |
| `third_party/ppvm` is empty | Cloned without `--recurse-submodules`. The script initialises it, or run `git submodule update --init`. |
| Rust compile errors | Toolchain mismatch. Install rustup so the pinned toolchain is used. |
