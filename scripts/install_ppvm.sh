#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
# Build PPVM from the submodule third_party/ppvm into the project environment (.venv) and record
# which commit (and which patches) were built. See docs/ppvm.md. Rerun after every change to the submodule.
#
#   scripts/install_ppvm.sh                 the pin as checked out (upstream v0.2.0), no patch
#   scripts/install_ppvm.sh --with-patches  the pin plus docs/notes/ppvm_upstream/patches/*.patch, applied in a temporary
#                                           worktree (the submodule checkout is not touched); needed for the native tag
#                                           I_ERROR[leak_loss_joint] (ppvm_lowering's native_tags)
#
# The stamp lists each patch with the sha256 of its file, so a result can name the exact build.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"

SUB=third_party/ppvm
PATCHES=docs/notes/ppvm_upstream/patches
with_patches=false
for arg in "$@"; do
  case "$arg" in
    --with-patches) with_patches=true ;;
    *) echo "usage: $0 [--with-patches]" >&2; exit 2 ;;
  esac
done

# 1. Submodule. Initialise it only if needed, so a deliberately checked-out PPVM commit is not reset.
if [[ "$(git submodule status "$SUB")" == -* ]]; then
  echo "Initialising submodule $SUB"
  git submodule update --init "$SUB"
fi
commit=$(git -C "$SUB" rev-parse HEAD)
pin=$(git rev-parse "HEAD:$SUB")
dirty=$([[ -n "$(git -C "$SUB" status --porcelain --untracked-files=no)" ]] && echo true || echo false)
[[ "$commit" == "$pin" ]] || echo "WARNING: building $SUB at ${commit:0:12}, but the pin is ${pin:0:12} (fine while testing a PPVM update)"
[[ "$dirty" == false ]] || echo "WARNING: $SUB has uncommitted changes; the build will not match any commit"

# 2. Source tree: the submodule itself, or a temporary worktree of it at the same commit with the patches applied.
src="$SUB"
patch_files=()
if [[ "$with_patches" == true ]]; then
  [[ "$dirty" == false ]] || { echo "ERROR: --with-patches needs a clean $SUB" >&2; exit 1; }
  patch_files=("$PATCHES"/*.patch)
  [[ -e "${patch_files[0]}" ]] || { echo "ERROR: no patches in $PATCHES" >&2; exit 1; }
  src=$(mktemp -d "${TMPDIR:-/tmp}/ppvm-patched.XXXXXX")
  trap 'git -C "$SUB" worktree remove --force "$src" >/dev/null 2>&1 || true' EXIT
  git -C "$SUB" worktree add --detach --quiet "$src" "$commit"
  export CARGO_TARGET_DIR="$PWD/$SUB/target"       # reuse the submodule's build cache (git-ignored), so rebuilds take seconds
  for p in "${patch_files[@]}"; do
    echo "Applying $(basename "$p")"
    git -C "$src" apply --whitespace=nowarn "$PWD/$p"
  done
fi

# 3. Rust. rustup honours rust-toolchain.toml; other installs (e.g. Homebrew) ignore it.
if ! command -v cargo >/dev/null; then
  echo "ERROR: cargo not found. Install Rust with rustup: https://rustup.rs" >&2
  exit 1
fi
want=$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "$src/rust-toolchain.toml")
if command -v rustup >/dev/null; then
  (cd "$src" && rustup show active-toolchain >/dev/null 2>&1 || rustup toolchain install "$want")
else
  echo "NOTE: no rustup; using $(cargo --version), while PPVM pins Rust $want. Usually fine; use rustup if the build fails."
fi
toolchain=$(cd "$src" && cargo --version)

# 4. Project environment, then the build. Upstream renamed the distribution from `ppvm` to `bloqade-ppvm` (v0.2.0; the
#    import is still `ppvm`), so remove an older build first; force a fresh build, as the version does not change per commit.
[[ -x .venv/bin/python ]] || uv sync --inexact
uv pip uninstall --python .venv/bin/python ppvm >/dev/null 2>&1 || true
echo "Building PPVM ${commit:0:12}$([[ "$with_patches" == true ]] && echo " plus ${#patch_files[@]} patch(es)") with $toolchain (first build takes several minutes)"
uv pip install --python .venv/bin/python --reinstall-package bloqade-ppvm --refresh-package bloqade-ppvm "$src/ppvm-python"

# 5. Stamp, read by oraql.backend.ppvm_env to detect stale builds and to name the build in results.
.venv/bin/python - "$commit" "$dirty" "$toolchain" "${patch_files[@]+"${patch_files[@]}"}" <<'EOF'
import datetime, hashlib, json, pathlib, sys
from oraql.backend.ppvm_env import STAMP
commit, dirty, cargo, *patches = sys.argv[1], sys.argv[2] == "true", sys.argv[3], *sys.argv[4:]
info = dict(commit=commit, dirty=dirty, cargo=cargo,
            built_at=datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))
if patches:
    info["patches"] = [dict(name=pathlib.Path(p).name, sha256=hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest())
                       for p in patches]
STAMP.write_text(json.dumps(info, indent=1))
EOF

# 6. Check.
.venv/bin/python -m oraql.backend.ppvm_env
