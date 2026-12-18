# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""PPVM availability and build provenance. See docs/ppvm.md.

PPVM is built from the submodule third_party/ppvm, not installed from PyPI (the PyPI package `ppvm` is unrelated).
scripts/install_ppvm.sh writes a stamp into the environment recording the submodule commit it built,
so a build that no longer matches the pinned commit can be detected (PPVM itself always reports 0.1.0). A build kept
outside the environment and put on the path (PYTHONPATH) carries its stamp next to its `ppvm` package, in the folder on
the path; that stamp wins. `scripts/install_ppvm.sh --with-patches` lists the patches applied on top of the commit as
`patches: [{name, sha256}]` (older stamps list names only).
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys


STAMP = pathlib.Path(sys.prefix) / "ppvm-build.json"
INSTALL_HINT = ("PPVM is not installed in this environment. Build it from the submodule with "
                "`scripts/install_ppvm.sh` (needs Rust; see docs/ppvm.md). "
                "Do not `pip install ppvm`: that PyPI package is unrelated.")


class PPVMNotInstalled(ImportError):
    pass


def require_ppvm():
    """Import and return the ppvm module, or raise PPVMNotInstalled with install instructions."""
    try:
        import ppvm
    except ImportError as e:
        raise PPVMNotInstalled(INSTALL_HINT) from e
    if not hasattr(ppvm, "GeneralizedTableau"):
        raise PPVMNotInstalled(f"The installed `ppvm` ({getattr(ppvm, '__file__', '?')}) is not QuEra's PPVM. {INSTALL_HINT}")
    return ppvm


def pinned_commit() -> str | None:
    """Submodule commit recorded in the superproject's HEAD (works without `git submodule update`); None outside a
    git checkout of this repository, e.g. for an installed package, where no pin applies."""
    here = pathlib.Path(__file__).resolve().parent
    p = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD:third_party/ppvm"], capture_output=True, text=True)
    return p.stdout.strip() or None


def stamp_path() -> pathlib.Path:
    """The stamp of the PPVM that `import ppvm` finds: `ppvm-build.json` beside its package folder if there is one (a build
    put on the path), else the environment's (`STAMP`, written by scripts/install_ppvm.sh)."""
    try:
        import ppvm
        beside = pathlib.Path(ppvm.__file__).resolve().parent.parent / "ppvm-build.json"
        if beside.exists():
            return beside
    except ImportError:
        pass
    return STAMP


def build_info() -> dict | None:
    """Stamp of the imported PPVM (`stamp_path`), or None for a build made some other way."""
    p = stamp_path()
    return json.loads(p.read_text()) if p.exists() else None


def build_identity() -> dict | None:
    """The imported PPVM as a result cites it: {"commit", "dirty", "patches": [{"name", "sha256"}]} from its stamp, without
    the build time, so two builds of the same source give the same identity. None for a build without a stamp; a patch
    from an older stamp, which lists names only, has sha256 None."""
    info = build_info()
    if info is None:
        return None
    patches = [p if isinstance(p, dict) else {"name": p, "sha256": None} for p in info.get("patches") or []]
    return {"commit": info.get("commit"), "dirty": bool(info.get("dirty", False)), "patches": patches}


def binary() -> dict:
    """The compiled extension that `import ppvm` loads, identified by its bytes (round 5, OQ-03): the stamp names the source
    it was built from, this names the file that runs. {"file": its name inside site-packages, "sha256", "size": of the bytes
    on disk, "record_sha256": the digest the install wrote in the distribution's RECORD (hex; None without one),
    "matches_record": whether the two agree (None without a RECORD entry)}. The file is the loaded module's own
    (`ppvm._core.__file__`), not a guess at the path. Raises PPVMNotInstalled without PPVM."""
    import base64
    import hashlib
    import importlib
    import importlib.metadata as md
    require_ppvm()
    so = pathlib.Path(importlib.import_module("ppvm._core").__file__).resolve()
    root = pathlib.Path(require_ppvm().__file__).resolve().parent.parent
    name = so.relative_to(root).as_posix() if so.is_relative_to(root) else so.name
    data = so.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    recorded = None
    for dist in md.packages_distributions().get("ppvm", []):
        for f in md.distribution(dist).files or []:
            if f.as_posix() == name and f.hash and f.hash.mode == "sha256":
                recorded = base64.urlsafe_b64decode(f.hash.value + "=" * (-len(f.hash.value) % 4)).hex()
    return {"file": name, "sha256": digest, "size": len(data), "record_sha256": recorded,
            "matches_record": None if recorded is None else recorded == digest}


def status() -> tuple[bool, str]:
    """(ok, message): PPVM importable and built from the pinned commit."""
    try:
        require_ppvm()
    except PPVMNotInstalled as e:
        return False, str(e)
    pin, info = pinned_commit(), build_info()
    if info is None:
        return False, f"PPVM is importable but has no build stamp ({stamp_path()}); rebuild with `scripts/install_ppvm.sh`."
    if pin and info.get("commit") != pin:
        return False, (f"PPVM was built from {info.get('commit', '?')[:12]} but the submodule pin is {pin[:12]}; "
                       "rebuild with `scripts/install_ppvm.sh`.")
    names = [p["name"] if isinstance(p, dict) else p for p in info.get("patches") or []]     # {name, sha256}; older stamps: names
    patches = f", plus {', '.join(names)}" if names else ""
    return True, (f"PPVM built from {info['commit'][:12]} (pinned){patches} with {info.get('cargo', '?')} at "
                  f"{info.get('built_at', '?')} ({stamp_path()})")


if __name__ == "__main__":
    ok, msg = status()
    print(msg)
    raise SystemExit(0 if ok else 1)
