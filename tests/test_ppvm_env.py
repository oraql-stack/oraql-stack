# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""PPVM guard rails that run without PPVM (see docs/ppvm.md)."""
import json
import sys
import types

import pytest

from oraql.backend import ppvm_env


def test_missing_ppvm_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "ppvm", None)  # makes `import ppvm` raise ImportError
    with pytest.raises(ppvm_env.PPVMNotInstalled, match="install_ppvm.sh"):
        ppvm_env.require_ppvm()


def test_wrong_pypi_ppvm_is_rejected(monkeypatch):
    monkeypatch.setitem(sys.modules, "ppvm", types.ModuleType("ppvm"))  # importable, but not QuEra's PPVM
    with pytest.raises(ppvm_env.PPVMNotInstalled, match="not QuEra's PPVM"):
        ppvm_env.require_ppvm()


def test_pin_is_readable_without_submodule_checkout():
    pin = ppvm_env.pinned_commit()
    assert pin is not None and len(pin) == 40


def test_stale_build_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(ppvm_env, "require_ppvm", lambda: None)
    stamp = tmp_path / "ppvm-build.json"
    stamp.write_text(json.dumps(dict(commit="0" * 40)))
    monkeypatch.setattr(ppvm_env, "stamp_path", lambda: stamp)
    ok, msg = ppvm_env.status()
    assert not ok and "rebuild" in msg


def test_a_build_on_the_path_is_described_by_its_own_stamp(monkeypatch, tmp_path):
    """A build put on PYTHONPATH carries its stamp beside its package folder, which wins over the environment's."""
    pkg = tmp_path / "ppvm"
    pkg.mkdir()
    mod = types.ModuleType("ppvm")
    mod.__file__ = str(pkg / "__init__.py")
    mod.GeneralizedTableau = object
    monkeypatch.setitem(sys.modules, "ppvm", mod)
    assert ppvm_env.stamp_path() == ppvm_env.STAMP                  # none beside it: the environment's
    pin = ppvm_env.pinned_commit()
    (tmp_path / "ppvm-build.json").write_text(json.dumps(dict(commit=pin, patches=["I_ERROR[reset_leakage]"])))
    assert ppvm_env.stamp_path() == tmp_path / "ppvm-build.json"
    ok, msg = ppvm_env.status()
    assert ok and "plus I_ERROR[reset_leakage]" in msg
    (tmp_path / "ppvm-build.json").write_text(json.dumps(dict(commit=pin, patches=[dict(name="0001-joint.patch", sha256="ab" * 32)])))
    ok, msg = ppvm_env.status()                                     # install_ppvm.sh --with-patches: {name, sha256}
    assert ok and "plus 0001-joint.patch" in msg


def test_build_identity_names_the_source_and_not_the_time(monkeypatch, tmp_path):
    """C19: results cite the build by commit and patch sha256; two builds of the same source give the same identity."""
    stamp = tmp_path / "ppvm-build.json"
    monkeypatch.setattr(ppvm_env, "stamp_path", lambda: stamp)
    assert ppvm_env.build_identity() is None
    patch = {"name": "0001-joint.patch", "sha256": "ab" * 32}
    stamp.write_text(json.dumps(dict(commit="1" * 40, dirty=False, cargo="cargo 1.99", built_at="2026-12-01T00:00:00Z", patches=[patch])))
    first = ppvm_env.build_identity()
    stamp.write_text(json.dumps(dict(commit="1" * 40, dirty=False, cargo="cargo 1.99", built_at="2026-12-02T00:00:00Z", patches=[patch])))
    assert ppvm_env.build_identity() == first == {"commit": "1" * 40, "dirty": False, "patches": [patch]}
    stamp.write_text(json.dumps(dict(commit="1" * 40, patches=["0001-joint.patch"])))      # an older stamp: names only
    assert ppvm_env.build_identity()["patches"] == [{"name": "0001-joint.patch", "sha256": None}]


def test_binary_hashes_the_loaded_extension_and_checks_the_record(monkeypatch, tmp_path):
    """OQ-03: the receipt authenticates the compiled extension that `import ppvm` loads, by its bytes, and compares them
    with the digest in the distribution's RECORD (none here, so `matches_record` is None)."""
    import hashlib
    pkg = tmp_path / "ppvm"
    pkg.mkdir()
    so = pkg / "_core.abi3.so"
    so.write_bytes(b"not really a library")
    mod, core = types.ModuleType("ppvm"), types.ModuleType("ppvm._core")
    mod.__file__, core.__file__ = str(pkg / "__init__.py"), str(so)
    mod.GeneralizedTableau = object
    monkeypatch.setitem(sys.modules, "ppvm", mod)
    monkeypatch.setitem(sys.modules, "ppvm._core", core)
    import importlib.metadata as md
    monkeypatch.setattr(md, "packages_distributions", lambda: {})
    b = ppvm_env.binary()
    assert b == {"file": "ppvm/_core.abi3.so", "sha256": hashlib.sha256(so.read_bytes()).hexdigest(), "size": so.stat().st_size,
                 "record_sha256": None, "matches_record": None}


@pytest.mark.ppvm
@pytest.mark.slow
def test_binary_of_the_real_build_matches_its_file_and_record(ppvm_ready):
    import hashlib
    import importlib
    b = ppvm_env.binary()
    so = importlib.import_module("ppvm._core").__file__
    with open(so, "rb") as fh:
        assert b["sha256"] == hashlib.sha256(fh.read()).hexdigest()
    assert b["matches_record"] is True
