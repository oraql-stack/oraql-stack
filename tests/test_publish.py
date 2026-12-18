# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""oraql.lab.publish (round 4 review, ACT-36 and ACT-37): the first whole, valid document stays; a missing, cut-short or
invalid one is read as missing and replaced; without hard links the file is still never partial."""
import json
import logging
import os
import threading

import pytest

from oraql.lab import publish as P


def check(doc):
    if doc.get("kind") != "result":
        raise ValueError("not a result")


def doc(i):
    return {"kind": "result", "writer": i, "rows": list(range(200))}


def only(path):
    """The folder holds `path` and no temporary file."""
    assert [p.name for p in path.parent.iterdir()] == [path.name]


@pytest.mark.parametrize("contents", [None, "", '{"kind": "res', '{"kind": "other"}', "\xff\xfe"])
def test_read_valid_takes_a_missing_cut_short_or_invalid_file_as_missing(tmp_path, contents):
    f = tmp_path / "result.json"
    if contents is not None:
        f.write_bytes(contents.encode("latin-1"))
    assert P.read_valid(f, check) is None
    f.write_text(json.dumps(doc(1)))
    assert P.read_valid(f, check) == doc(1)


def test_the_first_document_stays(tmp_path):
    f = tmp_path / "result.json"
    assert P.publish_first(f, doc(1), check) == doc(1)
    assert P.publish_first(f, doc(2), check) == doc(1) == json.loads(f.read_text())
    only(f)


@pytest.mark.parametrize("contents", ['{"kind": "res', '{"kind": "other"}', ""])
def test_an_invalid_file_is_replaced_and_reported(tmp_path, caplog, contents):
    f = tmp_path / "result.json"
    f.write_text(contents)
    with caplog.at_level(logging.WARNING, logger="oraql.lab.publish"):
        assert P.publish_first(f, doc(1), check) == doc(1)
    assert "not a valid document" in caplog.text
    assert P.publish_first(f, doc(2), check) == doc(1)
    only(f)


def test_competing_writers_all_return_the_one_file(tmp_path):
    f = tmp_path / "result.json"
    start, got = threading.Barrier(16), {}

    def writer(i):
        start.wait()
        got[i] = P.publish_first(f, doc(i), check)
    ts = [threading.Thread(target=writer, args=(i,)) for i in range(16)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    kept = json.loads(f.read_text())
    assert all(v == kept for v in got.values()) and kept["writer"] in got
    only(f)


def test_without_hard_links_the_file_is_written_whole_and_kept(tmp_path, monkeypatch):
    def refused(*a, **kw):
        raise PermissionError("no hard links here")
    monkeypatch.setattr(os, "link", refused)
    f = tmp_path / "result.json"
    assert P.publish_first(f, doc(1), check) == doc(1)
    assert P.publish_first(f, doc(2), check) == doc(1)
    only(f)


def test_a_failed_write_leaves_nothing(tmp_path, monkeypatch):
    import pathlib
    f = tmp_path / "result.json"

    def full(path, text, *a, **kw):
        with open(path, "w") as fh:
            fh.write(text[:10])
        raise OSError("disk full")
    monkeypatch.setattr(pathlib.Path, "write_text", full)
    for write in (lambda: P.publish_first(f, doc(1), check), lambda: P.write_atomic(f, doc(1))):
        with pytest.raises(OSError, match="disk full"):
            write()
        assert not list(tmp_path.iterdir())


def test_write_atomic_replaces(tmp_path):
    f = tmp_path / "state.json"
    P.write_atomic(f, {"state": "running"})
    P.write_atomic(f, {"state": "done"})
    assert json.loads(f.read_text()) == {"state": "done"}
    only(f)
