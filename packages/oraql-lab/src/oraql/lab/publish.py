# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Writing and reading a JSON document that more than one process may write (round 4 review, ACT-36 and ACT-37).

`publish_first(path, doc, check)`: `path` ends up holding one whole, valid document, and the first one published stays.
The document is written under a temporary name in the same folder and hard-linked to `path`; the link fails when `path`
exists, so a later writer never replaces the first (os.replace would). A file that is there but not valid (cut short,
as a crash could leave one before the atomic write of PR #84; edited by hand; or failing `check`) is replaced, and the
replacement is logged.
Two writers that both find an invalid file can each replace it, so the later one's document stays then; each is whole.

Supported file systems: those with hard links (APFS, ext4, XFS, btrfs, NFS). Where `os.link` is refused (FAT, exFAT,
many SMB and FUSE mounts), the document is moved into place with os.replace if `path` is still missing:
it is never partial, but two writers at the same instant can leave the later one's document.

`read_valid(path, check)`: the parsed document, or None for a missing, empty, cut-short (not JSON) or invalid file.
`write_atomic(path, doc)`: replace `path` in one step, for a file that is meant to change (a job's state).
"""
from __future__ import annotations

import json
import logging
import os
import pathlib
import uuid
from collections.abc import Callable

log = logging.getLogger(__name__)
Check = Callable[[dict], None]          # raises ValueError (or KeyError, TypeError) for an invalid document


def read_valid(path: pathlib.Path, check: Check | None = None):
    """The JSON at `path`, or None when it is missing, not JSON, or rejected by `check`."""
    try:
        doc = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except (ValueError, UnicodeDecodeError):            # json.JSONDecodeError is a ValueError; an empty file is one too
        return None
    if check is not None:
        try:
            check(doc)
        except (ValueError, KeyError, TypeError):
            return None
    return doc


def _staged(path: pathlib.Path, doc) -> pathlib.Path:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    try:
        tmp.write_text(json.dumps(doc, indent=1))
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return tmp


def write_atomic(path: pathlib.Path, doc) -> None:
    """Replace `path` with `doc`: a reader sees the old document or the new one, never part of one."""
    tmp = _staged(path, doc)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _replace_if_invalid(tmp: pathlib.Path, path: pathlib.Path, check: Check | None) -> None:
    if read_valid(path, check) is None:
        log.warning("%s is not a valid document; replacing it", path)
        os.replace(tmp, path)


def publish_first(path: pathlib.Path, doc, check: Check | None = None):
    """Write `doc` to `path` unless it holds a valid document already, and return what `path` holds then."""
    current = read_valid(path, check)
    if current is not None:
        return current
    tmp = _staged(path, doc)
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:                           # another writer was first, or the file is invalid
            _replace_if_invalid(tmp, path, check)
        except OSError:                                   # no hard links on this file system (module docstring)
            if path.exists():
                _replace_if_invalid(tmp, path, check)
            else:
                os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    got = read_valid(path, check)
    return doc if got is None else got
