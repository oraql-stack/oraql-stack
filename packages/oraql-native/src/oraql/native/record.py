# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The CalibrationRecord that L3 reads (L2 product; the Rb-87 example shipped with oraql.contracts by default).

Records are plain dicts in the `CalibrationRecord` contract shape. `load` caches by path and does no I/O at import time;
callers must not mutate the returned dict (`oraql.pulse.calibration.scale_record` returns a copy).
"""
import functools
import json
import pathlib

from oraql.contracts.resources import EXAMPLES
from oraql.contracts.versions import check_version

DEFAULT = EXAMPLES / "CalibrationRecord_rb87.json"


@functools.cache
def load(path: pathlib.Path | str | None = None) -> dict:
    """The record at `path` (default: the packaged Rb-87 record); a record of another major schema version is rejected."""
    record = json.loads((pathlib.Path(path) if path else DEFAULT).read_text())
    check_version(record, "calibration_record.json")
    return record


def durations(record: dict) -> dict:
    """Duration in us of every native op name, `measure` from the readout model."""
    dur = {p["primitive"]: p["duration_us"] for p in record["primitives"]}
    dur["measure"] = record["readout"]["duration_us"]
    return dur
