# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""schema_version: one constant per schema in oraql.contracts.versions, and readers reject another major version."""
import copy
import json
import re

import pytest

from oraql.contracts import resources, schema
from oraql.contracts.versions import SCHEMA_VERSIONS, check_version, major_pattern, version
from oraql.native import record
from oraql.paths import PACKAGES
from oraql.physical import physical as ph


def test_every_versioned_schema_pins_its_major():
    schemas = resources.schemas()
    for fn, v in SCHEMA_VERSIONS.items():
        root = schemas[fn]["$ref"].rsplit("/", 1)[-1]
        props = schemas[fn]["$defs"][root]["properties"]
        field = "format_version" if "format_version" in props else "schema_version"      # ProgramDocument's is format_version
        assert props[field]["pattern"] == major_pattern(v), fn
    unversioned = {fn for fn, s in schemas.items() if fn != "common.json" and "schema_version" in s["$defs"][s["$ref"].rsplit("/", 1)[-1]]["properties"]}
    assert unversioned <= set(SCHEMA_VERSIONS), f"schemas with a schema_version field but no entry in versions.py: {unversioned - set(SCHEMA_VERSIONS)}"


def test_no_version_literals_in_library_code():
    """Producers write versions.version(<file>), so a bump is one edit."""
    hits = [f"{p.relative_to(PACKAGES)}:{i}" for p in PACKAGES.glob("*/src/**/*.py")
            for i, line in enumerate(p.read_text().splitlines(), 1) if re.search(r'"(schema|format)_version":\s*"\d', line)]
    assert not hits, hits


@pytest.mark.parametrize("v, ok", [("0.1.0", True), ("0.7.3", True), ("1.0.0", False), ("2.1.0", False), ("0.1", False)])
def test_schema_rejects_other_major(v, ok):
    doc = copy.deepcopy(resources.example("PhysicalParameters_rb87_evered2023"))
    doc["schema_version"] = v
    assert (not schema.errors(doc, "physical_parameters.json")) == ok


def test_check_version():
    check_version({"schema_version": "0.9.1"}, "calibration_record.json")
    for bad in ({"schema_version": "1.0.0"}, {}, {"schema_version": "x"}):
        with pytest.raises(ValueError, match="calibration_record.json"):
            check_version(bad, "calibration_record.json")
    with pytest.raises(ValueError, match="major 1"):
        check_version({"schema_version": "0.1.0"}, "other_package.json", current="1.2.0")


def test_readers_reject_other_major(tmp_path):
    doc = copy.deepcopy(resources.example("PhysicalParameters_rb87_evered2023"))
    assert ph.from_document(doc).get("rabi_rel_sigma") > 0
    doc["schema_version"] = "1.0.0"
    with pytest.raises(ValueError, match="physical_parameters.json"):
        ph.from_document(doc)
    rec = record.load()
    assert rec["schema_version"] == version("calibration_record.json")
    p = tmp_path / "rec.json"
    p.write_text(json.dumps({**rec, "schema_version": "1.0.0"}))
    with pytest.raises(ValueError, match="calibration_record.json"):
        record.load(p)
