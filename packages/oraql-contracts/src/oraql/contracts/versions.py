# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The `schema_version` of every versioned contract document, and the major-version rule readers apply.

Producers write `version(<schema file>)`, never a literal (a `ProgramDocument` carries it as `format_version`). A reader accepts a document whose major version equals the
schema's: the generated schemas pin the major with a `pattern` (so `oraql.contracts.schema.errors` rejects it), and
readers that do not validate the whole document call `check_version`. Bump the minor for an additive change and the
major for a breaking one."""

SCHEMA_VERSIONS = {
    "physical_parameters.json": "0.9.0",      # 0.3: raman_loss_fraction, raman_dephasing_fraction, rprime_blockade_factor; 0.4: move_partner_dip_frac; 0.5: trap_freq_radial_khz; 0.6: move_k_share; 0.7: move_pair_share; 0.8: tweezer_wavelength_nm, trap_light_shift_ratio, without move_heating_kappa; 0.9: trap_freq_axial_khz
    "calibration_update.json": "0.1.0",
    "calibration_record.json": "0.8.0",       # 0.5: a move entry's `transport`; 0.6: the CZ entry's `heating`; 0.7: the CZ's `position_spread`, `heating.position_pauli2_per_quantum`; 0.8: `idle.thermal`, a move without `heating_pauli1` and `transport.heating_kappa`
    "native_program.json": "1.3.0",          # 1.0: readout_flip has both flip directions; 1.1: `motion`, a move's `segment`; 1.2: a CZ's `added_quanta`; 1.3: `echo.rule`
    "circuit_lowering.json": "0.1.0",
    "logical_lowering.json": "0.1.0",
    "backend_request.json": "0.1.0",
    "backend_result.json": "0.1.0",
    "gate_response.json": "0.1.0",
    "result_document.json": "0.2.0",          # 0.2: provenance `build`; no `p_L`/`p_l` columns (oraql.contracts.estimands)
    "program_document.json": "0.2.0",          # its field is `format_version`
}


def version(name: str) -> str:
    """The current `schema_version` of schema file `name`, for example `physical_parameters.json`."""
    return SCHEMA_VERSIONS[name]


def major(v: str) -> int:
    return int(v.split(".", 1)[0])


def major_pattern(v: str) -> str:
    """Regular expression for any semver with the same major as `v`."""
    return rf"^{major(v)}\.[0-9]+\.[0-9]+$"


def check_version(doc: dict, name: str, current: str | None = None) -> None:
    """Raise ValueError unless `doc["schema_version"]` has the major of `current` (default: this package's version of
    schema `name`)."""
    want = current or version(name)
    got = doc.get("schema_version")
    if not isinstance(got, str) or not got.split(".", 1)[0].isdigit():
        raise ValueError(f"{name}: document has no valid schema_version (got {got!r}, reader expects {want})")
    if major(got) != major(want):
        raise ValueError(f"{name}: document has schema_version {got}, this reader handles major {major(want)} ({want})")
