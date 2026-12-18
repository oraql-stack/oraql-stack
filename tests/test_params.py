# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""L1 parameters are explicit values: no module state to switch, and updates return copies (docs/modularity.md)."""
import pytest

from oraql.native import compile as CP
from oraql.physical import physical as ph
from oraql.pulse import calibration as C


def test_no_module_state():
    for name in ("active", "ACTIVE", "TABLE", "BY_NAME"):
        assert not hasattr(ph, name)
    assert not hasattr(C, "override")


def test_replace_returns_a_copy():
    pr = ph.load()
    new = pr.replace(rabi_rel_sigma=0.05)
    assert new.get("rabi_rel_sigma") == 0.05 and pr.get("rabi_rel_sigma") != 0.05
    assert ph.load().get("rabi_rel_sigma") == pr.get("rabi_rel_sigma")
    assert C.apply_updates([{"name": "t2star_rydberg_us", "new_value": 2.0}], pr).entry("t2star_rydberg_us").source == "calibrated"
    assert pr.entry("t2star_rydberg_us").source != "calibrated"
    with pytest.raises(KeyError):
        pr.replace(no_such_parameter=1.0)


def test_params_hash_by_value():
    assert ph.load("cs133_radnaev2024") == ph.Params("cs133_radnaev2024", ph.load("cs133_radnaev2024").entries)
    assert hash(ph.load()) == hash(ph.load().replace(rabi_rel_sigma=ph.load().get("rabi_rel_sigma")))
    assert ph.load() != ph.load().replace(rabi_rel_sigma=0.05)


def test_to_document_uses_the_profile_it_is_given():
    # the ccz study called to_document(params) positionally, which gave the default Rb document (bug-fix plan item 3)
    cs = ph.load("cs133_radnaev2024")
    assert ph.to_document(cs) == ph.to_document(params=cs) and ph.to_document(cs)["profile_id"] == "cs133_radnaev2024"
    with pytest.raises(TypeError):
        ph.to_document(sites=cs)
    with pytest.raises(TypeError):
        ph.to_document(None, [{"id": 0}])                     # sites is keyword only


def test_native_reads_the_contract_document():
    doc = ph.to_document(params="cs133_radnaev2024")
    assert CP.r_min_um(doc) == pytest.approx(
        (ph.get("c6_ghz_um6", ph.load("cs133_radnaev2024")) * 1e3 / (CP.RYDBERG_THRESHOLD * ph.get("rabi_two_photon_mhz", ph.load("cs133_radnaev2024")))) ** (1 / 6))
    assert CP.r_min_um() == CP.r_min_um(ph.to_document())
    assert CP.Layout(2, slm=[], physical=doc).spacing == doc_value(doc, "gate_spacing_um")


def doc_value(doc, name):
    return next(e["value"] for e in doc["parameters"] if e["name"] == name)


def test_resolve_names_the_fix_for_a_dict():
    assert ph.resolve(None) == ph.load() and ph.resolve("cs133_radnaev2024") == ph.load("cs133_radnaev2024")
    with pytest.raises(TypeError, match="replace"):
        ph.resolve({"t2star_rydberg_us": 2.0})


@pytest.mark.parametrize("profile", sorted(ph.PROFILES))
def test_t2star_no_longer_than_the_cold_motion_allows(profile):
    """T2* is the total of every static detuning, so it cannot exceed what the cold motion alone gives through the trap light shift
    (F1 of the thermal bug-fix pass, 2026-11-26). L1's check says so too."""
    p = ph.load(profile)
    assert p.get("t2star_ground_us") <= ph.thermal_t2star_us(p)
    assert ph.check(profile) == []
    assert p.replace(atom_temperature_uk=10.0).get("t2star_ground_us") > ph.thermal_t2star_us(p.replace(atom_temperature_uk=10.0)) \
        or profile.startswith("cs")                                   # the control: Rb at the cited 10 uK breaks the bound


def test_rb_temperature_note_numbers():
    """The numbers the Rb profile's notes quote (decided 2026-11-26): 5 uK at the kept 104.2 kHz, now with the axial mode (C7)."""
    from oraql.physical import derived as D
    p = ph.load("rb87_evered2023")
    assert (p.get("atom_temperature_uk"), p.get("trap_freq_radial_khz")) == (5.0, 104.2)
    assert p.entry("trap_freq_radial_khz").source == "assumed"              # C8: 104.2 kHz no longer follows from 5 uK
    assert round(ph.thermal_t2star_us(p) / 1e3, 1) == 10.6
    assert round(ph.cold_quanta(p), 2) == 0.58
    other = 1 / (1 / p.get("t2star_ground_us") ** 2 - 1 / ph.thermal_t2star_us(p) ** 2) ** 0.5   # what is left for other dephasing
    assert round(other / 1e3) == 30
    assert round(ph.thermal_t2star_us(p.replace(atom_temperature_uk=10.0)) / 1e3, 1) == 5.2
    assert (round(D.tweezer_waist_um(p), 2), p.get("trap_freq_axial_khz"), round(D.cold_quanta_axial(p), 2)) == (0.94, 21.1, 4.45)
    cs = ph.load("cs133_radnaev2024")
    assert (round(D.tweezer_waist_um(cs), 2), cs.get("trap_freq_axial_khz"), round(D.cold_quanta_axial(cs), 2)) == (1.31, 11.2, 4.35)
    assert ph.load("rb87_bluvstein2024").get("trap_freq_axial_khz") == 21.1


def test_the_axial_frequency_is_the_gaussian_tweezers():
    """f_z / f_r = w0 / (sqrt(2) z_R) for a Gaussian beam, w0 from the depth and the radial frequency (m w_r^2 = 4 U / w0^2)."""
    import math
    from oraql.physical import derived as D
    for profile in ph.PROFILES:
        p = ph.load(profile)
        w0 = D.tweezer_waist_um(p) * 1e-6
        u = D.KB * p.get("trap_depth_mk") * 1e-3
        m = p.get("atom_mass_amu") * D.AMU
        assert m * (2 * math.pi * p.get("trap_freq_radial_khz") * 1e3) ** 2 == pytest.approx(4 * u / w0 ** 2, rel=1e-12)
        z_r = math.pi * w0 ** 2 / (p.get("tweezer_wavelength_nm") * 1e-9)
        assert m * (2 * math.pi * D.trap_freq_axial_khz(p) * 1e3) ** 2 == pytest.approx(2 * u / z_r ** 2, rel=1e-12)


@pytest.mark.parametrize("profile", sorted(ph.PROFILES))
def test_every_computed_entry_follows_from_the_others(profile):
    """C8: a computed entry has a function in oraql.physical.derived and matches it; a copy whose inputs changed is flagged."""
    from oraql.physical import derived as D
    p = ph.load(profile)
    assert ph.stale(p) == []
    assert all(e.name in D.DERIVED for e in p.entries if e.source == "computed")
    hot = p.replace(trap_depth_mk=2 * p.get("trap_depth_mk"))             # the axial frequency depends on the depth on every profile
    assert [m.split(":")[0] for m in ph.stale(hot)] == ["trap_freq_axial_khz"]
    if profile.startswith("rb"):                                          # Rb's position spread is computed from the temperature
        assert "position_sigma_um" in " ".join(ph.stale(p.replace(atom_temperature_uk=10.0)))
    unknown = p.replace(source="computed", t1_ground_us=p.get("t1_ground_us"))
    assert any(m.startswith("t1_ground_us: computed, but") for m in ph.stale(unknown))


def test_a_stale_profile_fails_l1s_check(monkeypatch):
    """L1's check of a profile table flags a computed entry whose input was edited without it: the Cs table with a deeper trap."""
    import dataclasses
    cs = ph.TABLES["cs133_radnaev2024"]
    table = [dataclasses.replace(e, value=2.0) if e.name == "trap_depth_mk" else e for e in cs]
    monkeypatch.setitem(ph.TABLES, "cs133_radnaev2024", table)
    monkeypatch.setattr(ph, "_load", lambda pid: ph.Params(pid, tuple(ph.TABLES[pid]), ph.PROFILES[pid].SPECIES))
    assert any(m.startswith("trap_freq_axial_khz: stored") for m in ph.check("cs133_radnaev2024"))
