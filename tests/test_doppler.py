# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Per-atom Doppler detuning (bug-fix plan 2026-11, item 6): L1 derives the Doppler width from the atom temperature, the
mass and the Rydberg beams; the twirl makes it independent per atom (doppler="per_atom", the default since 2026-11-02;
"common" gives both atoms one detuning)."""
import math

import numpy as np
import pytest

from oraql.lab import sinter_ppvm as SP
from oraql.physical import physical as ph
from oraql.pulse import twirl as T

BEAMS = ("rydberg_lower_wavelength_nm", "rydberg_upper_wavelength_nm", "rydberg_beam_angle_deg")
PAULI2 = "IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ".split()


def test_the_doppler_width_comes_from_temperature_mass_and_beams():
    rb = ph.load()
    k = 2 * math.pi * (1 / 420e-9 - 1 / 1013e-9)                                  # counter-propagating 420 and 1013 nm
    assert rb.get("atom_temperature_uk") == 5.0                                   # assumed since 2026-11-26 (Evered: ~10 uK)
    v = math.sqrt(1.380649e-23 * 5e-6 / (86.909180527 * 1.66053906660e-27))       # 1-D thermal velocity at 5 uK
    assert ph.doppler_sigma_rad_us(rb) == pytest.approx(k * v * 1e-6, rel=1e-12)
    co = rb.replace(rydberg_beam_angle_deg=0.0)
    assert ph.doppler_sigma_rad_us(co) / ph.doppler_sigma_rad_us(rb) == pytest.approx((1 / 420 + 1 / 1013) / (1 / 420 - 1 / 1013))
    assert ph.doppler_sigma_rad_us(rb.replace(atom_temperature_uk=20.0)) == pytest.approx(2 * ph.doppler_sigma_rad_us(rb))
    dn = ph.detuning_noise(rb)
    assert dn["common"] ** 2 + dn["per_atom"] ** 2 == pytest.approx(dn["total"] ** 2) and dn["excess"] == 0
    cs = ph.detuning_noise("cs133_radnaev2024")                 # Radnaev's T2* is Doppler-limited; L1's width is a little above it
    assert cs["common"] == 0 and 0 < cs["excess"] < 0.2
    derived = next(e for e in ph.to_document(rb)["parameters"] if e["name"] == "doppler_sigma_rad_us")
    assert derived["source"] == "computed" and derived["value"] == pytest.approx(ph.doppler_sigma_rad_us(rb), abs=1e-6)
    assert ph.from_document(ph.to_document(rb)) == rb                                # the derived entry is not read back


def test_an_old_document_gets_the_beams_of_its_species():
    doc = ph.to_document(params="cs133_radnaev2024")
    doc = dict(doc, profile_id="lab_cs", parameters=[e for e in doc["parameters"] if e["name"] not in BEAMS])
    got = ph.from_document(doc)
    cs = ph.load("cs133_radnaev2024")
    assert [got.get(n) for n in BEAMS] == [cs.get(n) for n in BEAMS]
    assert all(got.entry(n).source == "assumed" for n in BEAMS)


def _product_output(pr, doppler):
    """Two atoms with no interaction from the |+><+| x |+><+| input: the pair's output and the product of the lone outputs."""
    omega, _ = T.rates_omega_v(pr)
    segs = T.PROTOCOLS[T.default_protocol(pr)].segments(omega)
    kw = dict(params=pr, doppler=doppler, intensity=False, n_gh_d=9)   # the Rabi noise is common to a pair: off here
    S2, S1 = T.seg_superop(segs, 2, 0.0, **kw), T.seg_superop(segs, 1, 0.0, **kw)
    psi = np.zeros(T.NL); psi[:2] = 1 / math.sqrt(2)
    rho = np.outer(psi, psi)
    one = T.unvec(S1 @ T.vec(rho), T.NL)
    return T.unvec(S2 @ T.vec(np.kron(rho, rho)), T.NL ** 2), np.kron(one, one)


def test_per_atom_detuning_is_independent_on_the_two_atoms():
    hot = ph.load().replace(atom_temperature_uk=40.0)              # Doppler width above the measured T2*: no common part
    assert ph.detuning_noise(hot)["common"] == 0
    pair, prod = _product_output(hot, "per_atom")
    assert np.abs(pair - prod).max() < 1e-9
    pair, prod = _product_output(hot, "common")                    # one detuning on both atoms correlates them
    assert np.abs(pair - prod).max() > 1e-3


def test_per_atom_doppler_moves_pair_z_error_to_single_atom_z():
    pr = ph.load()
    omega, _ = T.rates_omega_v(pr)
    segs = T.PROTOCOLS[T.default_protocol(pr)].segments(omega)
    lone = [T.seg_superop(segs, 1, 0.0, params=pr, doppler=d, n_gh=5, n_gh_amp=1) for d in T.DOPPLER]
    assert np.allclose(lone[0], lone[1], atol=1e-12)               # a lone atom sees the whole measured T2* either way
    fast = dict(params=pr, n_gh=5, n_gh_amp=1)
    (c, ec), (p, ep) = T.cz_record(doppler="common", **fast), T.cz_record(**fast)
    pc, pp = dict(zip(PAULI2, c["pauli2"]["p"])), dict(zip(PAULI2, p["pauli2"]["p"]))
    assert ep["F_avg"] < ec["F_avg"] and pp["IZ"] > pc["IZ"] and pp["ZZ"] < pc["ZZ"]
    assert ec["detuning_noise"] is None and ep["detuning_noise"] == ph.detuning_noise(pr)
    with pytest.raises(ValueError, match="doppler"):
        T.cz_record(doppler="independent", **fast)


def test_the_lab_option_is_checked_and_reaches_the_record():
    assert SP.PHYSICS_OPTIONS["doppler"]["default"] == "per_atom" and SP.RECORD_OPTIONS["doppler"] == "per_atom"
    with pytest.raises(ValueError, match="doppler"):
        SP.task(compile={"doppler": "independent"}, level="fast")
    SP.task(compile={"doppler": "common"}, level="fast")


@pytest.mark.slow
def test_the_record_notes_the_split_and_an_excess():
    rb, _ = T.build_record(generated_at="test")
    cs, _ = T.build_record(params=ph.load("cs133_radnaev2024"), generated_at="test")
    note = lambda r: [a["note"] for a in r["approximations"] if a["note"].startswith("quasi-static detuning")]
    assert len(note(rb)) == 1 and "split by origin" in note(rb)[0] and "above the measured" not in note(rb)[0]
    assert len(note(cs)) == 1 and "above the measured" in note(cs)[0]
    common = note(T.build_record(generated_at="test", doppler="common")[0])
    assert len(common) == 1 and "common to both atoms" in common[0]


def test_mirror_nodes_are_the_map_with_the_atoms_exchanged():
    pr = ph.load()
    omega, V = T.rates_omega_v(pr)
    live = T.live_indices(2)
    perm = T.swap_perm(live)
    L = lambda da, db: T.liouvillian(T.two_atom_h(omega, 0.0, da, V, db), T.two_atom_cops(T.cops_atom(params=pr)))[np.ix_(live, live)]
    assert np.allclose(L(0.3, -0.2)[np.ix_(perm, perm)], L(-0.2, 0.3), atol=1e-12)


@pytest.mark.slow
def test_three_nodes_over_the_difference_are_enough():
    for prof in ("rb87_evered2023", "cs133_radnaev2024"):
        pr = ph.load(prof)
        omega, V = T.rates_omega_v(pr)
        segs = T.PROTOCOLS[T.default_protocol(pr)].segments(omega)
        S3, S9 = (T.seg_superop(segs, 2, V, params=pr, n_gh_d=n) for n in (T.N_GH_D, 9))
        assert np.abs(S3 - S9).max() < 1e-8, prof
