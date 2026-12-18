# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Exact density-matrix facility (oraql.lab.full_dm): agreement with dm_reference and with Stim sampling, no PPVM."""
import copy
import json
import math

import numpy as np
import pytest
import stim

from oraql.backend import ppvm_lowering as L
from oraql.backend.dm_reference import run_program
from oraql.circuit import stim_doc
from oraql.lab import full_dm as F
from oraql.logical import memory_422 as M
from oraql.native import compile as CP
from oraql.native import record as RC
from oraql.pulse import twirl as T
from oraql.lab import pipeline as P
from scripts.sweep import CLASSES, Point, build, by_slot, keep_classes


def _ghz(basis):
    m = "M" if basis == "z" else "MX"
    c = stim.Circuit(f"H 0\nTICK\nCX 0 1\nTICK\nCX 1 2\nTICK\nCX 2 3\nTICK\n{m} 0 1 2 3\nOBSERVABLE_INCLUDE(0) rec[-1] rec[-4]")
    return c, CP.compile_program(stim_doc.to_document(c), RC.load(), CP.Layout(4, slm=[]))["native_program"]


@pytest.mark.parametrize("basis", "zx")
def test_ghz_matches_dm_reference(basis):
    c, prog = _ghz(basis)
    dm = run_program(prog)
    r = F.simulate(prog, c)
    surv = dm.expectation([])
    assert r["acceptance"] == pytest.approx(surv, abs=1e-12)
    if basis == "z":                                    # Z0 Z3 flips with probability (1 - <Z0 Z3>/surv) / 2
        assert r["logical_error"] == pytest.approx((1 - dm.expectation([0, 3]) / surv) / 2, abs=1e-12)
    else:
        assert r["logical_error"] == pytest.approx(0.5, abs=1e-12)


def test_noiseless_memory_is_perfect():
    e = P.memory_422(1, "x", True, RC.load())
    prog = copy.deepcopy(e["native_program"])
    for o in prog["ops"]:
        o["noise"] = []
    r = F.simulate(prog, e["circuit"])
    assert r["acceptance"] == pytest.approx(1.0, abs=1e-12) and r["logical_error"] == pytest.approx(0.0, abs=1e-12)


def test_postselection_matches_stim_sampling():
    """1 round, noise x10, loss-free: the exact branching postselection against 2e6 Stim shots of the same program."""
    _, e, prog = build(Point("T", 1, "z", True, False, scale=10.0))
    prog = keep_classes(prog, set(CLASSES) - {"loss"})
    exact = F.simulate(prog, e["circuit"])
    low = L.lower(prog, "GT")
    raw = stim.Circuit(low.stim_text).compile_sampler(seed=7).sample(2_000_000).astype(np.int8)
    s = M.decode(by_slot(raw, low), e["circuit"])
    assert abs(s["acceptance"] - exact["acceptance"]) < 4 * s["acceptance_se"]
    assert abs(s["logical_error"] - exact["logical_error"]) < 4 * s["logical_error_se"]
    assert s["logical_errors"] > 400                    # the comparison has power


def test_untwirled_maps_match_the_twirl():
    rec, ex = T.cz_spread_record()                     # the record's CZ: averaged over the pair distance, as the Lindblad map
    S = F.sup(F.lindblad_cz())
    assert 1 - np.real(np.trace(F.sup([F.CZ4]).conj().T @ S)) / 16 == pytest.approx(1 - ex["F_pro"], rel=1e-9)
    cz = next(p for p in RC.load()["primitives"] if p["primitive"] == "cz")
    survival = np.real(np.trace((S @ (np.eye(4) / 4).reshape(-1)).reshape(4, 4)))
    assert survival == pytest.approx(1 - cz["p_loss_corr"][0] - 2 * cz["p_loss_corr"][1], abs=1e-9)
    ry = F.lindblad_single("ry", math.pi / 2, math.pi / 2, 5.0)
    assert np.allclose(ry, F.sup([F.rot((0, 1, 0), math.pi / 2)]), atol=1e-3)


def test_zone_spectators_exact_and_twirled():
    """spectator_graph: the twirled run equals the backend's density-matrix reference, the Lindblad run (the lone pulse's
    exact map) is within 0.5% of it, the spectators' channels matter, and the pair-spectator crosstalk grows as they near."""
    from scripts import full_dm as S
    record = T.build_record(lone_atom=True, generated_at="test")[0]
    worst = []
    for pitch in (15.0, 8.0):
        out = S.spectator_program(pitch, record)
        prog, c = out["native_program"], out["circuit"]
        tw = F.simulate(prog, c, record=record)
        dm = run_program(prog)
        surv = dm.expectation([])
        assert tw["acceptance"] == pytest.approx(surv, abs=1e-12)
        assert tw["logical_error_per_observable"] == pytest.approx([(1 - dm.expectation(z) / surv) / 2 for z in ([1, 2], [0, 2])], abs=1e-12)
        lb = F.simulate(prog, c, noise="lindblad", record=record)
        assert lb["logical_error_per_observable"] == pytest.approx(tw["logical_error_per_observable"], rel=5e-3)
        off = F.simulate(S.without_spectators(prog), c, record=record)
        assert tw["logical_error_per_observable"][1] > 1.2 * off["logical_error_per_observable"][1]
        xt = F.simulate(prog, c, noise="lindblad", record=record, positions=out["positions"], crosstalk=True)
        worst.append(max(r["max_pair_spectator_infidelity"] for r in xt["crosstalk_layers"]))
    assert 0 < worst[0] < 1e-4 < 1e-2 < worst[1]


def test_zero_detuning_crosstalk_matches_the_doppler_average():
    """The pair-pair crosstalk E is taken at zero detuning and applied after each pair's Doppler-averaged map. Against the
    exact average over a quasi-static detuning per pair (sigma = sqrt(2)/T2*, as twirl.seg_superop) of the four-atom
    evolution with all couplings, that leaves under 1% of the crosstalk's effect (mean trace distance over Haar inputs),
    and averaging E over the detuning as well (counting each pair's dephasing twice) is farther from the exact map."""
    import itertools
    from oraql.physical import physical as ph
    pr = ph.resolve(None)
    segs = F.cz_segments(None, pr)
    sig, s = math.sqrt(2) / pr.get("t2star_rydberg_us"), pr.get("gate_spacing_um")
    x, w = T.gh_nodes(9)
    rng = np.random.default_rng(5)
    psis = rng.normal(size=(100, 16)) + 1j * rng.normal(size=(100, 16))
    psis /= np.linalg.norm(psis, axis=1, keepdims=True)

    def dist(A, B):
        out = []
        for p in psis:
            D = ((A - B) @ np.outer(p, p.conj()).reshape(-1)).reshape(16, 16)
            out.append(0.5 * np.abs(np.linalg.eigvalsh((D + D.conj().T) / 2)).sum())
        return float(np.mean(out))
    for pitch in (10.0, 15.0):
        pos, grp = [(0, 0), (s, 0), (pitch, 0), (pitch + s, 0)], ((0, 1), (2, 3))
        exact, pairs, mixed = (np.zeros((256, 256), complex) for _ in range(3))
        for (xa, wa), (xb, wb) in itertools.product(zip(x, w), zip(x, w)):
            d = [sig * xa] * 2 + [sig * xb] * 2
            U, Ug = F._rydberg_unitary(segs, pos, None, pr, d), F._rydberg_unitary(segs, pos, grp, pr, d)
            exact += wa * wb * F.sup([U])
            pairs += wa * wb * F.sup([Ug])
            mixed += wa * wb * F.sup([U @ Ug.conj().T])
        E0 = F.crosstalk_error(tuple(pos), pr, segs)
        assert np.allclose(E0, F._rydberg_unitary(segs, pos, None, pr, [0.0] * 4) @ F._rydberg_unitary(segs, pos, grp, pr).conj().T)
        effect, today, averaged = dist(exact, pairs), dist(exact, F.sup([E0]) @ pairs), dist(exact, mixed @ pairs)
        assert effect > 1e-3 and today < 1e-2 * effect and averaged > 2 * today


def test_kraus_round_trip():
    S = F.sup(F.pauli1_kraus([0.01, 0.02, 0.03])) * 0.9
    assert np.allclose(F.sup(F.kraus_of(S)), S, atol=1e-13)


def test_kron_super_is_the_product_channel():
    rng = np.random.default_rng(3)
    KA = F.kraus_of(F.sup(F.pauli1_kraus([0.05, 0.0, 0.1])) @ F.sup([F.rot((0, 1, 0), 0.4)]))
    KB = [np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))[0]]
    joint = sum(np.kron(np.kron(a, b), np.kron(a, b).conj()) for a in KA for b in KB)
    assert np.allclose(F.kron_super(F.sup(KA), F.sup(KB), 2, 2), joint, atol=1e-13)
    assert not np.allclose(np.kron(F.sup(KA), F.sup(KB)), joint)


@pytest.mark.parametrize("n_atoms", [1, 2])
def test_live_liouvillian_is_the_restriction_bit_for_bit(n_atoms):
    """`seg_superop` builds each node's generator on the live entries only (`twirl.liouvillian_live`), which made a heated CZ
    (unequal `added_quanta`, so no cache hit) about 30 times faster. It forms the same products as np.kron and sums them in
    the same order, so the Lindblad maps and every stored lindblad result are unchanged to the last bit: this pins that,
    on the pulse's own Hamiltonian at unequal detunings with every collapse operator, and on random operators."""
    from oraql.physical import physical as ph
    pr = ph.resolve(None)
    live, d = T.live_indices(n_atoms), T.NL ** n_atoms
    cops = T.cops_atom(params=pr)
    V = 2 * math.pi * ph.interaction_mhz(pr.get("gate_spacing_um"), params=pr)
    cases = [(T.two_atom_h(9.1, 0.0, -1.3, V, 0.7, 1.0), T.two_atom_cops(cops))] if n_atoms == 2 else [(T.drive_h1(9.1, 0.0, -1.3), cops)]
    rng = np.random.default_rng(5)
    rand = lambda: rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = rand()
    cases.append((H + H.conj().T, [rand() for _ in range(3)]))
    for H, cs in cases:
        assert np.array_equal(T.liouvillian_live(H, T.live_dissipator(cs, live, d), live, d), T.liouvillian(H, cs)[np.ix_(live, live)])


def test_pulse_superoperators_refuse_three_atoms():
    with pytest.raises(ValueError, match="one or two atoms"):
        T.live_indices(3)
    with pytest.raises(ValueError, match="one or two atoms"):
        T.seg_superop([(0.1, 1.0, 0.0, 0.0)], 3, 0.0, noise=False)


def test_limits():
    c, prog = _ghz("z")
    big = dict(prog, n_atoms=F.MAX_ATOMS + 1)
    with pytest.raises(ValueError, match="limited"):
        F.simulate(big, c)
    late = copy.deepcopy(prog)                          # a CZ after an atom's last measurement
    late["ops"].append(dict(op_id=10_000, name="cz", targets=[0, 1], start_us=1e9, duration_us=0.3, noise=[]))
    with pytest.raises(ValueError, match="not measured afterwards"):
        F.simulate(late, c)


def _cache_case(tmp_path, monkeypatch):
    """One fast job of `scripts.full_dm`, run once into a cache: (module, job, entry path, rows(), count of simulations)."""
    from scripts import full_dm as S
    from scripts.sweep import Point

    class Inline:                                # run_jobs' pool, in this process, so the calls can be counted
        def __init__(self, max_workers): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass

        def submit(self, f, *a):
            from concurrent.futures import Future
            fut = Future()
            fut.set_result(f(*a))
            return fut
    ran = []
    real = S.run_job
    monkeypatch.setattr(S, "ProcessPoolExecutor", Inline)
    monkeypatch.setattr(S, "run_job", lambda j: ran.append(j) or real(j))
    job = (Point("A", 1, "z", False, False), "twirled", 0)
    rows = lambda: S.run_jobs([job], str(tmp_path / "cache"), 1)
    first = rows()
    path = next((tmp_path / "cache").glob("*.json"))
    return S, job, path, rows, ran, first


def test_cache_hit_and_schema_miss(tmp_path, monkeypatch):
    """A cached job is used only if it is of this CACHE_SCHEMA and holds its mode's keys (round 3, I:REPRO-02); an entry that does
    not is recomputed and rewritten, so the rows and the file are those of a clean run."""
    S, job, path, rows, ran, first = _cache_case(tmp_path, monkeypatch)
    good = path.read_text()
    assert json.loads(good)["cache_schema"] == S.CACHE_SCHEMA and "cache_schema" not in first[0]      # results carry no stamp
    assert set(json.loads(good)["result"]) >= S.required_keys("twirled")
    assert rows() == first and len(ran) == 1                                       # (c) compatible: a hit
    entry = json.loads(good)
    edits = [lambda d: d.pop("cache_schema"), lambda d: d.update(cache_schema=S.CACHE_SCHEMA - 1), lambda d: d.update(cache_schema=S.CACHE_SCHEMA + 1),
             lambda d: d.pop("result"), lambda d: d["result"].update(acceptance=None)]
    edits += [lambda d, k=k: d["result"].pop(k) for k in sorted(S.required_keys("twirled"))]
    for n, edit in enumerate(edits, 2):                                            # (a) same program_ref, incompatible: a miss
        d = copy.deepcopy(entry)
        edit(d)
        path.write_text(json.dumps(d))
        assert rows() == first and len(ran) == n and path.read_text() == good
    monkeypatch.setattr(S, "required_keys", lambda mode: {"a key the simulator does not return"})
    with pytest.raises(RuntimeError, match="not a valid one"):
        rows()


def test_cache_refuses_a_row_of_another_job(tmp_path, monkeypatch):
    """(b) A payload whose program_ref, mode or chunk is not its file's is refused, whatever its schema (review D14)."""
    S, job, path, rows, ran, first = _cache_case(tmp_path, monkeypatch)
    entry = json.loads(path.read_text())
    for key, bad in (("program_ref", "0" * 16), ("mode", "lindblad"), ("chunk", 1)):
        for stamp in (S.CACHE_SCHEMA, 1):
            path.write_text(json.dumps(dict(entry, cache_schema=stamp, **{key: bad})))
            with pytest.raises(RuntimeError, match=f"cached {key}"):
                rows()
    assert len(ran) == 1


def test_committed_cache_is_of_this_schema():
    """Every entry of design/full_dm/cache is one the loader accepts as far as it can be told without compiling."""
    from oraql.paths import FULL_DM
    from scripts import full_dm as S
    files = sorted((FULL_DM / "cache").glob("*.json"))
    assert len(files) == 167
    for f in files:
        d = json.loads(f.read_text())
        assert d["cache_schema"] == S.CACHE_SCHEMA and f.stem.split("_")[1] == d["program_ref"], f.name
        assert all(d["result"].get(k) is not None for k in S.required_keys(d["mode"])), f.name


@pytest.mark.slow
def test_script_quick(tmp_path):
    from scripts import full_dm as S
    assert S.main(["memory_422", "--quick", "--draws", "8", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "memory_422.json").exists()


def test_note_builds(tmp_path):
    """The LaTeX note fills every placeholder from the stored results (no LaTeX run)."""
    from scripts import build_full_dm_note as N
    assert N.main(["--no-pdf", "--out", str(tmp_path)]) == 0
    tex = (tmp_path / "full_dm_422.tex").read_text()
    assert "<<" not in tex and "\\cite{ppvm}" in tex and (tmp_path / "fig" / "ppvm_vs_exact.pdf").exists()


@pytest.mark.parametrize("profile", ["rb87_evered2023", "rb87_bluvstein2024", "cs133_radnaev2024"])
def test_lindblad_pulses_twirl_to_the_record(profile):
    """The untwirled one-qubit pulse of the lindblad mode, twirled, is the record's entry: same Raman maps and the same residual
    errors per pi/2, `single_qubit_depol_error` and, on a local pulse, the light-shift rotation's `local_rz_error` (Cs; it was
    missing before 2026-11-11, which made the Cs lindblad side too good). The record adds the depolarizing error to the twirled
    probabilities, first order; the lindblad mode composes the two channels, so they agree to second order (1e-4 of the error on Rb
    Bluvstein), far inside the factor of 5 the missing term made on Cs."""
    from oraql.physical import physical as ph
    pr = ph.load(profile)
    P = [F.I2, F.X2, F.Y2, F.Z2]
    for name, phi in (("rx", 0.0), ("ry", math.pi / 2), ("global_r", 0.0)):
        rec, _ = T.single_record(name, theta=math.pi / 2, params=pr)
        S = F.lindblad_single(name, math.pi / 2, phi, rec["duration_us"], pr)
        U = F.rot((math.cos(phi), math.sin(phi), 0), math.pi / 2)
        R = np.array([[np.real(np.trace(Pi @ (S @ (U.conj().T @ Pj @ U).reshape(-1)).reshape(2, 2))) / 2 for Pj in P] for Pi in P])
        d = np.diag(R) / R[0, 0]
        got = [(1 + d[1] - d[2] - d[3]) / 4, (1 - d[1] + d[2] - d[3]) / 4, (1 - d[1] - d[2] + d[3]) / 4]
        want = [rec["pauli1"][k] for k in ("px", "py", "pz")]
        assert np.allclose(got, want, rtol=1e-3, atol=1e-15), (name, got, want)
