# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Code definitions, gadgets and the generic memory builder beyond the two reference codes (no PPVM)."""
import numpy as np
import pytest
import stim

from oraql.logical import codes as C
from oraql.logical import memory as MM
from oraql.logical.gadgets import bare_ancilla
from oraql.logical.memory import MemorySpec


@pytest.mark.parametrize("code", [C.CSS_4_2_2, C.FIVE_QUBIT, C.steane(), C.bacon_shor(3), C.bacon_shor(4),
                                  C.hgp("surface_d3", C.repetition(3), C.repetition(3)), C.hgp("hgp_hamming", C.hamming(3), C.hamming(3))],
                         ids=lambda c: c.name)
def test_code_algebra(code):
    assert code.check() == []
    assert len(code.logical_z) == len(code.logical_x)


@pytest.mark.parametrize("code,n,k", [(C.steane(), 7, 1), (C.hgp("s", C.repetition(3), C.repetition(3)), 13, 1),
                                      (C.hgp("h", C.hamming(3), C.hamming(3)), 58, 16), (C.FIVE_QUBIT, 5, 1)], ids=lambda x: str(x))
def test_parameters(code, n, k):
    assert (code.n, code.k) == (n, k)


def test_k_equals_n_minus_rank():
    h = C.hamming(3)
    code = C.hgp("h", h, h)
    hx = np.array([[c == "X" for c in w] for w in code.stabilizers if "X" in w], dtype=np.uint8)
    hz = np.array([[c == "Z" for c in w] for w in code.stabilizers if "Z" in w], dtype=np.uint8)
    assert code.k == code.n - C.rank(hx) - C.rank(hz)


def test_nullspace():
    m = C.hamming(3)
    ns = C.nullspace(m)
    assert ns.shape == (4, 7) and not ((m @ ns.T) % 2).any() and C.rank(ns) == 4


def test_check_catches_a_wrong_gauge_product():
    bs = C.bacon_shor(3)
    bad = C.CodeSpec("bad", bs.n, bs.stabilizers, bs.logical_z, bs.logical_x, checks=bs.checks,
                     stabilizer_checks=(bs.stabilizer_checks[1],) + bs.stabilizer_checks[1:])
    assert any("not the product" in f for f in bad.check())


def test_check_catches_bad_logicals():
    bad = C.CodeSpec("bad", 4, ("XXXX", "ZZZZ"), logical_z=("ZZII",), logical_x=("XXII",))
    assert any("wrong commutation" in f for f in bad.check())


def five_qubit_sequential():
    """[[5,1,3]] measured one check per step with bare ancillas (not fault tolerant; step 8 adds flags)."""
    return MemorySpec("five_qubit", C.FIVE_QUBIT, tuple((bare_ancilla, (i,)) for i in range(4)), 1)


def test_bare_ancilla_couples_by_letter():
    c = MM.memory_circuit(five_qubit_sequential(), 1, "z")
    first = [str(ins) for ins in c.flattened()][:12]
    assert "CX 5 0" in first and "CZ 5 1" in first and "CZ 5 2" in first and "CX 5 3" in first
    assert any(ins.name == "CY" for ins in c.flattened()) is False          # no Y letters in the generators


def test_bare_ancilla_rejects_overlapping_layers():
    spec = MemorySpec("five_qubit", C.FIVE_QUBIT, ((bare_ancilla, (0, 1, 2, 3)),), 4)
    with pytest.raises(ValueError, match="twice"):
        MM.memory_circuit(spec, 1, "z")


def test_y_check_uses_cy():
    code = C.CodeSpec("y", 4, ("YYYY", "ZZZZ"), logical_z=("ZZII", "ZIZI"), logical_x=("XIXI", "XXII"))
    spec = MemorySpec("y", code, ((bare_ancilla, (0,)), (bare_ancilla, (1,))), 1)
    assert code.check() == []
    c = MM.memory_circuit(spec, 2, "z")
    assert any(ins.name == "CY" for ins in c.flattened())
    c.detector_error_model()                                                # deterministic detectors


@pytest.mark.parametrize("basis", "zx")
def test_non_css_memory_has_deterministic_detectors(basis):
    """No stabilizer of [[5,1,3]] is fixed by R or RX: detectors start at round 1, and the final readout has none."""
    c = MM.memory_circuit(five_qubit_sequential(), 3, basis)
    c.detector_error_model()
    assert c.num_detectors == 4 * 2 and c.num_observables == 1
    shots = c.compile_detector_sampler(seed=1).sample(50, separate_observables=True)
    assert not shots[0].any() and not shots[1].any()


def test_stabilizer_split_across_steps_is_rejected():
    bs = C.bacon_shor(3)
    spec = MemorySpec("bs", bs, ((bare_ancilla, (0, 1)), (bare_ancilla, (2, 3, 4, 5)), (bare_ancilla, tuple(range(6, 12)))), 6)
    with pytest.raises(ValueError, match="one step"):
        MM.memory_circuit(spec, 1, "z")


def test_uniform_noise_covers_cy():
    c = stim.Circuit("RX 1\nCY 1 0\nMX 1")
    assert "DEPOLARIZE2" in str(MM.uniform_noise(c, 1e-3))


# ------------------------------------------------------------------ [[5,1,3]]: flags, logical checks, BP+OSD
from oraql.logical import decoders as DEC  # noqa: E402
from oraql.logical import registry as R  # noqa: E402


def test_flag_catches_the_hook_fault():
    """An X fault on the ancilla between the two flag CX spreads to data and must fire the flag detector."""
    c = MM.memory_circuit(R.five_qubit(), 3, "z")
    text = str(c)
    first_flag = text.index("CX 5 6")
    hooked = stim.Circuit(text[:first_flag] + "CX 5 6\nX_ERROR(1) 5\n" + text[first_flag + len("CX 5 6\n"):])
    dets = hooked.compile_detector_sampler(seed=1).sample(1)[0]
    coords = hooked.get_detector_coordinates()
    assert any(dets[i] and coords[i][1] == 1 for i in range(len(dets)))           # a flag detector (role 1) fired


@pytest.mark.parametrize("basis", "zx")
def test_logical_check_readout(basis):
    c = MM.memory_circuit(R.five_qubit(), 3, basis)
    c.detector_error_model()
    roles = [MM.default_role_of(co) for co in c.get_detector_coordinates().values()]
    assert roles.count("logical") == 2 + 2 and roles.count("final") == 1      # 2 preparation checks, 3 readout checks (2 comparisons)
    obs_rec = [ins for ins in c.flattened() if ins.name == "OBSERVABLE_INCLUDE"]
    assert len(obs_rec) == 1 and len(obs_rec[0].targets_copy()) == 1             # the last readout check, not the data


def test_observable_is_not_a_function_of_the_detectors():
    """Some fault combination flips the observable with no detector: otherwise the memory would be trivially perfect."""
    c = MM.memory_circuit(R.five_qubit(), 3, "z")
    n = MM.uniform_noise(c, 1e-3)
    found = n.search_for_undetectable_logical_errors(dont_explore_detection_event_sets_with_size_above=6, dont_explore_edges_with_degree_above=6,
                                                     dont_explore_edges_increasing_symptom_degree=False)
    assert len(found) == 3


def test_bposd_agrees_with_the_lookup_table():
    c = MM.memory_circuit(R.five_qubit(), 3, "z")
    noisy = MM.uniform_noise(c, 2e-3)
    raw = noisy.compile_sampler(seed=3).sample(3000).astype(np.int8)
    dets, obs, _ = DEC.detection_events(raw, c)
    bp = DEC.BpOsd(c, str(noisy), 5)
    lut = DEC.LookupTable(noisy.detector_error_model(approximate_disjoint_errors=True), 1)
    known = np.array([tuple(r) in lut.table for r in dets.astype(np.uint8)])
    assert known.mean() > 0.9 and (bp._predict(dets)[known] == lut.predict(dets)[known]).all()


def test_bposd_erasure_uses_the_erased_measurements():
    c = MM.memory_circuit(R.five_qubit(), 3, "z")
    noisy = str(MM.uniform_noise(c, 1e-3))
    out = np.tile(c.compile_sampler(seed=4).sample(1).astype(np.int8), (200, 1))
    roles = DEC.measurement_roles(c, 5)
    m = next(i for i, (k, a, _) in enumerate(roles) if k == "data" and a == 2)
    out[:, m] = 2                                                              # data atom 2 lost at the final readout
    d = DEC.BpOsd(c, noisy, 5).decode(out)
    assert d["shots_with_loss"] == 200 and d["logical_error"] == 0 and d["erasure_patterns"] == 1


# ------------------------------------------------------------------ erasure decoding with several observables
def _matching_422():
    spec = R.css_4_2_2()
    c = MM.memory_circuit(spec, 1, "z")
    return spec, c, str(MM.uniform_noise(c, 1e-3))


def test_matching_refuses_a_graph_that_lost_its_observables():
    """Faults on one detector flip L0, L1, both or neither of [[4,2,2]]: PyMatching keeps the set with neither, so
    matching would report no correction as correction. The same refusal reaches a task's decoder."""
    spec, c, text = _matching_422()
    with pytest.raises(ValueError, match=r"observables \[0, 1\].*postselect"):
        DEC.Matching(c, text, spec.code.n)
    from oraql.lab import sinter_ppvm as S
    meta = S.task(code="css_4_2_2", rounds=1, basis="z", loss=True, scale=5, decoders=["matching"]).json_metadata
    with pytest.raises(ValueError, match="Matching cannot correct"):
        S.build(meta)


def test_every_registered_code_of_distance_above_2_keeps_its_observables():
    for name in ("bacon_shor", "five_qubit", "repetition", "rotated_surface", "unrotated_surface"):
        c = MM.memory_circuit(R.get(name), 1, "z")
        assert DEC.uncarried_observables(*DEC._matching(MM.uniform_noise(c, 1e-3))) == [], name


def test_erasure_graph_predicts_every_observable():
    """Regression: a graph rebuilt edge by edge counts observables from the edges it adds, and PyMatching does not count those
    of an edge that replaces another. On [[4,2,2]] every erased measurement gave 0 columns, which crashed in `decode`."""
    spec, c, text = _matching_422()
    base, _ = DEC._matching(stim.Circuit(text))
    edges = DEC.measurement_edges(c)
    assert {len(obs) for _, obs in edges} == {0, 1, 2}
    for m in range(c.num_measurements):
        assert DEC.erasure_matching(base, edges, [m]).decode_batch(np.zeros((3, c.num_detectors), bool)).shape == (3, 2)


@pytest.mark.parametrize("atom,flips", [(0, [1, 1]), (1, [1, 0]), (2, [0, 1]), (3, [0, 0])])
def test_erased_data_atom_flips_only_its_own_observables(atom, flips):
    """A lost final data bit of [[4,2,2]], decoded end to end: whichever bit fills it, the erasure edge corrects exactly the
    observables of that atom, on each column apart."""
    spec, c, text = _matching_422()
    out = np.zeros((200, c.num_measurements), dtype=np.int8)
    out[:, c.num_measurements - spec.code.n + atom] = 2
    d = DEC.Matching(c, text, spec.code.n, data_rule="final", allow_uncarried=True, seed=1)
    pred = d._predict_erased(DEC.erased_slots(out[0] == 2, DEC.measurement_roles(c, spec.code.n), "final"),
                             DEC.measurement_edges(c), np.array([[0, 0, 0, 1]], dtype=bool))
    assert pred.tolist() == [flips]
    r = d.decode(out)
    assert r["logical_errors"] == 0
    assert (r["logical_error_loss_unaware"] > 0) == any(flips)     # the base graph never predicts a flip


def test_a_prediction_of_the_wrong_shape_is_refused_not_broadcast():
    class OneColumn(DEC.Correcting):
        def _predict(self, dets):
            return np.zeros((len(dets), 2), dtype=bool)

        def _predict_erased(self, slots, edges, dets):
            return np.zeros((len(dets), 1), dtype=bool)
    spec, c, _ = _matching_422()
    out = np.zeros((4, c.num_measurements), dtype=np.int8)
    out[:, -1] = 2
    with pytest.raises(ValueError, match="predicted shape"):
        OneColumn(c, spec.code.n).decode(out)


# ------------------------------------------------------------------ the bits that fill LOST outcomes
class _Fills(DEC.Correcting):
    """Keeps the detection events of each call, to see the fill."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.seen = []

    def _predict(self, dets):
        self.seen.append(np.array(dets))
        return np.zeros((len(dets), self.circuit.num_observables), dtype=bool)

    def _predict_erased(self, slots, edges, dets):
        return np.zeros((len(dets), self.circuit.num_observables), dtype=bool)


def _lost_shots(shots=500):
    spec = R.repetition()
    c = MM.memory_circuit(spec, 1, "z")
    out = np.zeros((shots, c.num_measurements), dtype=np.int8)
    out[:, -1] = 2
    return spec, c, out


def test_each_batch_on_one_decoder_gets_its_own_fill():
    spec, c, out = _lost_shots()
    d = _Fills(c, spec.code.n, seed=5)
    d.decode(out)
    d.decode(out)
    assert not np.array_equal(d.seen[0], d.seen[1])


def test_a_new_decoders_first_batch_is_the_seed_alone():
    """The frozen references of tests/test_reference.py rely on this: the first call has today's bytes."""
    spec, c, out = _lost_shots()
    a, b = _Fills(c, spec.code.n, seed=5), _Fills(c, spec.code.n, seed=5)
    a.decode(out)
    b.decode(out)
    assert np.array_equal(a.seen[0], b.seen[0])
    dets, _, _ = DEC.detection_events(out, c, np.random.default_rng(5))
    assert np.array_equal(a.seen[0], dets)


def test_a_clean_batch_takes_nothing_from_the_stream():
    spec, c, out = _lost_shots()
    a, b = _Fills(c, spec.code.n, seed=5), _Fills(c, spec.code.n, seed=5)
    a.decode(np.zeros_like(out))
    a.decode(out)
    b.decode(out)
    assert np.array_equal(a.seen[1], b.seen[0])


def test_build_seeds_the_fill_of_each_worker():
    from oraql.lab import sinter_ppvm as S
    meta = S.task(code="bacon_shor", rounds=1, decoders=["matching", "bposd"], level="fast").json_metadata
    a, b = S.build(meta), S.build(meta, decoder_seed=7)
    assert {d.seed for d in a["decoders"].values()} == {0} and {d.seed for d in b["decoders"].values()} == {7}
