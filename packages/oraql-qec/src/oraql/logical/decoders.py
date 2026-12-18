# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Decoders of memory-experiment outcomes (L5).

Every decoder takes outcomes as a (shots x measurements) array in Stim measurement order, codes 0 ZERO, 1 ONE,
2 LOST, and returns a dict of counts and rates; `pool` combines the dicts of independent chunks of one experiment.
  Postselect       keep a shot when no detector fires and no atom is LOST; optional repair of one final data erasure
  Matching         PyMatching on the DEM of a decoder-ready noisy circuit, erasure-aware for shots with lost atoms,
                   with postselection and loss-unaware matching reported on the same shots; refuses a graph that carries
                   no edge for an observable its faults flip, such as [[4,2,2]], where it could only predict "no flip"
Detector roles ("stab", "gadget", "final") come from `memory.detector_roles`; measurement roles from
`measurement_roles`, which reads them off the circuit.
"""
from __future__ import annotations

import math

import numpy as np
import stim

from oraql.logical.memory import TWO_QUBIT, records

RESETS = ("R", "RX", "RY", "MR", "MRX")
MEASUREMENTS = ("M", "MX", "MY", "MR", "MRX")


def _rate(x: int, m: int) -> tuple[float, float]:
    p = x / m if m else float("nan")
    return p, (float(np.sqrt(p * (1 - p) / m)) if m else float("nan"))


# ------------------------------------------------------------------ measurement roles and erasure
def measurement_roles(circuit: stim.Circuit, n_data: int) -> list[tuple]:
    """Per measurement (Stim order): ("data", atom, None) for a data atom (qubit < n_data), else ("anc", atom, support)
    with `support` the data atoms the ancilla interacted with directly since its last reset."""
    touched: dict = {}
    roles = []
    for ins in circuit.flattened():
        ts = [t.value for t in ins.targets_copy() if t.is_qubit_target]
        if ins.name in TWO_QUBIT:
            for a, b in zip(ts[::2], ts[1::2]):
                for x, y in ((a, b), (b, a)):
                    if x >= n_data and y < n_data:
                        touched.setdefault(x, set()).add(y)
        if ins.name in MEASUREMENTS:
            roles += [("data", a, None) if a < n_data else ("anc", a, frozenset(touched.get(a, ()))) for a in ts]
        if ins.name in RESETS:
            for a in ts:
                touched.pop(a, None)
    return roles


def erased_slots(lost_row: np.ndarray, roles: list[tuple], data_rule: str = "touching") -> frozenset:
    """Measurements (Stim order) whose bits carry no information in one shot. A lost ancilla stays lost, so its readouts
    from the first LOST on are erased. A lost data atom shows only at the final readout and its loss time is unknown:
    with data_rule "touching" its final bit and every ancilla readout that interacted with it are erased (right for
    Bacon-Shor, where a gauge touches two of 16 atoms); with "final" only its final bit is (better when every check
    touches most data atoms, as in [[5,1,3]], where "touching" erases nearly every check of every round)."""
    out = set()
    first = {}
    for m, (kind, atom, _) in enumerate(roles):
        if kind == "anc" and lost_row[m] and atom not in first:
            first[atom] = m
    for m, (kind, atom, _) in enumerate(roles):
        if kind == "anc" and atom in first and m >= first[atom]:
            out.add(m)
    lost_data = {atom for m, (kind, atom, _) in enumerate(roles) if kind == "data" and lost_row[m]}
    for m, (kind, atom, sup) in enumerate(roles):
        if kind == "data" and atom in lost_data:
            out.add(m)
        elif kind == "anc" and data_rule == "touching" and sup & lost_data:
            out.add(m)
    return frozenset(out)


def detection_events(outcomes: np.ndarray, circuit: stim.Circuit, rng: np.random.Generator | None = None):
    """Detection events and observable flips from outcomes (0, 1, 2 LOST). LOST bits are replaced by random bits (an
    erased measurement carries no information); returns (dets, obs, lost_mask). Without `rng` the bits are always those
    of seed 0, so a caller with several batches keeps one generator and passes it to each."""
    outcomes = np.asarray(outcomes)
    lost = outcomes == 2
    bits = outcomes == 1
    if lost.any():
        rng = rng or np.random.default_rng(0)
        bits = np.where(lost, rng.random(bits.shape) < 0.5, bits)
    dets, obs = circuit.compile_m2d_converter().convert(measurements=bits, separate_observables=True)
    return dets, obs, lost


def measurement_edges(circuit: stim.Circuit) -> list[tuple[tuple, frozenset]]:
    """For each measurement (Stim order), the detectors and observables a flip of that bit toggles (exact, from Stim's
    measurement-to-detection converter). An erased measurement is exactly such an edge with probability 1/2."""
    conv = circuit.compile_m2d_converter()
    n = circuit.num_measurements
    d0, o0 = conv.convert(measurements=np.zeros((1, n), dtype=bool), separate_observables=True)
    d, o = conv.convert(measurements=np.eye(n, dtype=bool), separate_observables=True)
    return [(tuple(np.nonzero(d[m] ^ d0[0])[0].tolist()), frozenset(np.nonzero(o[m] ^ o0[0])[0].tolist())) for m in range(n)]


# ------------------------------------------------------------------ postselection
class Postselect:
    """Keep a shot when no atom is LOST and no detector fires. Rejections are split by cause: LOST first, then a gadget
    detector (verifier, flag), then a stabilizer or final detector.

    `erasure`: a shot whose only LOST outcome is one data atom at the final readout is kept; the missing bit is set so
    that the first final detector containing it is satisfied. That corrects a single erasure of a distance-2 code, and
    that detector then carries no check for those shots."""
    loss_policy = "postselect"

    def __init__(self, circuit: stim.Circuit, roles: list[str], n_data: int, erasure: bool = False):
        self.circuit, self.roles, self.n_data, self.erasure = circuit, np.array(roles), n_data, erasure
        self.final = [idx for (idx, _), r in zip(records(circuit)[0], roles) if r == "final"]

    def _classify(self, outcomes: np.ndarray) -> dict:
        outcomes = np.asarray(outcomes).copy()
        recovered = np.zeros(len(outcomes), dtype=bool)
        if self.erasure:
            data_cols = list(range(outcomes.shape[1] - self.n_data, outcomes.shape[1]))
            lost_cols = outcomes == 2
            fix = (lost_cols[:, data_cols].sum(axis=1) == 1) & (lost_cols.sum(axis=1) == 1)
            for c in data_cols:
                det = next((d for d in self.final if c in d), None)
                rows = fix & lost_cols[:, c]
                if det is None:
                    fix &= ~rows
                    continue
                others = [i for i in det if i != c]
                outcomes[rows, c] = (outcomes[rows][:, others] == 1).sum(axis=1) % 2
            recovered = fix
        lost = (outcomes == 2).any(axis=1)
        dets, obs = self.circuit.compile_m2d_converter().convert(measurements=outcomes == 1, separate_observables=True)
        gadget_fired = dets[:, self.roles == "gadget"].any(axis=1)
        other_fired = dets[:, self.roles != "gadget"].any(axis=1)
        return dict(keep=~lost & ~gadget_fired & ~other_fired, obs=obs, lost=lost, gadget_fired=gadget_fired,
                    other_fired=other_fired, recovered=recovered)

    def shots(self, outcomes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per shot: accepted (bool, shots) and each observable wrong (bool, shots x observables; False where rejected).
        `decode` summarizes the same classification, so a paired estimate over arms can use these rows."""
        c = self._classify(outcomes)
        return c["keep"], c["obs"] & c["keep"][:, None]

    def decode(self, outcomes: np.ndarray) -> dict:
        c = self._classify(outcomes)
        keep, obs, lost, gadget_fired, other_fired, recovered = (c[k] for k in ("keep", "obs", "lost", "gadget_fired", "other_fired", "recovered"))
        shots, k = len(outcomes), int(keep.sum())
        err = obs[keep].any(axis=1)
        p_l = float(err.mean()) if k else float("nan")
        return {"shots": shots, "accepted": k, "acceptance": k / shots, "logical_errors": int(err.sum()),
                "erasures_recovered": int((recovered & keep).sum()),
                "acceptance_se": float(np.sqrt(k / shots * (1 - k / shots) / shots)),
                "rejected_lost": int(lost.sum()),
                "rejected_verify": int((~lost & gadget_fired).sum()),
                "rejected_syndrome": int((~lost & ~gadget_fired & other_fired).sum()),
                "logical_error": p_l,
                "logical_error_se": float(np.sqrt(p_l * (1 - p_l) / k)) if k else float("nan"),
                "logical_error_per_observable": [float(x) for x in obs[keep].mean(axis=0)] if k else []}

    @staticmethod
    def pool(parts: list[dict]) -> dict:
        shots = sum(p["shots"] for p in parts)
        k = sum(p["accepted"] for p in parts)
        err = sum(p["logical_errors"] for p in parts)
        p_l = err / k if k else float("nan")
        out = {"shots": shots, "accepted": k, "acceptance": k / shots, "logical_errors": err,
               "acceptance_se": math.sqrt(k / shots * (1 - k / shots) / shots), "logical_error": p_l,
               "logical_error_se": math.sqrt(p_l * (1 - p_l) / k) if k else float("nan")}
        for key in ("rejected_lost", "rejected_verify", "rejected_syndrome", "erasures_recovered"):
            out[key] = sum(p[key] for p in parts)
        return out


# ------------------------------------------------------------------ matching
def _matching(noisy: stim.Circuit):
    import pymatching
    dem = noisy.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
    return pymatching.Matching.from_detector_error_model(dem), dem


def uncarried_observables(graph, dem: stim.DetectorErrorModel) -> list[int]:
    """Observables that a fault of the DEM flips and no edge of its matching graph carries. PyMatching keeps one set of
    observables per detector pair, so when faults with the same detectors flip different observables (a distance-2
    code) the graph can lose an observable altogether, and matching then never predicts a flip of it."""
    flipped = {t.val for e in dem.flattened() if e.type == "error" for t in e.targets_copy() if t.is_logical_observable_id()}
    carried = set().union(*(attr["fault_ids"] for _, _, attr in graph.edges()))
    return sorted(flipped - carried)


def erasure_matching(base, edges: list[tuple], slots):
    """The base matching graph with the edges of the erased measurements replaced by weight-0 edges (p = 1/2). It predicts
    as many observables as the base graph: one built edge by edge counts them from its new edges, not from an edge that replaced another."""
    import pymatching
    m = pymatching.Matching()
    m.ensure_num_fault_ids(base.num_fault_ids)
    for u, v, attr in base.edges():
        kw = dict(fault_ids=attr["fault_ids"], weight=attr["weight"], error_probability=attr["error_probability"])
        m.add_boundary_edge(u, **kw) if v is None else m.add_edge(u, v, **kw)
    for s in slots:
        dets, obs = edges[s]
        if len(dets) == 2:
            m.add_edge(dets[0], dets[1], fault_ids=set(obs), weight=0.0, error_probability=0.5, merge_strategy="replace")
        elif len(dets) == 1:
            m.add_boundary_edge(dets[0], fault_ids=set(obs), weight=0.0, error_probability=0.5, merge_strategy="replace")
    return m                                     # an erased bit toggling more than two detectors is left to the base graph


class Correcting:
    """Shared part of the correcting decoders: LOST bits are randomised; with `erasure`, shots with lost atoms are decoded
    with their erased measurements as extra faults of probability 1/2 (one decoder per erasure pattern). Postselection
    on all detectors and no loss, and loss-unaware decoding of the same shots, are reported alongside. Subclasses give
    `_predict(dets)` and `_predict_erased(slots, edges, dets)` (observable predictions for detection-event rows).

    One generator lives on the decoder and fills the LOST bits of every call, so each batch gets its own bits and a new
    decoder's first call is a function of `seed` alone. Decoding the same outcomes twice on one decoder fills them apart."""
    loss_policy = "erasure_decode"

    def __init__(self, circuit: stim.Circuit, n_data: int, erasure: bool = True, seed: int = 0, data_rule: str = "touching"):
        self.circuit, self.n_data, self.erasure, self.seed, self.data_rule = circuit, n_data, erasure, seed, data_rule
        self.rng = np.random.default_rng(seed)

    def _classify(self, outcomes: np.ndarray) -> dict:
        dets, obs, lost = detection_events(outcomes, self.circuit, self.rng)
        pred = self._predict(dets)
        naive_fail = (pred != obs).any(axis=1)          # loss-unaware decoding of the same shots, for comparison
        any_lost = lost.any(axis=1)
        erased_groups = 0
        if self.erasure and any_lost.any():
            roles = measurement_roles(self.circuit, self.n_data)
            edges = measurement_edges(self.circuit)
            groups: dict = {}
            for i in np.nonzero(any_lost)[0]:
                groups.setdefault(erased_slots(lost[i], roles, self.data_rule), []).append(i)
            for slots, idx in groups.items():
                erased = self._predict_erased(slots, edges, dets[idx])
                if erased.shape != (len(idx), obs.shape[1]):     # numpy would broadcast one column onto every observable
                    raise ValueError(f"erasure decoder predicted shape {erased.shape} for {len(idx)} shots and {obs.shape[1]} observables")
                pred[idx] = erased
            erased_groups = len(groups)
        return dict(dets=dets, obs=obs, pred=pred, naive_fail=naive_fail, any_lost=any_lost, erased_groups=erased_groups)

    def shots(self, outcomes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per shot: accepted (all True: a correcting decoder keeps every shot) and each observable wrong (shots x
        observables). Draws the LOST bits from the decoder's generator, as `decode` does."""
        c = self._classify(outcomes)
        return np.ones(len(outcomes), dtype=bool), c["pred"] != c["obs"]

    def decode(self, outcomes: np.ndarray) -> dict:
        c = self._classify(outcomes)
        dets, obs, pred, naive_fail, any_lost, erased_groups = (c[k] for k in ("dets", "obs", "pred", "naive_fail", "any_lost", "erased_groups"))
        fail = (pred != obs).any(axis=1)
        n = len(outcomes)
        keep = ~dets.any(axis=1) & ~any_lost
        k = int(keep.sum())
        ps_err = int(obs[keep].any(axis=1).sum())
        pm, pm_se = _rate(int(fail.sum()), n)
        pl, pl_se = _rate(int(fail[any_lost].sum()), int(any_lost.sum()))
        pn, pn_se = _rate(int(naive_fail.sum()), n)
        ps, ps_se = _rate(ps_err, k)
        return {"shots": n, "logical_errors": int(fail.sum()), "logical_error": pm, "logical_error_se": pm_se,
                "postselect_logical_errors": ps_err,
                "shots_with_loss": int(any_lost.sum()), "logical_error_given_loss": pl, "logical_error_given_loss_se": pl_se,
                "erasure_patterns": erased_groups, "logical_error_loss_unaware": pn, "logical_error_loss_unaware_se": pn_se,
                "paired_loss_unaware_counts": paired_counts(fail, naive_fail),
                "postselect_accepted": k, "postselect_acceptance": k / n, "postselect_logical_error": ps,
                "postselect_logical_error_se": ps_se}

    @staticmethod
    def pool(parts: list[dict]) -> dict:
        n = sum(p["shots"] for p in parts)
        err = sum(p["logical_errors"] for p in parts)
        k = sum(p["postselect_accepted"] for p in parts)
        ps_err = sum(round(p["postselect_logical_error"] * p["postselect_accepted"]) if p["postselect_accepted"] else 0 for p in parts)
        pm, pp = err / n, (ps_err / k if k else float("nan"))
        paired = {}
        if all("paired_loss_unaware_counts" in p for p in parts):
            paired["paired_loss_unaware_counts"] = {c: sum(p["paired_loss_unaware_counts"][c] for p in parts) for c in PAIRED_CELLS}
        return {**paired, "shots": n, "logical_errors": err, "logical_error": pm, "logical_error_se": float(np.sqrt(pm * (1 - pm) / n)),
                "postselect_accepted": k, "postselect_acceptance": k / n, "postselect_logical_errors": ps_err,
                "postselect_logical_error": pp,
                "postselect_logical_error_se": float(np.sqrt(pp * (1 - pp) / k)) if k else float("nan")}


class Matching(Correcting):
    """PyMatching on the DEM of `noisy_text` (the decoder-ready noisy circuit); an erased measurement is a weight-0 edge.

    Refuses a graph that has lost an observable (`uncarried_observables`), since its "correction" would be no correction.
    `allow_uncarried` builds it anyway, to measure that no-op; it is not a decoder to report."""

    def __init__(self, circuit: stim.Circuit, noisy_text: str, n_data: int, erasure: bool = True, seed: int = 0,
                 data_rule: str = "touching", allow_uncarried: bool = False):
        super().__init__(circuit, n_data, erasure, seed, data_rule)
        self.base, dem = _matching(stim.Circuit(noisy_text))
        lost = uncarried_observables(self.base, dem)
        if lost and not allow_uncarried:
            raise ValueError(f"Matching cannot correct this code: faults flip observables {lost} but no edge of its matching "
                             "graph carries them (faults with the same detectors flip different observables, as in a distance-2 "
                             "code), so it would always predict no flip of them. Use postselect, postselect_erasure or bposd.")

    def _predict(self, dets):
        return self.base.decode_batch(dets)

    def _predict_erased(self, slots, edges, dets):
        return erasure_matching(self.base, edges, slots).decode_batch(dets)


# ------------------------------------------------------------------ BP+OSD and the exact lookup table
def dem_matrices(dem: stim.DetectorErrorModel):
    """(H detectors x faults, L observables x faults, priors) of a DEM, as dense uint8 arrays and a float array."""
    cols, obs, pri = [], [], []
    for e in dem.flattened():
        if e.type != "error":
            continue
        ts = e.targets_copy()
        cols.append([t.val for t in ts if t.is_relative_detector_id()])
        obs.append([t.val for t in ts if t.is_logical_observable_id()])
        pri.append(e.args_copy()[0])
    H = np.zeros((dem.num_detectors, len(cols)), dtype=np.uint8)
    L = np.zeros((dem.num_observables, len(cols)), dtype=np.uint8)
    for j, (c, o) in enumerate(zip(cols, obs)):
        H[c, j] ^= 1
        L[o, j] ^= 1
    return H, L, np.array(pri)


def sample_dem(dem: stim.DetectorErrorModel, shots: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(detection events, observable flips) of `shots` draws of the DEM's independent faults, with numpy's PCG64, so the
    same seed gives the same samples on every platform (Stim's own samplers only promise that per machine)."""
    H, L, p = dem_matrices(dem)
    e = (np.random.default_rng(seed).random((shots, len(p))) < p).astype(np.uint8)
    return (e @ H.T % 2).astype(bool), (e @ L.T % 2).astype(bool)


PAIRED_CELLS = ("both_ok", "aware_only_err", "unaware_only_err", "both_err")


def paired_counts(aware_fail, unaware_fail) -> dict:
    """2 x 2 counts of two decoders scored on the same shots (the erasure-aware and the loss-unaware decoder): the
    discordant cells are what a paired comparison (McNemar, `paired_difference`) needs; the marginals alone are not enough."""
    a, u = np.asarray(aware_fail, bool), np.asarray(unaware_fail, bool)
    return {"both_ok": int((~a & ~u).sum()), "aware_only_err": int((a & ~u).sum()), "unaware_only_err": int((~a & u).sum()),
            "both_err": int((a & u).sum())}


def paired_difference(counts: dict) -> dict:
    """Paired difference of two error rates on the same N shots, P(unaware fails) - P(aware fails) = (n01 - n10) / N, with
    n01 = unaware_only_err and n10 = aware_only_err: its standard error sqrt(n01 + n10 - (n01 - n10)^2 / N) / N and the exact
    two-sided McNemar p-value (binomial on the n01 + n10 discordant shots, p = 1/2)."""
    from scipy import stats
    n = sum(counts[c] for c in PAIRED_CELLS)
    n01, n10 = counts["unaware_only_err"], counts["aware_only_err"]
    return {"shots": n, "difference": (n01 - n10) / n, "difference_se": float(np.sqrt(n01 + n10 - (n01 - n10) ** 2 / n) / n),
            "mcnemar_exact_p": float(stats.binomtest(n01, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0}


class BpOsd(Correcting):
    """BP+OSD (ldpc) on the DEM of `noisy_text`, for detector error models that are not graphlike. Faults are the DEM's
    error mechanisms (hyperedges kept); an erased measurement adds a fault of probability 1/2 with its own detectors and
    observables. Each distinct syndrome is decoded once and remembered, also across calls (the sampler's chunks)."""

    def __init__(self, circuit: stim.Circuit, noisy_text: str, n_data: int, erasure: bool = True, seed: int = 0,
                 data_rule: str = "touching", osd_order: int = 7, max_iter: int = 30):
        super().__init__(circuit, n_data, erasure, seed, data_rule)
        dem = stim.Circuit(noisy_text).detector_error_model(approximate_disjoint_errors=True)
        self.H, self.L, self.p = dem_matrices(dem)
        self.kw = dict(max_iter=max_iter, bp_method="minimum_sum", ms_scaling_factor=0.625, osd_method="osd_cs", osd_order=osd_order)
        self.base = self._decoder(self.H, self.p)
        self.cache: dict = {}

    def _decoder(self, H, p):
        import scipy.sparse as sp
        from ldpc import BpOsdDecoder
        return BpOsdDecoder(sp.csr_matrix(H), error_channel=list(np.clip(p, 1e-12, 0.499)), **self.kw)

    def _solve(self, dec, L, dets, cache):
        uniq, inv = np.unique(np.asarray(dets, dtype=np.uint8), axis=0, return_inverse=True)
        out = np.zeros((len(uniq), L.shape[0]), dtype=bool)
        for u, row in enumerate(uniq):
            key = row.tobytes()
            if cache is None or key not in cache:
                v = (L @ dec.decode(row)) % 2 if row.any() else np.zeros(L.shape[0], dtype=np.uint8)
                if cache is None:
                    out[u] = v
                    continue
                cache[key] = v
            out[u] = cache[key]
        return out[inv.reshape(-1)]

    def _predict(self, dets):
        return self._solve(self.base, self.L, dets, self.cache)

    def _predict_erased(self, slots, edges, dets):
        extra = sorted(slots)
        cols = np.zeros((self.H.shape[0], len(extra)), dtype=np.uint8)
        for j, s_ in enumerate(extra):
            cols[list(edges[s_][0]), j] = 1
        H = np.hstack([self.H, cols])
        L = np.hstack([self.L] + [np.array([[k in edges[s][1]] for k in range(self.L.shape[0])], dtype=np.uint8) for s in extra])
        p = np.concatenate([self.p, np.full(len(extra), 0.499)])
        return self._solve(self._decoder(H, p), L, dets, None)


class LookupTable:
    """Exact most-likely-fault decoder for small DEMs: every combination of at most `max_weight` faults, the most
    probable one per syndrome. Syndromes beyond the table predict no flip (counted in `unknown`). A reference for BpOsd."""

    def __init__(self, dem: stim.DetectorErrorModel, max_weight: int = 2):
        import itertools
        H, L, p = dem_matrices(dem)
        w = np.log(p / (1 - p))
        best: dict = {(0,) * H.shape[0]: (0.0, (0,) * L.shape[0])}
        for k in range(1, max_weight + 1):
            for comb in itertools.combinations(range(H.shape[1]), k):
                syn = tuple(H[:, comb].sum(axis=1) % 2)
                score = float(w[list(comb)].sum())
                if syn not in best or score > best[syn][0]:
                    best[syn] = (score, tuple(L[:, comb].sum(axis=1) % 2))
        self.table = {s: np.array(o, dtype=bool) for s, (_, o) in best.items()}
        self.unknown = 0

    def predict(self, dets: np.ndarray) -> np.ndarray:
        out = np.zeros((len(dets), len(next(iter(self.table.values())))), dtype=bool)
        for i, row in enumerate(np.asarray(dets, dtype=np.uint8)):
            v = self.table.get(tuple(row))
            if v is None:
                self.unknown += 1
            else:
                out[i] = v
        return out
