# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Noiseless checks of a memory experiment, L5 -> L4 -> L3, no PPVM (run by scripts.check_memory).

For each variant of the spec (e.g. [[4,2,2]] with and without the verifier):
  1. code algebra (`CodeSpec.check`)
  2. detector determinism: Stim's detector_error_model raises on a non-deterministic detector (rounds 1-3, both bases)
  3. circuit distance under uniform test noise (`circuit_distance`): 1 or 2 decided exactly on the undecomposed DEM, else
     d >= 3 proved and the value from Stim's search (exact at 3); must equal the variant's expected distance (the code
     distance, or less for a negative control). Each row stores its witness, round structure and caveats
  4. decoder (BP+OSD studies): agreement with the exact lookup table (at most two faults) on uniform test noise
  5. compile: the four contract documents validate, NativeProgram invariants, ProgramDocument round trip, every
     statement lowered once, feasible AOD passes, only allowed L3 diagnostics; round time from rounds 1 and 4
Also returns the example documents of one variant, for the inspector and the design documents.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import stim

from oraql.circuit import stim_doc
from oraql.contracts.schema import errors
from oraql.logical import decoders as DEC
from oraql.logical import memory as MM
from oraql.logical import registry as R
from oraql.native import compile as CP
from oraql.native import feasibility as F
from oraql.native import record as RC
from oraql.lab import pipeline as P

# warnings of gaps that are reported, not enforced, and listed in docs/gaps.md: allowed in every plan (and printed)
REPORTED = frozenset({"L3-MOVE-MIN-DISTANCE"})


@dataclass(frozen=True)
class CheckPlan:
    code: str                                    # registry name
    out: str                                     # file name under design/
    variants: tuple = (({}, None),)              # ((factory kwargs, expected circuit distance or None for the code's), ...)
    distance_rounds: int = 2
    allowed_diagnostics: frozenset = frozenset()
    example: tuple = ({}, 1, "")                 # (factory kwargs, rounds, file prefix under design/examples)
    determinism_rounds: tuple = (1, 2, 3)
    compile_rounds: tuple = (1, 2, 4)            # must include 1 and 4 (round time)
    ablations: tuple = ()                        # ((label, factory kwargs, rounds, expected distance), ...): distance only
    dem_audit: tuple = ()                        # (Point, ...) of a noise study: `dem_audit` on its compiled loss-free DEMs


def label(kw: dict) -> str:
    return ",".join(str(v) for v in kw.values()) or "default"


def describe(loc) -> str:
    """`X5 from X_ERROR (tick 7)` for one Stim CircuitErrorLocation."""
    pauli = " ".join(f"{t.gate_target.pauli_type}{t.gate_target.value}" for t in loc.flipped_pauli_product)
    return f"{pauli} from {loc.instruction_targets.gate} (tick {loc.tick_offset})"


def _num(x: float):
    return int(x) if x == int(x) else x


def witness_term(e) -> dict:
    """One fault of a witness: its DEM term (detectors with their coordinates, observables) and the first circuit fault
    that makes it, from a Stim ExplainedError."""
    terms = [t for t in e.dem_error_terms]
    dets = [t for t in terms if t.dem_target.is_relative_detector_id()]
    loc = e.circuit_error_locations[0]
    ins = loc.instruction_targets
    return dict(detectors=[t.dem_target.val for t in dets], detector_coords=[[_num(x) for x in t.coords] for t in dets],
                observables=[t.dem_target.val for t in terms if t.dem_target.is_logical_observable_id()],
                fault=describe(loc), tick=loc.tick_offset,
                instruction=f"{ins.gate}({','.join(f'{a:g}' for a in ins.args)}) " + " ".join(str(t.gate_target.value) for t in ins.targets_in_range))


NOISE_CAVEAT = ("Circuit distance under uniform circuit-level test noise (DEPOLARIZE1/2 after every gate, a flip after every "
                "reset and before every measurement), not under the hardware noise model; a fault is one term of the "
                "undecomposed detector error model.")


def circuit_distance(c: stim.Circuit) -> dict:
    """Circuit distance under uniform test noise, with a witness (`examples`) and the `caveats` that qualify it.

    Distances 1 and 2 are decided exactly by `memory.short_logicals` on the undecomposed DEM; when it finds neither,
    distance >= 3 is proved and Stim's heuristic search gives an upper bound with its logical as the witness, exact when
    that logical has three faults."""
    noisy = MM.uniform_noise(c, 1e-3)
    dem = noisy.detector_error_model(decompose_errors=False)
    ones, twos = MM.short_logicals(dem)
    bound, found = None, []
    if ones or twos:
        d = 1 if ones else 2
        filt = stim.DetectorErrorModel("\n".join(map(str, ones[:1] or twos[0])))
        found = noisy.explain_detector_error_model_errors(dem_filter=filt, reduce_to_one_representative_error=True)
    else:
        for bound in (4, 6):                     # hyperedges (non-CSS codes) need the wider search
            try:
                found = noisy.search_for_undetectable_logical_errors(dont_explore_detection_event_sets_with_size_above=bound,
                                                                     dont_explore_edges_with_degree_above=bound,
                                                                     dont_explore_edges_increasing_symptom_degree=False)
                break
            except ValueError:
                continue
        d = len(found) or None
    exact = d is not None and d <= 3
    if d == 1:
        how = "Distance 1 is exact: the fault in `examples` flips the observable and fires no detector."
    elif d == 2:
        how = ("Distance 2 is exact: no single fault is an undetected logical (every DEM term checked), and the two faults in "
               "`examples` fire the same detectors and differ on the observable.")
    else:
        how = ("Distance at least 3 is proved: no undetected logical of one or two faults exists (every DEM term checked, "
               "grouped by the detectors it fires). " +
               ("It is exactly 3: Stim's search (search_for_undetectable_logical_errors) found the three-fault logical in `examples`."
                if exact else
                f"The value {d} is an upper bound from Stim's heuristic search (search_for_undetectable_logical_errors, detection-event "
                f"sets and edge degrees up to {bound}), which found the logical in `examples`; a shorter one is not excluded."
                if d else f"Stim's search (bound {bound}) found no logical, so the exact value is unknown."))
    try:
        terms = noisy.detector_error_model(decompose_errors=True).num_errors
    except ValueError:
        terms = None                             # not graphlike
    return dict(distance=d, distance_exact=exact, d_le_2_exhaustive=True, undetectable_single_faults=len(ones),
                weight2_syndromes=len(twos), search_bound=bound, dem_faults=dem.num_errors, dem_terms=terms,
                examples=[witness_term(e) for e in found], caveats=[NOISE_CAVEAT, how])


def round_structure(spec, rounds: int) -> dict:
    """Syndrome rounds (counted from 0) and, for a logical-check readout, the rounds followed by preparation and readout checks."""
    if spec.readout != "logical_check":
        return dict(rounds=rounds, readout=spec.readout)
    return dict(rounds=rounds, readout=spec.readout, preparation_checks=list(range(min(spec.prep_rounds, rounds))),
                readout_checks=list(range(max(rounds - spec.readout_rounds, 0), rounds)))


def structure_caveat(s: dict) -> str:
    if s["readout"] != "logical_check":
        return f"Counted for {s['rounds']} syndrome rounds with a transversal readout; other lengths can differ."
    return (f"Counted for {s['rounds']} syndrome rounds (from 0), with preparation checks after rounds "
            f"{', '.join(map(str, s['preparation_checks'])) or 'none'} and readout checks after rounds "
            f"{', '.join(map(str, s['readout_checks'])) or 'none'}; the distance depends on this structure.")


def mixed_basis_readout(code) -> dict:
    """Best readout by measuring every data atom in its own Pauli basis: over all 3^n assignments that read some
    representative of the Z logical (logical times a stabilizer), the most stabilizer elements read along with it."""
    import itertools
    group = [stim.PauliString(code.n)]
    for g in code.stabilizers:
        group += [p * stim.PauliString(g) for p in group if (p * stim.PauliString(g)) not in group]
    nontrivial = [g for g in group if g.weight]
    reps = [stim.PauliString(code.logical_z[0]) * g for g in group]
    fits = lambda p, b: all(c == "_" or c == x for c, x in zip(str(p)[1:], b))
    best = 0
    for b in itertools.product("XYZ", repeat=code.n):
        if any(fits(r, b) for r in reps):
            best = max(best, sum(fits(g, b) for g in nontrivial))
    return dict(assignments=3 ** code.n, stabilizer_elements=len(nontrivial), best_checked_with_logical=best)


def documents(e: dict) -> dict:
    return {"logical_lowering": e["logical_lowering"], "program_document": e["program_document"],
            "native_program": e["native_program"], "circuit_lowering": e["circuit_lowering"],
            "positions": [{"label": p["label"], "pos": {str(a): list(xy) for a, xy in p["pos"].items()}} for p in e["positions"]]}


def dem_audit(points) -> list[dict]:
    """Single-fault audit of the decoder on the compiled, loss-free DEM of each point (built as the study builds it).

    imaging_inert: removing L3's imaging dephasing channels (origin "imaging") leaves the DEM text unchanged. Then each
    DEM error term j alone (its detectors and observables) goes through the study's BP+OSD decoder; B is the set of terms
    whose observable flip it predicts wrongly. With P0 = prod_j (1 - p_j), the probability that exactly one term fires
    and it is in B is P0 sum_{j in B} p_j / (1 - p_j): a lower bound on the logical error the decoder leaves, exact in p."""
    from oraql.testing import sweep as SW
    out = []
    for pt in points:
        _, e, prog = SW.build(pt)
        spec, circuit = SW.spec_of(pt), e["circuit"]
        loss_free = SW.keep_classes(prog, set(SW.CLASSES) - {"loss"})
        no_img = copy.deepcopy(loss_free)
        n_img = 0
        for o in no_img["ops"]:
            n_img += sum(ch.get("origin") == "imaging" for ch in o["noise"])
            o["noise"] = [ch for ch in o["noise"] if ch.get("origin") != "imaging"]
        text = SW.decoder_ready_text(SW.L.lower(loss_free, "GT"), circuit)
        dem = stim.Circuit(text).detector_error_model(approximate_disjoint_errors=True)
        dem0 = stim.Circuit(SW.decoder_ready_text(SW.L.lower(no_img, "GT"), circuit)).detector_error_model(approximate_disjoint_errors=True)
        bp = DEC.BpOsd(circuit, text, spec.code.n)
        H, Lm, p = bp.H, bp.L, bp.p
        pred = bp._predict(H.T.astype(bool))
        bad = (pred != Lm.T.astype(bool)).any(axis=1)
        # math.prod / math.fsum in a fixed order and 12 significant digits: numpy's reductions differ in the last bit
        # between platforms, and the committed file must be byte-identical on CI
        sig = lambda x: float(f"{x:.12g}")                                    # noqa: E731
        p0 = math.prod(1.0 - float(x) for x in p)
        pb = [float(x) for x in p[bad]]
        out.append(dict(rounds=pt.rounds, basis=pt.basis, scale=pt.scale, **{k: v for k, v in pt.options if k != "code"},
                        imaging_channels=n_img, imaging_inert=str(dem) == str(dem0), dem_num_errors=int(len(p)),
                        misdecoded_single_terms=int(bad.sum()), misdecoded_prior_sum=sig(math.fsum(pb)),
                        no_fault_prob=sig(p0), exactly_one_fault_mass=sig(p0 * math.fsum(x / (1 - x) for x in pb))))
    return out


def check_memory(plan: CheckPlan, log=print) -> tuple[dict, list[str], dict]:
    """Returns (results for design/<plan.out>, failure messages, {example file name: document})."""
    fails = []

    def ck(cond, msg):
        log(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    rec = RC.load()
    specs = [(kw, d, R.get(plan.code, **kw)) for kw, d in plan.variants]
    code = specs[0][2].code
    out = {"study": plan.code,
           "code": {"stabilizers": list(code.stabilizers), "logical_z": list(code.logical_z), "logical_x": list(code.logical_x),
                    "checks": list(code.checks), "distance": code.distance}}
    ck(not code.check(), f"{code.name}: checks commute with stabilizers and logicals, stabilizers are check products, "
                         f"logical pairs anticommute {code.check()}")

    det = []
    for r in plan.determinism_rounds:
        for basis in "zx":
            for kw, _, spec in specs:
                c = MM.memory_circuit(spec, r, basis)
                try:
                    c.detector_error_model()
                    ok = True
                except ValueError:
                    ok = False
                det.append(dict(rounds=r, basis=basis, **kw, ok=ok, qubits=c.num_qubits, detectors=c.num_detectors,
                                measurements=c.num_measurements))
    ck(all(d["ok"] for d in det), f"detectors deterministic without noise ({len(det)} circuits)")
    out["determinism"] = det

    dist = []
    for basis in "zx":
        for kw, expect, spec in specs:
            d = circuit_distance(MM.memory_circuit(spec, plan.distance_rounds, basis))
            expect = spec.code.distance if expect is None else expect
            s = round_structure(spec, plan.distance_rounds)
            d["caveats"].append(structure_caveat(s))
            dist.append(dict(basis=basis, **kw, rounds=plan.distance_rounds, expected=expect, round_structure=s, **d))
            ck(d["distance"] == expect, f"basis {basis} {label(kw)}: circuit distance {d['distance']} "
                                        f"({'exact' if d['distance_exact'] else 'upper bound, at least 3'}; expected {expect}), "
                                        f"witness {[x['fault'] for x in d['examples']]}")
    out["distance"] = dist

    abl = []
    for name, kw, rounds, expect in plan.ablations:
        spec = R.get(plan.code, **kw)
        cd = [circuit_distance(MM.memory_circuit(spec, rounds, basis)) for basis in "zx"]
        d = [x["distance"] for x in cd]
        abl.append(dict(label=name, **{k: v for k, v in kw.items()}, rounds=rounds, round_structure=round_structure(spec, rounds),
                        distance_z=d[0], distance_x=d[1], distance_exact=all(x["distance_exact"] for x in cd), expected=expect))
        ck(d == [expect, expect], f"ablation {name}, {rounds} rounds: circuit distance {d} (expected {expect}, "
                                  f"{'exact' if abl[-1]['distance_exact'] else 'upper bound'})")
    if abl:
        out["ablations"] = abl
    if any(spec.readout == "logical_check" for _, _, spec in specs):
        out["mixed_basis_readout"] = mixed_basis_readout(code)

    kw0, _, spec0 = specs[0]
    if spec0.decoder_name == "bposd":
        dec = []
        for basis in "zx":
            c = MM.memory_circuit(spec0, plan.distance_rounds - 1, basis)
            noisy = MM.uniform_noise(c, 2e-3)
            dem = noisy.detector_error_model(approximate_disjoint_errors=True)
            dets, obs = DEC.sample_dem(dem, 20000, 7)             # numpy draws: the same on every platform (CI)
            bp = DEC.BpOsd(c, str(noisy), spec0.code.n)
            lut = DEC.LookupTable(dem, 2)
            pb, pl = bp._predict(dets), lut.predict(dets)
            known = np.array([tuple(row) in lut.table for row in dets.astype(np.uint8)])
            agree = float((pb[known] == pl[known]).all(axis=1).mean())
            dec.append(dict(basis=basis, rounds=plan.distance_rounds - 1, p=2e-3, shots=len(dets), syndromes=len(bp.cache),
                            known_fraction=float(known.mean()), agreement=agree,
                            logical_error_bposd=float((pb != obs).any(axis=1).mean()), logical_error_lookup=float((pl != obs).any(axis=1).mean())))
            ck(agree > 0.99, f"basis {basis}: BP+OSD agrees with the exact lookup table on {agree:.4f} of covered syndromes "
                             f"(P_L {dec[-1]['logical_error_bposd']:.2e} against {dec[-1]['logical_error_lookup']:.2e})")
        out["decoder"] = dec

    if plan.dem_audit:
        aud = dem_audit(plan.dem_audit)
        for a in aud:
            log(f"   E2 DEM audit s={a['scale']:g} flags={a.get('flags')}: {a['dem_num_errors']} terms, "
                f"{a['misdecoded_single_terms']} misdecoded alone (one-fault mass {a['exactly_one_fault_mass']:.3e}), "
                f"{a['imaging_channels']} imaging channels, inert {a['imaging_inert']}")
        ck(all(a["imaging_inert"] for a in aud), f"E2 DEM audit: imaging dephasing leaves all {len(aud)} DEMs unchanged")
        out["e2_dem_audit"] = aud

    comp = []
    for r in plan.compile_rounds:
        for kw, _, spec in specs:
            e = P.memory_experiment(spec, r, "z", rec)
            prog = e["native_program"]
            docs = {"logical_lowering.json": e["logical_lowering"], "program_document.json": e["program_document"],
                    "native_program.json": prog, "circuit_lowering.json": e["circuit_lowering"]}
            errs = {k: errors(v, k)[:1] for k, v in docs.items() if errors(v, k)}
            inv = CP.check_native_program(prog)
            back = stim_doc.from_document(e["program_document"]) == e["circuit"].flattened()
            cover = sorted(lo["circuit_op"] for lo in e["circuit_lowering"]["lowered"]) == list(range(len(e["program_document"]["statements"])))
            aod = F.aod_report(e["positions"])
            diags = sorted({d["code"] for d in e["diagnostics"]})
            bad = errs or inv or not back or not cover or any(x["violations"] for x in aod) or not set(diags) <= plan.allowed_diagnostics | REPORTED
            ck(not bad, f"rounds {r} {label(kw)}: documents validate, invariants, round trip, every statement lowered once, "
                        f"{len(aod)} feasible move passes, diagnostics {diags or 'none'}" + (f" {errs} {inv[:1]}" if bad else ""))
            ops = prog["ops"]
            comp.append(dict(rounds=r, **kw, total_duration_us=prog["total_duration_us"], n_ops=len(ops),
                             n_cz=sum(o["name"] == "cz" for o in ops), n_move=sum(o["name"] == "move" for o in ops),
                             n_move_passes=len({o["parallel_group"] for o in ops if o["name"] == "move"}), move_passes=len(aod),
                             n_measure=sum(o["name"] == "measure" for o in ops), diagnostics=diags))
    out["compile"] = comp
    keys = list(specs[0][0])                     # the variant's factory arguments, as recorded in each row
    t = {(c["rounds"], label({k: c[k] for k in keys})): c["total_duration_us"] for c in comp}
    out["round_time_us"] = {label(kw): (t[(4, label(kw))] - t[(1, label(kw))]) / 3 for kw, _, _ in specs}
    log("   round time (us): " + ", ".join(f"{k} {v:.1f}" for k, v in out["round_time_us"].items()))

    kw, rounds, prefix = plan.example
    ex = documents(P.memory_experiment(R.get(plan.code, **kw), rounds, "z", rec))
    return out, fails, {f"{prefix}_{k}.json": v for k, v in ex.items()}
