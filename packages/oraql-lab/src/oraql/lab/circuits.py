# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Circuit checks: small circuits on every profile, exact against sampled (goal 3 of docs/operations.md).

A fixed set of circuits of at most 11 atoms (GHZ-3, a ZZ check with an informative observable, the spectator graph, one syndrome
round of [[4,2,2]] and of the distance-3 repetition code), each compiled on a profile and reported as
  * the ledger: every atom's timeline covered by ops, every channel sourced (`origin`), and a first-order budget per channel
    class (the sum of each class's probabilities over the program);
  * exact: `oraql.lab.full_dm` with the twirled channels PPVM samples, with the untwirled Lindblad maps, and with those plus the
    coherent blockade crosstalk; acceptance and logical error per observable under postselection;
  * sampled: PPVM (GT, the presampled runner) against the exact twirled values, with |z|, and a control with every channel 20%
    higher, which must be rejected; and the structural controls (`operations.perturb`: the CZ's atoms exchanged in its Pauli, its
    joint departures made independent, X and Z exchanged), the same draws against each wrong program's exact values, which must be
    rejected wherever they move the acceptance or a logical error.
  * flags: each L1 flag toggled and the circuit compiled again (`flag_sweep`): the program must change exactly where the circuit
    reads the flag (`declared_flags`; round 4, C12: readout_scope_local matters only for circuits).
`judge` gives verdicts and expectations as `oraql.lab.operations.judge` does. Needs the extra `oraql-lab[validate]`. No I/O.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import stim

from oraql.lab import operations as O
from oraql.physical import physical as ph
from oraql.pulse import twirl as T

Z_FAIL = O.Z_FAIL
CONTROL = O.CONTROL
PPVM_SHOTS = 400_000

GHZ3 = ("R 0 1 2\nTICK\nH 0\nTICK\nCX 0 1\nTICK\nCX 1 2\nTICK\nM 0 1 2\n"
        "OBSERVABLE_INCLUDE(0) rec[-3] rec[-2]\nOBSERVABLE_INCLUDE(1) rec[-2] rec[-1]")                    # Z0Z1 and Z1Z2
ZZ_CHECK = ("R 0 1 2\nTICK\nH 0\nTICK\nCX 0 1\nTICK\nCX 0 2\nTICK\nCX 1 2\nTICK\nM 2\nDETECTOR rec[-1]\nTICK\nH 0 1\nTICK\nM 0 1\n"
            "OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]")         # a Bell pair, its ZZ read by ancilla 2 (detector), then X0X1 (observable)

CIRCUITS = {
    "ghz3": dict(title="GHZ-3 chain, Z0Z1 and Z1Z2", text=GHZ3, n=3, slm=[]),
    "zz_check": dict(title="ZZ check of a Bell pair, X0X1 read", text=ZZ_CHECK, n=3, slm=[]),
    "spectator_graph": dict(title="spectator graph (scripts/full_dm.py)", text=O.SPECTATOR_GRAPH, n=3, slm=[0, 1]),
    "css_4_2_2_r1": dict(title="[[4,2,2]] with the verifier, one syndrome round, Z basis", code="css_4_2_2", rounds=1),
    "repetition_r1": dict(title="repetition code, 3 data atoms, one syndrome round, Z basis", code="repetition", rounds=1),
}


ALLOW = ("global_readout",)     # envelope diagnostics a check compiles anyway (compile.ENVELOPE); `envelope` names them per circuit


def compiled(cid: str, record: dict, doc: dict) -> dict:
    """{native_program, circuit, positions, diagnostics} of circuit `cid` on the record and PhysicalParameters document. A check
    harness: a circuit with a mid-circuit readout on a profile whose readout images the whole array (Cs) is outside the
    physical envelope, and compiles here with `L3-GLOBAL-READOUT` (ALLOW) so the check can still exercise it; the report names
    it (`envelope`)."""
    c = CIRCUITS[cid]
    if "code" in c:
        from oraql.lab import pipeline as PL
        from oraql.logical import registry as R
        spec = R.css_4_2_2() if c["code"] == "css_4_2_2" else R.repetition(3)
        e = PL.memory_experiment(spec, c["rounds"], "z", record, physical=doc, allow=ALLOW)
        return dict(native_program=e["native_program"], circuit=e["circuit"], positions=e["positions"], diagnostics=e["diagnostics"])
    out = O.compile_text(c["text"], c["n"], c["slm"], record, doc, allow=ALLOW)
    return dict(out, circuit=stim.Circuit(c["text"]))


def declared_flags(prog: dict) -> dict:
    """{L1 flag: whether the compiled program reads it}: `readout_scope_local` where some readout images fewer than all atoms
    (the measurements that start together; L3-GLOBAL-READOUT's rule), `transport_available` where an atom moves,
    `reset_recools_motion` where an atom is reset after a move and before a later CZ (the quanta it carries into that CZ)."""
    ops = sorted(prog["ops"], key=lambda o: (o["start_us"], o["op_id"]))
    layers = {}
    for o in ops:
        if o["name"] == "measure":
            layers.setdefault(o["start_us"], set()).update(o["targets"])
    moved, recooled, recool_read = set(), set(), False
    for o in ops:
        for a in o["targets"]:
            if o["name"] == "move":
                moved.add(a)
            elif o["name"] == "reset" and a in moved:
                recooled.add(a)
            elif o["name"] == "cz" and a in recooled:
                recool_read = True
    return dict(readout_scope_local=any(len(v) < prog["n_atoms"] for v in layers.values()),
                transport_available=any(o["name"] == "move" for o in ops), reset_recools_motion=recool_read)


def _fingerprint(e: dict) -> tuple:
    """What a flag can change in a compiled circuit: its diagnostics and every op with its timing and noise."""
    ops = tuple((o["name"], tuple(o["targets"]), round(o["start_us"], 9), round(o["duration_us"], 9),
                 tuple((c["kind"], tuple(c["targets"]), tuple(round(x, 15) for x in c["p"])) for c in o["noise"]))
                for o in sorted(e["native_program"]["ops"], key=lambda o: o["op_id"]))
    return tuple(sorted({d["code"] for d in e["diagnostics"]})), ops


def flag_sweep(params: ph.Params | str | None = None) -> dict:
    """Each L1 flag toggled (`operations.sweep_values`), its record rebuilt and every circuit compiled again: {circuit: {flag:
    dict(value, declared, changed[, refused])}}. A compile the stack refuses (`refused`, its error) counts as a change."""
    params = ph.resolve(params)
    ctx = O.context(params)
    base = {cid: compiled(cid, ctx["record"], ctx["doc"]) for cid in CIRCUITS}
    out = {cid: {} for cid in CIRCUITS}
    for name, value, _ in O.sweep_values(params):
        if name not in ph.FLAGS:
            continue
        p = params.replace(**{name: value})
        rec = T.build_record(params=p, generated_at="operations", protocol_name=ctx["protocol"])[0]
        doc = ph.to_document(params=p)
        for cid, b in base.items():
            row = dict(value=value, declared=declared_flags(b["native_program"])[name])
            try:
                row["changed"] = _fingerprint(compiled(cid, rec, doc)) != _fingerprint(b)
            except Exception as e:                             # noqa: BLE001  (a toggle the compiler refuses: it reads the flag)
                row.update(changed=True, refused=f"{type(e).__name__}: {e}"[:200])
            out[cid][name] = row
    return out


def _class(ch: dict, op: dict) -> str:
    o = str(ch.get("origin", ""))
    if o.startswith("record:"):
        return o.split("@")[0].split("+")[0]
    return o.split("+")[0] if o else f"unsourced:{op['name']}"


def _p(ch: dict) -> float:
    if ch["kind"] == "readout_flip":
        return 0.5 * sum(ch["p"])                    # the mean of the two directions
    if ch["kind"] == "leak":
        return ch["p"][0]
    if ch["kind"] == "correlated_leak_loss":
        return sum(ch["p"][:10])
    if ch["kind"] == "correlated_loss":
        return ch["p"][0] + 2 * ch["p"][1]
    return sum(ch["p"])


def ledger(prog: dict) -> dict:
    """Coverage (busy plus idle ops tile each atom's [0, total]), sources (every channel has an `origin`), and the first-order
    budget per channel class: the sum over the program of each class's error probabilities (a readout flip as its mean)."""
    ops = prog["ops"]
    total = max(o["start_us"] + o["duration_us"] for o in ops)
    cover = {}
    for a in range(prog["n_atoms"]):
        iv = sorted((o["start_us"], o["start_us"] + o["duration_us"]) for o in ops if a in o["targets"])
        t, gap, overlap = 0.0, 0.0, 0.0
        for s, e in iv:
            gap += max(s - t, 0.0)
            overlap += max(t - s, 0.0)
            t = max(t, e)
        gap += max(total - t, 0.0)
        cover[a] = dict(uncovered_us=gap, overlapping_us=overlap)
    budget, unsourced, n = {}, [], 0
    for o in ops:
        for ch in o["noise"]:
            n += 1
            k = _class(ch, o)
            if k.startswith("unsourced"):
                unsourced.append(o["op_id"])
            budget[k] = budget.get(k, 0.0) + _p(ch)
    covered = all(v["uncovered_us"] < 1e-6 for v in cover.values())
    return dict(atoms=prog["n_atoms"], ops=len(ops), duration_us=total, channels=n, covered=covered,
                uncovered_us=max(v["uncovered_us"] for v in cover.values()), unsourced=len(unsourced),
                budget=dict(sorted(budget.items(), key=lambda kv: -kv[1])), budget_total=sum(budget.values()))


def _scaled(prog: dict, f: float) -> dict:
    p = copy.deepcopy(prog)
    for o in p["ops"]:
        o["noise"] = O.amplified(o["noise"], f)
    return p


def ppvm_postselected(prog: dict, circuit: stim.Circuit, shots: int, seed: int) -> dict:
    """PPVM (GT, presampled runner) on `prog`: a shot is kept when no atom reads LOST and no detector fires; per observable the
    flip rate among kept shots (the postselection decoder of `full_dm.simulate`)."""
    from oraql.backend import ppvm_lowering as L
    from oraql.backend.ppvm_env import require_ppvm
    from oraql.lab import full_dm as F
    from oraql.lab.programs import by_slot
    require_ppvm()
    low = L.lower(prog, "GT", L.Config(policy="ignore"))
    raw = by_slot(L.run_gt_presampled(low, shots, seed), low)
    regs, obs, _ = F.registers(circuit)
    n_det = len(regs) - len(obs)
    keep = ~(raw == 2).any(axis=1)
    ref = circuit.reference_sample()
    for r in regs[:n_det]:                           # a detector fires when its parity differs from the reference sample's
        keep &= (raw[:, r].sum(axis=1) % 2) == (int(np.sum(ref[r])) % 2)
    k = int(keep.sum())
    out = dict(shots=shots, acceptance=k / shots, acceptance_se=math.sqrt(max(k / shots * (1 - k / shots), 1 / shots) / shots))
    out["logical_error_per_observable"], out["se"] = [], []
    for r in regs[n_det:]:
        flips = (raw[keep][:, r].sum(axis=1) % 2) != (int(np.sum(ref[r])) % 2)
        pl = float(flips.mean()) if k else float("nan")
        out["logical_error_per_observable"].append(pl)
        out["se"].append(math.sqrt(max(pl * (1 - pl), 1 / max(k, 1)) / max(k, 1)))
    return out


def perturbed(prog: dict, kind: str) -> dict:
    """`prog` with every op's noise through `operations.perturb(noise, kind)`."""
    p = copy.deepcopy(prog)
    for o in p["ops"]:
        o["noise"] = O.perturb(o["noise"], kind)
    return p


def _z(pp: dict, ex: dict) -> list:
    za = (pp["acceptance"] - ex["acceptance"]) / pp["acceptance_se"]
    return [za] + [(a - b) / s for a, b, s in zip(pp["logical_error_per_observable"], ex["logical_error_per_observable"], pp["se"])]


def report(cid: str, params: ph.Params | str | None = None, parts=("fast",), seed: int = 0, shots: int = PPVM_SHOTS) -> dict:
    """The document of circuit `cid` on a profile: "fast" the ledger and the exact runs, "ppvm" the sampled check. The flag
    toggles are `flag_sweep`, of every circuit at once (the document's `flags`)."""
    from oraql.lab import full_dm as F
    params = ph.resolve(params)
    ctx = O.context(params)
    rec = ctx["record"]
    e = compiled(cid, rec, ctx["doc"])
    prog, circ = e["native_program"], e["circuit"]
    doc = dict(circuit=cid, title=CIRCUITS[cid]["title"], profile=params.profile_id)
    sim = lambda p, **kw: F.simulate(p, circ, record=rec, params=params, **kw)
    if "fast" in parts:
        tw, lb = sim(prog), sim(prog, noise="lindblad")
        xt = sim(prog, noise="lindblad", positions=e["positions"], crosstalk=True)
        keep = lambda r: dict(acceptance=r["acceptance"], logical_error=r["logical_error_per_observable"])
        rel = lambda a, b: abs(a - b) / max(abs(b), 1e-300)
        doc.update(ledger=ledger(prog), diagnostics=sorted({d["code"] for d in e["diagnostics"]}), trajectory=O.trajectory(e, params),
                   exact=dict(twirled=keep(tw), lindblad=keep(lb), lindblad_crosstalk=keep(xt)),
                   shifts=dict(lindblad_vs_twirled_acceptance=rel(lb["acceptance"], tw["acceptance"]),
                               lindblad_vs_twirled_logical=[rel(a, b) for a, b in zip(lb["logical_error_per_observable"], tw["logical_error_per_observable"])],
                               crosstalk_abs=max([abs(a - b) for a, b in zip(xt["logical_error_per_observable"], lb["logical_error_per_observable"])] or [0.0])))
    if "ppvm" in parts:
        tw = sim(prog)
        ctl = sim(_scaled(prog, CONTROL))
        pp = ppvm_postselected(prog, circ, shots, seed)
        z, zc = _z(pp, tw), _z(pp, ctl)
        doc["sampling"] = dict(shots=shots, acceptance=pp["acceptance"], logical_error=pp["logical_error_per_observable"],
                               z=z, max_abs_z=max(map(abs, z)), control_z=zc, control_max_abs_z=max(map(abs, zc)),
                               ok=max(map(abs, z)) < Z_FAIL, control_ok=max(map(abs, zc)) >= Z_FAIL)
        doc["sampling"]["structural"] = structural(prog, pp, tw, sim)
    return doc


def structural(prog: dict, pp: dict, tw: dict, sim) -> dict:
    """{control kind: None where the program has no channel it acts on, else its largest probability change (`channel_change`)
    and, where that is not 0, how far it moves the exact acceptance and logical errors (`shift`), the |z| of the PPVM draws `pp`
    against the wrong program's exact run (`sim`), and the |z| exact draws would get with the same standard errors (`expected_max_abs_z`)}."""
    out = {}
    for kind, change in O.structural_summary([c for o in prog["ops"] for c in o["noise"]]).items():
        if change is None or change <= O.CHANGE_ZERO:
            out[kind] = None if change is None else dict(channel_change=change)
            continue
        w = sim(perturbed(prog, kind))
        shift = max(abs(a - b) for a, b in zip([w["acceptance"]] + w["logical_error_per_observable"],
                                               [tw["acceptance"]] + tw["logical_error_per_observable"]))
        z = _z(pp, w)
        ze = _z(dict(pp, acceptance=tw["acceptance"], logical_error_per_observable=tw["logical_error_per_observable"]), w)
        out[kind] = dict(channel_change=change, shift=shift, z=z, max_abs_z=max(map(abs, z)), expected_max_abs_z=max(map(abs, ze)))
    return out


def sampling_scores(smp: dict) -> tuple[float, float]:
    """(max |z| against the exact run, max |z| of the x1.2 control) of a `sampling` part. The stored maxima and the lists they came
    from must tell the same story, so where both are present the less favourable one counts (the larger agreement score, the
    smaller control score); a score that is not a finite number is NaN and passes neither test."""
    def score(key, zs, worst):
        v = [smp[key]] + ([max(map(abs, smp[zs]))] if smp.get(zs) else [])
        return float(worst(v)) if all(math.isfinite(x) for x in v + list(smp.get(zs) or [])) else math.nan
    return score("max_abs_z", "z", max), score("control_max_abs_z", "control_z", min)


def structural_expectations(smp: dict) -> list:
    """The expectations of the structural controls of a circuit's `sampling` part (`operations.structural_expectation`; none for a
    part stored before them). The one sampler is "presampled"."""
    out = []
    for kind, v in (smp.get("structural") or {}).items():
        v = v or {}
        sampled = "max_abs_z" in v
        e = O.structural_expectation(kind, v.get("channel_change"), v.get("shift"),
                                     dict(presampled=v["expected_max_abs_z"]) if sampled else {},
                                     dict(presampled=v["max_abs_z"]) if sampled else {}, lambda z: z >= Z_FAIL)
        if e:
            out.append(e)
    return out


def judge(doc: dict) -> dict:
    """`doc` with `verdict`, `expectations` and `passed` derived from its numbers. The sampling verdict never reads the stored
    `ok` and `control_ok` (round 3, I:STAT-03): a flag that contradicts the scores is itself a failed expectation."""
    d = copy.deepcopy(doc)
    exp, ver = [], {}
    lg = d.get("ledger")
    if lg:
        exp.append(dict(name="every atom's timeline is covered by ops", passed=bool(lg["covered"]), value=lg["uncovered_us"]))
        exp.append(dict(name="every channel names its source", passed=lg["unsourced"] == 0, value=lg["unsourced"]))
        top = next(iter(lg["budget"].items()), ("none", 0.0))
        ver["ledger"] = O._v("right" if lg["covered"] and not lg["unsourced"] else "wrong",
                             f"{lg['channels']} channels over {lg['duration_us']:.4g} us, all sourced; largest class {top[0]} ({top[1]:.2g} of "
                             f"{lg['budget_total']:.2g})")
    tr = d.get("trajectory")
    if tr:
        exp.append(O.trajectory_expectation(tr))
        ver["trajectory"] = O._v("wrong", f"atoms pass too close on the way: {tr['violations'][0]}") if tr["violations"] else \
            O._v("right", f"{tr['passes']} move passes, {tr['moves']} moves; atoms that are not partners stay at least "
                          + (f"{tr['closest_um']:.3g} um apart" if tr["closest_um"] is not None else f"{tr['r_move_min_um']:g} um apart"))
    sh = d.get("shifts")
    if sh:
        worst = max(sh["lindblad_vs_twirled_logical"] + [sh["lindblad_vs_twirled_acceptance"]])
        ver["exact"] = O._v("right" if worst < 0.1 else ("approximate" if worst < 0.3 else "wrong"),
                            f"untwirled Lindblad against twirled: logical error and acceptance differ by at most {worst:.2g} (relative); "
                            f"crosstalk moves an observable by {sh['crosstalk_abs']:.2g}", size=worst)
    smp = d.get("sampling")
    if smp:
        z, zc = sampling_scores(smp)
        ok, control_ok = z < Z_FAIL, zc >= Z_FAIL
        exp.append(dict(name="PPVM agrees with the exact twirled run, |z| < 4.5", passed=ok, value=z))
        exp.append(dict(name="PPVM rejects the x1.2 negative control, |z| >= 4.5", passed=control_ok, value=zc))
        stale = {k: smp[k] for k, v in (("ok", ok), ("control_ok", control_ok)) if k in smp and bool(smp[k]) != v}
        if stale:
            exp.append(dict(name="the stored flags agree with the scores", passed=False, value=stale))
        st = structural_expectations(smp)
        exp += st
        ver["sampling"] = O._v("right" if ok and control_ok and not stale and all(e["passed"] for e in st) else "wrong",
                               f"max |z| {z:.2f} over acceptance and observables; x1.2 control max |z| {zc:.2f}"
                               + (f"; structural controls: {O.structural_note(st)}" if st else "")
                               + (f"; stored {', '.join(f'{k}={v}' for k, v in stale.items())} contradicts them" if stale else ""))
    fl = d.get("flags")
    if fl:
        bad = {f: v for f, v in fl.items() if bool(v["changed"]) != bool(v["declared"])}
        exp.append(dict(name="each L1 flag toggled changes the compiled circuit exactly where the circuit reads it", passed=not bad,
                        value=bad or sorted(f for f, v in fl.items() if v["changed"])))
    d["verdict"], d["expectations"] = ver, exp
    d["passed"] = all(e["passed"] for e in exp)
    return d
