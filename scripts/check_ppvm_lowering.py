# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Checks for the PPVM lowering prototype. Writes design/ppvm_lowering_check.log and design/ppvm_lowering_diagnostics.log.

Run from the repo root (needs PPVM, docs/ppvm.md):  python -m scripts.check_ppvm_lowering
"""
import io
import math
import sys
import warnings

import numpy as np

from scripts import ghz_prototype as G
from oraql.contracts.schema import validator
from oraql.backend import ppvm_lowering as L

D = G.D
log = io.StringIO()
dlog = io.StringIO()
FAILS = []


def say(msg, sink=log):
    print(msg)
    sink.write(msg + "\n")


def ck(cond, msg, sink=log):
    say(("PASS " if cond else "FAIL ") + msg, sink)
    if not cond:
        FAILS.append(msg)


def low_from_steps(backend, n, steps, cfg=None):
    return L.Lowered(backend, "python_api", n, steps, list(range(n)), list(range(n)), [], None, cfg or L.Config())


def prog(ops, n=2, diagnostics=None):
    p = dict(schema_version="0.1.0", n_atoms=n, calibration_ref="x", ops=ops,
             total_duration_us=max(o["start_us"] + o["duration_us"] for o in ops))
    if diagnostics:
        p["diagnostics"] = diagnostics
    return p


def op(i, name, tg, t0=0.0, dur=1.0, params=None, noise=None, **kw):
    o = dict(op_id=i, name=name, targets=tg, start_us=t0, duration_us=dur, source_op=i, noise=noise or [])
    if params is not None:
        o["params"] = params
    o.update(kw)
    return o


# ------------------------------------------------------------------------------------------ conventions
say("== 1. conventions between NativeProgram, Stim text, GT and PS ==")
# two-qubit order: index 1 is IY, index 3 is XI. Y on qubit 1 flips Z1, X on qubit 0 flips Z0.
for idx, name, flips in ((1, "IY", 1), (3, "XI", 0), (14, "ZZ", None)):
    pv = [0.0] * 15
    pv[idx] = 0.1
    steps = [("two_qubit_pauli_error", (0, 1), {"p": pv}), ("measure", (0,), {}), ("measure", (1,), {})]
    o = L.run_gt_api(low_from_steps("GT", 2, steps), 40000, 3)
    row = {}
    for q in (0, 1):
        ps, _ = L.run_ps(low_from_steps("PS", 2, steps), [q])
        row[q] = (ps, L.parity_estimate(o, [q]))
    exp = {0: 1.0, 1: 1.0}
    if flips is not None:
        exp[flips] = 0.8
    ok = all(abs(row[q][0] - exp[q]) < 1e-12 and abs(row[q][1][0] - exp[q]) < 3 * max(row[q][1][1], 1e-9) for q in (0, 1))
    ck(ok, f"two-qubit entry {idx} is {name}: <Z0>,<Z1> analytic {exp[0]},{exp[1]}; PS exact {row[0][0]:.4f},{row[1][0]:.4f}; GT sampled "
           f"{row[0][1][0]:.4f},{row[1][1][0]:.4f}")
helper = L.PAULI2_ORDER
ck(helper[1] == "IY" and len(helper) == 15, "explicit 15-key order starts IX IY IZ XI (helper `two_qubit_pauli_error_probabilities` is not used)")

# rotation sequence on one qubit against 2x2 matrices (sign of angles, r(phi, theta), reverse order on PS)
sx, sy, sz = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]])
rot = lambda a, th: math.cos(th / 2) * np.eye(2) - 1j * math.sin(th / 2) * a
seq = [("rx", 0.7), ("r", (0.4, 0.9)), ("ry", 0.5), ("rz", 0.3), ("rx", -0.4)]
U = np.eye(2, dtype=complex)
steps = []
for k, a in seq:
    if k == "r":
        phi, th = a
        U = rot(math.cos(phi) * sx + math.sin(phi) * sy, th) @ U
        steps.append(("r", (0, phi, th), {}))
    else:
        U = rot({"rx": sx, "ry": sy, "rz": sz}[k], a) @ U
        steps.append((k, (0,), {"theta": a}))
psi = U @ np.array([1, 0])
zexact = float(np.real(np.conj(psi) @ sz @ psi))
steps_m = steps + [("measure", (0,), {})]
ps_z, _ = L.run_ps(low_from_steps("PS", 1, steps_m), [0])
o = L.run_gt_api(low_from_steps("GT", 1, steps_m), 40000, 4)
m, se = L.parity_estimate(o, [0])
ck(abs(ps_z - zexact) < 1e-12 and abs(m - zexact) < 3 * se,
   f"rotation chain rx,r,ry,rz,rx: matrix <Z> {zexact:.5f}, PS {ps_z:.5f} (reverse order), GT {m:.5f}+-{se:.5f}")

# amplitude damping twirl against exact PS amplitude damping
g = 0.2
for th in (1.0, 0.4):
    mk = lambda mid, rot: [("ry", (0,), {"theta": th}), mid] + ([("ry", (0,), {"theta": rot})] if rot else []) + [("measure", (0,), {})]
    ad = ("amplitude_damping", (0, g), {})
    tw = ("pauli_error", (0,), {"p": L.ampdamp_twirl(g)})
    zA = L.run_ps(low_from_steps("PS", 1, mk(ad, None)), [0])[0]
    zT = L.run_ps(low_from_steps("PS", 1, mk(tw, None)), [0])[0]
    xA = L.run_ps(low_from_steps("PS", 1, mk(ad, math.pi / 2)), [0])[0]
    xT = L.run_ps(low_from_steps("PS", 1, mk(tw, math.pi / 2)), [0])[0]
    ck(abs(xA - xT) < 1e-12, f"amplitude damping gamma={g}, state ry({th}): X-type readout exact {xA:.6f} equals twirl {xT:.6f}")
    ck(abs((zA - zT) - g) < 1e-12, f"amplitude damping gamma={g}, state ry({th}): Z readout exact {zA:.6f}, twirl {zT:.6f}, difference {zA - zT:.6f} = gamma (non-unital part dropped, as stated in the spec)")

# correlated loss: GT survival against LPS II
p3 = [0.02, 0.03, 0.5]
steps = [("correlated_loss_channel", (0, 1, p3), {}), ("measure", (0,), {}), ("measure", (1,), {})]
o = L.run_gt_api(low_from_steps("GT", 2, steps), 100000, 5)
m, se = L.parity_estimate(o, [])
e, _ = L.run_ps(low_from_steps("LPS", 2, steps), [])
ck(abs(m - e) < 3 * se and abs(e - (1 - 2 * p3[1] - p3[0])) < 1e-12,
   f"correlated_loss [p0,p1,p2]={p3}: GT survival {m:.5f}+-{se:.5f}, LPS {e:.5f}, formula 1-2*p1-p0 = {1 - 2 * p3[1] - p3[0]:.5f}")

# LPS survival scaling: a loss on an atom that is not in the observable still scales the result
steps = [("loss_channel", (1, 0.3), {}), ("measure", (0,), {}), ("measure", (1,), {})]
e, _ = L.run_ps(low_from_steps("LPS", 2, steps), [0])
ck(abs(e - 0.7) < 1e-12, f"LPS <Z0> with loss 0.3 on atom 1 only = {e:.4f}: expectation is survival weighted over ALL atoms")

# noiseless GHZ sanity and emit-mode choice
for basis in "zx":
    p = G.ghz_native_program(basis=basis, noise_scale=0.0, with_loss=False)
    low = L.lower(p, "GT")
    o = L.run_gt_stim(low, 2000, 1)
    ck(low.emit_mode == "stim_text" and L.parity_estimate(o, [0, 1, 2, 3])[0] == 1.0,
       f"noiseless GHZ basis {basis}: emit_mode auto -> {low.emit_mode}, Z^4 parity = {L.parity_estimate(o, [0, 1, 2, 3])[0]}")
pl = G.ghz_native_program(noise_scale=1.0, with_loss=True)
ck(L.lower(pl, "GT").emit_mode == "python_api", "auto emit mode picks python_api when the program has loss")
pr = prog([op(0, "ry", [0], params=[0.3]), op(1, "measure", [0], t0=1.0, measure_slot=0)], n=1)
ck(L.lower(pr, "GT").emit_mode == "python_api", "auto emit mode picks python_api for a non-Clifford angle")
pc = prog([op(0, "ry", [0], params=[math.pi / 2]), op(1, "measure", [0], t0=1.0, measure_slot=0)], n=1)
ck(L.lower(pc, "GT").emit_mode == "stim_text" and "SQRT_Y 0" in L.lower(pc, "GT").stim_text, "ry(pi/2) is written as SQRT_Y in Stim text")

# ------------------------------------------------------------------------------------------ diagnostics
say("\n== 2. diagnostics: every unsupported construct, default policy warn ==", dlog)
say("Policy is configurable per program (Config.policy, Config.overrides). Hard constructs raise under every policy.\n", dlog)


def expect(name, construct, layer, build, policy="warn", hard=False, backend="GT", cfg_kw=None, overrides=None):
    cfg = L.Config(policy=policy, overrides=overrides or {}, **(cfg_kw or {}))
    p = build()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            low = L.lower(p, backend, cfg)
            raised = None
        except L.LoweringError as e:
            raised, low = e.diagnostic, None
    pol = f"policy={policy}" + (f", override {overrides}" if overrides else "")
    if raised:
        d = raised
        say(f"  raised   [{pol}] LoweringError: {L.LoweringError(d)}", dlog)
        ok = d["construct"] == construct and d["layer"] == layer and (hard or policy == "error" or overrides)
    else:
        ds = [d for d in low.diagnostics if d["construct"] == construct]
        d = ds[0] if ds else None
        ws = [str(x.message) for x in w if issubclass(x.category, L.LoweringWarning)]
        say(f"  {'warning ' if policy == 'warn' else 'recorded'} [{pol}] {d and (d['code'], d['construct'], d['layer'], d['severity'])}; "
            f"python warnings: {len(ws)}; reduction: {d and d.get('reduction')}", dlog)
        ok = d is not None and d["layer"] == layer and not hard and (policy != "warn" or (len(ws) >= 1 and d["severity"] == "warning"))
    ck(ok, f"{name}: construct '{construct}', layer {layer}, {pol}, outcome {'raised' if raised else 'continued'}" + (" (hard)" if hard else ""), dlog)
    return raised or d


def diag_up(construct, layer, severity="error"):
    return [dict(code="X", severity=severity, construct=construct, layer=layer, message=f"{construct} reported by the scheduler")]


base = lambda: G.ghz_native_program(n=4, basis="z", noise_scale=1.0, with_loss=False)
withdiag = lambda c, l: (lambda: {**base(), "diagnostics": diag_up(c, l)})
e = list(validator("native_program.json").iter_errors(withdiag("coherent_crosstalk", "L3")()))
ck(not e, "NativeProgram carrying an upstream Diagnostic validates against native_program.json", dlog)

for c, l in (("coherent_crosstalk", "L3"), ("coherent_error", "L2"), ("motional_heating", "L3"), ("state_dependent_loss", "L2"),
             ("pulse_shape", "L2"), ("non_markovian_noise", "L2")):
    say(f"-- {c}", dlog)
    expect(f"{c} default", c, l, withdiag(c, l))
    expect(f"{c} program policy error", c, l, withdiag(c, l), policy="error")
    expect(f"{c} policy ignore", c, l, withdiag(c, l), policy="ignore")
say("-- per-construct override (program policy warn, coherent_crosstalk error)", dlog)
expect("override", "coherent_crosstalk", "L3", withdiag("coherent_crosstalk", "L3"), overrides={"coherent_crosstalk": "error"})
say("-- leakage_coherence (no reduction)", dlog)
expect("leakage_coherence", "leakage_coherence", "L2", withdiag("leakage_coherence", "L2"), hard=True)
say("-- hard constructs raised from the lowering itself (layer B)", dlog)
ad = lambda: prog([op(0, "ry", [0], params=[1.0], noise=[dict(kind="amplitude_damping", targets=[0], p=[0.1])]),
                   op(1, "measure", [0], t0=1, measure_slot=0)], n=1)
expect("amplitude damping on GT", "amplitude_damping_on_gt", "B", ad)
expect("amplitude damping on GT, policy error", "amplitude_damping_on_gt", "B", ad, policy="error")
asy = lambda: prog([op(0, "ry", [0], params=[1.0], noise=[dict(kind="asymmetric_loss", targets=[0], p=[0.01, 0.02])]),
                    op(1, "measure", [0], t0=1, measure_slot=0)], n=1)
expect("asymmetric loss on LPS", "asymmetric_loss_on_ps", "B", asy, backend="LPS")
expect("asymmetric loss on PS (needs LPS)", "loss_on_pauli_sum", "B", asy, backend="PS", hard=True)
lossp = lambda: G.ghz_native_program(n=4, with_loss=True)
expect("loss on PauliSum", "loss_on_pauli_sum", "B", lossp, backend="PS", hard=True)
expect("loss in forced Stim text", "loss_in_stim_text", "B", lossp, cfg_kw=dict(emit_mode="stim_text"))
leakp = lambda: prog([op(0, "ry", [0], params=[math.pi / 2], noise=[dict(kind="leak", targets=[0], p=[0.01, 0.6])]),
                      op(1, "measure", [0], t0=1, measure_slot=0)], n=1)
expect("leakage on LPS", "leakage_on_pauli_sum", "B", leakp, backend="LPS", hard=True)
expect("leakage in forced Stim text", "loss_in_stim_text", "B", leakp, cfg_kw=dict(emit_mode="stim_text"))
expect("loss in forced Stim text, policy error", "loss_in_stim_text", "B", lossp, policy="error", cfg_kw=dict(emit_mode="stim_text"))
asyro = lambda: prog([op(0, "measure", [0], measure_slot=0, noise=[dict(kind="readout_flip", targets=[0], p=[1e-3, 3e-3])])], n=1)
expect("asymmetric readout in forced Stim text", "asymmetric_readout_in_stim", "B", asyro, cfg_kw=dict(emit_mode="stim_text"))
jointp = lambda: prog([op(0, "ry", [0], params=[math.pi / 2]), op(1, "cz", [0, 1], t0=1, noise=[dict(kind="correlated_leak_loss", targets=[0, 1], p=[1e-3] * 8 + [1e-3, 2e-3, 0.6])]),
                       op(2, "measure", [0], t0=2, measure_slot=0), op(3, "measure", [1], t0=2, measure_slot=1)], n=2)
expect("joint leak/loss table in extended Stim text", "joint_leak_loss_in_stim", "B", jointp, cfg_kw=dict(emit_mode="stim_extended"))
extp = lambda: prog([op(0, "ry", [0], params=[math.pi / 2]), op(1, "cz", [0, 1], t0=1, noise=[dict(kind="correlated_leak_loss", targets=[0, 1], p=[1e-3] * 8 + [1e-3, 2e-3, 0.6] + [0, 0, 1, 0.7, 0, 1] + [1e-4, 1e-4, 1e-3])]),
                     op(2, "measure", [0], t0=2, measure_slot=0), op(3, "measure", [1], t0=2, measure_slot=1)], n=2)
expect("state-dependent departures in extended Stim text", "state_dependent_in_stim", "B", extp, cfg_kw=dict(emit_mode="stim_extended"))
expect("lone-atom Pauli in extended Stim text", "lone_pauli_in_stim", "B", extp, cfg_kw=dict(emit_mode="stim_extended"))
expect("leak_visible in extended Stim text", "leak_visible_in_stim", "B", leakp, cfg_kw=dict(emit_mode="stim_extended", leak_visible=True), hard=True)
rotp = lambda: prog([op(0, "ry", [0], params=[0.3]), op(1, "measure", [0], t0=1, measure_slot=0)], n=1)
expect("rotation in forced Stim text", "rotation_in_stim_text", "B", rotp, cfg_kw=dict(emit_mode="stim_text"), hard=True)
midp = lambda: prog([op(0, "measure", [0], measure_slot=0), op(1, "rx", [0], t0=1.0, params=[0.3])], n=1)
expect("mid-circuit measure on PS", "mid_circuit_measure_on_ps", "B", midp, backend="PS", hard=True)
expect("mid-circuit measure on GT is fine", "mid_circuit_measure_on_ps", "B", midp, backend="GT", hard=True) if False else None
rstp = lambda: prog([op(0, "ry", [0], params=[0.3]), op(1, "reset", [0], t0=1.0), op(2, "measure", [0], t0=2.0, measure_slot=0)], n=1)
expect("reset on PS", "reset_on_ps", "B", rstp, backend="PS", hard=True)
unk = lambda: prog([op(0, "ry", [0], params=[0.3], noise=[dict(kind="coherent_zz", targets=[0], p=[0.1])]),
                    op(1, "measure", [0], t0=1, measure_slot=0)], n=1)
expect("unknown noise kind", "unknown_noise_kind", "B", unk, hard=True)
unk2 = lambda: prog([op(0, "swap", [0, 1]), op(1, "measure", [0], t0=1, measure_slot=0)], n=2)
expect("unknown native op", "unknown_native_op", "B", unk2, hard=True)
ffs = dict(kind="feed_forward", name="x", targets=[1], condition="rec[-1]")
for nm, be, em, c in (("feed-forward on PS", "PS", "python_api", "feed_forward_on_ps"),
                      ("feed-forward in Stim text", "GT", "stim_text", "feed_forward_in_stim_text")):
    try:
        L.lower_feed_forward(ffs, be, em)
        ck(False, f"{nm} should raise", dlog)
    except L.LoweringError as ex:
        say(f"  raised   {ex}", dlog)
        ck(ex.diagnostic["construct"] == c and ex.diagnostic["layer"] == "B", f"{nm}: construct '{c}', layer B (hard)", dlog)
ok_ff = L.lower_feed_forward(ffs, "GT", "python_api")
ck(len(ok_ff) == 1, "feed-forward on GT python_api is accepted", dlog)
tested = {l.split("construct '")[1].split("'")[0] for l in dlog.getvalue().splitlines() if "construct '" in l and l.startswith("PASS")}
missing = set(L.UNSUPPORTED) - tested
ck(not missing, f"every entry of ppvm_lowering.UNSUPPORTED has a diagnostic test (missing: {sorted(missing)})", dlog)

say(f"\n{'ALL PASS' if not FAILS else 'FAILURES: ' + str(FAILS)}")
say(f"\n{'ALL PASS' if not FAILS else 'FAILURES: ' + str(FAILS)}", dlog)
(D / "ppvm_lowering_check.log").write_text(log.getvalue())
(D / "ppvm_lowering_diagnostics.log").write_text(dlog.getvalue())
sys.exit(1 if FAILS else 0)
