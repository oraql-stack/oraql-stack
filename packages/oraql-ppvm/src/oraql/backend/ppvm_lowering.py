# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Thin lowering of a `NativeProgram` (see design/07_ppvm_lowering.md) to PPVM.

Targets
  GT  python_api   GeneralizedTableau, forward order, one fresh tableau per shot (loss, rotations, any angle)
  GT  stim_text    `sample_stim` on Stim-like text (Clifford gates and Pauli channels only)
  PS  / LPS        PauliSum / LossyPauliSum, Heisenberg picture, ops applied in REVERSE order

This is a prototype, not a compiler: it handles the native ops rz rx ry r global_r cz move idle measure reset
and the channel kinds pauli1 pauli2 loss correlated_loss asymmetric_loss reset_loss amplitude_damping readout_flip leak
correlated_leak_loss.

Lowering needs no PPVM; the run_* functions do (install: scripts/install_ppvm.sh, docs/ppvm.md).
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import functools

import numpy as np

from oraql.backend.ppvm_env import require_ppvm

SCHEMA_VERSION = "0.1.0"
HALF_PI = math.pi / 2

# Order of the 15 two-qubit Pauli probabilities, identical in `NoiseChannel.p`, Stim PAULI_CHANNEL_2 and
# PPVM `two_qubit_pauli_error`. We never call `two_qubit_pauli_error_probabilities` (it drops "IY").
PAULI2_ORDER = ("IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ").split()

# Constructs the lowering cannot represent. `hard` = no reduction exists, always an error.
# code, layer of origin, hard?, reduction text (for the warn policy)
UNSUPPORTED = {
    "coherent_crosstalk": ("PPVM-UNSUPPORTED-COHERENT-CROSSTALK", "L3", False,
                           "dropped; any twirled part already sits in the pauli1/pauli2 channels of the record"),
    "coherent_error": ("PPVM-UNSUPPORTED-COHERENT-ERROR", "L2", False,
                       "dropped; the Pauli twirl in the CalibrationRecord is used instead"),
    "motional_heating": ("PPVM-UNSUPPORTED-HEATING", "L3", False,
                         "nothing in the program is dropped: the heating already folded into its pauli1 (move) and pauli2 (cz) channels "
                         "is sampled as it is; what PPVM cannot carry is a motional state, i.e. heating beyond those linear terms"),
    "state_dependent_loss": ("PPVM-UNSUPPORTED-STATE-LOSS", "L2", False,
                             "state-averaged loss_channel (GT keeps asymmetric_loss_channel)"),
    "leakage_coherence": ("PPVM-UNSUPPORTED-LEAKAGE-COHERENCE", "L2", True, ""),
    "pulse_shape": ("PPVM-UNSUPPORTED-PULSE-SHAPE", "L2", False, "dropped; only the duration is used"),
    "non_markovian_noise": ("PPVM-UNSUPPORTED-NON-MARKOVIAN", "L2", False, "dropped; effective Markov rate is used"),
    "amplitude_damping_on_gt": ("PPVM-AMPDAMP-ON-GT", "B", False,
                                "Pauli twirl px=py=g/4, pz=(2-g-2*sqrt(1-g))/4, non-unital part lost"),
    "asymmetric_loss_on_ps": ("PPVM-ASYMLOSS-ON-PS", "B", False, "symmetric loss_channel with p=(p0+p1)/2"),
    "joint_leak_loss_in_stim": ("PPVM-STIM-NO-JOINT-LEAK", "B", False,
                                "independent leak and loss per atom with the table's marginals; the joint cells and the "
                                "partner-gone rates are lost (docs/ppvm_upstream.md)"),
    "state_dependent_in_stim": ("PPVM-STIM-NO-STATE-DEPENDENCE", "B", False,
                                "the departures are the state-averaged ones of the record; the qubit-state dependence is dropped"),
    "lone_pauli_in_stim": ("PPVM-STIM-NO-LONE-PAULI", "B", False,
                           "dropped; the live atom of a CZ whose partner is gone gets no Pauli error (PPVM skips the pair's channel)"),
    "leak_visible_in_stim": ("PPVM-STIM-NO-LEAK-VISIBLE", "B", True, ""),
    "loss_in_stim_text": ("PPVM-STIM-NO-LOSS", "B", False, "loss channel dropped from the Stim text; survival is biased"),
    "asymmetric_readout_in_stim": ("PPVM-STIM-SYMMETRIC-READOUT", "B", False,
                                   "X_ERROR with the mean of the two flip probabilities; the readout's asymmetry is dropped"),
    "loss_on_pauli_sum": ("PPVM-PS-NO-LOSS", "B", True, ""),
    "leakage_on_pauli_sum": ("PPVM-PS-NO-LEAKAGE", "B", True, ""),
    "rotation_in_stim_text": ("PPVM-STIM-NO-ROTATION", "B", True, ""),
    "mid_circuit_measure_on_ps": ("PPVM-PS-MID-MEASURE", "B", True, ""),
    "reset_on_ps": ("PPVM-PS-NO-RESET", "B", True, ""),
    "feed_forward_on_ps": ("PPVM-PS-NO-FEEDFORWARD", "B", True, ""),
    "feed_forward_in_stim_text": ("PPVM-STIM-NO-FEEDFORWARD", "B", True, ""),
    "unknown_noise_kind": ("PPVM-UNKNOWN-CHANNEL", "B", True, ""),
    "unknown_native_op": ("PPVM-UNKNOWN-OP", "B", True, ""),
}


# steps that take an atom out of the qubit; they need the Python API of the tableau (Stim text has no loss)
DEPARTURES = ("loss_channel", "correlated_loss_channel", "asymmetric_loss_channel", "reset_loss_channel", "leak_channel",
              "correlated_leak_loss_channel")


class LoweringError(Exception):
    """Raised for an error-severity diagnostic. `.diagnostic` is a schema `Diagnostic` dict."""

    def __init__(self, diagnostic: dict):
        self.diagnostic = diagnostic
        super().__init__(f"[{diagnostic['code']}] construct={diagnostic['construct']} layer={diagnostic['layer']}: "
                         f"{diagnostic['message']}")


class LoweringWarning(UserWarning):
    pass


@dataclass
class Config:
    """`policy` applies to every construct that has a reduction. Hard constructs always raise."""
    policy: str = "warn"                       # "warn" (default) | "error" | "ignore"
    overrides: dict = field(default_factory=dict)   # construct -> policy
    emit_mode: str = "auto"                    # "auto" | "python_api" | "stim_text" | "stim_extended" (GT only)
    min_abs_coeff: float = 1e-10
    max_pauli_weight: int | None = None        # default: n_qubits (no truncation)
    max_loss_weight: int | None = None         # default: n_qubits
    preserve_strings: list = field(default_factory=list)
    native_tags: bool = False                  # stim_extended: use I_ERROR[leak_loss_joint] and [reset_leakage] (a patched PPVM)
    repump: bool = True                        # a reset returns a leaked atom to the qubit; False: it stays leaked, as Stim-text R does
    leak_visible: bool = False                 # GT runners: a leaked atom reads LOST, an ideal leakage detector (an upper bound)


@dataclass
class Lowered:
    backend: str                  # GT | PS | LPS
    emit_mode: str                # python_api | stim_text
    n: int
    steps: list                   # (method, qargs, kwargs) in forward circuit order
    measure_slots: list           # measure_slot per measured column, in measurement order
    measure_atoms: list
    diagnostics: list
    stim_text: str | None = None
    config: Config | None = None


class _Ctx:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.diags: list[dict] = []

    def report(self, construct: str, message: str, location: str | None = None, layer: str | None = None):
        code, lay, hard, reduction = UNSUPPORTED[construct]
        pol = "error" if hard else self.cfg.overrides.get(construct, self.cfg.policy)
        d = dict(code=code, severity="error" if pol == "error" else ("warning" if pol == "warn" else "info"),
                 construct=construct, layer=layer or lay, message=message)
        if location is not None:
            d["location"] = location
        if reduction and pol != "error":
            d["reduction"] = reduction
        if pol == "error":
            raise LoweringError(d)
        if pol == "warn":
            warnings.warn(f"[{code}] {construct} (layer {d['layer']}): {message}; reduction: {reduction}",
                          LoweringWarning, stacklevel=3)
        self.diags.append(d)
        return pol


# ----------------------------------------------------------------------------------------------- channels
def ampdamp_twirl(g: float):
    """Pauli twirl of amplitude damping with decay probability g (non-unital part dropped)."""
    return [g / 4, g / 4, (2 - g - 2 * math.sqrt(1 - g)) / 4]


def _clifford_name(gate: str, theta: float):
    """Stim name of rx/ry/rz(theta) when theta is a multiple of pi/2, '' for identity, None otherwise."""
    k = theta / HALF_PI
    if abs(k - round(k)) > 1e-9:
        return None
    k = int(round(k)) % 4
    base = {"rx": ("", "SQRT_X", "X", "SQRT_X_DAG"), "ry": ("", "SQRT_Y", "Y", "SQRT_Y_DAG"),
            "rz": ("", "S", "Z", "S_DAG")}[gate]
    return base[k]


def _channel_steps(ch: dict, backend: str, ctx: _Ctx, loc: str):
    """Backend call(s) for one NoiseChannel."""
    kind, t, p = ch["kind"], ch["targets"], list(ch["p"])
    if kind == "pauli1":
        return [("pauli_error", (t[0],), {"p": p})]
    if kind == "pauli2":
        assert len(p) == 15
        return [("two_qubit_pauli_error", (t[0], t[1]), {"p": p})]      # explicit 15-list, no dict helper
    if kind in ("loss", "correlated_loss", "asymmetric_loss", "reset_loss"):
        if backend == "PS":
            ctx.report("loss_on_pauli_sum", f"channel '{kind}' on atoms {t} needs LossyPauliSum", loc, layer="B")
        if kind == "loss":
            return [("loss_channel", (t[0], p[0]), {})]
        if kind == "correlated_loss":
            return [("correlated_loss_channel", (t[0], t[1], p), {})]
        if kind == "reset_loss":
            return [("reset_loss_channel", (t[0],), {})]
        if backend == "GT":
            return [("asymmetric_loss_channel", (t[0], p[0], p[1]), {})]
        ctx.report("asymmetric_loss_on_ps", f"asymmetric_loss {p} on atom {t[0]} has no LossyPauliSum call", loc)
        return [("loss_channel", (t[0], 0.5 * (p[0] + p[1])), {})]
    if kind in ("leak", "correlated_leak_loss"):
        if backend != "GT":
            ctx.report("leakage_on_pauli_sum", f"channel '{kind}' on atoms {t} needs the tableau's runner", loc, layer="B")
        if kind == "leak":
            return [("leak_channel", (t[0],), {"p": p[0], "p_one": p[1]})]
        return [("correlated_leak_loss_channel", (t[0], t[1]), {"p": p})]
    if kind == "amplitude_damping":
        if backend in ("PS", "LPS"):
            return [("amplitude_damping", (t[0], p[0]), {})]
        ctx.report("amplitude_damping_on_gt", f"amplitude_damping gamma={p[0]:.3g} on atom {t[0]}", loc)
        return [("pauli_error", (t[0],), {"p": ampdamp_twirl(p[0])})]
    if kind == "readout_flip":
        return _readout_steps(t[0], p[0], p[1], backend)
    ctx.report("unknown_noise_kind", f"channel kind '{kind}'", loc)


def _readout_steps(a: int, p01: float, p10: float, backend: str) -> list:
    """An X before the Z measurement with probability p01 from |0> and p10 from |1>. Equal: one x_error. Otherwise GT
    arms `readout_flip`, which the runners draw from the measured state (Stim text takes the mean); PS and LPS take the
    exact decomposition, amplitude damping toward the likelier report and then the symmetric flip:
    P(1|0) = p01 and P(0|1) = g (1 - p01) + (1 - g) p01 = p10 for p10 > p01, mirrored by X gates for p01 > p10."""
    if p01 == p10:
        return [("x_error", (a,), {"p": p01})]
    if backend == "GT":
        return [("readout_flip", (a,), {"p01": p01, "p10": p10})]
    lo, hi = min(p01, p10), max(p01, p10)
    damp = [("amplitude_damping", (a, (hi - lo) / (1 - 2 * lo)), {})]
    if p01 > p10:
        damp = [("x", (a,), {})] + damp + [("x", (a,), {})]
    return damp + [("x_error", (a,), {"p": lo})]


_CLIFFORD_1Q = {"x", "y", "z", "s", "s_dag", "sqrt_x", "sqrt_x_dag", "sqrt_y", "sqrt_y_dag"}


def _clifford_steps(steps: list) -> list:
    """GT only: rotations by multiples of pi/2 as PPVM's Clifford gates. A rotation given by angle is applied as a
    general rotation, which branches the generalized tableau (2**24 terms in one Bacon-Shor shot); the Clifford gate is
    the same operation up to global phase (the Stim-text path uses the same map). Identity rotations are dropped."""
    out = []
    for s in steps:
        g = _stim_gate(s)
        if g is None:
            out.append(s)
        elif g:
            out.append((g.lower(), (s[1][0],), {}))
    return out


def _op_steps(op: dict, backend: str, ctx: _Ctx, loc: str):
    name, tg, prm = op["name"], op["targets"], op.get("params") or []
    if name in ("move", "idle"):
        return [], []                              # no ideal action, noise only
    if name == "rz":
        steps = [("rz", (a,), {"theta": prm[0]}) for a in tg]
        return (_clifford_steps(steps) if backend == "GT" else steps), []
    if name in ("rx", "ry"):
        steps = [(name, (a,), {"theta": prm[0]}) for a in tg]
        return (_clifford_steps(steps) if backend == "GT" else steps), []
    if name in ("r", "global_r"):
        th, phi = prm[0], (prm[1] if len(prm) > 1 else 0.0)
        steps = [("r", (a, phi, th), {}) for a in tg]
        return (_clifford_steps(steps) if backend == "GT" else steps), []
    if name == "cz":
        return [("cz", (tg[0], tg[1]), {})], []
    if name == "reset":
        if backend != "GT":
            ctx.report("reset_on_ps", f"reset of atom {tg} in the Heisenberg picture", loc, layer="B")
        return [("reset", (a,), {}) for a in tg], []
    if name == "measure":
        return [], [("measure", (a,), {}) for a in tg]
    ctx.report("unknown_native_op", f"native op '{name}'", loc)


def lower(program: dict, backend: str, cfg: Config | None = None) -> Lowered:
    """Lower a NativeProgram dict. Returns a Lowered with forward-ordered steps (reversal happens at run time)."""
    cfg = cfg or Config()
    ctx = _Ctx(cfg)
    n = program["n_atoms"]
    assert backend in ("GT", "PS", "LPS")

    # constructs flagged by upstream layers travel in NativeProgram.diagnostics and are re-decided here
    for d in program.get("diagnostics", []):
        if d["construct"] in UNSUPPORTED and d["severity"] in ("error", "warning"):
            ctx.report(d["construct"], f"flagged by layer {d['layer']}: {d['message']}", d.get("location"), layer=d["layer"])

    steps, meas_atoms, meas_slots = [], [], []
    ops = sorted(program["ops"], key=lambda o: (o["start_us"], o["op_id"]))
    first_measure = {}
    for op in ops:
        loc = f"op {op['op_id']} ({op['name']})"
        if op["name"] == "measure":
            for a in op["targets"]:
                first_measure.setdefault(a, op["start_us"])
        elif op["name"] != "idle":
            for a in op["targets"]:
                if a in first_measure and backend != "GT":
                    ctx.report("mid_circuit_measure_on_ps", f"atom {a} is acted on after its measurement ({loc})", loc, layer="B")
    for op in ops:
        loc = f"op {op['op_id']} ({op['name']})"
        ideal, meas = _op_steps(op, backend, ctx, loc)
        chans = [s for ch in op["noise"] for s in _channel_steps(ch, backend, ctx, loc)]
        if op["name"] == "measure":      # imaging loss and readout flip act BEFORE the Z measurement (04 spec, sec 5)
            steps += chans + meas
            meas_atoms += op["targets"]
            meas_slots += [op["measure_slot"]] * len(op["targets"]) if "measure_slot" in op else op["targets"]
        else:                            # noise acts AFTER the ideal op
            steps += ideal + chans

    has_loss = any(s[0] in DEPARTURES for s in steps)
    nonclifford = any(s[0] in ("rx", "ry", "rz", "r") and _stim_gate(s) is None for s in steps)
    mode = cfg.emit_mode
    if backend != "GT":
        mode = "python_api"
    elif mode == "auto":
        mode = "python_api" if (has_loss or nonclifford) else "stim_text"
    text = None
    n_run = n
    if mode in ("stim_text", "stim_extended") and any(s[0] == "readout_flip" for s in steps):
        ctx.report("asymmetric_readout_in_stim", "the two readout flip directions differ; Stim text has one X_ERROR", layer="B")
    if mode == "stim_extended":
        if cfg.leak_visible:
            ctx.report("leak_visible_in_stim", "a leaked atom reads its pinned bit in Stim text", layer="B")
        if nonclifford:
            ctx.report("rotation_in_stim_text", "rotation angle is not a multiple of pi/2", layer="B")
        lengths = {len(s[2]["p"]) for s in steps if s[0] == "correlated_leak_loss_channel"}
        if lengths & {17, 20}:
            ctx.report("state_dependent_in_stim", "the departures' dependence on the qubit state has no Stim-text form", layer="B")
        if lengths & {14, 20}:
            ctx.report("lone_pauli_in_stim", "the Pauli error of a live atom whose partner is gone has no Stim-text form", layer="B")
        if not cfg.native_tags and any(s[0] == "correlated_leak_loss_channel" for s in steps):
            ctx.report("joint_leak_loss_in_stim", "correlated_leak_loss has no Stim-text form")
        text, n_run = _stim_text_extended(steps, n, cfg.native_tags, cfg.repump)
    if mode == "stim_text":
        if nonclifford:
            ctx.report("rotation_in_stim_text", "rotation angle is not a multiple of pi/2, Stim text has no rotations",
                       layer="B")
        if has_loss:
            ctx.report("loss_in_stim_text", "loss and leakage channels cannot be written as Stim text", layer="B")
            steps = [s for s in steps if s[0] not in DEPARTURES]
        text = _stim_text(steps, n)
    return Lowered(backend, mode, n_run, steps, meas_slots, meas_atoms, ctx.diags, text, cfg)


def lower_feed_forward(statement: dict, backend: str, emit_mode: str = "python_api", cfg: Config | None = None):
    """Statement-level check for a ProgramDocument `feed_forward` statement (condition `rec[-k]` or `lost(q)`).
    Only GT with emit_mode python_api can run it; every other target raises (no reduction exists)."""
    ctx = _Ctx(cfg or Config())
    if backend != "GT":
        ctx.report("feed_forward_on_ps", f"condition {statement.get('condition')} on {backend}", layer="B")
    if emit_mode == "stim_text":
        ctx.report("feed_forward_in_stim_text", f"condition {statement.get('condition')}: `CX rec[-1] q` is rejected by the parser",
                   layer="B")
    return [("feed_forward", tuple(statement["targets"]), {"name": statement["name"], "condition": statement["condition"]})]


# ----------------------------------------------------------------------------------------------- Stim text
def _stim_gate(step):
    m, q, kw = step
    if m in ("rx", "ry", "rz"):
        return _clifford_name(m, kw["theta"])
    if m == "r":
        phi, th = q[1], q[2]
        kphi = phi / HALF_PI
        if abs(kphi - round(kphi)) > 1e-9:
            return None
        phi_k = int(round(kphi)) % 4
        g = {0: "rx", 1: "ry", 2: "rx", 3: "ry"}[phi_k]
        th = th if phi_k in (0, 1) else -th
        return _clifford_name(g, th)
    return None


def _stim_text(steps, n):
    L = [f"QUBIT_COORDS({i}) {i}" for i in range(0)]  # none needed
    for s in steps:
        m, q, kw = s
        if m in ("rx", "ry", "rz", "r"):
            g = _stim_gate(s)
            if g:
                L.append(f"{g} {q[0]}")
        elif m in _CLIFFORD_1Q:
            L.append(f"{m.upper()} {q[0]}")
        elif m == "cz":
            L.append(f"CZ {q[0]} {q[1]}")
        elif m == "pauli_error":
            L.append("PAULI_CHANNEL_1(" + ",".join(repr(float(x)) for x in kw["p"]) + f") {q[0]}")
        elif m == "two_qubit_pauli_error":
            L.append("PAULI_CHANNEL_2(" + ",".join(repr(float(x)) for x in kw["p"]) + f") {q[0]} {q[1]}")
        elif m == "x_error":
            L.append(f"X_ERROR({float(kw['p'])!r}) {q[0]}")
        elif m == "readout_flip":
            L.append(f"X_ERROR({0.5 * (float(kw['p01']) + float(kw['p10']))!r}) {q[0]}")
        elif m == "reset":
            L.append(f"R {q[0]}")
        elif m == "measure":
            L.append(f"M {q[0]}")
        else:
            raise AssertionError(f"step {m} has no Stim text form")
    return "\n".join(L)


def _marginals(p: list) -> tuple[list, list]:
    """[leak, lose] of the first target, then of the second, from a `correlated_leak_loss` table when both atoms are in the
    qubit (cells qk ql kq kk kl lq lk ll: first letter the first target's fate, k leaks, l is lost)."""
    qk, ql, kq, kk, kl, lq, lk, ll = p[:8]
    return [kq + kk + kl, lq + lk + ll], [qk + kk + lk, ql + kl + ll]


def _stim_text_extended(steps, n, native=False, repump=True):
    """Stim text in PPVM's extended dialect (`I_ERROR[loss]`, `[correlated_loss]`, `[leakage]`) for the fast sampler.
    Returns (text, qubits). The dialect has no repump, so a reset gives the atom a fresh tableau qubit in |0> and the
    old one is never touched again, which is the partial trace a reset is. A lost atom must stay lost, so the new qubit
    copies the loss: `correlated_loss(0, 0, 1)` on (old, new) loses the new one only when the old one is lost (a live or
    leaked old atom takes the both-present branch, which has p0 = p1 = 0). A `correlated_leak_loss` becomes independent
    leak and loss per atom with the table's marginals."""
    cur = list(range(n))
    nxt = n
    L = []
    f = lambda x: repr(float(x))
    for s in steps:
        m, q, kw = s
        a = cur[q[0]] if q else None
        if m in ("rx", "ry", "rz", "r"):
            g = _stim_gate(s)
            if g:
                L.append(f"{g} {a}")
        elif m in _CLIFFORD_1Q:
            L.append(f"{m.upper()} {a}")
        elif m == "cz":
            L.append(f"CZ {a} {cur[q[1]]}")
        elif m == "pauli_error":
            L.append("PAULI_CHANNEL_1(" + ",".join(f(x) for x in kw["p"]) + f") {a}")
        elif m == "two_qubit_pauli_error":
            L.append("PAULI_CHANNEL_2(" + ",".join(f(x) for x in kw["p"]) + f") {a} {cur[q[1]]}")
        elif m == "x_error":
            L.append(f"X_ERROR({f(kw['p'])}) {a}")
        elif m == "readout_flip":
            L.append(f"X_ERROR({f(0.5 * (kw['p01'] + kw['p10']))}) {a}")
        elif m == "loss_channel":
            L.append(f"I_ERROR[loss]({f(q[1])}) {a}")
        elif m == "correlated_loss_channel":
            L.append("I_ERROR[correlated_loss](" + ",".join(f(x) for x in q[2]) + f") {a} {cur[q[1]]}")
        elif m == "leak_channel":
            L.append(f"I_ERROR[leakage]({f(kw['p'] * (1 - kw['p_one']))},{f(kw['p'] * kw['p_one'])}) {a}")
        elif m == "correlated_leak_loss_channel" and native:
            p = kw["p"]
            L.append("I_ERROR[leak_loss_joint](" + ",".join(f(x) for x in [*p[:8], p[8], p[9], p[8], p[9], p[10]])
                     + f") {a} {cur[q[1]]}")
        elif m == "correlated_leak_loss_channel":
            b = cur[q[1]]
            p = kw["p"]
            for x, (leak, lose) in zip((a, b), _marginals(p)):
                L.append(f"I_ERROR[loss]({f(lose)}) {x}")
                L.append(f"I_ERROR[leakage]({f(leak * (1 - p[10]))},{f(leak * p[10])}) {x}")
        elif m == "reset" and not repump:
            L.append(f"R {a}")
        elif m == "reset" and native:
            L.append(f"I_ERROR[reset_leakage] {a}")
            L.append(f"R {a}")
        elif m == "reset":
            L.append(f"I_ERROR[correlated_loss](0,0,1) {a} {nxt}")
            cur[q[0]] = nxt
            nxt += 1
        elif m == "measure":
            L.append(f"M {a}")
        else:
            raise AssertionError(f"step {m} has no extended Stim text form")
    return "\n".join(L), nxt


# ----------------------------------------------------------------------------------------------- run
def _apply(obj, step):
    m, q, kw = step
    getattr(obj, m)(*q, **kw)


def shot_seeds(seed: int, shots: int) -> np.ndarray:
    """Per-shot seeds drawn from numpy's SeedSequence, so calls with nearby `seed` values share no streams (the earlier
    scheme, `seed + i`, made two calls with seeds s and s + 1 reuse all but one shot's stream)."""
    return np.random.SeedSequence(seed).generate_state(shots, dtype=np.uint64)


_FORK_STREAM = 2                                # `run_gt_api`'s leakage draws are stream 1 of a shot's seed


class _Leaks:
    """Leaked atoms of one shot. PPVM has one kind of missing atom, so a leaked atom is a lost one in the tableau (later
    gates skip it, so its CZ partners see no blockade) that this class remembers: a reset returns it to the qubit
    (`reset_loss_channel`, then the reset), a later loss makes it lost for good, and its measurement gives 1 with the
    probability its leak channel carried instead of LOST (LOST with `visible`, an ideal leakage detector). With a `log`
    list, each leak is appended as (atom, measurements before it, measurements before its end, "reset" | "loss" |
    "end"). `shot_seed` is the shot's entry of `shot_seeds`, which `_fork` seeds its copies from."""

    def __init__(self, t, rng, shot_seed, log=None, visible=False, repump=True):
        self.t, self.rng, self.one, self.flip = t, rng, {}, {}
        self.log, self.visible, self.start, self.c, self.repump = log, visible, {}, 0, repump
        self.shot_seed, self.forks = shot_seed, 0

    def _fork(self):
        """A copy of the tableau with an RNG of its own, seeded from the shot's seed and the number of forks so far. PPVM's
        `fork()` without a seed takes OS entropy, and any random outcome the copy then measures would make the shot depend on
        it. Draws nothing from `rng`, so the other draws of the shot do not move."""
        self.forks += 1
        seed = np.random.SeedSequence([self.shot_seed, _FORK_STREAM, self.forks]).generate_state(1, dtype=np.uint64)[0]
        return self.t.fork(seed=int(seed))

    def leak(self, q, p_one):
        if not self.t.is_lost(q):
            self.t.loss_channel(q, 1.0)
            self.one[q] = p_one
            self.start[q] = self.c

    def _end(self, q, how):
        if self.one.pop(q, None) is None:
            return False
        if self.log is not None:
            self.log.append((q, self.start[q], self.c, how))
        return True

    def lose(self, q):
        self._end(q, "loss")
        self.t.loss_channel(q, 1.0)

    def lose_leaked(self, q, p):
        """A loss channel with probability p on a leaked atom (already lost in the tableau)."""
        if self.rng.random() < p:
            self._end(q, "loss")

    def reset(self, q):
        if self.repump and self._end(q, "reset"):
            self.t.reset_loss_channel(q)

    def finish(self):
        for q in list(self.one):
            self._end(q, "end")

    def arm_flip(self, q, p01, p10):
        """The `readout_flip` step: the next measurement of q reports the other bit with p01 from 0 and p10 from 1."""
        self.flip[q] = (p01, p10)

    def measure(self, q) -> int:
        self.c += 1
        flip = self.flip.pop(q, None)
        if q in self.one:                      # a leaked atom is outside the qubit: the X does nothing
            return 2 if self.visible else int(self.rng.random() < self.one[q])
        o = int(self.t.measure(q))
        if flip is not None and o in (0, 1) and self.rng.random() < flip[o]:
            self.t.x(q)                        # the flip is an X before the measurement: the atom is left in the state it reports
            o ^= 1
        return o

    def pair(self, a, b, p, u):
        """`correlated_leak_loss` with uniform draw u: joint outcome of both atoms when both are in the qubit, the
        `p_out_alone` outcome of one atom when its partner is already gone (lost or leaked)."""
        gone_a, gone_b = self.t.is_lost(a), self.t.is_lost(b)
        if gone_a and gone_b:
            return
        n = len(p)
        if n in (14, 20) and gone_a != gone_b:              # p[n - 3:] is `p_lone_pauli`; a Clifford gate on the live atom, only in these rare shots
            self._lone_pauli(b if gone_a else a, p[n - 3:])
        if n in (17, 20):
            return self._pair_state_dependent(a, b, p, u, gone_a, gone_b)
        if gone_a or gone_b:
            cells, atoms = [(1,), (2,)], [b if gone_a else a]
            probs = p[8:10]
        else:
            cells, atoms, probs = _JOINT, [a, b], p[:8]
        acc = 0.0
        for cell, pr in zip(cells, probs):
            acc += pr
            if u < acc:
                for q, c in zip(atoms, cell):
                    if c == 1:
                        self.leak(q, p[10])
                    elif c == 2:
                        self.lose(q)
                return


    def _lone_pauli(self, live, p3):
        """The Pauli error of a live atom whose CZ partner is gone: X, Y or Z with the probabilities p3, drawn here (a stabilizer
        operation, so the tableau does not branch)."""
        r = self.rng.random()
        if r < p3[0]:
            self.t.x(live)
        elif r < p3[0] + p3[1]:
            self.t.y(live)
        elif r < sum(p3):
            self.t.z(live)

    def _pair_state_dependent(self, a, b, p, u, gone_a, gone_b):
        """`pair` when the departures depend on the qubit state (`p_depart_shape`, p[11:17]). The event is drawn with the
        largest probability it can have, `c * max(scale)`, from the same uniform u as before, which costs nothing when it does
        not fire. When it does (a rare shot), a forked copy of the tableau is measured in Z on the atom or atoms that leave to get their
        state, and the event is accepted with probability `scale / max(scale)`, the scale averaged over the populations of an atom
        that stays (read, not measured, so its coherence is kept). If accepted the copy replaces the tableau, so the leaving atoms
        are collapsed in the state the departure came from; if not, the original state is kept untouched. This
        draws the departure with the exact state-dependent probability and the exact state of the atoms given a departure.
        What it leaves out is the survivors' back-action (their tilt toward the less leaky level), which is non-Clifford;
        PPVM's `asymmetric_loss_channel` omits it too."""
        s1, F, fmax, s1max = _state_scales(tuple(p[11:17]))
        if gone_a or gone_b:
            x = b if gone_a else a
            e_leak = p[8] * s1max
            if u >= e_leak + p[9] * s1max:
                return
            f = self._fork()
            i = int(f.measure(x))
            if self.rng.random() * s1max >= s1[i]:
                return
            self.t = f
            self.leak(x, p[10]) if u < e_leak else self.lose(x)
            return
        acc = 0.0
        for k, (cell, c) in enumerate(zip(_JOINT, p[:8])):
            acc += c * fmax[k]
            if u < acc:
                break
        else:
            return
        fa, fb = cell
        f = self._fork()
        if fa and fb:                                                   # both leave: both are collapsed
            i, j = int(f.measure(a)), int(f.measure(b))
            accept = F[k][i][j]
        else:                                                           # one leaves: collapse it, leave the other atom's state alone
            leaving, staying = (a, b) if fa else (b, a)
            x = int(f.measure(leaving))
            word = ["I"] * f.n_qubits
            word[staying] = "Z"
            z = f.expectation("".join(word))                           # the staying atom's populations given the departure
            pop = ((1 + z) / 2, (1 - z) / 2)
            accept = sum(pop[y] * (F[k][x][y] if fa else F[k][y][x]) for y in (0, 1))
        if self.rng.random() * fmax[k] >= accept:
            return
        self.t = f
        for q, fate in zip((a, b), cell):
            if fate == 1:
                self.leak(q, p[10])
            elif fate == 2:
                self.lose(q)


@functools.lru_cache(maxsize=64)
def _state_scales(shape: tuple):
    """From `p_depart_shape`: the lone-atom scale per state, the pair scale F[cell][i][j] of each joint cell (the product of the
    scales of the atoms that leave), and their maxima."""
    w = np.asarray(shape, float)
    s2, s1 = w[:4] / w[:4].mean(), w[4:] / w[4:].mean()
    F = [np.array([[(s2[2 * i + j] if fa else 1.0) * (s2[2 * j + i] if fb else 1.0) for j in (0, 1)] for i in (0, 1)]) for fa, fb in _JOINT]
    return s1, F, [float(m.max()) for m in F], float(s1.max())


_JOINT = [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]     # cells of p_out_joint: 0 qubit, 1 leaked, 2 lost


def _step(t, leaks, s, rng, out, i, c):
    """One step of `run_gt_api`. Returns the measurement count after the step."""
    m, q, kw = s
    if m == "measure":
        out[i, c] = leaks.measure(q[0])
        return c + 1
    if m == "leak_channel":
        if rng.random() < kw["p"]:
            leaks.leak(q[0], kw["p_one"])
    elif m == "readout_flip":
        leaks.arm_flip(q[0], kw["p01"], kw["p10"])
    elif m == "correlated_leak_loss_channel":
        leaks.pair(q[0], q[1], kw["p"], rng.random())
    elif m == "loss_channel" and q[0] in leaks.one:
        leaks.lose_leaked(q[0], q[1])
    else:
        if m == "reset":
            leaks.reset(q[0])
        _apply(t, s)
    return c


def run_gt_api(low: Lowered, shots: int, seed: int = 0, leak_log: list | None = None) -> np.ndarray:
    """One fresh GeneralizedTableau per shot. Returns int array shots x measurements, 0 ZERO, 1 ONE, 2 LOST. A
    `leak_log` list collects every leak of every shot (`_Leaks`). For a given PPVM build one `seed` gives one array, here and in
    `run_gt_presampled` each; the two sample the same distribution but draw differently, so they give different arrays."""
    require_ppvm()
    from ppvm import GeneralizedTableau
    out = np.zeros((shots, len(low.measure_atoms)), dtype=np.int8)
    for i, ss in enumerate(shot_seeds(seed, shots)):
        t = GeneralizedTableau(low.n, min_abs_coeff=low.config.min_abs_coeff, seed=int(ss))
        rng = np.random.default_rng([int(ss), 1])               # leakage draws, a stream apart from the tableau's
        leaks = _Leaks(t, rng, int(ss), leak_log, _visible(low), low.config.repump)
        c = 0
        for s in low.steps:
            c = _step(leaks.t, leaks, s, rng, out, i, c)
        leaks.finish()
    return out


def _visible(low: Lowered) -> bool:
    return bool(low.config and low.config.leak_visible)


_PAULI_GATE = {1: "x", 2: "y", 3: "z"}


def run_gt_presampled(low: Lowered, shots: int, seed: int = 0, leak_log: list | None = None) -> np.ndarray:
    """Same distribution as `run_gt_api`, faster for large programs with sparse noise. The independent channels
    (pauli_error, two_qubit_pauli_error, x_error, loss_channel, leak_channel) are drawn for all shots at once with numpy
    and only the ones that fire are applied, as Pauli gates, certain loss or certain leakage; `correlated_leak_loss`
    gets one uniform draw per shot, resolved against the live state; gates and every other channel (correlated loss,
    whose p2 branch depends on the live loss state) are applied as in `run_gt_api`. Returns shots x measurements
    (0, 1, 2); `leak_log` as in `run_gt_api`. The draws of the leaked atoms (`_Leaks`) share one stream across shots, so which
    numbers a shot gets depends on the shots before it, but not its distribution: every draw is fresh."""
    require_ppvm()
    from ppvm import GeneralizedTableau
    rng = np.random.default_rng(np.random.SeedSequence(seed).generate_state(4))
    two = ["I" + b for b in "XYZ"] + [a + b for a in "XYZ" for b in "IXYZ"]          # IX IY IZ XI XX ... ZZ (15)
    plan = []                                    # per step: None (apply as is) or an array of outcomes per shot
    for m, q, kw in low.steps:
        if m == "pauli_error":
            p = list(kw["p"])
            plan.append(rng.choice(4, size=shots, p=[1 - sum(p)] + p))
        elif m == "two_qubit_pauli_error":
            p = list(kw["p"])
            plan.append(rng.choice(16, size=shots, p=[1 - sum(p)] + p))
        elif m == "x_error":
            plan.append((rng.random(shots) < kw["p"]).astype(np.int8))
        elif m == "loss_channel":
            plan.append((rng.random(shots) < q[1]).astype(np.int8))
        elif m == "leak_channel":
            plan.append((rng.random(shots) < kw["p"]).astype(np.int8))
        elif m == "correlated_leak_loss_channel":
            plan.append(rng.random(shots))
        else:
            plan.append(None)
    out = np.zeros((shots, len(low.measure_atoms)), dtype=np.int8)
    seeds = shot_seeds(seed, shots)
    for i in range(shots):
        t = GeneralizedTableau(low.n, min_abs_coeff=low.config.min_abs_coeff, seed=int(seeds[i]))
        leaks = _Leaks(t, rng, int(seeds[i]), leak_log, _visible(low), low.config.repump)
        c = 0
        for s, drawn in zip(low.steps, plan):
            m, q, kw = s
            if drawn is None:
                if m == "measure":
                    out[i, c] = leaks.measure(q[0])
                    c += 1
                elif m == "readout_flip":
                    leaks.arm_flip(q[0], kw["p01"], kw["p10"])
                else:
                    if m == "reset":
                        leaks.reset(q[0])
                    _apply(t, s)
                continue
            if m == "correlated_leak_loss_channel":
                leaks.pair(q[0], q[1], kw["p"], drawn[i])
                t = leaks.t                                  # a state-dependent departure replaces the tableau by its collapsed copy
                continue
            k = int(drawn[i])
            if not k:
                continue
            if m == "pauli_error":
                getattr(t, _PAULI_GATE[k])(q[0])
            elif m == "two_qubit_pauli_error":
                for a, letter in zip(q, two[k - 1]):
                    if letter != "I":
                        getattr(t, letter.lower())(a)
            elif m == "x_error":
                t.x(q[0])
            elif m == "leak_channel":
                leaks.leak(q[0], kw["p_one"])
            else:
                leaks.lose(q[0])
        leaks.finish()
    return out


def run_gt_stim(low: Lowered, shots: int, seed: int = 0) -> np.ndarray:
    require_ppvm()
    from ppvm import StimProgram, sample_stim
    prog = StimProgram.parse(low.stim_text)
    return np.asarray(sample_stim(prog, n_qubits=low.n, min_abs_coeff=low.config.min_abs_coeff, num_shots=shots,
                                  seed=seed, as_numpy=True)).astype(np.int8)


def run_ps(low: Lowered, observable_atoms: list[int]):
    """Heisenberg evolution of Z_{observable_atoms}. Returns (expectation, truncation_report dict)."""
    require_ppvm()
    from ppvm import LossyPauliSum, PauliSum
    cfg, n = low.config, low.n
    word = "".join("Z" if a in observable_atoms else "I" for a in range(n))
    kw = dict(min_abs_coeff=cfg.min_abs_coeff, max_pauli_weight=cfg.max_pauli_weight or n)
    if cfg.preserve_strings:
        kw["preserve_strings"] = cfg.preserve_strings
    if low.backend == "LPS":
        ps = LossyPauliSum.new(n, word, max_loss_weight=cfg.max_loss_weight or n, **kw)
    else:
        ps = PauliSum.new(n, word, **kw)
    for s in reversed(low.steps):            # REVERSED circuit order; the library applies each op's adjoint
        if s[0] == "measure":
            continue                         # the observable stands for the Z measurement
        _apply(ps, s)
    active = (cfg.min_abs_coeff > 1e-10 or (cfg.max_pauli_weight or n) < n or (cfg.max_loss_weight or n) < n
              or bool(cfg.preserve_strings))   # the PPVM default 1e-10 is not counted as truncation
    rep = dict(n_terms=len(ps.terms) if hasattr(ps, "terms") else len(ps), max_weight_seen=int(ps.current_max_weight())
               if hasattr(ps, "current_max_weight") else 0, biased_low=bool(active))
    return float(ps.overlap_with_zero()), rep


# ----------------------------------------------------------------------------------------------- estimators
def parity_estimate(outcomes: np.ndarray, cols: list[int]):
    """Sampled counterpart of a LossyPauliSum expectation <Z_cols>.

    LossyPauliSum.overlap_with_zero() is the expectation restricted to the all-survived sector: the identity
    is the qubit-subspace identity, so a loss on ANY atom, observed or not, removes weight. The estimator is
        1{no measured atom is LOST} * (-1)^(sum of the bits in `cols`),
    and with cols=[] it is the survival probability of the whole register.
    Mean and standard error over shots are returned. On a PauliSum (no loss) no outcome is 2."""
    alive = (outcomes != 2).all(axis=1)
    bits = outcomes[:, cols].sum(axis=1) % 2 if cols else np.zeros(len(outcomes), dtype=int)
    val = np.where(alive, 1 - 2 * bits, 0).astype(float)
    return float(val.mean()), float(val.std(ddof=1) / math.sqrt(len(val)))
