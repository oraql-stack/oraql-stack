"""Twirled Stim route (M3): the rules encoded as Stim text.

Rules (see m3_notes.md for the derivation of what each one drops):
  R1 leak of a data atom (Raman leak, CZ cells k): the atom is depolarized at the leak,
     I/X/Y/Z with probability 1/4 each, and keeps interacting afterwards. No noise suppression.
  R2 leak of an ancilla: flag qubit f_a is flipped with probability 1/2. Before the ancilla is
     measured, CX(f_a -> a) flips the readout, then f_a is reset. No spreading to data.
     The reset of the next round repumps it, so the flip lasts one round.
  R3 readout of a leaked data atom is uniform: this follows from R1 (relative to the true bit).
  R4 loss (CZ cells with l, readout loss): a herald bit, carried by a helper qubit that is measured
     and reset, and declared as a DETECTOR. The shot is discarded if any herald is 1, which is
     exactly what the reference's LOST readout does under both decoders used here.
  CZ Pauli error and readout flip are Pauli channels already.
Option hook=True adds the one error R2 drops that is first order: the collapse of an ancilla that
leaks mid-check applies the check's Pauli (X for XXXX, Z for ZZZZ) to the data already touched, w.p. 1/2.
"""
import itertools
import numpy as np
import stim
from .leak_model import PAULI2_NAMES, pauli2_default, JOINT_CELLS, CELLS


def _chain(outcomes):
    """outcomes: list of (prob, [instruction target strings]) mutually exclusive.
    Returns Stim lines using CORRELATED_ERROR / ELSE_CORRELATED_ERROR."""
    lines, used = [], 0.0
    first = True
    for p, tg in outcomes:
        if p <= 0 or not tg:
            continue
        cond = p / (1 - used)
        name = "CORRELATED_ERROR" if first else "ELSE_CORRELATED_ERROR"
        lines.append(f"{name}({cond:.17g}) {' '.join(tg)}")
        used += p; first = False
    return lines


def _leak_outcomes(role, prob, q, flag, hook_targets, frozen=None):
    """Outcomes (prob, targets) of one atom entering state k with total probability `prob`.
    frozen=(p_data, p_anc): bias-aware variant for a Z-basis memory whose atoms hold 0, a leaked atom
    is stuck at 0 and reads 1 with probability p, so its readout flips with probability p."""
    if frozen is not None:
        return [(prob * (frozen[0] if role == "data" else frozen[1]), [f"X{flag}"])]
    if role == "data":
        return [(prob / 4, [f"{P}{q}"]) for P in "XYZ"]
    out = [(prob / 2, [f"X{flag}"])]
    if hook_targets:
        out = [(prob / 4, [f"X{flag}"]), (prob / 4, hook_targets), (prob / 4, [f"X{flag}"] + hook_targets)]
    return out


def build(circ, scale, hook=False, loss=True, noise=True, frozen=None):
    n = circ["n"]; anc = circ["ancillas"]; xanc = set(circ.get("xanc", []))
    flagged = list(range(n)) if frozen is not None else list(anc)
    fl = {a: n + i for i, a in enumerate(flagged)}
    herald = n + len(flagged)
    p2 = pauli2_default() * scale
    cells = np.array(JOINT_CELLS) * scale
    leak1 = 1.5e-4 * scale; rflip = 8.5e-4 * scale; rloss = 1.0e-3 * scale
    lines = []; nm = 0; heralds = 0; meas_idx = []
    touched = {a: [] for a in anc}

    def role(q): return "anc" if q in anc else "data"

    def hook_t(a):
        if not hook: return None
        P = "X" if a in xanc else "Z"
        return [f"{P}{d}" for d in touched[a]] or None

    def emit_herald():
        nonlocal heralds, nm
        lines.append(f"MR {herald}"); lines.append("DETECTOR rec[-1]"); heralds += 1; nm += 1

    for op in circ["ops"]:
        o = op[0]
        if o == "H":
            q = op[1]; lines.append(f"H {q}")
            if noise:
                outs = _leak_outcomes(role(q), leak1, q, fl.get(q), hook_t(q) if role(q) == "anc" else None, frozen)
                lines += _chain(outs)
        elif o == "RESET":
            q = op[1]; lines.append(f"R {q}")
            if q in touched: touched[q] = []
        elif o == "CZ":
            a, b = op[1], op[2]
            lines.append(f"CZ {a} {b}")
            for x, y in ((a, b), (b, a)):
                if x in touched: touched[x].append(y)
            if noise:
                lines.append("PAULI_CHANNEL_2(" + ",".join(f"{v:.17g}" for v in p2) + f") {a} {b}")
                outcomes = []
                for cell, c in zip(CELLS, cells):
                    sa, sb = cell[0], cell[1]
                    ea = _atom_outcomes(sa, role(a), a, fl.get(a), hook_t(a) if role(a) == "anc" else None, frozen)
                    eb = _atom_outcomes(sb, role(b), b, fl.get(b), hook_t(b) if role(b) == "anc" else None, frozen)
                    outcomes += _combine(c, ea, eb, herald)
                lines += _chain(outcomes)
                if loss and any(("l" in cl) for cl in CELLS):
                    # one herald measurement per CZ; lost atoms flip helper qubit parity once
                    emit_herald()
        elif o == "M":
            q = op[1]
            if noise and loss:
                lines.append(f"CORRELATED_ERROR({rloss:.17g}) X{herald}"); emit_herald()
            if q in fl and noise:
                lines.append(f"CX {fl[q]} {q}"); lines.append(f"R {fl[q]}")
            lines.append(f"M({rflip:.17g}) {q}" if noise else f"M {q}")
            meas_idx.append(nm); nm += 1
        else:
            raise ValueError(op)
    for d in circ["detectors"]:
        lines.append("DETECTOR " + " ".join(f"rec[{meas_idx[i] - nm}]" for i in d))
    lines.append("OBSERVABLE_INCLUDE(0) " + " ".join(f"rec[{meas_idx[i] - nm}]" for i in circ["observable"]))
    return stim.Circuit("\n".join(lines)), heralds


def _atom_outcomes(state, rl, q, flag, hook, frozen=None):
    """Effect on one atom: list of (weight, pauli targets, lost) with weights summing to 1."""
    if state == "q":
        return [(1.0, [], False)]
    if state == "l":
        return [(1.0, [], True)]
    outs = _leak_outcomes(rl, 1.0, q, flag, hook, frozen)
    rest = 1.0 - sum(p for p, _ in outs)
    return [(p, t, False) for p, t in outs] + [(rest, [], False)]


def _merge(targets):
    """Multiply Paulis acting on the same qubit; Stim rejects repeated qubits in one error."""
    prod = {}
    mult = {("X", "X"): None, ("Z", "Z"): None, ("Y", "Y"): None, ("X", "Z"): "Y", ("Z", "X"): "Y",
            ("X", "Y"): "Z", ("Y", "X"): "Z", ("Y", "Z"): "X", ("Z", "Y"): "X"}
    for t in targets:
        P, q = t[0], t[1:]
        if q in prod:
            prod[q] = mult[(prod[q], P)]
            if prod[q] is None: del prod[q]
        else:
            prod[q] = P
    return [f"{P}{q}" for q, P in prod.items()]


def _combine(c, ea, eb, herald):
    out = []
    for wa, ta, la in ea:
        for wb, tb, lb in eb:
            tg = _merge(ta + tb + ([f"X{herald}"] if (la or lb) else []))
            out.append((c * wa * wb, tg))
    return out
