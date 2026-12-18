"""Benchmark circuits (Stim text) for the PPVM fast-path baseline.

Two circuits, each in a loss-free form and a form with loss/leakage:
  * GHZ chain: H 0, CX chain, measure all.
  * Repetition-code memory: distance d, R rounds, CX syndrome extraction,
    MR on ancillas, final M on data.
`with_loss=True` adds PPVM extended-Stim loss/leakage lines after every
two-qubit gate and a loss line on every measured qubit, using the section 3
CZ numbers of the brief (per-atom loss 1.26e-3, leak 4.47e-4).
The same lists of ops drive the Python-API runner (src/baseline_bench.py),
so all back ends run the identical circuit.
"""
P_LOSS_CZ = 1.26e-3 - 4.47e-4   # lost-only part per atom per 2q gate
P_LEAK_CZ = 4.47e-4             # leak (pinned 0/1, 2/3 reads one: here p0=1/3, p1=2/3 split)
P_LOSS_MEAS = 1.0e-3


def ghz_ops(n):
    ops = [("H", (0,))]
    ops += [("CX", (i, i + 1)) for i in range(n - 1)]
    ops += [("M", tuple(range(n)))]
    return ops


def repcode_ops(d, rounds):
    """Data qubits 0..d-1, ancillas d..2d-2."""
    ops = []
    anc = list(range(d, 2 * d - 1))
    for _ in range(rounds):
        for k, a in enumerate(anc):
            ops.append(("CX", (k, a)))
        for k, a in enumerate(anc):
            ops.append(("CX", (k + 1, a)))
        ops.append(("MR", tuple(anc)))
    ops.append(("M", tuple(range(d))))
    return ops


def to_stim(ops, with_loss=False, with_leak=False):
    lines = []
    for name, t in ops:
        lines.append(f"{name} " + " ".join(map(str, t)))
        if name == "CX":
            if with_loss:
                lines.append(f"I_ERROR[loss]({P_LOSS_CZ:.6g}) " + " ".join(map(str, t)))
            if with_leak:
                for q in t:
                    lines.append(f"I_ERROR[leakage]({P_LEAK_CZ/3:.6g}, {2*P_LEAK_CZ/3:.6g}) {q}")
    return "\n".join(lines) + "\n"


def to_stim_vanilla(ops):
    return to_stim(ops, False, False)
