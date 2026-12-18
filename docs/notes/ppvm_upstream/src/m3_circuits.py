"""Native-gate memory circuits for the M3 comparison.

ops: ("H",q) ("CZ",a,b) ("RESET",q) ("M",q)   -- every "M" appends to the measurement record.
Circuit = dict(n, ops, detectors, observable, ancillas, data, cz_order_note)
detectors / observable are lists of measurement-record indices whose parity is the detector /
observable value (0 in a noiseless run).

CX(c->t) is compiled to H(t) CZ(c,t) H(t); consecutive H on the same ancilla cancel.
Only a Z-basis memory is run (state |0...0>, logical Z read at the end).
"""


def _cx_to_anc(ops, data_list, anc):
    """Z-type check: anc measures the parity of data_list (CX data->anc)."""
    ops.append(("H", anc))
    for d in data_list:
        ops.append(("CZ", d, anc))
    ops.append(("H", anc))


def _cx_from_anc(ops, anc, data_list):
    """X-type check: anc in |+> controls X on each data (CX anc->data), then X-basis readout of anc."""
    ops.append(("H", anc))
    for d in data_list:
        ops += [("H", d), ("CZ", anc, d), ("H", d)]
    ops.append(("H", anc))


def code_422(rounds=4, x_order=(0, 1, 2, 3), z_order=(0, 1, 2, 3)):
    """[[4,2,2]]: data 0..3, ancilla 4 (ZZZZ) and 5 (XXXX). Logical Z = Z0 Z1.
    Decoder: postselection (accept only shots with all detectors 0 and no LOST readout)."""
    ops, nm = [], 0
    recZ, recX = [], []
    for r in range(rounds):
        ops.append(("RESET", 4)); _cx_to_anc(ops, z_order, 4); ops.append(("M", 4)); recZ.append(nm); nm += 1
        ops.append(("RESET", 5)); _cx_from_anc(ops, 5, x_order); ops.append(("M", 5)); recX.append(nm); nm += 1
    fin = []
    for d in range(4):
        ops.append(("M", d)); fin.append(nm); nm += 1
    det = [[recZ[0]]] + [[recZ[i], recZ[i - 1]] for i in range(1, rounds)] + [fin + [recZ[-1]]]
    det += [[recX[i], recX[i - 1]] for i in range(1, rounds)]
    return dict(n=6, ops=ops, detectors=det, observable=[fin[0], fin[1]], ancillas=[4, 5], xanc=[5], data=[0, 1, 2, 3],
                name="422")


def code_rep(d=3, rounds=4):
    """Repetition code, data 0..d-1, ancilla d+i checks Z_i Z_{i+1}. Logical Z = Z0. Min-weight matching."""
    ops, nm = [], 0
    rec = [[None] * (d - 1) for _ in range(rounds)]
    for r in range(rounds):
        for i in range(d - 1):
            a = d + i
            ops.append(("RESET", a)); _cx_to_anc(ops, [i, i + 1], a); ops.append(("M", a))
            rec[r][i] = nm; nm += 1
    fin = []
    for q in range(d):
        ops.append(("M", q)); fin.append(nm); nm += 1
    det = [[rec[0][i]] for i in range(d - 1)]
    for r in range(1, rounds):
        det += [[rec[r][i], rec[r - 1][i]] for i in range(d - 1)]
    det += [[rec[-1][i], fin[i], fin[i + 1]] for i in range(d - 1)]
    return dict(n=2 * d - 1, ops=ops, detectors=det, observable=[fin[0]], ancillas=list(range(d, 2 * d - 1)),
                data=list(range(d)), name=f"rep{d}")


def cz_counts(c):
    from collections import Counter
    cnt = Counter()
    for op in c["ops"]:
        if op[0] == "CZ":
            cnt[op[1]] += 1; cnt[op[2]] += 1
    return dict(cnt)
