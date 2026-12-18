# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Stabilizer codes used by L5, as data. Pauli words are over the code's data qubits, in order.

A code lists the operators that are measured (`checks`) and, for each stabilizer, the checks whose product it is. For
a plain stabilizer code each stabilizer is its own check; for a subsystem code such as Bacon-Shor the checks are gauge
operators and each stabilizer is a product of several of them. `css` and `hgp` build codes from parity-check matrices.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import stim


@dataclass(frozen=True)
class CodeSpec:
    name: str
    n: int
    stabilizers: tuple                      # Pauli words over the data qubits
    logical_z: tuple
    logical_x: tuple
    distance: int | None = None
    checks: tuple = ()                      # measured Pauli words; () means the stabilizers themselves
    stabilizer_checks: tuple = ()           # per stabilizer, the indices of the checks whose product it is
    coords: tuple = field(default=())       # (x, y) per data qubit, for drawings and layout hints

    def __post_init__(self):
        if not self.checks:
            object.__setattr__(self, "checks", self.stabilizers)
            object.__setattr__(self, "stabilizer_checks", tuple((i,) for i in range(len(self.stabilizers))))

    @property
    def k(self) -> int:
        return len(self.logical_z)

    def check(self) -> list[str]:
        """Commutation checks of the stabilizer formalism, plus: every check commutes with every stabilizer and logical,
        and each stabilizer is the product of its checks. Returns the failures."""
        ps = lambda w: stim.PauliString(w)
        fails = []
        allops = self.stabilizers + self.logical_z + self.logical_x
        for s in self.stabilizers:
            fails += [f"{s} anticommutes with {o}" for o in allops if not ps(s).commutes(ps(o))]
        for i, z in enumerate(self.logical_z):
            for j, x in enumerate(self.logical_x):
                if ps(z).commutes(ps(x)) == (i == j):
                    fails.append(f"logical pair Z{i}={z}, X{j}={x} has the wrong commutation")
        for group in (self.logical_z, self.logical_x):
            fails += [f"{a} anticommutes with {b}" for a in group for b in group if not ps(a).commutes(ps(b))]
        if self.checks != self.stabilizers:
            for g in self.checks:
                fails += [f"check {g} anticommutes with {o}" for o in allops if not ps(g).commutes(ps(o))]
        if len(self.stabilizer_checks) != len(self.stabilizers):
            fails.append("stabilizer_checks does not have one entry per stabilizer")
        for s, idx in zip(self.stabilizers, self.stabilizer_checks):
            prod = stim.PauliString(self.n)
            for i in idx:
                prod *= ps(self.checks[i])
            if prod != ps(s):          # also catches a sign: the product of checks must be the stabilizer itself
                fails.append(f"stabilizer {s} is not the product of checks {list(idx)}")
        return fails


StabilizerCode = CodeSpec                    # earlier name


# ------------------------------------------------------------------ GF(2) helpers and CSS constructions
def _rref(m: np.ndarray) -> tuple[np.ndarray, list[int]]:
    m = (np.array(m, dtype=np.uint8) % 2).copy()
    piv, r = [], 0
    for c in range(m.shape[1]):
        rows = np.nonzero(m[r:, c])[0]
        if not len(rows):
            continue
        p = r + rows[0]
        m[[r, p]] = m[[p, r]]
        for i in np.nonzero(m[:, c])[0]:
            if i != r:
                m[i] ^= m[r]
        piv.append(c)
        r += 1
        if r == m.shape[0]:
            break
    return m[:r], piv


def rank(m: np.ndarray) -> int:
    return len(_rref(m)[1]) if np.size(m) else 0


def nullspace(m: np.ndarray) -> np.ndarray:
    """Basis of {v : m v = 0} over GF(2), one vector per row."""
    m = np.atleast_2d(np.array(m, dtype=np.uint8))
    r, piv = _rref(m)
    free = [c for c in range(m.shape[1]) if c not in piv]
    out = np.zeros((len(free), m.shape[1]), dtype=np.uint8)
    for k, f in enumerate(free):
        out[k, f] = 1
        for row, p in zip(r, piv):
            out[k, p] = row[f]
    return out


def _independent_of(rows: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Rows of `rows` that extend the span of `base`, greedily."""
    keep, cur = [], np.array(base, dtype=np.uint8).reshape(-1, rows.shape[1])
    for v in rows:
        trial = np.vstack([cur, v])
        if rank(trial) > rank(cur):
            keep.append(v)
            cur = trial
    return np.array(keep, dtype=np.uint8).reshape(-1, rows.shape[1])


def css_logicals(hx: np.ndarray, hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Paired logical operators of the CSS code (X checks hx, Z checks hz): lz[i] . lx[j] = delta_ij (mod 2)."""
    lz = _independent_of(nullspace(hx), hz)          # Z logicals commute with the X checks, outside the Z-check span
    lx = _independent_of(nullspace(hz), hx)
    lz, lx = lz.astype(np.int64), lx.astype(np.int64)
    for i in range(len(lz)):                         # symplectic Gram-Schmidt
        j = next(j for j in range(i, len(lx)) if (lz[i] @ lx[j]) % 2)
        lx[[i, j]] = lx[[j, i]]
        for k in range(len(lx)):
            if k != i and (lz[i] @ lx[k]) % 2:
                lx[k] ^= lx[i]
        for k in range(len(lz)):
            if k != i and (lz[k] @ lx[i]) % 2:
                lz[k] ^= lz[i]
    return lz.astype(np.uint8), lx.astype(np.uint8)


def _word(pauli: str, row) -> str:
    return "".join(pauli if b else "I" for b in row)


def css(name: str, hx, hz, distance: int | None = None, lz=None, lx=None, coords: tuple = ()) -> CodeSpec:
    """CSS code from its X- and Z-check matrices; logicals are computed (or given, one operator per row)."""
    hx, hz = np.atleast_2d(np.asarray(hx, dtype=np.uint8)), np.atleast_2d(np.asarray(hz, dtype=np.uint8))
    if lz is None or lx is None:
        lz, lx = css_logicals(hx, hz)
    return CodeSpec(name, hx.shape[1], tuple(_word("X", r) for r in hx) + tuple(_word("Z", r) for r in hz),
                    logical_z=tuple(_word("Z", r) for r in np.atleast_2d(lz)), logical_x=tuple(_word("X", r) for r in np.atleast_2d(lx)),
                    distance=distance, coords=coords)


def hgp(name: str, h1, h2, distance: int | None = None) -> CodeSpec:
    """Hypergraph product of two classical parity-check matrices (Tillich-Zemor): hx = [h1 x I, I x h2^T],
    hz = [I x h2, h1^T x I]."""
    h1, h2 = np.asarray(h1, dtype=np.uint8), np.asarray(h2, dtype=np.uint8)
    (m1, n1), (m2, n2) = h1.shape, h2.shape
    hx = np.hstack([np.kron(h1, np.eye(n2, dtype=np.uint8)), np.kron(np.eye(m1, dtype=np.uint8), h2.T)]) % 2
    hz = np.hstack([np.kron(np.eye(n1, dtype=np.uint8), h2), np.kron(h1.T, np.eye(m2, dtype=np.uint8))]) % 2
    return css(name, hx, hz, distance)


def hamming(r: int = 3) -> np.ndarray:
    """Parity-check matrix of the [2^r - 1, 2^r - 1 - r, 3] Hamming code (column j is j + 1 in binary)."""
    n = 2 ** r - 1
    return np.array([[(j + 1) >> i & 1 for j in range(n)] for i in range(r)], dtype=np.uint8)


def repetition(n: int) -> np.ndarray:
    return np.array([[1 if j in (i, i + 1) else 0 for j in range(n)] for i in range(n - 1)], dtype=np.uint8)


# ------------------------------------------------------------------ codes
CSS_4_2_2 = CodeSpec("css_4_2_2", 4, ("XXXX", "ZZZZ"), logical_z=("ZZII", "ZIZI"), logical_x=("XIXI", "XXII"), distance=2,
                     coords=((0, 0), (1, 0), (0, 1), (1, 1)))

FIVE_QUBIT = CodeSpec("five_qubit", 5, ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"), logical_z=("ZZZZZ",), logical_x=("XXXXX",),
                      distance=3, coords=tuple((round(float(np.cos(2 * np.pi * k / 5)), 6), round(float(np.sin(2 * np.pi * k / 5)), 6))
                                                for k in range(5)))   # rounded: cos and sin differ in the last bit across platforms


def steane() -> CodeSpec:
    h = hamming(3)
    return css("steane", h, h, distance=3)


# ------------------------------------------------------------------ surface codes, with their coupling slots
def rotated_surface_checks(d: int) -> list[tuple[str, list]]:
    """Checks of the rotated surface code of distance d on a d x d grid of data, q(x, y) = d y + x, y up: one per
    plaquette with lower-left corner (i, j), i, j = -1..d-1, as (Pauli, [NW, NE, SW, SE] data or None off the grid).
    X on (i + j) even, Z on odd; weight-2 plaquettes only on the X boundaries (bottom and top) and the Z boundaries
    (left and right). X checks first."""
    q = lambda x, y: d * y + x if 0 <= x < d and 0 <= y < d else None
    out = []
    for pauli in "XZ":
        for j in range(-1, d):
            for i in range(-1, d):
                if ((i + j) % 2 == 0) != (pauli == "X"):
                    continue
                slots = [q(i, j + 1), q(i + 1, j + 1), q(i, j), q(i + 1, j)]
                w = sum(x is not None for x in slots)
                edge = j in (-1, d - 1) if pauli == "X" else i in (-1, d - 1)
                if w == 4 or (w == 2 and edge):
                    out.append((pauli, slots))
    return out


def unrotated_surface_checks(d: int) -> list[tuple[str, list]]:
    """Checks of the unrotated (planar) surface code of distance d: sites (x, y) of a (2d-1) x (2d-1) grid, data on
    x + y even (indexed row by row), X checks on (odd, even), Z checks on (even, odd), as (Pauli, [N, E, S, W] data or
    None). The same code as hgp(repetition(d), repetition(d)). X checks first."""
    m = 2 * d - 1
    data = {(x, y): k for k, (y, x) in enumerate((y, x) for y in range(m) for x in range(m) if (x + y) % 2 == 0)}
    out = []
    for pauli, par in (("X", 1), ("Z", 0)):
        for y in range(m):
            for x in range(m):
                if (x + y) % 2 == 1 and x % 2 == par:
                    out.append((pauli, [data.get(p) for p in ((x, y + 1), (x + 1, y), (x, y - 1), (x - 1, y))]))
    return out


def _surface(name: str, n: int, d: int, checks: list, coords: tuple) -> CodeSpec:
    """CSS code from (Pauli, slots) checks, with straight-line logicals: rows and columns of `coords`."""
    h = {p: np.array([[1 if k in s else 0 for k in range(n)] for pp, s in checks if pp == p], np.uint8) for p in "XZ"}
    lines = [[k for k, c in enumerate(coords) if c[axis] == v] for axis in (0, 1) for v in sorted({c[axis] for c in coords})]
    vec = lambda line: np.array([1 if k in line else 0 for k in range(n)], np.uint8)
    lz = next(vec(L) for L in lines if not (h["X"] @ vec(L) % 2).any() and len(L) == d and rank(np.vstack([h["Z"], vec(L)])) > rank(h["Z"]))
    lx = next(vec(L) for L in lines if not (h["Z"] @ vec(L) % 2).any() and len(L) == d and lz @ vec(L) % 2)
    return css(name, h["X"], h["Z"], distance=d, lz=lz, lx=lx, coords=coords)


def rotated_surface(d: int = 3) -> CodeSpec:
    """[[d^2, 1, d]] rotated surface code (`rotated_surface_checks`); logicals: a column of Z, a row of X (or the
    transposes, whichever commute)."""
    return _surface("rotated_surface", d * d, d, rotated_surface_checks(d), tuple((k % d, k // d) for k in range(d * d)))


def unrotated_surface(d: int = 3) -> CodeSpec:
    """[[d^2 + (d-1)^2, 1, d]] unrotated surface code (`unrotated_surface_checks`); logicals along a boundary row and
    column."""
    m = 2 * d - 1
    coords = tuple((x, y) for y in range(m) for x in range(m) if (x + y) % 2 == 0)
    return _surface("unrotated_surface", len(coords), d, unrotated_surface_checks(d), coords)


def bacon_shor(L: int = 4) -> CodeSpec:
    """[[L^2, 1, L]] Bacon-Shor code on an L x L grid, data q(r, c) = L r + c. Checks: X gauges X_{r,c} X_{r+1,c}
    (index L r + c), then Z gauges Z_{r,c} Z_{r,c+1} (index L(L-1) + (L-1) r + c). Stabilizers: X on rows r, r+1 (the
    row-r X gauges), then Z on columns c, c+1 (the column-c Z gauges). Logicals: Z on column 0, X on row 0."""
    q = lambda r, c: L * r + c
    word = lambda p, qs: "".join(p if i in set(qs) else "I" for i in range(L * L))
    xg = [(q(r, c), q(r + 1, c)) for r in range(L - 1) for c in range(L)]
    zg = [(q(r, c), q(r, c + 1)) for r in range(L) for c in range(L - 1)]
    xs = [[L * r + c for c in range(L)] for r in range(L - 1)]
    zs = [[len(xg) + (L - 1) * r + c for r in range(L)] for c in range(L - 1)]
    checks = tuple(word("X", g) for g in xg) + tuple(word("Z", g) for g in zg)
    stabs = tuple(word("X", [x for i in s for x in xg[i]]) for s in xs) + \
        tuple(word("Z", [x for i in s for x in zg[i - len(xg)]]) for s in zs)
    return CodeSpec("bacon_shor", L * L, stabs, logical_z=(word("Z", [q(r, 0) for r in range(L)]),),
                    logical_x=(word("X", [q(0, c) for c in range(L)]),), distance=L, checks=checks,
                    stabilizer_checks=tuple(tuple(s) for s in xs + zs), coords=tuple((c, r) for r in range(L) for c in range(L)))
