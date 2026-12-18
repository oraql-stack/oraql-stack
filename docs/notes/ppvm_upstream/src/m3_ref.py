"""Per-shot `track` reference for memory circuits with mid-circuit readout.

Same semantics as src/leak_ref.py (leak/loss collapse the atom and gates skip it; reset repumps a
leaked atom and leaves a lost atom lost; readout of a leaked atom is Bernoulli(2/3), never LOST;
readout of a qubit-space atom is LOST with the readout loss, which also destroys the atom),
extended with ("M", q) measurement ops. `scale` multiplies every probability of the model
(leak, loss, Pauli, readout flip, readout loss).
"""
import numpy as np
import stim
from .leak_model import TrackParams, PAULI2_NAMES, pauli2_default

Q, K, L = 0, 1, 2
_CELL_STATES = [(Q, K), (Q, L), (K, Q), (K, K), (K, L), (L, Q), (L, K), (L, L)]


def scaled_params(scale):
    """All noise scaled: this is the QEC noise scale (the earlier GHZ tests scaled leak and loss only)."""
    return TrackParams(scale=scale, pauli2=pauli2_default() * scale, readout_flip=8.5e-4 * scale)


class Runner:
    def __init__(self, circ, prm, p_one_atom=None):
        self.c = circ; self.prm = prm; self.p_one_atom = p_one_atom or {}
        self.cells = prm.s_cells(); self.cum_cells = np.cumsum(self.cells)
        self.alone = prm.s_alone(); self.p2cum = np.cumsum(prm.pauli2)
        self.leak1 = prm.s_leak1()
        self.nm = sum(1 for o in circ["ops"] if o[0] == "M")

    @staticmethod
    def _gone(sim, st, q, new):
        sim.measure(q); st[q] = new

    @staticmethod
    def _pauli(sim, ch, q):
        if ch == "X": sim.x(q)
        elif ch == "Y": sim.y(q)
        elif ch == "Z": sim.z(q)

    def _draw(self, rng, ptot):
        """One fault location with total event probability ptot. Returns (fired, u) with u uniform
        in [0, ptot) when fired. `self.forced` makes locations before it silent and fires it:
        this is exact conditional sampling of 'at least one fault', with `self.record` logging ptot."""
        idx = self.loc; self.loc += 1
        if self.record is not None:
            self.record.append(ptot)
            return False, 0.0
        if self.forced is None or idx > self.forced:
            u = rng.random()
            return u < ptot, u
        if idx < self.forced:
            return False, 0.0
        return True, rng.random() * ptot

    def shot(self, rng, forced=None, record=None):
        """Returns record codes (0, 1, 2 = LOST) of length nm."""
        c, prm = self.c, self.prm
        self.loc = 0; self.forced = forced; self.record = record
        sim = stim.TableauSimulator(); sim.set_num_qubits(c["n"])
        st = [Q] * c["n"]
        rec = np.empty(self.nm, np.int8); k = 0
        for op in c["ops"]:
            o = op[0]
            if o == "H":
                q = op[1]
                if st[q] == Q:
                    sim.h(q)
                    if self._draw(rng, self.leak1)[0]: self._gone(sim, st, q, K)
            elif o == "RESET":
                q = op[1]
                if st[q] != L:
                    sim.reset(q); st[q] = Q
            elif o == "CZ":
                a, b = op[1], op[2]
                if st[a] == Q and st[b] == Q:
                    sim.cz(a, b)
                    fired, u = self._draw(rng, self.p2cum[-1])
                    if fired:
                        name = PAULI2_NAMES[int(np.searchsorted(self.p2cum, u, side="right"))]
                        self._pauli(sim, name[0], a); self._pauli(sim, name[1], b)
                    fired, u = self._draw(rng, self.cum_cells[-1])
                    if fired:
                        sa, sb = _CELL_STATES[int(np.searchsorted(self.cum_cells, u, side="right"))]
                        if sa != Q: self._gone(sim, st, a, sa)
                        if sb != Q: self._gone(sim, st, b, sb)
                elif st[a] == Q or st[b] == Q:
                    live = a if st[a] == Q else b
                    u = rng.random()
                    if u < self.alone[0]: self._gone(sim, st, live, K)
                    elif u < self.alone.sum(): self._gone(sim, st, live, L)
            elif o == "M":
                q = op[1]
                if st[q] == Q:
                    if self._draw(rng, prm.s_rloss())[0]:
                        rec[k] = 2; st[q] = L          # readout loss destroys the atom
                    else:
                        m = int(sim.measure(q))
                        if self._draw(rng, prm.readout_flip)[0]: m ^= 1
                        rec[k] = m
                elif st[q] == K:
                    rec[k] = int(rng.random() < self.p_one_atom.get(q, prm.p_one))
                else:
                    rec[k] = 2
                k += 1
            else:
                raise ValueError(op)
        return rec

    def sample(self, shots, seed):
        rng = np.random.default_rng(seed)
        out = np.empty((shots, self.nm), np.int8)
        for i in range(shots):
            out[i] = self.shot(rng)
        return out

    def locations(self):
        """Fault-location probabilities of the clean (fault-free) run, in order."""
        rec = []
        self.shot(np.random.default_rng(0), record=rec)
        return np.array(rec)

    def sample_conditional(self, shots, seed):
        """Records for `shots` shots, importance-split exactly: with probability P_none no location fires
        (the fault-free record is returned once, with its multiplicity), otherwise a forced first fault.
        Returns (records of fault shots, n_fault_shots, clean_record)."""
        rng = np.random.default_rng(seed)
        p = self.locations()
        surv = np.concatenate([[1.0], np.cumprod(1 - p)])
        p_none = surv[-1]
        n_fault = int(rng.binomial(shots, 1 - p_none))
        w = surv[:-1] * p; w /= w.sum()
        firsts = rng.choice(len(p), size=n_fault, p=w)
        out = np.empty((n_fault, self.nm), np.int8)
        for i, f in enumerate(firsts):
            out[i] = self.shot(rng, forced=int(f))
        return out, n_fault
