# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Rydberg light outside the lit zone: how much it costs an atom that is not in a CZ, and a memory experiment, for the
default profile (Evered et al. 2023 gate parameters) in L3's zoned layout. Nothing here is in the compiled programs;
it sizes a gap (docs/gaps.md, "Zoned layout with single-zone gate parameters").

Run: python -m scripts.halo_check [shots]        (needs PPVM for the five_qubit rows; default 100000 shots)
Writes design/halo_check.json.

Model of a halo atom. Both Rydberg beams are SLM top-hats (Evered 2023), so an atom at intensity fraction h of the lit
zone has Omega_eff = h Omega and its intermediate-state scattering scaled by h. The laser is resonant for lit atoms,
light shift included, so the halo atom misses (1 - h) of the differential light shift LS: its detuning is the pulse's
own plus or minus 2 pi LS (1 - h) (the sign is not tracked; both are reported). Its map is the CZ pulse on a lone
atom (`full_dm._lindblad_lone`) with its own best Z correction; Rydberg population left at the end counts as loss.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import math
import sys
from collections import defaultdict

import numpy as np

from oraql.lab import full_dm as FD
from oraql.paths import DESIGN
from oraql.physical import physical as ph
from oraql.testing import sweep as SW
from oraql.testing.studies import STUDIES

HS = (1e-3, 1e-2, 3e-2, 0.1)
LS_BLUVSTEIN_MHZ = 20.0      # "the ~20 MHz 1013 light shift detuning", Bluvstein et al. 2023 (arXiv:2312.03982), Methods
TAIL_BLUVSTEIN = 0.1         # "the tail of the tophat Rydberg excitation beams is only suppressed to ~0.1x intensity", ibid.
PAULI = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])]


def _zsup(a):
    U = np.diag([np.exp(-0.5j * a), np.exp(0.5j * a)])
    return np.kron(U, U.conj())


def _ptm(S):
    return np.array([[0.5 * np.trace(P @ (S @ Q.reshape(-1)).reshape(2, 2)).real for Q in PAULI] for P in PAULI])


def light_shift_mhz(pr) -> float:
    """Differential light shift of the two-photon resonance in the lit zone, (Omega_upper^2 - Omega_lower^2) / (4 Delta), MHz:
    leading order for Omega << Delta (Jiang et al. 2023, Eq. 135), its sign not tracked against the sign of Delta."""
    om = lambda name: 2 * math.pi * pr.get(name)
    return (om("rabi_upper_mhz") ** 2 - om("rabi_lower_mhz") ** 2) / (4.0 * (om("intermediate_detuning_ghz") * 1e3)) / (2 * math.pi)


def halo_channel(pr, h: float, ls_mhz: float, sign: int) -> dict:
    """Pauli probabilities (x, y, z) and departure of a halo atom during one CZ pulse."""
    pr2 = pr.replace(rabi_lower_mhz=pr.get("rabi_lower_mhz") * math.sqrt(h), rabi_upper_mhz=pr.get("rabi_upper_mhz") * math.sqrt(h))
    segs = tuple((d, om, phi, D + sign * 2 * math.pi * ls_mhz * (1 - h)) for d, om, phi, D in FD.cz_segments(None, pr))
    S = FD._lindblad_lone(h - 1.0, True, pr2, segs)
    grid = np.linspace(-math.pi, math.pi, 1441)
    best = grid[int(np.argmax([np.trace(_zsup(p) @ S).real for p in grid]))]
    R = _ptm(_zsup(best) @ S)
    surv = R[0, 0]
    Rn = R / surv
    p = [(1 + Rn[1, 1] - Rn[2, 2] - Rn[3, 3]) / 4, (1 - Rn[1, 1] + Rn[2, 2] - Rn[3, 3]) / 4, (1 - Rn[1, 1] - Rn[2, 2] + Rn[3, 3]) / 4]
    return dict(h=h, light_shift_mhz=ls_mhz, sign=sign, pauli=[max(float(v), 0.0) for v in p], departure=max(float(1 - surv), 0.0))


def worse(pr, h, ls):
    return max((halo_channel(pr, h, ls, s) for s in ((1,) if ls == 0 else (1, -1))), key=lambda c: c["departure"])


def with_halo(prog: dict, ch: dict) -> dict:
    """Every atom that is neither a target nor a spectator of a CZ layer (CZ ops sharing a start) gets the halo channel
    on the layer's first CZ, as zone spectators get theirs."""
    prog = copy.deepcopy(prog)
    layers = defaultdict(list)
    for o in prog["ops"]:
        if o["name"] == "cz":
            layers[o["start_us"]].append(o)
    for ops in layers.values():
        lit = {a for o in ops for a in list(o["targets"]) + list(o.get("spectators") or [])}
        ops[0]["noise"] += [c for a in range(prog["n_atoms"]) if a not in lit
                            for c in (dict(kind="pauli1", targets=[a], p=ch["pauli"]), dict(kind="loss", targets=[a], p=[ch["departure"]]))]
    return prog


def main(shots: int = 100_000) -> int:
    pr = ph.resolve(None)
    ls = light_shift_mhz(pr)
    single = [halo_channel(pr, h, x, s) for h in HS for x in (0.0, ls, LS_BLUVSTEIN_MHZ) for s in ((1,) if x == 0 else (1, -1))]
    for c in single:
        print(f"h={c['h']:6.0e} LS={c['light_shift_mhz']:6.2f} MHz sign {c['sign']:+d}: departure {c['departure']:.3e}, Pauli {sum(c['pauli']):.3e}")
    circuits = []
    for code, pt in (("css_4_2_2", SW.Point("A", 1, "z", True, True)), ("css_4_2_2", SW.Point("A", 1, "x", True, True))):
        rec, e, prog = SW.build(pt)
        base = FD.simulate(prog, e["circuit"], record=rec, positions=e["positions"], noise="twirled")
        for h in (0.0,) + HS:
            for x in (0.0, ls):
                if h == 0 and x:
                    continue
                res = base if h == 0 else FD.simulate(with_halo(prog, worse(pr, h, x)), e["circuit"], record=rec, positions=e["positions"], noise="twirled")
                circuits.append(dict(code=code, method="full_dm twirled (exact)", rounds=pt.rounds, basis=pt.basis, h=h, light_shift_mhz=x,
                                     acceptance=res["acceptance"], logical_error=res["logical_error"]))
                print(f"{code} r={pt.rounds} {pt.basis} h={h:6.0e} LS={x:5.2f}: acceptance {res['acceptance']:.5f}, P_L {res['logical_error']:.4e}")
    from oraql.backend.ppvm_env import require_ppvm
    require_ppvm()
    pt = next(p for p in STUDIES["five_qubit"].points(4 * shots) if p.loss and p.verify and p.basis == "z")
    pt = dataclasses.replace(pt, shots=shots, bare=False)
    rec, e, prog = SW.build(pt)
    for h in (0.0, 1e-2, 3e-2):
        r = SW.sample(pt, prog if h == 0 else with_halo(prog, worse(pr, h, ls)), e["circuit"], SW.spec_of(pt))["ppvm_gt_api"]
        circuits.append(dict(code="five_qubit", method="PPVM GT", rounds=pt.rounds, basis=pt.basis, h=h, light_shift_mhz=ls if h else 0.0, shots=shots,
                             logical_error=r["logical_error"], logical_error_se=r["logical_error_se"], shots_with_loss=r["shots_with_loss"]))
        print(f"five_qubit r={pt.rounds} z h={h:6.0e} LS={ls:5.2f}: P_L {r['logical_error']:.4e} +- {r['logical_error_se']:.1e}")
    out = dict(profile=pr.profile_id, light_shift_mhz=ls, bluvstein_2023=dict(light_shift_mhz=LS_BLUVSTEIN_MHZ, tail_intensity=TAIL_BLUVSTEIN,
               source="arXiv:2312.03982, Methods (zone parameter choices)"), single_atom=single, circuits=circuits,
               notes=["both beams SLM top-hats (Evered 2023), so the halo Rabi scale equals the intensity fraction h",
                      "light-shift sign not tracked; circuit rows use the sign with the larger departure",
                      "no halo channel is in any compiled program: this sizes the gap only"])
    (DESIGN / "halo_check.json").write_text(json.dumps(out, indent=1) + "\n")
    print("wrote design/halo_check.json")
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 100_000))
