# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Generic memory experiment of one code block (L5): circuit with detectors and observables, LogicalLowering, contract
documents down to L3, the unencoded baseline, and test-noise helpers.

A `MemorySpec` is a code plus how its checks are measured: a round is a list of steps, each a gadget measuring a group
of checks in parallel. The builder
  1. resets the data in the basis (R for "z", RX for "x"),
  2. runs the steps of every round; after a step, each stabilizer whose checks were all measured in it gets a detector:
     from round 0 if the preparation fixes it (its word has only the preparation's Pauli), round-to-round after that,
  3. reads the data out transversally in the basis, compares each stabilizer made only of that Pauli with its last
     round (final detectors), and includes the logicals of the basis as observables.
Detector coordinates come from `spec.coords(role, round, index)`, role "stab" or "final" (index: the stabilizer),
"gadget" (index: the check) or "logical"; `spec.role_of(coords)` maps them back.

Readout "logical_check" (for codes such as [[5,1,3]], where no stabilizer is fixed by R or RX and no transversal
readout checks the code), with the logical of the basis measured as one more check by `readout_gadget`:
  - preparation checks, after the stabilizers of each of the first `prep_rounds` rounds: the preparation fixes the
    logical, so each outcome is a detector on its own. They catch data errors before the first stabilizer round, which
    no stabilizer can see. One is not enough: a hook fault inside it (the logical times one Z, harmless to the state)
    fires the same detectors as a logical-flipping data error in round 0, so a second check is needed to tell them apart;
  - readout checks, after the stabilizers of each of the last `readout_rounds` rounds: compared with each other round
    to round, never with the preparation (that would make the observable a function of the detectors). The
    observable is the last one. The data are still read out at the end (so that loss shows), and their logical
    parity is compared with the last readout check as a final detector.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Callable

import stim

from oraql.logical.codes import CodeSpec
from oraql.contracts.versions import version
from oraql.logical.gadgets import Builder, support

ROLES = ("stab", "gadget", "final", "logical")


def default_coords(role: str, r: int, i: int) -> list:
    return [r, ROLES.index(role), i]


def default_role_of(coords) -> str:
    return ROLES[int(coords[1])]


@dataclass(frozen=True)
class MemorySpec:
    name: str
    code: CodeSpec
    schedule: tuple                              # ((gadget, (check indices...)), ...) per round, in order
    n_ancilla: int
    coords: Callable = default_coords
    role_of: Callable = default_role_of
    layout: str = "auto"                         # "auto", "fixed" (data atoms in the SLM) or "mobile"
    loss_policy: str = "postselect"
    decoder: str = "auto"                        # "postselect", "matching", "bposd"; auto: by loss_policy
    readout: str = "transversal"                 # or "logical_check": the logical is measured as a check (below)
    readout_rounds: int = 0                      # logical_check: readout checks in the last readout_rounds rounds
    prep_rounds: int = 0                         # logical_check: preparation checks in the first prep_rounds rounds
    readout_gadget: Callable | None = None
    erase_data: str = "touching"                 # decoders.erased_slots data_rule for a lost data atom
    options: dict = field(default_factory=dict)  # the factory arguments, for reports

    @property
    def decoder_name(self) -> str:
        if self.decoder != "auto":
            return self.decoder
        return "postselect" if self.loss_policy == "postselect" else "matching"

    @property
    def data(self) -> list[int]:
        return list(range(self.code.n))

    @property
    def ancillas(self) -> list[int]:
        return list(range(self.code.n, self.code.n + self.n_ancilla))


def memory_circuit(spec: MemorySpec, rounds: int, basis: str = "z") -> stim.Circuit:
    """Noiseless memory circuit with detectors and observables (module docstring)."""
    return memory_circuit_rounds(spec, rounds, basis)[0]


def memory_circuit_rounds(spec: MemorySpec, rounds: int, basis: str = "z") -> tuple[stim.Circuit, list]:
    """`memory_circuit` and the index of the first instruction of each syndrome round in it (for `stim_doc.to_document`'s
    `round` annotations)."""
    if basis not in ("z", "x"):
        raise ValueError(basis)
    code, P = spec.code, basis.upper()
    owner = {}
    for s, idx in enumerate(code.stabilizer_checks):
        steps = {k for k, (_, checks) in enumerate(spec.schedule) for i in idx if i in checks}
        if len(steps) != 1:
            raise ValueError(f"stabilizer {s} of {spec.name}: its checks must all be measured in one step, found {sorted(steps)}")
        owner.setdefault(steps.pop(), []).append(s)
    logical = (code.logical_z if basis == "z" else code.logical_x)
    if spec.readout == "logical_check" and len(logical) != 1:
        raise ValueError("logical_check readout needs one logical qubit")
    b = Builder(spec.coords)
    b.append("R" if basis == "z" else "RX", spec.data)
    b.tick()
    last: dict = {}
    last_logical = None
    starts = []
    for r in range(rounds):
        starts.append(len(b.c))
        for k, (gadget, checks) in enumerate(spec.schedule):
            rec = gadget(b, [(i, code.checks[i]) for i in checks], spec.ancillas, r)
            for s in owner.get(k, []):
                now = [m for i in code.stabilizer_checks[s] for m in rec[i]]
                if s in last:
                    b.detector(last[s] + now, spec.coords("stab", r, s))
                elif set(code.stabilizers[s]) <= {"I", P}:
                    b.detector(now, spec.coords("stab", r, s))
                last[s] = now
            b.tick()
        if spec.readout == "logical_check" and r < spec.prep_rounds:
            now = spec.readout_gadget(b, [(len(code.checks), logical[0])], spec.ancillas, r)[len(code.checks)]
            b.detector(now, spec.coords("logical", r, 0))
            b.tick()
        if spec.readout == "logical_check" and r >= rounds - spec.readout_rounds:
            now = spec.readout_gadget(b, [(len(code.checks) + 1, logical[0])], spec.ancillas, r)[len(code.checks) + 1]
            if last_logical is not None:
                b.detector(now + last_logical, spec.coords("logical", r, 1))
            last_logical = now
            b.tick()
    data_idx = b.measure("M" if basis == "z" else "MX", spec.data)
    for s, w in enumerate(code.stabilizers):
        if set(w) <= {"I", P}:
            b.detector([data_idx[x] for x in support(w)] + last.get(s, []), spec.coords("final", rounds, s))
    if last_logical is not None:
        b.detector([data_idx[x] for x in support(logical[0])] + last_logical, spec.coords("final", rounds, len(code.stabilizers)))
        b.observable(last_logical, 0)
        return b.c, starts
    for k, w in enumerate(logical):
        b.observable([data_idx[x] for x in support(w)], k)
    return b.c, starts


def detector_roles(spec: MemorySpec, circuit: stim.Circuit) -> list[str]:
    co = circuit.get_detector_coordinates()
    return [spec.role_of(co[i]) for i in range(circuit.num_detectors)]


def records(circuit: stim.Circuit) -> tuple[list, list]:
    """Absolute measurement indices of every detector and observable: ([(indices, coords)], [(id, indices)])."""
    n = 0
    dets, obs = [], {}
    for ins in circuit.flattened():
        if ins.name in ("M", "MX", "MY", "MR", "MRX"):
            n += len(ins.targets_copy())
        elif ins.name == "DETECTOR":
            dets.append((sorted(n + t.value for t in ins.targets_copy()), list(ins.gate_args_copy())))
        elif ins.name == "OBSERVABLE_INCLUDE":
            k = int(ins.gate_args_copy()[0])
            obs.setdefault(k, []).extend(n + t.value for t in ins.targets_copy())
    return dets, sorted((k, sorted(v)) for k, v in obs.items())


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def logical_lowering(spec: MemorySpec, circuit: stim.Circuit, rounds: int, program_document: dict) -> dict:
    """`LogicalLowering` contract document for one memory circuit and the `ProgramDocument` it was emitted as."""
    dets, obs = records(circuit)
    return {"schema_version": version("logical_lowering.json"),
            "blocks": [{"block_id": 0, "code": spec.code.name, "distance": spec.code.distance, "data_qubits": spec.data,
                        "ancilla_qubits": list(range(spec.code.n, circuit.num_qubits)),
                        "rounds": rounds, "stabilizers": list(spec.code.stabilizers)}],
            "detectors": [{"id": i, "meas_indices": m, "coords": co} for i, (m, co) in enumerate(dets)],
            "observables": [{"id": k, "meas_indices": m} for k, m in obs],
            "loss_policy": spec.loss_policy,
            "circuit_ref": sha(program_document)}


TWO_QUBIT = ("CX", "CY", "CZ")


def data_fixed(circuit: stim.Circuit, n_data: int) -> bool:
    """True when every layer (between TICKs) of two-qubit gates that touches a data atom touches all of them. Then the
    data can sit fixed in the entangling zone: a zone-wide Rydberg pulse never finds an unpaired data atom there."""
    touched: set = set()
    for ins in list(circuit.flattened()) + [stim.CircuitInstruction("TICK", [])]:
        if ins.name == "TICK":
            if touched and len(touched) != n_data:
                return False
            touched = set()
        elif ins.name in TWO_QUBIT:
            touched |= {t.value for t in ins.targets_copy() if t.value < n_data}
    return True


# ------------------------------------------------------------------ test noise and distance
_FLIP = {"M": "X_ERROR", "R": "X_ERROR", "MX": "Z_ERROR", "RX": "Z_ERROR", "MY": "X_ERROR", "RY": "X_ERROR"}
_ONE_QUBIT = ("H", "S", "S_DAG", "SQRT_X", "SQRT_X_DAG", "H_YZ")


def uniform_noise(circuit: stim.Circuit, p: float) -> stim.Circuit:
    """Circuit-level test noise for distance checks: DEPOLARIZE1/2 after every gate, a flip after every reset and
    before every measurement. Not a hardware model (that comes from L3)."""
    out = stim.Circuit()
    for ins in circuit.flattened():
        if ins.name in ("M", "MX", "MY"):
            out.append(_FLIP[ins.name], ins.targets_copy(), p)
        out.append(ins)
        if ins.name in ("R", "RX", "RY"):
            out.append(_FLIP[ins.name], ins.targets_copy(), p)
        elif ins.name in _ONE_QUBIT:
            out.append("DEPOLARIZE1", ins.targets_copy(), p)
        elif ins.name in TWO_QUBIT:
            out.append("DEPOLARIZE2", ins.targets_copy(), p)
    return out


def short_logicals(dem: stim.DetectorErrorModel) -> tuple[list, list]:
    """Exact test for circuit distance <= 2, in one pass over an undecomposed DEM (each error term is one circuit fault).

    Returns (ones, twos). `ones`: the terms that flip an observable and fire no detector, each an undetectable logical of
    one fault. `twos`: for each detector set reached by terms with different observable masks, the first two of them;
    together they fire nothing and flip an observable, an undetectable logical of two faults. Two faults cancel each
    other's detectors only if they fire the same set, so this finds every such pair: both empty proves distance >= 3."""
    groups: dict = {}
    for e in dem.flattened():
        if e.type != "error":
            continue
        t = e.targets_copy()
        if any(x.is_separator() for x in t):
            raise ValueError("short_logicals needs an undecomposed DEM (decompose_errors=False)")
        det = frozenset(x.val for x in t if x.is_relative_detector_id())
        obs = frozenset(x.val for x in t if x.is_logical_observable_id())
        groups.setdefault(det, {}).setdefault(obs, e)
    ones = [e for obs, e in groups.get(frozenset(), {}).items() if obs]
    twos = [tuple(by_obs.values())[:2] for det, by_obs in groups.items() if det and len(by_obs) > 1]
    return ones, twos


def undetectable_single_faults(circuit: stim.Circuit, p: float = 1e-3) -> list:
    """Circuit faults that flip a logical observable and fire no detector (exact: every single fault is one DEM term).
    Empty means circuit-level distance >= 2 under postselection."""
    noisy = uniform_noise(circuit, p)
    bad = short_logicals(noisy.detector_error_model(decompose_errors=False))[0]
    if not bad:
        return []
    filt = stim.DetectorErrorModel("\n".join(str(e) for e in bad))
    return noisy.explain_detector_error_model_errors(dem_filter=filt, reduce_to_one_representative_error=True)
