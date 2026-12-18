# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""End-to-end wiring: an L5 memory spec through L4 (Stim ProgramDocument) and the L3 compiler to the NativeProgram,
and the unencoded baseline. It lives in oraql-lab, the one package that joins the separately released layers
(docs/modularity.md, docs/research.md); the layers themselves only exchange contract documents."""
from __future__ import annotations

import math

import stim

from oraql.circuit import stim_doc
from oraql.contracts.versions import version
from oraql.logical import memory as MM
from oraql.logical import registry as R
from oraql.native import compile as CP
from oraql.native import noise as NZ


def layout_for(spec: MM.MemorySpec, circuit: stim.Circuit, physical: dict | None = None) -> CP.Layout:
    """Fixed data atoms (SLM) or all atoms mobile: `spec.layout`, or decided by `data_fixed` when "auto". `physical`:
    PhysicalParameters document for the partner spacing (None: packaged default)."""
    fixed = spec.layout == "fixed" or (spec.layout == "auto" and MM.data_fixed(circuit, spec.code.n))
    return CP.Layout(circuit.num_qubits, slm=spec.data if fixed else [], physical=physical)


ECHO_OPTIONS = ("echo", "echo_min_us")         # the circuit layer's echo choice: written into the ProgramDocument, not passed to L3


def memory_experiment(spec: MM.MemorySpec, rounds: int, basis: str, record: dict, **compile_options) -> dict:
    """All contract documents of one memory run, top to bottom: L5 LogicalLowering, L4 ProgramDocument,
    L3 NativeProgram and CircuitLowering, plus the Stim circuit and the layout trace. The ProgramDocument marks each syndrome
    round (`round` annotations), and the options `echo` and `echo_min_us` (None: not set) are its fields, which L3 reads
    over the record's echo crossover."""
    c, starts = MM.memory_circuit_rounds(spec, rounds, basis)
    doc = stim_doc.to_document(c, starts)
    for k in ECHO_OPTIONS:
        v = compile_options.pop(k, None)
        if v is not None:
            doc[k] = bool(v) if k == "echo" else float(v)
    out = CP.compile_program(doc, record, layout_for(spec, c, compile_options.get("physical")), **compile_options)
    return {"circuit": c, "program_document": doc, "logical_lowering": MM.logical_lowering(spec, c, rounds, doc),
            "native_program": out["native_program"], "circuit_lowering": out["circuit_lowering"],
            "positions": out["positions"], "diagnostics": out["diagnostics"]}


def bare_memory(total_us: float, basis: str, record: dict, n: int = 2) -> tuple[stim.Circuit, dict]:
    """Unencoded baseline: `n` atoms prepared in |0...0> or |+...+>, idle, measured, lasting `total_us` like the memory
    it is compared with. Each bit plays the role of one logical observable."""
    pre = "R" if basis == "z" else "RX"
    m = "M" if basis == "z" else "MX"
    atoms = " ".join(map(str, range(n)))
    c = stim.Circuit(f"{pre} {atoms}\nTICK\n{m} {atoms}\n" + "\n".join(f"OBSERVABLE_INCLUDE({a}) rec[-{n - a}]" for a in range(n)))
    prim = NZ.primitives(record)
    t_ro = record["readout"]["duration_us"]
    ops = []

    def add(name, a, start, params=None, slot=None):
        d = t_ro if name == "measure" else NZ.pulse_entry(name, params, record)["duration_us"] if name == "ry" else prim[name]["duration_us"]
        o = dict(op_id=len(ops), name=name, targets=[a], start_us=start, duration_us=d, source_op=0 if start == 0 else 2,
                 noise=NZ.noise_for(name, [a], record, params=params))
        if params is not None:
            o["params"] = params
        if slot is not None:
            o["measure_slot"] = slot
        ops.append(o)
        return start + d

    t_ry = NZ.pulse_entry("ry", [-math.pi / 2], record)["duration_us"]
    for a in range(n):
        t = add("reset", a, 0.0)
        if basis == "x":
            add("ry", a, t, [math.pi / 2])
        t_m = total_us - t_ro
        if basis == "x":
            add("ry", a, t_m - t_ry, [-math.pi / 2])
        add("measure", a, t_m, slot=a)
    NZ.fill_idle(ops, total_us, n, lambda a, g: NZ.idle_channels(a, g, record))
    ops.sort(key=lambda o: (o["start_us"], o["op_id"]))
    for k, o in enumerate(ops):
        o["op_id"] = k
    return c, {"schema_version": version("native_program.json"), "n_atoms": n, "calibration_ref": CP.sha(record), "ops": ops,
               "total_duration_us": total_us, "diagnostics": []}


def memory_422(rounds: int, basis: str, verify: bool, record: dict, cat: dict | None = None, **compile_options) -> dict:
    """The [[4,2,2]] memory (registry.css_4_2_2) through `memory_experiment`."""
    return memory_experiment(R.css_4_2_2(verify, cat), rounds, basis, record, **compile_options)


def bacon_shor(rounds: int, basis: str, record: dict, **compile_options) -> dict:
    """The [[16,1,4]] Bacon-Shor memory through `memory_experiment`. Every atom is mobile (`layout_for`): a gauge layer
    never pairs all 16 data atoms, and the zone-wide Rydberg pulse would hit unpaired atoms in a fixed data zone."""
    return memory_experiment(R.bacon_shor(), rounds, basis, record, **compile_options)
