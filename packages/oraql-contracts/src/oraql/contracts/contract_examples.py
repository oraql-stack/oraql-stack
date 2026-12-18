# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""One valid example instance per contract (a 2-atom Bell-pair program), numbers computed here."""
import math, json, hashlib

from oraql.contracts import estimands as E
from oraql.contracts import idle as IDLE
from oraql.contracts.versions import version

def sha(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()[:16]

def examples():
    t2, t1 = 1000.0, 5.0e6          # us, assumed values for the example only
    t_cz = 0.4                       # us, assumed
    t2star = 100.0                   # us, assumed
    rx = {"primitive": "rx", "arity": 1, "duration_us": 0.5, "angle_rad": math.pi / 2, "pauli1": {"px": 0.0, "py": 0.0, "pz": 1e-5}, "p_loss": [0.0]}
    idle = {"t1_us": t1, "t2_us": t2, "loss_rate_per_us": 1e-7, "t2star_us": t2star}
    crossover = IDLE.echo_crossover_us(idle, rx)
    pauli2 = [0.0] * 15
    pauli2[14] = 2e-3                # ZZ
    pauli2[2] = 1e-3                 # IZ
    pauli2[11] = 1e-3                # ZI
    phys = {
        "schema_version": version("physical_parameters.json"), "profile_id": "example", "species": "Rb87",
        "sites": [{"id": 0, "x": 0.0, "y": 0.0, "zone": "entangling", "trap": "tweezer_array"},
                  {"id": 1, "x": 4.0, "y": 0.0, "zone": "entangling", "trap": "tweezer_array"}],
        "parameters": [
            {"name": "t2_us", "value": t2, "unit": "us", "source": "assumed", "valid_lo": 1.0, "valid_hi": 1e6},
            {"name": "blockade_radius_um", "value": 8.0, "unit": "um", "source": "assumed"},
            {"name": "c6_ghz_um6", "value": 30.0, "unit": "GHz*um^6", "source": "computed",
             "method": "ARC 3.x, PairStateInteractions(Rubidium87, 53,0,0.5, ...).getC6perturbatively", "note": "illustrative value"},
        ]}
    upd = {"schema_version": version("calibration_update.json"), "experiment_id": "ramsey-0001", "experiment_kind": "ramsey_t2",
           "timestamp": "2026-10-08T12:00:00Z", "data_ref": "data/ramsey-0001.csv",
           "fits": [{"name": "t2_us", "value": 950.0, "unit": "us", "stderr": 30.0, "reduced_chi2": 1.1}],
           "updates": [{"name": "t2_us", "old_value": 1000.0, "new_value": 950.0, "unit": "us", "prior_weight": 0.2}]}
    cal = {"schema_version": version("calibration_record.json"), "physical_ref": sha(phys), "cz_protocol": "time_optimal_two_pulse",
           "generated_at": "2026-10-08T12:05:00Z",
           "primitives": [
               {"primitive": "rz", "arity": 1, "duration_us": 0.0, "pauli1": {"px": 0.0, "py": 0.0, "pz": 0.0}, "p_loss": [0.0], "virtual": True},
               rx,
               {"primitive": "cz", "arity": 2, "duration_us": t_cz, "pauli2": {"p": pauli2},
                "p_loss": [2e-3, 2e-3], "p_loss_corr": [1e-4, 1e-3, 0.05], "twirl_residual": 3e-4}],
           "idle": dict(idle, echo={"sequence": "cpmg2", "pulse": "rx", "crossover_us": crossover}),
           "readout": {"p_flip_0to1": 0.002, "p_flip_1to0": 0.01, "p_loss_readout": 0.003, "duration_us": 5000.0},
           "approximations": [{"kind": "coherent_error", "bound": 3e-4, "note": "twirled, coherent part dropped"},
                              {"kind": "leakage_as_loss", "note": "Rydberg decay treated as loss"}]}
    ops = [
        {"op_id": 0, "name": "rx", "targets": [0], "params": [math.pi / 2], "start_us": 0.0, "duration_us": 0.5, "source_op": 0,
         "noise": [{"kind": "pauli1", "targets": [0], "p": [0.0, 0.0, 1e-5], "origin": "record:rx"}], "spectators": [1], "site_id": "E1:0", "round_index": 0},
        {"op_id": 1, "name": "cz", "targets": [0, 1], "start_us": 0.5, "duration_us": t_cz, "source_op": 1, "parallel_group": 0, "zone": "entangling",
         "noise": [{"kind": "pauli2", "targets": [0, 1], "p": pauli2},
                   {"kind": "loss", "targets": [0], "p": [2e-3]}, {"kind": "loss", "targets": [1], "p": [2e-3]}]},
        {"op_id": 2, "name": "measure", "targets": [0], "start_us": 0.9, "duration_us": 5000.0, "source_op": 2, "measure_slot": 0,
         "noise": [{"kind": "readout_flip", "targets": [0], "p": [0.002, 0.01]}, {"kind": "loss", "targets": [0], "p": [0.003]}]},
        {"op_id": 3, "name": "measure", "targets": [1], "start_us": 0.9, "duration_us": 5000.0, "source_op": 2, "measure_slot": 1, "parallel_group": 1,
         "noise": [{"kind": "readout_flip", "targets": [1], "p": [0.002, 0.01]}, {"kind": "loss", "targets": [1], "p": [0.003]}]},
    ]
    nat = {"schema_version": version("native_program.json"), "n_atoms": 2, "calibration_ref": sha(cal), "ops": ops, "total_duration_us": 5000.9, "diagnostics": [],
           "echo": {"enabled": True, "min_us": crossover, "source": "record", "rule": "stretch"}}
    doc = {"format_version": version("program_document.json"), "dialect": "nadsl", "n_qubits": 2,
           "statements": [
               {"kind": "gate", "name": "rx", "targets": [0], "args": [math.pi / 2]},
               {"kind": "gate", "name": "cz", "targets": [0, 1]},
               {"kind": "measure", "name": "m", "targets": [0, 1]}],
           "text": "rx(1.5707963267948966) 0\ncz 0 1\nm 0 1\n"}
    low = {"schema_version": version("circuit_lowering.json"), "circuit_ref": sha(doc), "native_target": "gemini_one_zone", "calibration_ref": sha(cal),
           "qubit_map": [{"circuit_qubit": 0, "atom_id": 0}, {"circuit_qubit": 1, "atom_id": 1}],
           "lowered": [{"circuit_op": 0, "native_ops": [0], "rule": "identity", "exact": True, "feed_forward": "none"},
                       {"circuit_op": 1, "native_ops": [1], "rule": "identity", "exact": True, "feed_forward": "none"},
                       {"circuit_op": 2, "native_ops": [2, 3], "rule": "measure_all", "exact": True, "feed_forward": "none"}],
           "scheduler": "asap", "native_program_ref": sha(nat), "diagnostics": []}
    logical = {"schema_version": version("logical_lowering.json"),
               "blocks": [{"block_id": 0, "code": "repetition", "distance": 3, "data_qubits": [0, 1, 2], "ancilla_qubits": [3, 4],
                           "rounds": 1, "stabilizers": ["ZZI", "IZZ"]}],
               "detectors": [{"id": 0, "meas_indices": [0]}, {"id": 1, "meas_indices": [1]}],
               "observables": [{"id": 0, "meas_indices": [2]}], "loss_policy": "erasure_decode", "circuit_ref": sha(doc)}
    req = {"schema_version": version("backend_request.json"), "native_program_ref": sha(nat), "backend": "GT", "emit_mode": "python_api", "shots": 100000, "seed": 1,
           "truncation": {"min_abs_coeff": 1e-10}}
    res = {"schema_version": version("backend_result.json"), "request_ref": sha(req), "backend": "GT", "outcomes": [[0, 0], [1, 1], [2, 0]], "measure_labels": [0, 1],
           "std_error": 0.003, "lost_fraction": [0.003, 0.003],
           "truncation_report": {"biased_low": False}, "diagnostics": []}
    rows = [{"rounds": r, E.P_FAIL_ANY: p, f"{E.P_FAIL_ANY}_se": se} for r, p, se in ((1, 2.0e-4, 1.0e-5), (2, 3.0e-4, 1.2e-5))]   # illustrative
    result = {"schema_version": version("result_document.json"), "id": "example", "title": "Example result",
              "question": "How does the logical error grow with rounds?",
              "provenance": {"script": "python -m scripts.example", "sources": [{"path": "design/example.json", "ref": sha(rows)}]},
              "tables": [{"name": "points", "rows": rows,
                          "columns": [{"name": "rounds", "unit": "1"}, {"name": E.P_FAIL_ANY, "unit": "1", "description": E.DESCRIPTIONS[E.P_FAIL_ANY]},
                                      {"name": f"{E.P_FAIL_ANY}_se", "unit": "1"}]}],
              "figures": [{"id": "p_fail", "title": "Logical error against rounds", "table": "points",
                           "spec": {"data": {"name": "points"}, "mark": "line",
                                    "encoding": {"x": {"field": "rounds", "type": "quantitative"},
                                                 "y": {"field": E.P_FAIL_ANY, "type": "quantitative"}}}}]}
    return {"ResultDocument": result, "PhysicalParameters": phys, "CalibrationUpdate": upd, "CalibrationRecord": cal, "NativeProgram": nat,
            "CircuitLowering": low, "LogicalLowering": logical, "ProgramDocument": doc, "BackendRequest": req, "BackendResult": res}
