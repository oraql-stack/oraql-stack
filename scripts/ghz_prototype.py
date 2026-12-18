# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""End-to-end prototype: noisy GHZ, compiled by L3, -> PPVM (GT stim text, GT python API, PauliSum, LossyPauliSum).

Run from the repo root (needs PPVM, docs/ppvm.md):
    python -m scripts.ghz_prototype [shots]
Writes design/ghz_comparison.json, design/ghz_comparison.md, design/examples/ghz_backend_{request,result}.json
and design/examples/ghz_native_program.json.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time

import stim

from oraql.backend import ppvm_lowering as L
from oraql.circuit import stim_doc
from oraql.contracts.schema import validator
from oraql.native import compile as CP
from oraql.native import record as RC
from oraql.pulse.calibration import scale_record

from oraql.paths import DESIGN as D
CAL = RC.load()
N = 4


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def ghz_circuit(n: int, basis: str) -> stim.Circuit:
    """GHZ chain: H on atom 0, CX(k-1, k) for k = 1..n-1, then M (basis z) or MX (basis x) on every atom."""
    text = "H 0\nTICK\n" + "".join(f"CX {k - 1} {k}\nTICK\n" for k in range(1, n)) + ("M" if basis == "z" else "MX")
    return stim.Circuit(text + " " + " ".join(map(str, range(n))))


def ghz_native_program(n=N, basis="z", noise_scale=1.0, with_loss=True) -> dict:
    """The GHZ chain compiled by L3 (moves, zones, schedule, noise) with the Rb-87 CalibrationRecord scaled by
    `noise_scale` (0 removes all noise); `with_loss=False` removes every loss channel. Since 2026-10-15 this goes
    through `oraql.native.compile`; the hand-built schedule it replaces had no moves."""
    rec = CAL if noise_scale in (0.0, 1.0) else scale_record(CAL, noise_scale)
    prog = CP.compile_program(stim_doc.to_document(ghz_circuit(n, basis)), rec, CP.Layout(n, slm=[]))["native_program"]
    for o in prog["ops"]:
        if noise_scale == 0.0:
            o["noise"] = []
        elif not with_loss:
            o["noise"] = [c for c in o["noise"] if "loss" not in c["kind"]]
    return prog




# ------------------------------------------------------------------------------------------ comparison
OBS = {"z": [("I (survival of all 4)", []), ("Z0 Z3", [0, 3]), ("Z0 Z1 Z2 Z3", [0, 1, 2, 3])], "x": [("X0 X1 X2 X3 (after basis change)", [0, 1, 2, 3])]}


def compare(shots: int, scales=(1.0, 10.0), seed=12345):
    rows, extra = [], {}
    for scale in scales:
        for with_loss in (False, True):
            for basis in ("z", "x"):
                prog = ghz_native_program(basis=basis, noise_scale=scale, with_loss=with_loss)
                errs = list(validator("native_program.json").iter_errors(prog))
                assert not errs, errs[:1]
                ps_backend = "LPS" if with_loss else "PS"
                ps_low = L.lower(prog, ps_backend)
                runs = {}
                if with_loss:
                    runs["GT python_api"] = L.run_gt_api(L.lower(prog, "GT"), shots, seed)
                else:
                    t0 = time.time()
                    low = L.lower(prog, "GT")
                    assert low.emit_mode == "stim_text"
                    runs["GT stim_text"] = L.run_gt_stim(low, shots, seed)
                    print(f"GT stim_text sampling: {time.time() - t0:.2f} s")      # printed, not stored: files stay reproducible
                    runs["GT python_api"] = L.run_gt_api(L.lower(prog, "GT", L.Config(emit_mode="python_api")), shots, seed + 7)
                for label, cols in OBS[basis]:
                    if not cols and not with_loss:
                        continue                        # survival is trivially 1 without loss
                    exact, rep = L.run_ps(ps_low, cols)
                    for name, out in runs.items():
                        m, se = L.parity_estimate(out, cols)
                        z = (m - exact) / se if se > 0 else (0.0 if abs(m - exact) < 1e-12 else float("inf"))
                        rows.append(dict(noise_scale=scale, loss=with_loss, basis=basis, observable=label, sampler=name,
                                         exact_backend=ps_backend, sampled=m, std_error=se, exact=exact,
                                         diff=m - exact, n_sigma=z, shots=shots, ps_terms=rep["n_terms"],
                                         lost_fraction=float((out == 2).mean()), passed=bool(abs(z) < 3)))
    return rows, extra


def write_table(rows, shots):
    f = ["| noise x | loss | observable | sampler | exact backend | sampled | SE | exact | (s-e)/SE | within 3 SE |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f.append(f"| {r['noise_scale']:g} | {'yes' if r['loss'] else 'no'} | {r['observable']} | {r['sampler']} | {r['exact_backend']} "
                 f"| {r['sampled']:.5f} | {r['std_error']:.5f} | {r['exact']:.5f} | {r['n_sigma']:+.2f} | "
                 f"{'PASS' if r['passed'] else 'FAIL'} |")
    return "\n".join(f)


def main(shots=100_000):
    t0 = time.time()
    rows, extra = compare(shots)
    (D / "ghz_comparison.json").write_text(json.dumps(dict(shots=shots, n_atoms=N, rows=rows, **extra), indent=1))
    md = (f"# GHZ comparison: sampled tableau against exact PauliSum\n\n"
          f"{N}-atom GHZ chain, {shots} shots per sampler, native noise from the Rb-87 `CalibrationRecord` "
          f"(noise x 1) and the same record scaled by 10 (noise x 10). "
          f"LossyPauliSum expectations carry the survival of all atoms, so the sampled estimator is 1{{no atom LOST}} x parity (see 07 spec, section 5).\n\n"
          f"{write_table(rows, shots)}\n\n"
          f"Largest |(sampled - exact)/SE| = {max(abs(r['n_sigma']) for r in rows):.2f}; "
          f"{sum(r['passed'] for r in rows)} of {len(rows)} rows within 3 SE.\n")
    (D / "ghz_comparison.md").write_text(md)

    # one BackendRequest / BackendResult pair, validated against the contract schemas
    prog = ghz_native_program(basis="z", noise_scale=1.0, with_loss=True)
    (D / "examples/ghz_native_program.json").write_text(json.dumps(prog, indent=1))
    req = dict(schema_version=L.SCHEMA_VERSION, native_program_ref=_sha(prog), backend="GT", emit_mode="python_api",
               shots=min(shots, 2000), seed=1, truncation=dict(min_abs_coeff=1e-10))
    out = L.run_gt_api(L.lower(prog, "GT"), req["shots"], 1)
    m, se = L.parity_estimate(out, [0, 3])
    res = dict(schema_version=L.SCHEMA_VERSION, request_ref=_sha(req), backend="GT", outcomes=out.tolist(),
               measure_labels=[0, 1, 2, 3], std_error=se, lost_fraction=[float((out[:, i] == 2).mean()) for i in range(4)],
               truncation_report=dict(biased_low=False), diagnostics=[])
    ps_val, rep = L.run_ps(L.lower(prog, "LPS"), [0, 3])
    res_ps = dict(schema_version=L.SCHEMA_VERSION, request_ref=_sha(req), backend="LPS", expectation=ps_val, std_error=0.0,
                  truncation_report=dict(n_terms=rep["n_terms"], max_weight_seen=rep["max_weight_seen"], biased_low=False),
                  diagnostics=[])
    for nm, obj, sch in (("ghz_backend_request", req, "backend_request.json"), ("ghz_backend_result_GT", res, "backend_result.json"),
                         ("ghz_backend_result_LPS", res_ps, "backend_result.json")):
        e = list(validator(sch).iter_errors(obj))
        assert not e, (nm, e[:1])
        (D / f"examples/{nm}.json").write_text(json.dumps(obj))
    print(md)
    print(f"total {time.time() - t0:.0f} s")
    return rows


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100_000)
