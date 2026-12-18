# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Build the showcase page: three worked examples of oraql-lab (pulse designer, experimentalist, decoder developer).

Run: python -m scripts.build_showcase --run [section ...]
                                                 (PPVM; a few minutes; sections pulse, exp, dec, layers, default all;
                                                  merged into design/showcase.json)
     python -m scripts.build_showcase            (fills design/templates/showcase.template.html from the JSON into
                                                  design/inspector/showcase.html; no sampling)
The run uses sinter's unseeded sampling, as research sweeps do (docs/research.md), so a rerun changes the numbers within
their errors; the build alone is deterministic. Examples 1 and 2 run at level fast (Stim, loss-free), example 3 at level
full (PPVM, with loss and leakage tracking). The "lab" detection events of example 2 are sampled from the model with the
CZ noise doubled; the page says so. The layer walk-through of the [[16,1,4]] Bacon-Shor memory takes L1-L4 from the
lab API (section layers) and L5 and PPVM from the stored study, design/check_bs.json and design/memory_bs.json.
"""
import importlib.metadata
import json
import os
import pathlib
import sys
import tempfile

from oraql.paths import DESIGN, TEMPLATES

DATA = DESIGN / "showcase.json"
TEMPLATE = TEMPLATES / "showcase.template.html"
OUT = DESIGN / "inspector" / "showcase.html"
WORKERS = 8

BASE = dict(code="css_4_2_2", code_options={"verify": True}, profile="rb87_evered2023", basis="z", rounds=2)
PULSES = ["time_optimal_two_pulse", "smooth_phase_sinusoid"]
MEASURED_CZ = {"quantity": "cz_fidelity", "value": 0.9948, "se": 0.0005}


def _clean(o):
    return json.loads(json.dumps(o, default=lambda v: v.item() if hasattr(v, "item") else str(v)))


def collect(exp: dict):
    import time

    import sinter

    from oraql.lab import experiment as X
    from oraql.lab.sinter_ppvm import DECODER, PPVMSampler
    t = time.time()
    st = sinter.collect(num_workers=WORKERS, tasks=X.tasks_for(exp), custom_decoders={DECODER: PPVMSampler()}, **X.stopping(exp))
    print(f"collected in {time.time() - t:.0f} s", flush=True)     # printed, not stored: files stay reproducible
    return st


def pulse_example() -> dict:
    """Two CZ pulses: the L2 view (describe_pulse) and the logical view over 1-3 rounds."""
    from oraql.lab import analysis as A
    from oraql.lab import experiment as X
    exp = dict(base=dict(BASE), variants=[dict(label=p, pulse=p) for p in PULSES], axes={"rounds": [1, 2, 3]},
               level="fast", max_shots=2_000_000, target_rse=0.1)
    st = collect(exp)
    return dict(describe=[X.describe_pulse(p, profile=BASE["profile"]) for p in PULSES], experiment=exp,
                rows=X.summarize(st), fit=A.fit_scaling(st, "rounds"),
                compare=A.compare(st, {"label": PULSES[1], "rounds": 3}, {"label": PULSES[0], "rounds": 3}))


def experimentalist_example(data_root: pathlib.Path) -> dict:
    """describe_device, fit_parameter, error_budget and compare_detectors against a control and a stand-in lab file."""
    from oraql.lab import data as D
    from oraql.lab import experiment as X
    dev = X.describe_device(BASE["profile"], overrides={"t2star_rydberg_us": 3.0})
    fit = D.fit_parameter(MEASURED_CZ, "t2star_rydberg_us", (0.5, 20), profile=BASE["profile"])
    bexp = D.error_budget(dict(BASE), level="fast", max_shots=10_000_000, target_rse=0.03)   # shares are differences: need precision
    st = collect(bexp)

    def against(config: dict, seed: int) -> dict:
        ex = D.export_samples(config, shots=200_000, level="fast", seed=seed)
        rel = pathlib.Path(ex["dir"]).relative_to(data_root)
        return D.compare_detectors(dict(BASE), {"path": str(rel / "detection_events.b8"), "format": "b8"}, shots=200_000)
    return dict(device=dict(cz=dev["cz"], warnings=dev["warnings"]), fit=fit, budget_experiment=bexp, budget=D.budget(st),
                compare_bad=against(dict(BASE, classes={"cz": 2.0}), 11), compare_ok=against(dict(BASE), 12))


def decoder_example() -> dict:
    """Postselection and erasure repair on the same PPVM shots with loss, the compile report and a sample export."""
    from oraql.lab import analysis as A
    from oraql.lab import data as D
    from oraql.lab import experiment as X
    exp = dict(base=dict(BASE, loss=True), axes={"rounds": [1, 2, 3]}, decoders=["postselect", "postselect_erasure"],
               level="full", max_shots=200_000, target_rse=0.1)
    st = collect(exp)
    ex = D.export_samples(dict(BASE, loss=True), shots=50_000, level="full", seed=3)
    ex["dir"] = "ORAQL_LAB_DATA/exports/" + ex["export_id"]
    return dict(compile=X.compile_report(dict(BASE, loss=True)), experiment=exp, rows=X.summarize(st),
                compare=A.compare(st, {"decoder": "postselect_erasure", "rounds": 2}, {"decoder": "postselect", "rounds": 2}),
                fit=A.fit_scaling(st, "rounds"), export=ex, notes=X.model_notes(exp))


L1_SHOWN = ["rydberg_n", "c6_ghz_um6", "gate_spacing_um", "rabi_two_photon_mhz", "t2star_rydberg_us", "rydberg_lifetime_us",
            "rabi_rel_sigma", "move_duration_us", "move_loss_prob", "reset_error", "readout_fidelity", "cz_fidelity_measured"]


def layers_example() -> dict:
    """One artifact per layer for the [[16,1,4]] Bacon-Shor memory, one round, Z basis: L1 parameters, the L2 CZ record,
    the L3 native program and its movement frames, the L4 Stim circuit."""
    from oraql.lab import experiment as X
    from oraql.lab.sinter_ppvm import build
    config = dict(code="bacon_shor", profile=BASE["profile"], rounds=1, basis="z")
    dev = X.describe_device(BASE["profile"])
    b = build(X.tasks_for({"base": config, "level": "fast"})[0].json_metadata)
    e = b["experiment"]
    frames = [dict(label=f["label"], pos=[[round(x, 2), round(y, 2)] for _, (x, y) in sorted(f["pos"].items())])
              for f in e["positions"]]
    return dict(config=config, l1=dict(parameters=[p for p in dev["parameters"] if p["name"] in L1_SHOWN],
                                       v_over_omega=dev["rates_per_us"]["V_rad_us"] / dev["rates_per_us"]["omega_rad_us"]),
                l2=X.describe_pulse(profile=BASE["profile"]), l3=dict(report=X.compile_report(config), frames=frames),
                l4=dict(circuit=str(e["circuit"]), qubits=e["circuit"].num_qubits))


SECTIONS = dict(pulse=pulse_example, exp=None, dec=decoder_example, layers=layers_example)


def run(sections: list[str]):
    from oraql.backend import ppvm_env
    ppvm_env.require_ppvm()
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["ORAQL_LAB_DATA"] = tmp
        root = pathlib.Path(tmp).resolve()
        out = json.loads(DATA.read_text()) if DATA.exists() else {}
        for name in sections:
            out[name] = experimentalist_example(root) if name == "exp" else SECTIONS[name]()
    info = ppvm_env.build_info() or {}
    out["provenance"] = dict(oraql_lab=importlib.metadata.version("oraql-lab"),
                             ppvm_commit=info.get("commit", "unknown")[:12], workers=WORKERS, profile=BASE["profile"])
    DATA.write_text(json.dumps(_clean(out), indent=1, sort_keys=True) + "\n")
    print(f"wrote {DATA}")


def build():
    data = json.loads(DATA.read_text())
    bs, mem = json.loads((DESIGN / "check_bs.json").read_text()), json.loads((DESIGN / "memory_bs.json").read_text())
    data["layers"]["l5"] = dict(code=bs["code"], distance=bs["distance"], decoder=mem["decoder"], per_round=mem["per_round"],
                                slopes=mem["slopes"])
    e1 = [r for r in mem["rows"] if r["experiment"] == "E1" and r["basis"] == "z"]
    data["layers"]["ppvm"] = dict(
        shots=mem["shots"], loss_shots=mem["loss_shots"],
        points=[dict(rounds=r["rounds"], loss=r["loss"], **{k: {q: v[q] for q in ("logical_error", "logical_error_se")}
                                                             for k, v in r["samplers"].items()}) for r in e1],
        checks=dict(n=len(mem["checks"]), passed=sum(c["passed"] for c in mem["checks"]),
                    max_abs_z=max(abs(c["z"]) for c in mem["checks"])))
    p = data["provenance"]
    data["stamp"] = (f"Numbers from oraql-lab {p['oraql_lab']} (python -m scripts.build_showcase --run): "
                     f"profile {p['profile']}, verified [[4,2,2]] memory, PPVM {p['ppvm_commit']}. Examples 1 and 2 at "
                     "level fast (Stim, loss-free), example 3 at level full (PPVM, with loss and leakage tracking).")
    html = TEMPLATE.read_text().replace("__DATA__", json.dumps(data, separators=(",", ":"), sort_keys=True))
    OUT.write_text(html)
    print(f"wrote {OUT}")


def main(argv: list[str]) -> int:
    if "--run" in argv:
        sections = [a for a in argv if a != "--run"] or list(SECTIONS)
        unknown = set(sections) - set(SECTIONS)
        if unknown:
            raise SystemExit(f"unknown sections {sorted(unknown)}; choose from {list(SECTIONS)}")
        run(sections)
    build()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
