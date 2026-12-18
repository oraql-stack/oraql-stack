# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Export the data behind oraql-visualizer: one JSON file per layer for a profile and the [[4,2,2]] memory.

Run: python -m scripts.export_viz_data [--check]
Writes oraql-visualizer/public/data/{index,l1,l2,l3,l4,l5,b}.json from the contract documents (design/examples), the
calibration record and the L1 profile, results/<id>.json and results/index.json (the result documents of
scripts.result_views, and layer_<id> for the layer pages' charts from scripts.layer_figures) and vega_theme.json (the chart
theme of oraql.lab.views). Each source document is validated against its shipped schema first. The views invent no numbers:
everything they show is in these files. With --check nothing is written and the exit status says whether the files on disk
are current (CI). Every number comes
from the default L1 profile and the packaged CalibrationRecord built from it, so the export refuses any other PROFILE.
"""
import json
import math
import re
import sys
import warnings

import stim

from oraql.contracts import schema
from oraql.lab import views
from oraql.backend import ppvm_lowering as LW
from oraql.native import compile as CP
from oraql.native import record as RC
from oraql.logical import registry as Rg
from oraql.paths import DESIGN, EXAMPLES, ROOT
from oraql.physical import physical as ph
from oraql.pulse import twirl as T
from oraql.testing.analysis import bare_error, main_sampler, metrics, variant_of
from oraql.testing.studies import STUDIES
from scripts import layer_figures as LF
from scripts import result_views as RV

OUT = ROOT / "oraql-visualizer" / "public" / "data"
PAULI2 = "IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ".split()
PROFILE = "rb87_evered2023"


def require_default_profile() -> None:
    """Every number comes from `ph` without a profile argument and from the packaged CalibrationRecord, both the default
    profile, so another PROFILE would only relabel that data. Refused until the export is per profile."""
    if PROFILE != ph.DEFAULT:
        sys.exit(f"export_viz_data: PROFILE is {PROFILE!r}, but the export takes every number from the default profile "
                 f"{ph.DEFAULT!r} and the packaged CalibrationRecord built from it; a per-profile export is not written yet, "
                 f"so PROFILE must be {ph.DEFAULT!r}")


def checked(doc: dict, name: str) -> dict:
    errs = schema.errors(doc, name)
    assert not errs, f"{name}: {errs[0].message}"
    return doc


def example(name: str):
    return json.loads((EXAMPLES / f"memory_422_{name}.json").read_text())


def gaps() -> dict:
    """Rows of docs/gaps.md by layer (section 1: L1 and L2, 2: L3, 3: L4 and L5, 4: L5): bold title, visibility column, priority."""
    out, sec = {"L1": [], "L2": [], "L3": [], "L4": [], "L5": [], "B": []}, 0
    for line in (ROOT / "docs" / "gaps.md").read_text().splitlines():
        if line.startswith("## "):
            sec = int(line[3]) if line[3].isdigit() else 0
        if not line.startswith("|") or sec not in (1, 2, 3, 4):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        m = re.match(r"\*\*(.+?)\*\*", cells[0])
        if not m and (cells[0] in ("Gap", "") or set(cells[0]) <= set("-:")):
            continue
        title = (m.group(1) if m else re.split(r"(?<=[.:)]) |, ", cells[0])[0]).rstrip(".").replace("`", "")
        vis = cells[2] if sec == 1 else cells[1]
        row = {"title": title[:110], "visible": re.sub(r"[*`]", "", vis)[:60], "priority": cells[-1][:20]}
        for layer in {1: ("L1", "L2"), 2: ("L3",), 3: ("L4", "L5", "B"), 4: ("L5", "B")}[sec]:
            out[layer].append(row)
    return out


def meta(layer: str, **extra) -> dict:
    return {"layer": layer, "profile": PROFILE, "code": "css_4_2_2", **extra}


def frame_times(positions: list, program: dict) -> list:
    """Time window of each position frame: frame 0 is the start, frame k is reached when the k-th group of simultaneous
    `move` ops (same start time) ends. Checked against the data: the atoms that differ between frames k-1 and k are
    exactly the targets of group k."""
    moves = [o for o in program["ops"] if o["name"] == "move"]
    groups: dict[float, list] = {}
    for o in moves:
        groups.setdefault(round(o["start_us"], 6), []).append(o)
    starts = sorted(groups)
    assert len(starts) == len(positions) - 1, f"{len(starts)} move groups for {len(positions)} frames"
    out = [{"start_us": 0.0, "end_us": 0.0}]
    for k, st in enumerate(starts, 1):
        ops = groups[st]
        moved = {str(a) for o in ops for a in o["targets"]}
        changed = {a for a in positions[k]["pos"] if positions[k]["pos"][a] != positions[k - 1]["pos"].get(a)}
        assert changed <= moved, f"frame {k}: atoms {sorted(changed - moved)} moved without a move op"
        out.append({"start_us": st, "end_us": max(o["start_us"] + o["duration_us"] for o in ops)})
    return out


def array_data(positions: list, program: dict) -> dict:
    """What the array view needs: atom positions per move step with their time windows, the zones, the blockade radius."""
    times = frame_times(positions, program)
    return {"zones_y_um": CP.zone_geometry()["zone_y"], "blockade_radius_um": ph.blockade_radius_um(),
            "frames": [{**f, **t} for f, t in zip(positions, times)],
            "atoms": ([{"id": str(i), "label": f"d{i}", "kind": "data"} for i in range(4)]
                      + [{"id": str(4 + i), "label": f"a{i}", "kind": "ancilla"} for i in range(4)] + [{"id": "8", "label": "v", "kind": "verifier"}])}


def l1(physical: dict, positions: list, program: dict) -> dict:
    return {"meta": meta("L1"), "species": physical["species"], "parameters": physical["parameters"], "spacing_um": ph.get("gate_spacing_um"),
            "r_min_um": CP.r_min_um(), "profile_id": ph.resolve(PROFILE).profile_id, **array_data(positions, program)}


def l2(rec: dict) -> dict:
    proto = T.PROTOCOLS[rec["cz_protocol"]]
    segs = [dict(duration_us=d, omega_rad_us=o, phase_rad=f, delta_rad_us=dl) for d, o, f, dl in proto.segments(ph.rates()["omega_rad_us"])]
    cz = next(p for p in rec["primitives"] if p["primitive"] == "cz")
    return {"meta": meta("L2", cz_protocol=rec["cz_protocol"], physical_ref=rec["physical_ref"]),
            "primitives": rec["primitives"], "idle": rec["idle"], "readout": rec["readout"],
            "approximations": rec["approximations"], "pauli2_order": PAULI2, "cz_pauli2": cz["pauli2"]["p"],
            "cz_segments": segs, "cz_budget": T.cz_budget(proto)}


def l3(program: dict, positions: list) -> dict:
    ops = [{"op_id": o["op_id"], "name": o["name"], "targets": o["targets"], "start_us": o["start_us"], "duration_us": o["duration_us"],
            "source_op": o["source_op"], "noise": o["noise"],          # each channel with its `origin` (NativeProgram 0.2)
            **{k: o[k] for k in ("echoed", "site_id", "round_index", "segment") if k in o}} for o in program["ops"]]
    return {"meta": meta("L3", calibration_ref=program["calibration_ref"]), "n_atoms": program["n_atoms"], "echo": program.get("echo"),
            "total_duration_us": program["total_duration_us"], "ops": ops, "diagnostics": program["diagnostics"], **array_data(positions, program)}


def l4(lowering: dict, doc: dict, logical: dict) -> dict:
    """The diagrams are drawn from the ProgramDocument's own text, the program the lowering table lowers (all its rounds)."""
    assert lowering["circuit_ref"] == logical["circuit_ref"] == CP.sha(doc), "the examples are from different programs; rerun scripts.check_memory"
    circuit = stim.Circuit(doc["text"])
    stim_sts = [st for st in doc["statements"] if st["kind"] != "annotation"]       # `round` annotations are not Stim instructions
    assert len(circuit.flattened()) == len(stim_sts) and len(doc["statements"]) == len(lowering["lowered"])
    return {"meta": meta("L4", circuit_ref=lowering["circuit_ref"], rounds=logical["blocks"][0]["rounds"], n_statements=len(doc["statements"])),
            "timeline_svg": str(circuit.diagram("timeline-svg")),
            "detslice_svg": str(circuit.diagram("detslice-svg")), "lowered": lowering["lowered"], "qubit_map": lowering["qubit_map"],
            "stim_text": doc["text"]}


def rounded(x, digits: int = 8):
    """Floats to `digits` significant digits, recursively: the simulations' last bits differ between platforms (macOS and
    the CI runner), and the views show three or four digits, so the export is the same everywhere."""
    if isinstance(x, float):
        return float(f"{x:.{digits - 1}e}")
    if isinstance(x, dict):
        return {k: rounded(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v, digits) for v in x]
    return x


def l5() -> dict:
    """Per memory study: the code (Pauli words, logicals, coordinates) and the logical error against noise and rounds, from the
    studies' own results files (design/memory_*.json)."""
    out = {}
    for name, st in STUDIES.items():
        if st.kind != "memory":                     # the flag study has its own summary (oraql.testing.studies.FlagStudy)
            continue
        R = json.loads((DESIGN / st.out).read_text())
        spec = Rg.get(name)
        c = spec.code
        rows = []
        for r in R["rows"]:
            m = metrics(main_sampler(r))
            rows.append({"rounds": r["rounds"], "basis": r["basis"], "loss": r["loss"], "noise_scale": r["noise_scale"], "variant": variant_of(r, st.variant_key),
                         "p": m["p"], "se": m["se"], "acceptance": m["acc"], "shots": m["shots"], "bare": bare_error(r, st.k)})
        out[name] = {"code": {"name": c.name, "n": c.n, "k": c.k, "distance": c.distance, "coords": [list(x) for x in c.coords], "checks": list(c.checks),
                              "stabilizers": list(c.stabilizers), "stabilizer_checks": [list(x) for x in c.stabilizer_checks],
                              "logical_z": list(c.logical_z), "logical_x": list(c.logical_x)},
                     "study": {"decoder": st.decoder, "variant_header": st.variant_header, "variants": [[v, label] for v, label in st.variant_names]},
                     "rows": rows, "per_round": R["per_round"], "slopes": R["slopes"], "shots": R["shots"]}
    return {"meta": meta("L5"), "studies": out}


def _num(x) -> str:
    if isinstance(x, float):
        return f"{x:.4g}"
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(_num(v) for v in x) + "]"
    return str(x)


def _step_text(step) -> str:
    method, args, kw = step
    return f"{method}({', '.join([_num(a) for a in args] + [f'{k}={_num(v)}' for k, v in kw.items()])})"


def backend() -> dict:
    """How one small native program (the GHZ-4 example) becomes PPVM calls on each backend and emit mode, op by op, what each
    backend refuses and says so (diagnostics), and the sampled-vs-exact and twirled-vs-Lindblad checks the repository ran."""
    program = checked(json.loads((EXAMPLES / "ghz_native_program.json").read_text()), "native_program.json")
    ops = sorted(program["ops"], key=lambda o: (o["start_us"], o["op_id"]))
    modes = [("GT", "python_api"), ("GT", "stim_text"), ("LPS", "python_api"), ("PS", "python_api")]
    lowerings = []
    for be, em in modes:
        cfg = LW.Config(emit_mode=em)
        item = {"backend": be, "emit_mode": em}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                full = LW.lower(program, be, cfg)
                counts = [len(LW.lower({**program, "ops": ops[:k]}, be, cfg).steps) for k in range(len(ops) + 1)]
        except LW.LoweringError as e:
            item["refused"] = e.args[0] if e.args and isinstance(e.args[0], dict) else {"message": str(e)}
            lowerings.append(item)
            continue
        item.update(diagnostics=full.diagnostics, n_steps=len(full.steps), stim_text=full.stim_text,
                    per_op=[[_step_text(st) for st in full.steps[counts[k]:counts[k + 1]]] for k in range(len(ops))])
        lowerings.append(item)
    ghz = json.loads((DESIGN / "ghz_comparison.json").read_text())
    dm = json.loads((DESIGN / "full_dm" / "memory_422.json").read_text())
    keep = ("noise_scale", "loss", "basis", "observable", "sampler", "exact_backend", "sampled", "std_error", "exact", "n_sigma", "shots", "passed")
    return {"meta": meta("B", calibration_ref=program.get("calibration_ref")), "example": "ghz_native_program (4 atoms)",
            "ops": [{"op_id": o["op_id"], "name": o["name"], "targets": o["targets"], "start_us": o["start_us"]} for o in ops],
            "lowerings": lowerings, "ghz": {"shots": ghz["shots"], "n_atoms": ghz["n_atoms"], "rows": [{k: r[k] for k in keep} for r in ghz["rows"]]},
            "full_dm": {"profile": dm["profile"], "draws": dm["draws"], "ppvm_comparison": dm["ppvm_comparison"], "rabi_rel_sigma": dm["rabi_rel_sigma"],
                        "shifts": [{k: r[k] for k in ("rounds", "basis", "verify", "mode", "d_acceptance", "d_logical_error", "ratio_logical_error", "ppvm_se", "flagged")} for r in dm["shifts"]]}}


def checks_page(kind: str) -> dict:
    """The O and C pages: the committed check results of every profile (design/operations/, design/circuits/) as they are, with
    the case or circuit list. These pages are per profile; the numbers are the checks' own (scripts.check_operations,
    scripts.check_circuits), so nothing here is recomputed."""
    from oraql.lab import circuits as C
    from oraql.lab import operations as O
    folder, key = ("operations", "cases") if kind == "O" else ("circuits", "circuits")
    profiles = {}
    for pid in O.PROFILES:
        f = DESIGN / folder / f"{pid}.json"
        if f.exists():
            d = json.loads(f.read_text())
            profiles[pid] = {"title": ph.PROFILES[pid].TITLE, key: d[key], **({"sweep": d.get("sweep")} if kind == "O" else {})}
    if kind == "O":
        items = [{"id": c["id"], "goal": c["goal"], "kind": c["kind"], "title": c["title"]} for c in O.CASES]
    else:
        items = [{"id": k, "title": v["title"]} for k, v in C.CIRCUITS.items()]
    return {"meta": {"layer": kind, "source": f"design/{folder}/<profile>.json", "built_by": f"scripts.check_{folder}"},
            "items": items, "profiles": profiles, "pauli2_order": PAULI2}


def build() -> dict:
    require_default_profile()
    rec = checked(RC.load(), "calibration_record.json")
    physical = checked(ph.to_document(), "physical_parameters.json")
    program = checked(example("native_program"), "native_program.json")
    lowering = checked(example("circuit_lowering"), "circuit_lowering.json")
    files = {"l1": l1(physical, example("positions"), program), "l2": l2(rec), "l3": l3(program, example("positions")), "l4": l4(lowering, example("program_document"), checked(example("logical_lowering"), "logical_lowering.json"))}
    files["l5"] = l5()
    files["o"], files["c"] = checks_page("O"), checks_page("C")
    files["b"] = backend()
    g = gaps()
    for k, v in files.items():
        v.setdefault("gaps", g.get(k.upper(), []))
    files["index"] = {"layers": [{"id": k.upper(), "file": f"{k}.json"} for k in ("l1", "l2", "l3", "l4", "l5", "b", "o", "c")], "meta": meta("index")}
    docs = {k: RV.build(k) for k in RV.RESULTS}
    for k, make in LF.DOCS.items():             # the layer pages' charts, inside the layer file and as a result of their own
        files[k]["doc"] = docs[f"layer_{k}"] = make(rounded(files[k]))
    files.update({f"results/{k}": d for k, d in docs.items()})
    files["results/index"] = RV.index(docs)
    files["vega_theme"] = {v: views.theme(v) for v in views.VARIANTS}
    return files


def differs(a, b, path="") -> str | None:
    """The first place where two JSON values differ, or None. Numbers match within a small tolerance (relative 1e-6, absolute
    1e-9): the simulations behind l2.json and b.json end in different last digits on macOS and on the CI runner."""
    if isinstance(a, bool) or isinstance(b, bool) or not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        if isinstance(a, dict) and isinstance(b, dict):
            if set(a) != set(b):
                return f"{path}: keys differ ({sorted(set(a) ^ set(b))[:4]})"
            return next((d for k in sorted(a) if (d := differs(a[k], b[k], f"{path}/{k}"))), None)
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                return f"{path}: length {len(a)} vs {len(b)}"
            return next((d for i, (x, y) in enumerate(zip(a, b)) if (d := differs(x, y, f"{path}[{i}]"))), None)
        return None if type(a) is type(b) and a == b else f"{path}: {str(a)[:60]} vs {str(b)[:60]}"
    return None if math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9) else f"{path}: {a!r} vs {b!r}"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    stale = []
    files = build()
    for f in (OUT / "results").glob("*.json"):
        if f"results/{f.stem}" not in files:
            stale.append(f"results/{f.name} (no longer built)")
            if "--check" not in argv:
                f.unlink()
    for name, data in files.items():
        text = json.dumps(rounded(data), indent=None, separators=(",", ":"), sort_keys=True) + "\n"
        f = OUT / f"{name}.json"
        if "--check" in argv:
            if not f.exists():
                stale.append(f"{f.name} (missing)")
            elif f.read_text() != text and (why := differs(json.loads(f.read_text()), json.loads(text))):
                stale.append(f"{f.name} ({why})")
        else:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(text)
            print(f"wrote {f.relative_to(ROOT)} ({len(text) / 1e3:.0f} kB)")
    if stale and "--check" in argv:
        sys.exit(f"stale: {', '.join(stale)}; run python -m scripts.export_viz_data")


if __name__ == "__main__":
    main()
