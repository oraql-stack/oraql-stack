# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Studies: the run points of a memory experiment, its summary, its pass criterion and its report lines.

`STUDIES[name]` is run by `python -m scripts.memory <name>`, which writes `design/<out>` and any `extra` files;
`CHECKS[name]` by `python -m scripts.check_memory <name>` (noiseless checks, oraql.testing.checks).
  css_4_2_2   08: A rounds 1-4, both bases, verifier on/off, with and without loss, against the bare baseline;
              B noise scale 0.1-10 at 2 rounds; C error budget, one channel class at a time
  bacon_shor  09: E1 rounds 1, 2, 3, 4, 6, both bases, with and without loss, against a bare atom;
              E2 noise scale 0.1-1 at 2 rounds; slopes of matching and postselected P_L
  five_qubit  10: E1 rounds 3-6 with flags; E2 noise scales at 3 rounds, flags on and off
  five_qubit_flags  the flag break-even at 4 rounds (round 4 review C3): flagged, unflagged and unflagged padded to the
              flagged duration, over noise scale x echoed T2, adaptive shots (`FlagStudy`)
A study's `kind` is "memory" (the summary of oraql.testing.analysis.summarize, read by the viewer export and the documents)
or "flags" (its own summary); consumers of memory summaries skip the others.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Callable

from scipy.stats import beta

from oraql.backend import ppvm_lowering as L
from oraql.logical import registry as R
from oraql.native import record as RC
from oraql.testing.analysis import find, summarize
from oraql.testing.checks import CheckPlan
from oraql.testing.sweep import CLASSES, Point, build, decoder_ready, decoder_ready_text, keep_classes, padded
from oraql.lab import pipeline as P


@dataclass(frozen=True)
class Study:
    name: str                                    # registry name of the code
    out: str                                     # file name under design/
    points: Callable                             # shots -> [Point]
    rounds_exp: str                              # experiment name of the rounds sweep
    noise_exp: str                               # experiment name of the noise sweep
    loss_shots: Callable                         # shots -> shots of the points with loss
    decoder: str                                 # "postselect", "matching" or "bposd" (the spec's loss policy decides)
    variant_key: str | None = None               # Point field that distinguishes variants (e.g. "verify")
    variant_names: tuple = ()                    # ((value, label), ...) for reports
    variant_header: str = ""
    k: int = 1                                   # logical qubits (the bare baseline compares as many atoms)
    family_wise: float = 0.01                    # chance that a correct PPVM fails any PPVM-against-Stim check (sets z_bound)
    min_slope: float = 1.5                       # fault order the decoded (or postselected) P_L must reach
    extra: Callable = lambda summary: {}         # summary -> {file name under design/examples: text}; may add to summary
    workers: int = 6
    doc: tuple = ()                              # (template under design/templates, output under design/) for build_code_doc
    kind: str = "memory"                         # "memory": analysis.summarize's summary; otherwise the study's own (module docstring)

    def summarize(self, rows: list[dict], shots: int) -> dict:
        return summarize(rows, shots, rounds_exp=self.rounds_exp, noise_exp=self.noise_exp, variant_key=self.variant_key,
                         k=self.k, family_wise=self.family_wise, loss_shots=self.loss_shots(shots), decoder=self.decoder)

    def variant_label(self, v) -> str:
        return dict(self.variant_names).get(v, "" if v is None else str(v))

    def main_slope(self, summary: dict, variant=None) -> dict | None:
        """The slope that shows the fault order: decoded P_L for a correcting decoder, else postselected."""
        metric = "postselect" if self.decoder == "postselect" else "decoded"
        return find(summary["slopes"], variant=variant, metric=metric)

    def report(self, summary: dict) -> list[str]:
        c = summary["checks"]
        nfail = sum(not x["passed"] for x in c)
        out = [f"PPVM vs Stim: {len(c) - nfail} of {len(c)} within {summary['z_bound']:.2f} SE ({100 * summary['family_wise']:g}% "
               f"family-wise), max |z| {max(abs(x['z']) for x in c):.2f}"]
        for d in summary["slopes"]:
            out.append(f"slope of log P_L vs log noise scale ({self.variant_label(d['variant']) or 'all'}, {d['metric']}): "
                       f"{d['slope']:.2f} ± {d['se']:.2f} over {d['points']} scales")
        for d in summary["per_round"]:
            out.append(f"{d['basis']} {self.variant_label(d['variant'])} loss={d['loss']}: P_L per round {d['logical_error_per_round']:.2e} ± "
                       f"{d['logical_error_per_round_se']:.1e}, acceptance per round {d['acceptance_per_round']:.4f}"
                       + (f", loss-unaware {d['loss_unaware_per_round']:.2e}" if "loss_unaware_per_round" in d else "")
                       + (f", bare {d['bare_per_round']:.2e}" if "bare_per_round" in d else ""))
        return out

    def ok(self, summary: dict) -> bool:
        """Every cross-check passes and the first variant's P_L falls at least as fast as min_slope."""
        first = summary["per_round"][0]["variant"] if summary["per_round"] else None
        s = self.main_slope(summary, first)
        return all(c["passed"] for c in summary["checks"]) and s is not None and s["slope"] > self.min_slope


# ------------------------------------------------------------------ [[4,2,2]]
SCALES_422 = (0.1, 0.3, 1.0, 3.0, 10.0)


def points_422(shots: int) -> list[Point]:
    half = shots // 2
    pts = []
    for rounds in (1, 2, 3, 4):
        for basis in "zx":
            for verify in (True, False):
                pts.append(Point("A", rounds, basis, verify, False, shots, samplers=("ppvm", "stim"), bare=True))
                pts.append(Point("A", rounds, basis, verify, True, half, bare=True))
    for scale in SCALES_422:
        for verify in (True, False):
            hs = ("stim_hs",) if scale <= 1.0 else ()
            pts.append(Point("B", 2, "z", verify, False, shots, scale, samplers=("ppvm", "stim") + hs, bare=True))
    for cls in CLASSES:
        loss = cls == "loss"
        pts.append(Point("C", 2, "z", True, loss, half if loss else shots, keep=(cls,),
                         samplers=("ppvm",) if loss else ("ppvm", "stim")))
    return pts


def extra_422(summary: dict) -> dict:
    """The decoder-ready noisy circuit of 2 rounds, Z basis, verifier on (input for a later decoder)."""
    e = P.memory_experiment(R.css_4_2_2(True), 2, "z", RC.load())
    low = L.lower(keep_classes(e["native_program"], set(CLASSES) - {"loss"}), "GT")
    noisy = decoder_ready(low, e["circuit"])
    dem = noisy.detector_error_model(approximate_disjoint_errors=True)   # PAULI_CHANNEL_2 as disjoint terms, exact to first order
    summary["decoder_ready"] = dict(file="design/examples/memory_422_noisy.stim", rounds=2, basis="z", verify=True,
                                    num_detectors=noisy.num_detectors, num_observables=noisy.num_observables,
                                    dem_errors=sum(1 for i in dem.flattened() if i.type == "error"))
    return {"memory_422_noisy.stim": decoder_ready_text(low, e["circuit"])}


# ------------------------------------------------------------------ Bacon-Shor
BS = (("code", "bacon_shor"),)
ROUNDS_BS = (1, 2, 3, 4, 6)
SCALES_BS = (0.1, 0.2, 0.3, 0.5, 1.0)


def points_bs(shots: int) -> list[Point]:
    pts = []
    for r in ROUNDS_BS:
        for basis in "zx":
            pts.append(Point("E1", r, basis, True, False, shots, samplers=("ppvm", "stim"), bare=True, options=BS))
            pts.append(Point("E1", r, basis, True, True, shots // 4, options=BS))
    for s in SCALES_BS:
        pts.append(Point("E2", 2, "z", True, False, shots, s, samplers=("ppvm", "stim", "stim_hs"), options=BS))
    return pts


# ------------------------------------------------------------------ [[5,1,3]]
ROUNDS_5 = (3, 4, 5, 6)                          # distance 3 needs the preparation and readout checks in separate rounds
SCALES_5 = (0.1, 0.2, 0.3, 0.5, 1.0)


def points_5(shots: int) -> list[Point]:
    """E1 rounds 3-6, both bases, with and without loss, flags on, against one bare atom; E2 noise scales at 3 rounds,
    Z basis, flags on and off. At 3 rounds both circuits have distance 3 under uniform test noise (`CHECKS` ablation "no flags, 3
    rounds"); the unflagged one drops to 2 at 4 rounds."""
    on, off = (("code", "five_qubit"), ("flags", True)), (("code", "five_qubit"), ("flags", False))
    pts = []
    for r in ROUNDS_5:
        for basis in "zx":
            pts.append(Point("E1", r, basis, True, False, shots, samplers=("ppvm", "stim"), bare=True, options=on))
            pts.append(Point("E1", r, basis, True, True, shots // 4, options=on))
    for s in SCALES_5:
        for opts in (on, off):
            pts.append(Point("E2", 3, "z", True, False, shots, s, samplers=("ppvm", "stim", "stim_hs"), options=opts))
    return pts


# ------------------------------------------------------------------ [[5,1,3]] flag break-even (C3)
SCALES_FLAGS = (0.05, 0.1, 0.15, 0.2)
T2_FLAGS_S = (3, 5, 10, 20)                      # echoed T2 in s (option t2_us), set after the noise scale
ROUNDS_FLAGS = 4                                 # the unflagged circuit has distance 2 at 4 rounds (CHECKS five_qubit)
FLAG_TARGET, FLAG_CAP = 0.05, 10_000_000         # adaptive stopping: relative SE of each arm's P_L, most shots per point
ARMS = ("flagged", "unflagged", "unflagged_padded")


@functools.lru_cache(maxsize=None)
def _padded_arm(unflagged: Point, flagged: Point) -> Point:
    return padded(unflagged, build(flagged)[2]["total_duration_us"])


def points_flags(shots: int, max_shots: int = FLAG_CAP) -> list[Point]:
    """Per noise scale and T2: [[5,1,3]] at 4 rounds, Z basis, loss-free, Stim + BP+OSD, with flags, without, and without
    flags padded to the flagged program's duration (every reset lengthened, `sweep.padded`), which separates the flags' hook
    protection from the flagged schedule's extra time. Each point samples batches until its P_L has relative SE FLAG_TARGET
    or `max_shots` (option `adaptive`; `shots` is the first batch). Compiling the padded arm takes a few programs per cell."""
    pts = []
    for s in SCALES_FLAGS:
        for t2 in T2_FLAGS_S:
            common = (("adaptive", (FLAG_TARGET, max_shots)), ("code", "five_qubit"), ("t2_us", t2 * 1e6))
            arm = lambda name, flags: Point("F", ROUNDS_FLAGS, "z", True, False, shots, s, samplers=("stim",),
                                            options=tuple(sorted(common + (("arm", name), ("flags", flags)))))
            on, off = arm("flagged", True), arm("unflagged", False)
            pts += [on, off, _padded_arm(arm("unflagged_padded", False), on)]
    return pts


def ratio_ci(k1: int, n1: int, k2: int, n2: int, level: float = 0.95) -> dict:
    """(k1/n1) / (k2/n2) of two independent binomial rates, with the conditional-binomial (Clopper-Pearson) interval: given
    k1 + k2 failures, k1 is binomial with p = r n1 / (r n1 + n2). `z` is log r over its SE sqrt(1/k1 + 1/k2)."""
    r = (k1 / n1) / (k2 / n2) if k2 and n1 else float("nan")
    a = 1 - level
    lo = beta.ppf(a / 2, k1, k2 + 1) if k1 else 0.0
    hi = beta.ppf(1 - a / 2, k1 + 1, k2) if k2 else 1.0
    to_r = lambda pi: pi / (1 - pi) * n2 / n1 if pi < 1 else float("inf")
    z = math.log(r) / math.sqrt(1 / k1 + 1 / k2) if k1 and k2 else float("nan")
    return dict(ratio=r, ci_low=float(to_r(lo)), ci_high=float(to_r(hi)), level=level, z=z)


@dataclass(frozen=True)
class FlagStudy(Study):
    """The flag break-even grid (`points_flags`); its summary is per (noise scale, T2) cell."""
    kind: str = "flags"

    def summarize(self, rows: list[dict], shots: int) -> dict:
        def opt(r, k):
            return dict(map(tuple, r["options"])).get(k)
        cells = {}
        for r in rows:
            m = r["samplers"]["stim"]
            c = cells.setdefault((r["noise_scale"], opt(r, "t2_us")), dict(noise_scale=r["noise_scale"], t2_s=opt(r, "t2_us") / 1e6, arms={}))
            c["arms"][opt(r, "arm")] = dict(p_fail_any_observable=m["logical_error"], p_fail_any_observable_se=m["logical_error_se"],
                                            failures=m["logical_errors"], shots=m["shots"], duration_us=r["total_duration_us"],
                                            stopped=r["adaptive"]["stopped"], batches=r["adaptive"]["batches"],
                                            reset_us=dict(map(tuple, opt(r, "durations") or ())).get("reset"))
        out = []
        for c in sorted(cells.values(), key=lambda c: (c["noise_scale"], c["t2_s"])):
            a = c["arms"]
            ci = lambda x, y: ratio_ci(a[x]["failures"], a[x]["shots"], a[y]["failures"], a[y]["shots"])
            c["flagged_over_unflagged"] = ci("flagged", "unflagged")
            c["flagged_over_padded"] = ci("flagged", "unflagged_padded")
            c["padded_over_unflagged"] = ci("unflagged_padded", "unflagged")
            c["padded_duration_matches"] = abs(a["unflagged_padded"]["duration_us"] - a["flagged"]["duration_us"]) < 1e-3
            out.append(c)
        return dict(shots=shots, kind=self.kind, rounds=ROUNDS_FLAGS, decoder=self.decoder, target_rel_se=FLAG_TARGET,
                    arms=list(ARMS), rows=rows, cells=out,
                    note="p_fail_any_observable is BP+OSD's logical error over all shots (one observable); ratio CIs are "
                         "conditional-binomial (Clopper-Pearson) at 95%; flagged_over_padded isolates the flags from the "
                         "flagged schedule's duration, padded_over_unflagged the duration alone")

    def report(self, summary: dict) -> list[str]:
        out = []
        for c in summary["cells"]:
            a, fu, fp = c["arms"], c["flagged_over_unflagged"], c["flagged_over_padded"]
            out.append(f"s={c['noise_scale']:g} T2={c['t2_s']:g} s: flagged {a['flagged']['p_fail_any_observable']:.3e}, unflagged "
                       f"{a['unflagged']['p_fail_any_observable']:.3e}, padded {a['unflagged_padded']['p_fail_any_observable']:.3e}; "
                       f"flagged/unflagged {fu['ratio']:.3f} [{fu['ci_low']:.3f}, {fu['ci_high']:.3f}], flagged/padded "
                       f"{fp['ratio']:.3f} [{fp['ci_low']:.3f}, {fp['ci_high']:.3f}]; shots "
                       + "/".join(f"{a[k]['shots']:.0e}" for k in ARMS))
        return out

    def ok(self, summary: dict) -> bool:
        """Every padded arm lasts as long as its flagged arm."""
        return bool(summary["cells"]) and all(c["padded_duration_matches"] for c in summary["cells"])


STUDIES = {
    "css_4_2_2": Study("css_4_2_2", "memory_422.json", points_422, "A", "B", lambda s: s // 2, "postselect", variant_key="verify",
                       variant_names=((True, "on"), (False, "off")), variant_header="Verifier", k=2, extra=extra_422),
    "bacon_shor": Study("bacon_shor", "memory_bs.json", points_bs, "E1", "E2", lambda s: s // 4, "matching", workers=8,
                        doc=("bacon_shor.template.md", "09_bacon_shor.md")),
    "five_qubit": Study("five_qubit", "memory_513.json", points_5, "E1", "E2", lambda s: s // 4, "bposd", variant_key="opt:flags",
                        variant_names=((True, "on"), (False, "off")), variant_header="Flags", workers=8,
                        doc=("five_qubit.template.md", "10_five_qubit.md")),
    "five_qubit_flags": FlagStudy("five_qubit", "memory_513_flags.json", points_flags, "F", "F", lambda s: 0, "bposd",
                                  variant_key="opt:arm", workers=8),
}


# ------------------------------------------------------------------ noiseless checks (scripts.check_memory)
CHECKS = {
    "css_4_2_2": CheckPlan("css_4_2_2", "check_422.json", variants=(({"verify": True}, None), ({"verify": False}, 1)),
                           distance_rounds=2, example=({"verify": True}, 2, "memory_422")),
    "bacon_shor": CheckPlan("bacon_shor", "check_bs.json", distance_rounds=3, allowed_diagnostics=frozenset({"L3-HEATING-RANGE"}),
                            example=({}, 1, "bacon_shor")),
    "five_qubit": CheckPlan("five_qubit", "check_513.json", variants=(({"flags": True}, None), ({"flags": False}, 2)),
                            distance_rounds=4, allowed_diagnostics=frozenset({"L3-HEATING-RANGE"}), example=({"flags": True}, 3, "five_qubit"),
                            compile_rounds=(1, 3, 4),
                            ablations=(("default", {}, 3, 3), ("default", {}, 2, 2), ("default", {}, 1, 1),
                                       ("no flags, 3 rounds", {"flags": False}, 3, 3),
                                       ("one preparation check", {"prep_rounds": 1}, 4, 2),
                                       ("two readout checks", {"readout_rounds": 2}, 4, 2),
                                       ("no flags", {"flags": False}, 4, 2)),
                            dem_audit=tuple(p for p in points_5(1) if p.experiment == "E2")),
    "rotated_surface": CheckPlan("rotated_surface", "check_rotated_surface.json",
                                 variants=(({"d": 3}, None), ({"d": 4}, None)), distance_rounds=3,
                                 allowed_diagnostics=frozenset({"L3-HEATING-RANGE"}), example=({"d": 3}, 1, "rotated_surface")),
    "unrotated_surface": CheckPlan("unrotated_surface", "check_unrotated_surface.json",
                                   variants=(({"d": 3}, None), ({"d": 4}, None)), distance_rounds=3,
                                   allowed_diagnostics=frozenset({"L3-HEATING-RANGE"}), example=({"d": 3}, 1, "unrotated_surface")),
}
