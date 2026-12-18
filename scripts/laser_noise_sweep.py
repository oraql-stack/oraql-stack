# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Sensitivity of the CZ error to laser intensity noise and laser phase noise, per L1 profile.

Both noise levels are `assumed` in every profile (no paper quotes them), so this sweep is the evidence:
CZ error against rabi_rel_sigma (shot-to-shot relative Rabi error) and against laser_linewidth_khz
(white frequency noise FWHM), the other one held at its profile value, with the measured CZ error marked.
`python -m scripts.laser_noise_sweep` writes design/laser_noise.json, design/laser_noise.log and design/fig/laser_noise.png.
rb87_bluvstein2024 has the same CZ inputs as rb87_evered2023 and is not swept separately.
"""
from __future__ import annotations
import json
from oraql.physical import physical as ph
from oraql.pulse import twirl as T
from oraql.paths import DESIGN

PROFILES = ["rb87_evered2023", "cs133_radnaev2024"]
SIGMAS = [0.0, 0.005, 0.01, 0.015, 0.02, 0.03]
WIDTHS_KHZ = [0.0, 1.0, 3.0, 10.0, 30.0]
OUT = f"{DESIGN}/laser_noise.json"


def cz_err(params) -> float:
    return 1 - T.cz_record(params=params)[1]["F_avg"]


def sweep(pid: str) -> dict:
    pr = ph.load(pid)
    r = {"title": ph.PROFILES[pid].TITLE, "measured": 1 - pr.get("cz_fidelity_measured"),
         "sigma0": pr.get("rabi_rel_sigma"), "width0": pr.get("laser_linewidth_khz"),
         "protocol": T.default_protocol(pr), "at_profile": cz_err(pr)}
    _, e = T.cz_record(intensity=False, phase=False, params=pr)
    r["no_laser_noise"] = 1 - e["F_avg"]
    r["sigma"] = [cz_err(pr.replace(rabi_rel_sigma=s)) for s in SIGMAS]
    r["width"] = [cz_err(pr.replace(laser_linewidth_khz=w)) for w in WIDTHS_KHZ]
    return r


def plot(path: str):
    """The overview figure of the `laser_noise` result document (scripts/result_views.py), paper theme, from the JSON."""
    from oraql.lab import views as V
    from scripts import result_views as RV
    open(path, "wb").write(V.to_png(RV.build("laser_noise"), "overview", "paper", scale=3))


if __name__ == "__main__":
    res = {"sigmas": SIGMAS, "widths_khz": WIDTHS_KHZ, "profiles": {pid: sweep(pid) for pid in PROFILES}}
    json.dump(res, open(OUT, "w"), indent=1)
    plot(f"{DESIGN}/fig/laser_noise.png")
    lines = []
    for pid, r in res["profiles"].items():
        lines.append(f"{pid} [{r['protocol']}]: CZ error {100 * r['no_laser_noise']:.3f}% without laser noise, {100 * r['at_profile']:.3f}% "
                     f"with sigma = {100 * r['sigma0']:g}% and {r['width0']:g} kHz; measured {100 * r['measured']:.3f}%")
        lines.append("  sigma (%):  " + "  ".join(f"{100 * s:g}->{100 * e:.3f}" for s, e in zip(SIGMAS, r["sigma"])))
        lines.append("  width (kHz): " + "  ".join(f"{w:g}->{100 * e:.3f}" for w, e in zip(WIDTHS_KHZ, r["width"])))
    open(f"{DESIGN}/laser_noise.log", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
