# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""`GateResponse` documents: L2's CZ error tabulated against an L1 input, for consumers that do not run L2
(to price a Rabi-noise budget, say). Each node is one `twirl.cz_record` call (a few seconds).

The Rabi curve is tabulated at nodes equally spaced in sigma^2, where the quasi-static error is smooth, and is read back
by PCHIP in sigma^2 (`interpolate`); the probes record how far that is from direct calls between the nodes."""
from __future__ import annotations

from importlib.metadata import version as package_version

import numpy as np
from scipy.interpolate import PchipInterpolator

from oraql.contracts.versions import version
from oraql.physical import physical as ph
from oraql.pulse import twirl

PROBES = (0.0037, 0.0123, 0.0471, 0.1)


def cz_error(params: ph.Params, **inputs) -> float:
    """1 - F_avg of the CZ of `params` with the given entries replaced, for example `rabi_rel_sigma=0.01`."""
    _, extra = twirl.cz_record(params=params.replace(**{k: float(v) for k, v in inputs.items()}) if inputs else params)
    return 1.0 - float(extra["F_avg"])


def interpolate(curve: dict, x: float) -> float:
    """The metric at input `x` as the document says to read it (`pchip_in_square`, constant beyond the last node)."""
    if curve["interpolation"] != "pchip_in_square":
        raise ValueError(f"unknown interpolation {curve['interpolation']!r}")
    nodes = np.asarray(curve["nodes"])
    f = PchipInterpolator(nodes**2, curve["values"])
    return float(f(min(float(x), float(nodes[-1])) ** 2))


def rabi_response(params: ph.Params | str | None = None, sigma_max: float = 0.4, n: int = 25, probes=PROBES) -> dict:
    """`GateResponse` of the CZ against `rabi_rel_sigma` from 0 to `sigma_max`, every other entry at the profile's value."""
    pr = ph.resolve(params)
    nodes = [float(x) for x in np.sqrt(np.linspace(0.0, sigma_max**2, n))]
    curve = {"input": "rabi_rel_sigma", "unit": "1", "interpolation": "pchip_in_square", "nodes": nodes,
             "values": [cz_error(pr, rabi_rel_sigma=s) for s in nodes], "probes": list(probes)}
    curve["max_interpolation_error"] = max(abs(interpolate(curve, s) - cz_error(pr, rabi_rel_sigma=s)) for s in probes)
    return {"schema_version": version("gate_response.json"), "physical_ref": ph.doc_hash(ph.to_document(params=pr))[:16],
            "profile_id": pr.profile_id, "gate": "cz", "cz_protocol": twirl.default_protocol(pr), "metric": "one_minus_f_avg",
            "generator": f"oraql.pulse.response.rabi_response, oraql-atoms {package_version('oraql-atoms')}", "curves": [curve]}


def check(doc: dict, params: ph.Params | str | None = None, points=(0.0, 0.01)) -> float:
    """Largest |document - direct cz_record| at `points`, for a document claimed to describe `params`."""
    pr = ph.resolve(params)
    if doc["physical_ref"] != ph.doc_hash(ph.to_document(params=pr))[:16]:
        raise ValueError(f"GateResponse is for physical_ref {doc['physical_ref']}, not for profile {pr.profile_id}")
    curve = next(c for c in doc["curves"] if c["input"] == "rabi_rel_sigma")
    return max(abs(interpolate(curve, s) - cz_error(pr, rabi_rel_sigma=s)) for s in points)
