# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""CZ pulses from outside oraql: Pulser sequences, protocol classes in another package, or the built-in protocols.

A pulse reference is a string, so it can sit in a sinter task's JSON metadata:
  "time_optimal_two_pulse"     a built-in protocol (oraql.pulse.twirl.PROTOCOLS); its params, if any, are the systematic
                               errors of oraql.pulse.twirl.Miscalibrated (omega_rel, delta_mhz, phase_rad)
  "mypkg.pulses:MyCZ"          a CZProtocol subclass (called with the pulse's params) or instance, in an installed package
  "path/to/sequence.json"      a Pulser sequence in its JSON abstract representation
  None                         the default protocol of the L1 profile

Pulser convention. Pulser drives the ground-Rydberg basis with H = Omega/2 (cos phi sx - sin phi sy) - delta n_r, that is
Omega/2 (e^{i phi}|r><g| + h.c.) - delta |r><r|, which is oraql.pulse.twirl.drive_h1 with |g> -> |1> and Delta = delta.
Units: Pulser amplitude and detuning are in rad/us, phase in rad, time in ns on a 1 ns grid.

Plugins. A reference never runs arbitrary code: only a CZProtocol subclass is called. If an allowlist of top-level
packages is given (argument `allowed`, or the environment variable ORAQL_LAB_PLUGINS="pkg1,pkg2"), a reference outside it
is refused before its module is imported; oraql itself is always allowed. The MCP server always sets an allowlist.
"""
from __future__ import annotations

import importlib
import json
import os
import pathlib

from oraql.pulse import twirl as T

PULSER_DT_US = 1e-3
MAX_PULSE_US = float(os.environ.get("ORAQL_LAB_MAX_PULSE_US", "10"))     # a CZ pulse longer than this is refused


class SegmentsProtocol(T.CZProtocol):
    """Fixed piecewise-constant segments (duration_us, Omega_rad_us, phase_rad, Delta_rad_us). The pulse is absolute:
    the Rabi frequency of the L1 profile is ignored."""

    def __init__(self, name: str, segments: list[tuple[float, float, float, float]]):
        self.name = name
        self._segs = [tuple(float(x) for x in s) for s in segments]

    def segments(self, omega_rad_us: float):
        return list(self._segs)


def _load_pulser(sequence):
    from pulser import Sequence
    if isinstance(sequence, Sequence):
        return sequence
    text = str(sequence)
    if not text.lstrip().startswith("{"):
        text = pathlib.Path(text).read_text()
    return Sequence.from_abstract_repr(text)


def from_pulser(sequence, channel: str | None = None, name: str | None = None) -> SegmentsProtocol:
    """A Pulser `Sequence` (object, JSON text or path to a JSON file) as a CZ protocol. Uses the sequence's only
    ground-rydberg channel unless `channel` names one. Consecutive equal samples merge into one segment."""
    import pulser.sampler
    try:
        seq = _load_pulser(sequence)
    except Exception as e:                     # Pulser raises several types for malformed input
        raise ValueError(f"not a valid Pulser sequence (JSON abstract representation): {e}") from e
    ryd = [c for c, obj in seq.declared_channels.items() if obj.basis == "ground-rydberg"]
    channel = channel or (ryd[0] if len(ryd) == 1 else None)
    if channel is None:
        raise ValueError(f"the sequence has ground-rydberg channels {ryd}; pass channel=")
    s = pulser.sampler.sample(seq).channel_samples[channel]
    segs: list[list[float]] = []
    for om, de, phi in zip(s.amp, s.det, s.phase):
        if segs and (segs[-1][1], segs[-1][2], segs[-1][3]) == (float(om), float(phi), float(de)):
            segs[-1][0] += PULSER_DT_US
        else:
            segs.append([PULSER_DT_US, float(om), float(phi), float(de)])
    if not segs:
        raise ValueError(f"channel {channel} has no samples")
    total = sum(x[0] for x in segs)
    if total > MAX_PULSE_US:
        raise ValueError(f"the pulse lasts {total:g} us, longer than the limit of {MAX_PULSE_US:g} us (ORAQL_LAB_MAX_PULSE_US)")
    return SegmentsProtocol(name or f"pulser:{channel}", [tuple(x) for x in segs])


def allowed_packages(allowed=None) -> set[str] | None:
    """The plugin allowlist: `allowed` if given, else ORAQL_LAB_PLUGINS, else None (no restriction)."""
    if allowed is not None:
        return set(allowed)
    env = os.environ.get("ORAQL_LAB_PLUGINS")
    return None if env is None else {x.strip() for x in env.split(",") if x.strip()}


def resolve(ref: str, allowed=None):
    """The object named by "package.module:attribute". With an allowlist, the package is checked before the import and
    the object's defining module after it (a re-exported foreign function is refused too)."""
    module, _, attr = ref.partition(":")
    if not attr:
        raise ValueError(f"{ref!r} is not of the form 'package.module:attribute'")
    ok = allowed_packages(allowed)
    ok = None if ok is None else ok | {"oraql"}
    if ok is not None and module.split(".")[0] not in ok:
        raise PermissionError(f"{ref!r}: package {module.split('.')[0]!r} is not in the plugin allowlist {sorted(ok)}")
    obj = importlib.import_module(module)
    for part in attr.split("."):
        obj = getattr(obj, part)
    home = getattr(obj, "__module__", None) or getattr(type(obj), "__module__", "")
    if ok is not None and home.split(".")[0] not in ok:
        raise PermissionError(f"{ref!r} is defined in {home!r}, outside the plugin allowlist {sorted(ok)}")
    return obj


def protocol(ref, allowed=None, **params) -> T.CZProtocol | None:
    """The CZ protocol a reference names (module docstring); `params` go to a CZProtocol subclass. None stays None (the
    profile's default protocol)."""
    if ref is None or isinstance(ref, T.CZProtocol):
        if any(params.values()):
            raise TypeError(f"params {sorted(params)} need a named pulse; for the profile default name it, e.g. "
                            f"{T.TIME_OPTIMAL_TWO_PULSE.name!r}")
        return ref
    ref = str(ref)
    if ref in T.PROTOCOLS:
        bad = set(params) - set(T.Miscalibrated.KEYS)
        if bad:
            raise TypeError(f"built-in protocol {ref} takes only the miscalibration params {list(T.Miscalibrated.KEYS)}, "
                            f"not {sorted(bad)}")
        return T.Miscalibrated(T.PROTOCOLS[ref], **params) if any(params.values()) else T.PROTOCOLS[ref]
    if ":" in ref and not ref.endswith(".json") and not ref.lstrip().startswith("{"):
        obj = resolve(ref, allowed)
        if isinstance(obj, type) and issubclass(obj, T.CZProtocol):
            return obj(**params)
        if isinstance(obj, T.CZProtocol):
            if params:
                raise TypeError(f"{ref} is a protocol instance; it takes no params ({sorted(params)})")
            return obj
        raise TypeError(f"{ref} is a {type(obj).__name__}, not a CZProtocol subclass or instance; nothing was called")
    if ref.endswith(".json") or ref.lstrip().startswith("{"):
        return from_pulser(ref, **params)
    raise ValueError(f"unknown pulse reference {ref!r}: not a built-in protocol {sorted(T.PROTOCOLS)}, a "
                     f"'package.module:Name' reference or a Pulser .json file")


def describe(p: T.CZProtocol, omega_rad_us: float) -> dict:
    """JSON summary of a protocol's segments at a Rabi frequency (for reports)."""
    segs = p.segments(omega_rad_us)
    return {"name": p.name, "segments": len(segs), "duration_us": sum(s[0] for s in segs),
            "first": json.loads(json.dumps(segs[0]))}
