# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Tools for pulse designers and architects (docs/mcp.md, step 5): the CZ error budget, the pulse race, the exact twirl
check, the layout axis and the resource estimate."""
import json
import math

import pytest
import sinter

from oraql.lab import experiment as X
from oraql.lab import sinter_ppvm as SP
from oraql.pulse import twirl as T


def test_cz_budget_matches_the_records():
    b = T.cz_budget()
    rec, ex = T.cz_record()
    assert b["total"]["error"] == pytest.approx(1 - ex["F_avg"])
    assert b["total"]["p_leak"] == pytest.approx(rec["p_leak"][0])
    src = b["sources"]
    assert set(src) == {name for name, _ in T.BUDGET_SOURCES} | {"finite blockade (noise off)"}
    assert all(v["error"] > 0 for k, v in src.items())
    # radiative Rydberg decay and intermediate-state scattering are the two sources of leakage (black-body transfer
    # leaves the atom Rydberg, so it is not leakage)
    assert src["Rydberg T1"]["p_leak"] > 0.3 * b["total"]["p_leak"] and src["scattering"]["p_leak"] > 0.3 * b["total"]["p_leak"]
    assert src["finite blockade (noise off)"]["p_leak"] == pytest.approx(0, abs=1e-12)


def test_layout_is_an_experiment_field():
    t = X.tasks_for({"base": {"code": "bacon_shor", "rounds": 1}, "axes": {"layout": ["fixed", "mobile"]}, "level": "fast"})
    assert [x.json_metadata["layout"] for x in t] == ["fixed", "mobile"]
    assert "layout" not in SP.task(rounds=1).json_metadata          # earlier tasks keep their metadata (and CSV identity)
    with pytest.raises(ValueError, match="layout"):
        SP.task(layout="diagonal")
    fixed = X.compile_report({"code": "bacon_shor", "rounds": 1, "layout": "fixed"})
    mobile = X.compile_report({"code": "bacon_shor", "rounds": 1, "layout": "mobile"})
    assert fixed["layout"] == "fixed" and fixed["move_passes"] < mobile["move_passes"]


def _fake_stats(tasks, shots, p):
    """sinter statistics with exactly the expected number of errors for logical error p[label]."""
    out = []
    for t in tasks:
        m = t.json_metadata
        out.append(sinter.TaskStats(strong_id=m["label"], decoder="ppvm", json_metadata=m, shots=shots,
                                    errors=round(p[m["label"]] * shots), discards=0))
    return out


def test_race_drops_a_clearly_worse_candidate_and_stops():
    exp = {"base": {"code": "css_4_2_2", "rounds": 1}, "level": "fast", "max_shots": 160_000,
           "variants": [{"label": "good", "pulse": "time_optimal_two_pulse"}, {"label": "bad", "pulse": "smooth_phase_sinusoid"},
                        {"label": "close", "pulse": "harmonic3_v3p43"}],
           "race": {"z_drop": 3.0, "first_shots": 10_000}}
    p = {"good": 1e-3, "close": 1.1e-3, "bad": 5e-3}
    seen = []

    def collect(tasks, shots):
        seen.append((shots, sorted(t.json_metadata["label"] for t in tasks)))
        return _fake_stats(tasks, shots, p)
    log = X.run_race(exp, collect)
    assert seen[0] == (10_000, ["bad", "close", "good"])
    assert log["stages"][0]["dropped"] == ["bad"]                 # z = 5 at 10k shots
    assert [s for s, _ in seen] == [10_000, 20_000, 40_000, 80_000, 160_000]       # doubling up to max_shots
    assert "winner" not in log or log["winner"] == "good"
    assert log["ranking"][0]["label"] == "good" and log["ranking"][0]["z_vs_best"] == 0


def test_race_reports_its_winner_to_each_stage():
    exp = {"base": {"code": "css_4_2_2", "rounds": 1}, "level": "fast", "max_shots": 80_000,
           "variants": [{"label": "good"}, {"label": "bad", "pulse": "smooth_phase_sinusoid"}], "race": {"metric": "acceptance"}}
    logs = []
    stats = lambda ts, shots: [sinter.TaskStats(strong_id=t.json_metadata["label"], decoder="ppvm", json_metadata=t.json_metadata,
                                                shots=shots, errors=0, discards=shots // (10 if t.json_metadata["label"] == "good" else 2))
                               for t in ts]
    log = X.run_race(exp, stats, on_stage=lambda lg: logs.append(json.loads(json.dumps(lg))))
    assert log["winner"] == "good" and logs[-1]["winner"] == "good" and len(log["stages"]) == 1


def test_race_needs_one_task_per_candidate():
    with pytest.raises(ValueError, match="one task per candidate"):
        X.race_settings({"base": {"code": "css_4_2_2"}, "axes": {"rounds": [1, 2]},
                         "variants": [{"label": "a"}, {"label": "b", "pulse": "smooth_phase_sinusoid"}], "race": {}})
    with pytest.raises(ValueError, match="two candidates"):
        X.race_settings({"base": {"code": "css_4_2_2"}, "race": {}})


def test_resource_estimate_from_a_fast_sweep():
    ts = X.tasks_for({"base": {"code": "css_4_2_2"}, "axes": {"rounds": [1, 2, 3, 4]}, "level": "fast"})
    p = {1: 1.8e-4, 2: 2.4e-4, 3: 3.0e-4, 4: 3.6e-4}
    stats = [sinter.TaskStats(strong_id=str(t.json_metadata["rounds"]), decoder="ppvm", json_metadata=t.json_metadata,
                              shots=10 ** 7, errors=round(p[t.json_metadata["rounds"]] * 10 ** 7 * 0.9 ** t.json_metadata["rounds"]),
                              discards=round(10 ** 7 * (1 - 0.9 ** t.json_metadata["rounds"]))) for t in ts]
    (e,) = X.resource_estimate(stats, 1e-3)
    assert e["error_per_round"] == pytest.approx(6e-5, rel=0.02) and e["acceptance_per_round"] == pytest.approx(0.9, rel=1e-3)
    assert e["rounds_to_target"] == pytest.approx((1e-3 - 1.2e-4) / 6e-5, rel=0.05)
    assert e["atoms"] == 9 and e["time_to_target_us"] == pytest.approx(e["rounds_to_target"] * e["time_per_round_us"])
    assert e["acceptance_at_target"] == pytest.approx(0.9 ** e["rounds_to_target"], rel=0.01)
    with pytest.raises(ValueError):
        X.resource_estimate(stats, 2.0)


def test_validate_model_on_the_422_memory():
    from oraql.lab.validate import validate_model
    r = validate_model({"code": "css_4_2_2", "rounds": 1})
    assert r["atoms"] == 9 and r["verdict"] == "adequate"
    assert abs(r["relative_difference"]["logical_error"]) < 0.1
    assert 0.75 < r["twirled"]["acceptance"] < 0.9 and math.isfinite(r["lindblad"]["logical_error"])   # 0.80 with lone_atom and distance-timed moves
    with pytest.raises(ValueError, match="11 atoms"):
        validate_model({"code": "bacon_shor", "rounds": 1})
    json.dumps(r)


def test_validate_model_judges_a_fully_detected_observable_on_the_rejected_shots():
    """The ZZ check (repetition, n=2) detects every logical flip, so its logical error is 0 on both sides: the verdict is on
    the rejected shots, not on 0/0 (which used to read "inadequate" from an infinite difference)."""
    from oraql.lab.validate import validate_model
    r = validate_model({"code": "repetition", "code_options": {"n": 2}, "rounds": 1, "profile": "cs133_radnaev2024",
                        "compile": {"allow": ["global_readout"]}})          # Cs mid-circuit readout: outside the envelope
    assert r["twirled"]["logical_error"] == 0 and r["lindblad"]["logical_error"] == 0
    assert r["relative_difference"]["logical_error"] == 0 and math.isfinite(r["relative_difference"]["rejected"])
    assert "rejected shots" in r["explanation"]
    rel = r["relative_difference"]["rejected"]
    assert r["verdict"] == ("adequate" if abs(rel) < 0.1 else "marginal" if abs(rel) < 0.3 else "inadequate")


def test_validate_model_simulates_the_experiments_own_pulse():
    """The Lindblad side used to be the profile's default CZ whatever the pulse, so a miscalibrated or custom pulse was
    compared with the wrong gate. A coherent phase error must move the Lindblad value and, over rounds, grow faster than
    its twirl."""
    from oraql.lab.validate import validate_model
    cfg = {"code": "css_4_2_2", "pulse": "time_optimal_two_pulse"}
    base = validate_model({**cfg, "rounds": 2})
    off = validate_model({**cfg, "rounds": 2, "params": {"phase_rad": 0.15}})
    assert off["lindblad"]["logical_error"] > 2 * base["lindblad"]["logical_error"]
    assert off["relative_difference"]["logical_error"] > 0.3 and off["verdict"] == "inadequate"


@pytest.mark.ppvm
@pytest.mark.slow
def test_validate_model_ppvm_agrees_with_the_exact_value(ppvm_ready):
    from oraql.lab.validate import validate_model
    r = validate_model({"code": "css_4_2_2", "rounds": 1}, ppvm_shots=200_000)
    assert abs(r["ppvm"]["z_vs_twirled"]) < 4
