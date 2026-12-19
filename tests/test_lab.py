# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""oraql-lab: pulses from outside oraql (Pulser, plugins) and the sinter sampler (docs/research.md)."""
import json
import math

import pytest

from oraql.lab import pulses
from oraql.physical import physical as ph
from oraql.pulse import twirl as T

OMEGA = 2 * math.pi * ph.load().get("rabi_two_photon_mhz")


def time_optimal_pulser(delta_sign: float = 1.0):
    """The built-in time-optimal CZ written as a Pulser sequence on the 1 ns grid (each pulse rounded to whole ns)."""
    from pulser import Pulse, Register, Sequence
    from pulser.devices import MockDevice
    from pulser.waveforms import ConstantWaveform
    seq = Sequence(Register.from_coordinates([(0, 0), (2, 0)], prefix="q"), MockDevice)
    seq.declare_channel("ryd", "rydberg_global")
    for om, phi, delta in [(s[1], s[2], s[3]) for s in T.TIME_OPTIMAL_TWO_PULSE.segments(OMEGA)]:
        n = round(4.29266 / OMEGA * 1e3)
        seq.add(Pulse(ConstantWaveform(n, om), ConstantWaveform(n, delta_sign * delta), phi), "ryd")
    return seq


def test_protocol_object_and_name_give_the_same_record():
    a, _ = T.build_record("time_optimal_two_pulse", generated_at="x")
    b, _ = T.build_record(pulses.protocol("time_optimal_two_pulse"), generated_at="x")
    assert a == b and pulses.protocol(None) is None


def test_plugin_references_resolve():
    assert pulses.protocol("oraql.pulse.twirl:SMOOTH_PHASE") is T.SMOOTH_PHASE
    p = pulses.protocol("oraql.lab.pulses:SegmentsProtocol", name="mine", segments=[(0.1, OMEGA, 0.0, 0.0)])
    assert p.name == "mine" and p.segments(1.0) == [(0.1, OMEGA, 0.0, 0.0)]
    with pytest.raises(ValueError):
        pulses.protocol("no_such_protocol")


def test_pulser_sequence_reproduces_the_time_optimal_cz():
    pytest.importorskip("pulser")
    proto = pulses.from_pulser(time_optimal_pulser().to_abstract_repr(), name="pulser_to")
    assert len(proto.segments(OMEGA)) == 2                       # equal samples merged into two segments
    _, ideal = T.cz_record(proto, noise=False)
    _, built_in = T.cz_record(T.TIME_OPTIMAL_TWO_PULSE)
    _, ours = T.cz_record(proto)
    assert 1 - ideal["F_pro"] < 1e-3                              # still a CZ after rounding to whole ns
    assert ours["F_avg"] == pytest.approx(built_in["F_avg"], abs=2e-4)


def test_pulser_detuning_sign_matters():
    """Pulser's -delta n_r is oraql's -Delta |r><r|; with the opposite sign the pulse is no longer a CZ. (The phase sign
    cannot be checked this way: conjugating every phase conjugates the gate, which is still a CZ.)"""
    pytest.importorskip("pulser")
    flipped = pulses.from_pulser(time_optimal_pulser(delta_sign=-1.0))
    _, e = T.cz_record(flipped, noise=False)
    assert 1 - e["F_pro"] > 1e-2


@pytest.mark.ppvm
@pytest.mark.slow
def test_sinter_runs_ppvm_tasks_with_and_without_loss(ppvm_ready):
    import sinter
    from oraql.lab.sinter_ppvm import PPVMSampler, task
    tasks = [task(rounds=1, loss=False), task(rounds=1, loss=True), task(code="bacon_shor", rounds=1)]
    stats = sinter.collect(num_workers=2, tasks=tasks, custom_decoders={"ppvm": PPVMSampler()}, max_shots=20_000)
    by = {(s.json_metadata["code"], s.json_metadata["loss"]): s for s in stats}
    for s in stats:
        assert s.shots >= 20_000 and 0 <= s.errors <= s.shots - s.discards
    assert by[("css_4_2_2", True)].discards > by[("css_4_2_2", False)].discards     # lost atoms are rejected too
    assert by[("bacon_shor", False)].discards == 0                                    # a correcting decoder keeps every shot


# ------------------------------------------------------------------ plugin safety (docs/mcp.md)
@pytest.fixture
def probe(monkeypatch):
    import sys
    import types
    called = []
    mod = types.ModuleType("probe_pkg")
    mod.side_effect = lambda **kw: called.append(kw)
    mod.Proto = type("Proto", (T.CZProtocol,), {"name": "probe", "segments": lambda self, om: [(0.1, om, 0.0, 0.0)]})
    mod.Proto.__module__ = "probe_pkg"
    monkeypatch.setitem(sys.modules, "probe_pkg", mod)
    return called


def test_a_callable_that_is_not_a_protocol_is_refused_without_being_called(probe):
    with pytest.raises(TypeError, match="nothing was called"):
        pulses.protocol("probe_pkg:side_effect", x=1)
    assert probe == []
    assert pulses.protocol("probe_pkg:Proto").name == "probe"


def test_the_allowlist_refuses_before_import(probe, monkeypatch):
    with pytest.raises(PermissionError, match="allowlist"):
        pulses.protocol("os:getcwd", allowed=["my_research"])
    with pytest.raises(PermissionError):
        pulses.protocol("probe_pkg:Proto", allowed=["my_research"])
    monkeypatch.setenv("ORAQL_LAB_PLUGINS", "probe_pkg")
    assert pulses.protocol("probe_pkg:Proto").name == "probe"                        # allowlisted through the environment
    assert pulses.protocol("oraql.pulse.twirl:SMOOTH_PHASE") is T.SMOOTH_PHASE         # oraql itself is always allowed


def test_code_factories_follow_the_same_rules(probe):
    from oraql.lab.sinter_ppvm import code_spec
    with pytest.raises(PermissionError):
        code_spec("os:getcwd", allowed=["my_research"])
    with pytest.raises(TypeError, match="not a MemorySpec"):
        code_spec("probe_pkg:side_effect")
    assert code_spec("css_4_2_2").name == "css_4_2_2"


def test_bad_pulser_input_is_a_clear_error():
    pytest.importorskip("pulser")
    with pytest.raises(ValueError, match="not a valid Pulser sequence"):
        pulses.from_pulser('{"version": "1", "nonsense": true}')


# ------------------------------------------------------------------ experiment API
def test_describe_pulse_matches_the_packaged_record():
    from oraql.contracts.resources import example
    from oraql.lab import experiment as X
    d = X.describe_pulse()
    cz = next(p for p in example("CalibrationRecord_rb87")["primitives"] if p["primitive"] == "cz")
    # the packaged record was computed on one platform; another platform's BLAS differs in the last digits
    same = lambda a, b: a == pytest.approx(b, rel=1e-9, abs=1e-15)
    assert same(list(d["pauli2"].values()), cz["pauli2"]["p"]) and same(d["p_loss"], cz["p_loss"])
    assert same(d["p_loss_corr"], cz["p_loss_corr"]) and same(d["twirl_residual"], cz["twirl_residual"])
    assert d["noiseless_infidelity"] < 1e-3 and d["top_paulis"][0]["pauli"] in ("IZ", "ZI", "ZZ")      # Z errors dominate


def test_tasks_need_unique_labels():
    from oraql.lab import experiment as X
    with pytest.raises(ValueError, match="unique"):
        X.tasks([{"label": "a"}, {"label": "a"}])
    assert len(X.tasks([{"label": "a"}, {"label": "b"}], rounds=[1, 2], bases=["z", "x"])) == 8


# ------------------------------------------------------------------ background jobs
def _wait(jobs, job_id, timeout=7200):                      # against a hung job, not a slow CI runner
    import time
    t = time.time()
    while jobs.status(job_id)["state"] == "running":
        assert time.time() - t < timeout, "job did not finish"
        time.sleep(1)
    return jobs.status(job_id)


def test_job_limits_and_unknown_ids(tmp_path, monkeypatch):
    from oraql.lab import jobs
    monkeypatch.setenv("ORAQL_LAB_JOBS", str(tmp_path))
    monkeypatch.setenv("ORAQL_LAB_MAX_TASKS", "2")
    with pytest.raises(ValueError, match="ORAQL_LAB_MAX_TASKS"):
        jobs.start(dict(pulses=[{"label": "a"}], rounds=[1, 2, 3]))
    with pytest.raises(ValueError, match="ORAQL_LAB_MAX_SHOTS"):
        jobs.start(dict(pulses=[{"label": "a"}], max_shots=10 ** 9))
    with pytest.raises(KeyError):
        jobs.status("no-such-job")
    with pytest.raises(KeyError):
        jobs.status("../escape")


@pytest.mark.ppvm
@pytest.mark.slow
def test_job_lifecycle_and_cancel(tmp_path, monkeypatch, ppvm_ready):
    import sinter
    from oraql.lab import experiment as X
    from oraql.lab import jobs
    monkeypatch.setenv("ORAQL_LAB_JOBS", str(tmp_path))
    monkeypatch.setenv("ORAQL_LAB_WORKERS", "2")
    j = jobs.start(dict(pulses=[{"label": "default"}], rounds=[1, 2], max_shots=2000))
    assert j["tasks"] == 2
    st = _wait(jobs, j["job_id"])
    assert st["state"] == "done" and {p["shots"] >= 2000 for p in st["progress"]} == {True}
    res = jobs.results(j["job_id"])
    assert res["rows"] == X.summarize(sinter.read_stats_from_csv_files(res["csv"]))
    big = jobs.start(dict(pulses=[{"label": "default"}], rounds=[1], max_shots=10 ** 7))
    assert jobs.status(big["job_id"])["state"] == "running"
    assert jobs.cancel(big["job_id"])["state"] == "cancelled"
    assert [x["job_id"] for x in jobs.list_jobs()][:2] == sorted([j["job_id"], big["job_id"]], reverse=True)


# ------------------------------------------------------------------ experiment axes, decoders, levels (docs/mcp.md step 1)
def _sample(t, shots):
    from oraql.lab.sinter_ppvm import PPVMSampler
    return PPVMSampler().compiled_sampler_for_task(t).sample(shots)


def test_experiment_axes_expand_with_labels_and_nested_overrides():
    from oraql.lab import experiment as X
    exp = {"base": {"overrides": {"t2star_rydberg_us": 3.1}, "compile": {"aod_split": True}},
           "axes": {"rounds": [1, 2], "overrides.rabi_rel_sigma": [0.005, 0.02]},
           "variants": [{"label": "default"}, {"label": "smooth", "pulse": "smooth_phase_sinusoid"}]}
    cfg = X.expand(exp)
    assert len(cfg) == 8 and {c["label"] for c in cfg} == {"default, rabi_rel_sigma=0.005", "default, rabi_rel_sigma=0.02",
                                                         "smooth, rabi_rel_sigma=0.005", "smooth, rabi_rel_sigma=0.02"}
    assert all(c["overrides"]["t2star_rydberg_us"] == 3.1 for c in cfg)                 # base kept under the axis
    assert X.stopping({"target_rse": 0.1}) == {"max_shots": 10 ** 6, "max_errors": 100}
    assert len(X.tasks_for({"axes": {"rounds": [1, 1]}})) == 1                             # identical configurations collapse
    for bad, match in (({"base": {"nonsense": 1}}, "unknown experiment field"), ({"base": {"compile": {"x": 1}}}, "compile options"),
                       ({"decoders": ["nope"]}, "unknown decoder"), ({"base": {"classes": {"x": 1}}}, "channel classes"),
                       ({"level": "medium"}, "level")):
        with pytest.raises(ValueError, match=match):
            X.tasks_for(bad)
    with pytest.raises(KeyError):
        X.tasks_for({"base": {"overrides": {"no_such_parameter": 1.0}}})


def test_all_decoders_see_the_same_samples():
    from oraql.lab import experiment as X
    from oraql.lab.sinter_ppvm import task
    t = task(code="css_4_2_2", decoders=["postselect", "postselect_erasure"], level="fast")
    s = _sample(t, 20_000)
    cc = s.custom_counts
    assert cc["errors:postselect"] == cc["errors:postselect_erasure"] == s.errors      # no loss at level fast: identical
    assert cc["discards:postselect"] == cc["discards:postselect_erasure"] == s.discards
    rows = X.summarize([__import__("sinter").TaskStats(strong_id="x", decoder="ppvm", json_metadata=t.json_metadata,
                                                       shots=s.shots, errors=s.errors, discards=s.discards,
                                                       custom_counts=cc)])
    assert [r["decoder"] for r in rows] == ["postselect", "postselect_erasure"]


def test_fast_level_reproduces_the_stored_loss_free_study_point():
    """design/memory_422.json, experiment A, rounds 1, z, verifier, no loss (PPVM's sample_stim), within 4 standard errors."""
    from oraql.lab.sinter_ppvm import task
    from oraql.paths import DESIGN
    row = next(r for r in json.loads((DESIGN / "memory_422.json").read_text())["rows"]
               if r["experiment"] == "A" and r["rounds"] == 1 and r["basis"] == "z" and r["verify"] and not r["loss"])["samplers"]["ppvm_sample_stim"]
    s = _sample(task(code="css_4_2_2", code_options={"verify": True}, rounds=1, level="fast"), 400_000)
    kept = s.shots - s.discards
    acc, pl = kept / s.shots, s.errors / kept
    assert abs(acc - row["acceptance"]) / math.hypot(math.sqrt(acc * (1 - acc) / s.shots), row["acceptance_se"]) < 4
    assert abs(pl - row["logical_error"]) / math.hypot(math.sqrt(pl / kept), row["logical_error_se"]) < 4


def test_sinter_decoders_run_inside_the_sampler():
    from oraql.lab.sinter_ppvm import task
    s = _sample(task(code="bacon_shor", rounds=1, decoders=["matching", "pymatching"], level="fast"), 50_000)
    a, b = s.custom_counts["errors:matching"], s.custom_counts["errors:pymatching"]
    assert s.discards == 0 and abs(a - b) <= 4 * math.sqrt(a + b + 1)                   # same samples, same matching graph
    with pytest.raises(ValueError, match="cannot see loss"):
        task(code="bacon_shor", decoders=["pymatching"], loss=True, level="full")


def test_overrides_and_channel_classes_change_the_model():
    from oraql.lab.sinter_ppvm import build, task
    base = task(code="css_4_2_2", level="fast").json_metadata
    better = task(code="css_4_2_2", level="fast", overrides={"t2star_rydberg_us": 100.0}).json_metadata
    cz = lambda m: sum(next(p for p in build(m)["record"]["primitives"] if p["primitive"] == "cz")["pauli2"]["p"])
    assert cz(better) < cz(base)
    no_cz = _sample(task(code="css_4_2_2", level="fast", classes={"cz": 0.0}), 50_000)
    with_cz = _sample(task(code="css_4_2_2", level="fast"), 50_000)
    assert no_cz.discards < with_cz.discards                                                # the CZ is the largest error source


def test_plugin_decoders_are_called_through_the_oraql_interface(monkeypatch):
    import sys
    import types
    from oraql.lab.sinter_ppvm import task
    mod = types.ModuleType("probe_dec")

    class Count:
        def decode(self, outcomes, circuit):
            return {"shots": len(outcomes), "accepted": len(outcomes), "logical_errors": 0}
    Count.__module__ = "probe_dec"
    mod.Count = Count
    monkeypatch.setitem(sys.modules, "probe_dec", mod)
    s = _sample(task(code="css_4_2_2", decoders=["probe_dec:Count", "postselect"], level="fast"), 5_000)
    assert s.errors == 0 and s.discards == 0 and s.custom_counts["discards:postselect"] > 0


@pytest.mark.ppvm
@pytest.mark.slow
def test_full_level_erasure_keeps_at_least_as_many_shots(ppvm_ready):
    from oraql.lab.sinter_ppvm import task
    s = _sample(task(code="css_4_2_2", loss=True, decoders=["postselect", "postselect_erasure"], level="full"), 20_000)
    assert s.custom_counts["discards:postselect_erasure"] <= s.custom_counts["discards:postselect"]


def test_fit_scaling_handles_points_with_no_logical_errors():
    import sinter
    from oraql.lab import analysis as A
    from oraql.lab.sinter_ppvm import task
    stats = []
    for r, e in ((1, 0), (2, 3), (3, 7)):                       # the first point has no errors: SE floored, no singular fit
        m = task(rounds=r, level="fast").json_metadata
        stats.append(sinter.TaskStats(strong_id=str(r), decoder="ppvm", json_metadata=m, shots=10_000, errors=e, discards=0))
    (fit,) = A.fit_scaling(stats, "rounds")
    assert fit["error_per_round"] > 0 and math.isfinite(fit["error_per_round_se"])
    one = A.fit_scaling(stats[:1] * 2, "rounds")[0]
    assert "error" in one                                            # two identical rounds: no fit, a message instead


# ------------------------------------------------------------------ data tools (docs/mcp.md step 3)
@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("ORAQL_LAB_DATA", str(tmp_path / "data"))
    (tmp_path / "data").mkdir()
    return tmp_path / "data"


@pytest.mark.slow
def test_fit_parameter_recovers_a_known_value():
    from oraql.lab import data as D
    f_at_2 = T.cz_record(params=ph.load().replace(t2star_rydberg_us=2.0))[1]["F_avg"]
    fit = D.fit_parameter({"quantity": "cz_fidelity", "value": f_at_2}, "t2star_rydberg_us", (1.0, 4.0))
    assert fit["fitted_value"] == pytest.approx(2.0, abs=1e-3) and fit["current_value"] == 3.0 and "not a measurement" in fit["warning"]


def test_fit_parameter_says_when_the_bounds_cannot_reach_the_measurement():
    from oraql.lab import data as D
    with pytest.raises(ValueError, match="widen them"):
        D.fit_parameter({"value": 0.5}, "t2star_rydberg_us", (2.0, 4.0))


def test_export_round_trip(data_dir):
    import stim
    from oraql.lab import data as D
    ex = D.export_samples({"code": "css_4_2_2", "rounds": 2}, shots=20_000, fmt="01")
    assert {"README.md", "model.dem", "circuit_noisy.stim", "metadata.json", "detection_events.01"} <= set(ex["files"])
    read = lambda name, **kw: stim.read_shot_data_file(path=f"{ex['dir']}/{name}.01", format="01", **kw)
    dets = read("detection_events", num_detectors=ex["detectors"])
    obs = read("observable_flips", num_observables=ex["observables"])
    lost = read("measurements_lost", num_measurements=ex["measurements"])
    assert D.postselect_summary(dets, obs, lost) == ex["postselection"] and dets.shape == (20_000, ex["detectors"])
    stim.DetectorErrorModel(open(f"{ex['dir']}/model.dem").read())                    # the DEM parses


def test_compare_detectors_accepts_the_same_model_and_rejects_a_hotter_one(data_dir):
    import shutil
    from oraql.lab import data as D
    cfg = {"code": "css_4_2_2", "rounds": 2}
    same = D.export_samples(cfg, shots=40_000, seed=11)
    hot = D.export_samples(dict(cfg, classes={"cz": 3.0}), shots=40_000, seed=12)
    shutil.copy(f"{same['dir']}/detection_events.b8", data_dir / "same.b8")
    shutil.copy(f"{hot['dir']}/detection_events.b8", data_dir / "hot.b8")
    a = D.compare_detectors(cfg, {"path": "same.b8"}, shots=80_000, seed=13)
    b = D.compare_detectors(cfg, {"path": "hot.b8"}, shots=80_000, seed=13)
    assert a["consistent"] and not b["consistent"] and b["chi2"] > 10 * a["chi2"]
    assert "two_point" in a and a["largest_deviations"][0]["role"] in ("stab", "gadget", "final")
    with pytest.raises(PermissionError):
        D.compare_detectors(cfg, {"path": "../outside.b8"})
    with pytest.raises(ValueError, match="measured rates"):
        D.compare_detectors(cfg, {"rates": [0.1], "shots": 10})


def test_budget_shares_from_results():
    import sinter
    from oraql.lab import data as D
    exp = D.error_budget({"code": "css_4_2_2"}, level="fast")
    assert [v["label"] for v in exp["variants"]] == ["all", "no cz", "no 1q", "no move", "no idle", "no reset", "no readout"]
    from oraql.lab.sinter_ppvm import task
    mk = lambda lab, cls, errors: sinter.TaskStats(strong_id=lab, decoder="ppvm", shots=10_000, errors=errors, discards=0,
                                                  json_metadata=task(label=lab, classes=cls, level="fast").json_metadata)
    (b,) = D.budget([mk("all", {}, 100), mk("no cz", {"cz": 0.0}, 40), mk("no idle", {"idle": 0.0}, 90)])
    shares = {c["cls"]: round(c["share_of_logical_error"], 3) for c in b["classes"]}
    assert shares == {"cz": 0.6, "idle": 0.1} and b["classes"][0]["cls"] == "cz"


def test_physical_documents_go_through_the_experiment_api():
    from oraql.lab import experiment as X
    doc = ph.to_document(params=ph.load("cs133_radnaev2024"))
    doc["profile_id"] = "my_lab_2026"
    t = X.tasks_for({"base": {"physical": doc}, "level": "fast"})[0]
    assert t.json_metadata["profile"] == "my_lab_2026" and t.json_metadata["physical"]["species"] == "Cs133"
    dev = X.describe_device(physical=doc)            # a lab's copy of the Cs profile: the pulse is chosen from V/Omega, not the id
    assert not dev["warnings"] and dev["cz"]["name"] == "sinusoid_v3p43"
    assert X.describe_device(overrides={"c6_ghz_um6": 1e-8})["warnings"]                 # no listed pulse is a CZ there
    assert not X.describe_device(profile="cs133_radnaev2024")["warnings"]
    with pytest.raises(ValueError, match="does not match its schema"):
        X.tasks_for({"base": {"physical": dict(doc, parameters="nope")}})


def test_builtin_pulse_params_are_miscalibrations_not_dropped():
    from oraql.lab.experiment import describe_pulse
    base = describe_pulse("time_optimal_two_pulse")
    assert pulses.protocol("time_optimal_two_pulse", omega_rel=0.0) is T.PROTOCOLS["time_optimal_two_pulse"]
    for key, val in (("omega_rel", 0.02), ("delta_mhz", 0.05), ("phase_rad", 0.05)):
        off = describe_pulse("time_optimal_two_pulse", {key: val})
        assert off["name"] == f"time_optimal_two_pulse[{key}={val:g}]"
        assert off["noiseless_infidelity"] > 2 * base["noiseless_infidelity"]
        assert off["twirl_residual"] > base["twirl_residual"]
    with pytest.raises(TypeError, match="miscalibration params"):
        pulses.protocol("time_optimal_two_pulse", omega=1.0)
    with pytest.raises(TypeError, match="need a named pulse"):
        pulses.protocol(None, omega_rel=0.01)


def test_zero_miscalibration_is_the_base_protocol():
    base = T.PROTOCOLS["time_optimal_two_pulse"]
    m = T.Miscalibrated(base)
    assert m.name == base.name and m.segments(10.0) == base.segments(10.0)


def _program(code="bacon_shor", **base):
    from oraql.lab import experiment as X
    from oraql.lab.sinter_ppvm import build
    t = X.tasks_for({"base": {"code": code, "rounds": 1, **base}, "decoders": ["matching", "matching@nominal"],
                     "level": "fast"})[0]
    return t, build(t.json_metadata)


def test_atom_scale_scales_only_channels_on_that_atom():
    from oraql.lab.programs import scale_atoms
    _, b = _program()
    prog = b["experiment"]["native_program"]
    assert scale_atoms(prog, {}) == prog
    out = scale_atoms(prog, {"3": 10.0})
    for o, o2 in zip(prog["ops"], out["ops"]):
        for ch, ch2 in zip(o["noise"], o2["noise"]):
            if 3 in ch["targets"] and any(ch["p"]) and ch["kind"] in ("pauli1", "pauli2"):
                assert sum(ch2["p"]) == pytest.approx(10 * sum(ch["p"]))
            elif 3 not in ch["targets"]:
                assert ch2 == ch
    only_cz = scale_atoms(prog, {"3": {"cz": 10.0}})
    assert all(ch2 == ch for o, o2 in zip(prog["ops"], only_cz["ops"]) if o["name"] != "cz"
               for ch, ch2 in zip(o["noise"], o2["noise"]))


def test_atom_scale_rejects_impossible_probabilities_and_unknown_atoms():
    from oraql.lab.programs import scale_atoms
    _, b = _program()
    with pytest.raises(ValueError, match="non-CPTP"):
        scale_atoms(b["experiment"]["native_program"], {"3": 1e4})
    with pytest.raises(ValueError, match="names atoms"):
        _program(atom_scale={"99": 2.0})
    with pytest.raises(ValueError, match="no nominal variant"):
        from oraql.lab import experiment as X
        X.tasks_for({"base": {"code": "css_4_2_2"}, "decoders": ["postselect@nominal"], "level": "fast"})


def test_nominal_decoder_ignores_atom_scale():
    t, b = _program(atom_scale={"3": 20.0})
    assert t.json_metadata["atom_scale"] == {"3": 20.0}
    t0, b0 = _program()
    assert "atom_scale" not in t0.json_metadata                 # earlier tasks keep their metadata (and sinter ids)
    assert b["models"]["matching"] != b["models"]["matching@nominal"]
    assert b["models"]["matching@nominal"] == b0["models"]["matching"]


@pytest.mark.slow
def test_a_decoder_that_knows_the_bad_atom_beats_the_nominal_one():
    """Bacon-Shor L=4 (even distance) with one data atom 30x noisier: the DEM decoder that knows it corrects the
    tie-breaking cases that the nominal one gets wrong (the even-distance effect of arXiv:2511.01080)."""
    from oraql.lab.sinter_ppvm import _Compiled
    t, _ = _program(atom_scale={"5": 30.0}, rounds=2)
    r = _Compiled(t.json_metadata).sample(150_000).custom_counts
    assert r["errors:matching"] * 2 < r["errors:matching@nominal"]


class DemProbe:
    """A plugin decoder that asks for the noise model."""
    seen = []

    def __init__(self, dem):
        DemProbe.seen.append(dem)

    def decode(self, outcomes, circuit):
        return {"shots": len(outcomes), "logical_errors": 0}


def test_plugin_decoder_gets_the_detector_error_model(monkeypatch):
    import stim
    from oraql.lab import experiment as X
    from oraql.lab.sinter_ppvm import build
    monkeypatch.setattr(pulses, "resolve", lambda ref, allowed=None: DemProbe)
    DemProbe.seen.clear()
    t = X.tasks_for({"base": {"code": "bacon_shor", "atom_scale": {"0": 5.0}}, "decoders": ["probe:DemProbe", "probe:DemProbe@nominal"],
                     "level": "fast"})[0]
    build(t.json_metadata)
    assert len(DemProbe.seen) == 2 and all(isinstance(d, stim.DetectorErrorModel) for d in DemProbe.seen)
    assert str(DemProbe.seen[0]) != str(DemProbe.seen[1])


def _stats(experiment, errors):
    """sinter statistics with given error counts for the tasks of an experiment (no sampling)."""
    import sinter
    from oraql.lab import experiment as X
    ts = X.tasks_for(experiment)
    return [sinter.TaskStats(strong_id=str(i), decoder="ppvm", json_metadata=t.json_metadata, shots=10**6, errors=e,
                             discards=0) for i, (t, e) in enumerate(zip(ts, errors))]


def test_distance_is_a_row_axis_and_fit_scaling_gives_lambda():
    from oraql.lab import analysis as A
    from oraql.lab import experiment as X
    exp = {"base": {"code": "rotated_surface", "rounds": 3}, "axes": {"distance": [3, 5, 7]}, "level": "fast"}
    ts = X.tasks_for(exp)
    assert [t.json_metadata["code_options"] for t in ts] == [{"d": 3}, {"d": 5}, {"d": 7}]
    assert len({t.json_metadata["label"] for t in ts}) == 1                  # distance stays out of the label
    stats = _stats(exp, [8000, 2000, 500])                                    # Lambda = 4 exactly
    assert [r["distance"] for r in X.summarize(stats)] == [3, 5, 7]
    (fit,) = A.fit_scaling(stats, "distance")
    assert fit["lambda"] == pytest.approx(4.0, rel=0.02) and 0 < fit["lambda_se"] < 0.2
    with pytest.raises(ValueError, match="no distance option"):
        X.tasks_for({"base": {"code": "css_4_2_2", "distance": 3}, "level": "fast"})


def test_fit_scaling_over_a_scale_axis_fits_one_group():
    """An axis over scale puts scale=... in the labels; the fit against scale must still see all its points."""
    from oraql.lab import analysis as A
    exp = {"base": {"code": "bacon_shor", "rounds": 2}, "axes": {"scale": [0.5, 1.0, 2.0]}, "level": "fast"}
    (fit,) = A.fit_scaling(_stats(exp, [250, 1000, 4000]), "scale")
    assert fit["label"] == "default" and fit["slope"] == pytest.approx(2.0, abs=0.05)


def test_rows_carry_a_wilson_interval():
    from oraql.lab import experiment as X
    (row,) = X.summarize(_stats({"base": {"code": "bacon_shor"}, "level": "fast"}, [0]))
    lo, hi = row["logical_error_ci"]
    assert lo == 0.0 and 0 < hi < 1e-5                       # no errors in 10^6 shots: an upper bound, not 0 +- 0
    assert X.wilson(1, 5000)[0] == pytest.approx(3.53e-5, rel=1e-2)


def test_scaling_raises_instead_of_clipping_and_flags_unphysical_idles():
    """Scaled channels are checked for complete positivity and trace preservation: a factor that pushes a group of
    exclusive outcomes past 1 raises (it used to be clipped silently for single entries). Idle dephasing past 1/2 is
    CPTP but no dephasing process reaches it, so compile_report warns."""
    from oraql.lab import experiment as X
    from oraql.lab.programs import CPTP_GROUPS, cptp_violations, scale_atoms, scale_classes
    _, b = _program()
    prog = b["experiment"]["native_program"]
    assert not cptp_violations(prog)
    kinds = {ch["kind"] for o in prog["ops"] for ch in o["noise"]}
    assert kinds <= set(CPTP_GROUPS)
    loss = next(ch["p"][0] for o in prog["ops"] for ch in o["noise"] if ch["kind"] == "loss" and ch["p"][0] > 0)
    with pytest.raises(ValueError, match="not clipped"):
        scale_classes(prog, {"loss": 2 / loss})
    with pytest.raises(ValueError, match="non-CPTP"):
        scale_atoms(prog, {"3": 1e4})
    bad = {"ops": [{"name": "cz", "noise": [{"kind": "correlated_loss", "targets": [0, 1], "p": [0.5, 0.3, 0.1]}]}]}
    assert cptp_violations(bad) and "sum to 1.1" in cptp_violations(bad)[0]
    pz = max(ch["p"][2] for o in prog["ops"] if o["name"] == "idle" for ch in o["noise"] if ch["kind"] == "pauli1")
    rep = X.compile_report({"code": "bacon_shor", "rounds": 1, "classes": {"idle": 0.75 / pz}})   # CPTP, past 1/2
    assert any(d["code"] == "LAB-UNPHYSICAL-IDLE" for d in rep["diagnostics"])
    assert not any(d["code"] == "LAB-UNPHYSICAL-IDLE" for d in X.compile_report({"code": "bacon_shor", "rounds": 1})["diagnostics"])


@pytest.mark.ppvm
@pytest.mark.slow
def test_heralded_classes_add_up_to_the_total(ppvm_ready):
    """Shots with and without a LOST outcome are decoded apart; kept-weighted, the classes give the total exactly, and
    with loss the logical error is higher."""
    import sinter
    from oraql.lab import experiment as X
    from oraql.lab.sinter_ppvm import _Compiled
    t = X.tasks_for({"base": {"code": "bacon_shor", "rounds": 2, "loss": True, "scale": 3.0},
                     "decoders": ["matching", "postselect"], "level": "full"})[0]
    c = _Compiled(t.json_metadata)
    r = c.sample(20_000)
    st = sinter.TaskStats(strong_id="x", decoder="ppvm", json_metadata=t.json_metadata, shots=r.shots, errors=r.errors,
                          discards=r.discards, custom_counts=r.custom_counts)
    for row in X.summarize([st]):
        cl = row["classes"]
        assert cl["clean"]["shots"] + cl["loss"]["shots"] == row["shots"] and cl["loss"]["shots"] > 0
        assert cl["clean"]["errors"] + cl["loss"]["errors"] == row["errors"]
        kept = row["shots"] - row["discards"]
        total = sum(cl[k]["kept"] / kept * cl[k]["logical_error"] for k in cl if cl[k]["kept"])
        assert total == pytest.approx(row["logical_error"], rel=1e-12)
    m = next(r for r in X.summarize([st]) if r["decoder"] == "matching")["classes"]
    assert m["loss"]["logical_error"] > m["clean"]["logical_error"]


def test_echo_adds_pulse_pairs_and_keeps_the_noiseless_detectors_silent():
    """Compile option echo (the default): X(pi) pairs only (the identity), invariants hold, and without noise no detector fires;
    echo false compiles none."""
    import collections
    from oraql.lab import experiment as X
    from oraql.lab.programs import decoder_ready, keep_classes
    from oraql.lab.sinter_ppvm import build, lower
    from oraql.native import compile as CP
    for code in ("css_4_2_2", "bacon_shor"):
        t = X.tasks_for({"base": {"code": code, "rounds": 2, "compile": {"echo": True}}, "level": "fast"})[0]
        b = build(t.json_metadata)
        prog = b["experiment"]["native_program"]
        assert CP.check_native_program(prog) == []
        pulses = collections.Counter(o["targets"][0] for o in prog["ops"] if o["name"] == "rx" and o["source_op"] == -1)
        assert pulses and all(n % 2 == 0 for n in pulses.values())
        quiet = decoder_ready(lower(keep_classes(prog, set())), b["experiment"]["circuit"])
        dets, obs = quiet.compile_detector_sampler().sample(64, separate_observables=True)
        assert not dets.any() and not obs.any()
    plain = X.tasks_for({"base": {"code": "css_4_2_2", "rounds": 2, "compile": {"echo": False}}, "level": "fast"})[0]
    assert not any(o["name"] == "rx" and o["source_op"] == -1 for o in build(plain.json_metadata)["experiment"]["native_program"]["ops"])


def test_classes_survive_sinter_dropping_zero_counts():
    """At level fast no shot has loss; sinter drops the zero count, and the classes must still be reported."""
    import collections
    import sinter
    from oraql.lab import experiment as X
    t = X.tasks_for({"base": {"code": "css_4_2_2"}, "level": "fast"})[0]
    st = sinter.TaskStats(strong_id="x", decoder="ppvm", json_metadata=t.json_metadata, shots=1000, errors=3, discards=10,
                          custom_counts=collections.Counter({"shots:clean": 1000, "errors:postselect": 3, "discards:postselect": 10}))
    (row,) = X.summarize([st])
    assert row["classes"]["clean"]["shots"] == 1000 and row["classes"]["loss"]["shots"] == 0
    assert row["classes"]["clean"]["logical_error"] == row["logical_error"]
    # the empty class has no logical error: None, not NaN, so rows compare equal and are valid JSON
    assert row["classes"]["loss"]["logical_error"] is None and row["classes"]["loss"]["fraction"] == 0.0
    assert X.summarize([st]) == X.summarize([st])
    json.dumps(X.summarize([st]), allow_nan=False)


def test_rates_with_nothing_kept_are_none_and_consumers_cope():
    """A task whose shots were all discarded: logical error and its SE are None; compare, the race ranking and the
    budget treat that as missing rather than raising or sorting NaN."""
    import collections

    import sinter
    from oraql.lab import analysis as A
    from oraql.lab import data as D
    from oraql.lab import experiment as X

    def stats(label, errors, discards):
        t = X.tasks_for({"base": {"code": "css_4_2_2"}, "variants": [{"label": label}], "level": "fast"})[0]
        cc = collections.Counter({"shots:clean": 100, "errors:postselect": errors, "discards:postselect": discards})
        return sinter.TaskStats(strong_id=label, decoder="ppvm", json_metadata=t.json_metadata, shots=100, errors=errors,
                                discards=discards, custom_counts=cc)
    empty, good = stats("all", 0, 100), stats("no cz", 1, 10)
    (row,) = X.summarize([empty])
    assert row["logical_error"] is None and row["logical_error_se"] is None and row["acceptance"] == 0.0
    c = A.compare([empty, good], {"label": "all"}, {"label": "no cz"})
    assert c["logical_error_diff"] is None and c["logical_error_z"] is None
    assert c["acceptance_diff"] == -0.9 and c["significant"] is True        # the acceptance still compares
    rank = X.race_ranking([empty, good], z_drop=3.0)
    assert [r["label"] for r in rank] == ["no cz", "all"] and rank[1]["z_vs_best"] is None and rank[1]["out"] is False
    (b,) = D.budget([empty, good])
    assert b["classes"][0]["share_of_logical_error"] is None
