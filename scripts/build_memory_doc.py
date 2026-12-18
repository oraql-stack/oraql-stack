# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Generate design/08_memory_422.md from design/templates/memory_422.template.md and the results of check_422 and
memory_422. Run: python -m scripts.build_memory_doc"""
import json

from oraql.native import compile as CP
from oraql.paths import DESIGN, FULL_DM, TEMPLATES
from oraql.physical import physical as ph
from oraql.testing import report
from oraql.testing.analysis import find
from oraql.testing.studies import STUDIES


def e(x, d=2):
    if x != x:
        return "–"
    return "0" if x == 0 else (f"{x:.{d}e}" if abs(x) < 1e-2 else f"{x:.{d + 2}f}")


def pm(s):
    if s["logical_error"] == 0:
        return f"0 of {s['accepted']:,}"
    return f"{e(s['logical_error'])} ± {e(s['logical_error_se'], 1)}"


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def main():
    ck = json.loads((DESIGN / "check_422.json").read_text())
    R = json.loads((DESIGN / "memory_422.json").read_text())
    st = STUDIES["css_4_2_2"]
    main_s = lambda r: r["samplers"].get("ppvm_gt_api") or r["samplers"]["ppvm_sample_stim"]
    bare_s = lambda r: r["bare"].get("ppvm_gt_api") or r["bare"]["ppvm_sample_stim"]
    sub = report.substitutions(st, ck, R)          # check, compile, rounds, per-round and sweep tables; cross-check

    dist = {(d["basis"], d["verify"]): d for d in ck["distance"]}
    sub["hook_example"] = " and ".join(f"`{x['fault']}`" for b in "zx" for x in dist[(b, False)]["examples"][:1])
    sub["round_ms_v"] = f"{ck['round_time_us']['True'] / 1e3:.3f}"
    sub["round_ms_nv"] = f"{ck['round_time_us']['False'] / 1e3:.3f}"
    sub["spacing"] = f"{ph.get('gate_spacing_um'):g}"
    sub["rmin"] = f"{CP.r_min_um():.2f}"
    A = [r for r in R["rows"] if r["experiment"] == "A"]
    ver = [d for d in R["per_round"] if d["variant"]]
    nv = [d["logical_error_per_round"] for d in R["per_round"] if not d["variant"]]
    zmax = max(abs(d["logical_error_per_round"]) / d["logical_error_per_round_se"] for d in ver)
    cross = [r["rounds"] for r in sorted(A, key=lambda r: r["rounds"]) if r["basis"] == "z" and not r["verify"] and not r["loss"]
             and main_s(r)["logical_error"] > bare_s(r)["logical_error"]]
    sub["per_round_note"] = (
        f"With the verifier, $P_L$ grows by {e(min(d['logical_error_per_round'] for d in ver))} to "
        f"{e(max(d['logical_error_per_round'] for d in ver))} per round, "
        f"at most {zmax:.1f} standard errors from zero, so most accepted errors come from preparation and final readout. "
        f"Without the verifier, $P_L$ grows by {e(min(nv))} to {e(max(nv))} per round"
        + (f", and in the Z basis it is above the bare baseline from round {cross[0]} on." if cross else "."))
    sv, snv = find(R["slopes"], variant=True), find(R["slopes"], variant=False)
    sub["slope_v"] = f"{sv['slope']:.2f} ± {sv['se']:.2f}" if sv else "–"
    sub["slope_nv"] = f"{snv['slope']:.3f} ± {snv['se']:.3f}" if snv else "–"
    C = [r for r in R["rows"] if r["experiment"] == "C"]
    sub["budget_table"] = table(["Channel class kept", "Rejected", "$P_L$ (accepted)"],
                                [[", ".join(r["classes"]), f"{1 - main_s(r)['acceptance']:.4f}", pm(main_s(r))] for r in C])
    allr = next(r for r in A if r["rounds"] == 2 and r["basis"] == "z" and r["verify"] and r["loss"])
    worst = min(C, key=lambda r: main_s(r)["acceptance"])
    sub["budget_note"] = (f"Single classes alone sum to {e(sum(main_s(r)['logical_error'] for r in C))}, against "
                          f"{e(main_s(allr)['logical_error'])} with every class on, so most accepted logical errors pair faults from two "
                          f"different classes. The largest source of rejections is {', '.join(worst['classes'])} "
                          f"({1 - main_s(worst)['acceptance']:.1%} of shots).")
    dr = R["decoder_ready"]
    sub["dr_det"], sub["dr_obs"], sub["dr_err"] = dr["num_detectors"], dr["num_observables"], dr["dem_errors"]
    sub["heating"] = f"{ph.get('move_heating_quanta'):g}"
    sub.update(overnight_sections())
    sub.update(full_dm_sections())
    t = (TEMPLATES / "memory_422.template.md").read_text()
    for k, v in sub.items():
        t = t.replace("{{" + k + "}}", str(v))
    assert "{{" not in t, t[t.index("{{"):t.index("{{") + 40]
    (DESIGN / "08_memory_422.md").write_text(t)
    print("wrote design/08_memory_422.md")



# ------------------------------------------------------------------ section 6: overnight checks and sweeps
def _load(path):
    return json.loads(path.read_text()) if path.exists() else None


def _b11_best(rows) -> str:
    """One sentence per basis: the lowest loss-free P_L among B11's picks by P_L, against the default, in standard errors."""
    out = []
    for b in "zx":
        sel = [r for r in rows if r["basis"] == b and not r["loss"]]
        d = next(r for r in sel if r["chosen_by"] == "default")
        best = min((r for r in sel if r["chosen_by"] == "P_L"), key=lambda r: r["logical_error"])
        z = (d["logical_error"] - best["logical_error"]) / (d["logical_error_se"] ** 2 + best["logical_error_se"] ** 2) ** 0.5
        out.append(f"{b.upper()} basis, loss-free: {best['cat']['layers']} verify {best['cat']['verify']} gives {e(best['logical_error'])} against "
                   f"the default's {e(d['logical_error'])}, {abs(z):.1f} standard errors {'below' if z > 0 else 'above'} it.")
    return "Lowest confirmed pick by $P_L$. " + " ".join(out)


def overnight_sections() -> dict:
    """Tables of section 6 from the overnight JSON files; an experiment that has not run reads 'not run'."""
    O = DESIGN / "overnight"
    sub = {}
    rows = []
    rc = _load(DESIGN / "check_random_circuits.json")
    if rc:
        rows.append(["A2 random Clifford circuits through L4, L3, B (noiseless, exact affine-subspace test, both PPVM samplers)",
                     f"{rc['n']} circuits, {rc['measurements']} measurements, {rc['failures']} failures"])
    be = _load(DESIGN / "check_422_backend.json")
    if be:
        rows.append(["A3 PPVM Python-API path against sample_stim, loss-free", f"{len(be['a3'])} comparisons, max \\|z\\| {max(abs(x['z']) for x in be['a3']):.2f}"])
        rows.append(["A4 loss-only acceptance against the exact survival product", f"max \\|z\\| {max(abs(x['z']) for x in be['a4']):.2f}"])
        za = [q["z"] for x in be["a4"] for q in x["per_atom"]]
        rows.append(["A4 per-atom lost fraction against analytic survival", f"{len(za)} atom-configs, max \\|z\\| {max(abs(z) for z in za):.2f}"])
        rows.append(["A4 LOST persists in later measurements", "every shot" if all(x["persistence"] for x in be["a4"]) else "**violated**"])
    dm = _load(DESIGN / "check_dem.json")
    if dm:
        lo = {r["scale"]: r for r in dm["leading_order"]}
        rows.append(["A5 DEM sampling against circuit sampling (x1)", f"z {dm['dem_vs_circuit']['z']['acceptance']:+.2f} (acceptance), {dm['dem_vs_circuit']['z']['logical_error']:+.2f} (P_L)"])
        rows.append(["A5 weight-2 DEM pair prediction of P_L, measured/predicted",
                     ", ".join(f"x{s:g}: {lo[s]['ratio']:.2f} ({lo[s]['measured']['logical_errors']} events)" for s in sorted(lo))])
    si = _load(DESIGN / "check_sinter.json")
    if si:
        rows.append(["A11 L5 decode against sinter postselection (decoder-ready circuit)",
                     f"{si['shots']:,} shots each: acceptance z {si['z']['acceptance']:+.2f}, P_L z {si['z']['logical_error']:+.2f}; "
                     f"PyMatching correction without postselection P_L {e(si['sinter']['matching']['logical_error'])}"])
    po = _load(DESIGN / "check_pauli_order.json")
    if po:
        rows.append(["A12 asymmetric pauli1 and 15-entry pauli2 channels: PPVM PauliSum against the density-matrix reference; sampled paths",
                     f"{po['n']} programs: max \\|PS − DM\\| {po['max_exact_diff']:.1e}; sampled max \\|z\\| {po['max_abs_z']:.2f} "
                     f"({po['n_above_3sigma']} of {po['n_sampled']} above 3)"])
    cl = _load(DESIGN / "check_correlated_loss.json")
    if cl:
        rows.append(["A13 PPVM correlated_loss_channel with p2 > 0 (p = " + ", ".join(f"{v:g}" for v in cl["p"]) + ")",
                     f"both alive: chi2 p {cl['both_alive']['p_value']:.2f}; partner lost first: z {cl['atom0_lost_first']['z']:+.2f}, {cl['atom1_lost_first']['z']:+.2f}"])
    gh = _load(DESIGN / "check_ghz_compiled.json")
    if gh:
        rows.append(["A6 compiled GHZ: LossyPauliSum against the density-matrix reference", f"max \\|LPS − DM\\| {max(abs(r['lps_minus_dm']) for r in gh['rows']):.1e}"])
        rows.append(["A6 compiled GHZ: sampled tableau against the density-matrix reference", f"max \\|z\\| {max(abs(r['z']) for r in gh['rows']):.2f}"])
    fz = _load(DESIGN / "check_feasibility.json")
    if fz:
        for r in fz["rows"]:
            rows.append([f"A9 AOD passes, verifier {'on' if r['verify'] else 'off'}, {'aod_split on (default)' if r['aod_split'] else 'aod_split off'}",
                         f"{r['infeasible_round1']} of {r['passes_round1']} infeasible, round {r['round_time_us'] / 1e3:.2f} ms, max n̄ per round {r['nbar_per_round_max']:.2f} "
                         f"(peak {r['nbar_peak_recool_on_reset']:.2f} if reset recools)"])
    sub["overnight_checks"] = table(["Check", "Result"], rows) if rows else "not run"

    def ms(r):
        return r["samplers"].get("ppvm_gt_api") or r["samplers"].get("ppvm_sample_stim")

    b1 = _load(O / "B1.json")
    sub["b1"] = "not run" if not b1 else table(
        ["Basis", "Loss", "$P_L$ per round, encoded", "$P_L$ per round, bare", "Acceptance per round"],
        [[k[0].upper(), "yes" if "lossTrue" in k else "no", f"{e(v['logical_error_per_round'])} ± {e(v['logical_error_per_round_se'], 1)}",
          f"{e(b1['summary'][k + '_bare']['logical_error_per_round'])} ± {e(b1['summary'][k + '_bare']['logical_error_per_round_se'], 1)}",
          f"{v['acceptance_per_round']:.4f}"] for k, v in b1["summary"].items() if not k.endswith("_bare")]) + \
        ("\n\nWeighted linear fit over 1 to 10 rounds (verifier on). These runs predate T1 in L3's idle (2026-11), when the idle "
         "was pure dephasing, so the bare Z-basis memory does not decay; with T1 it decays only through T1. It is no benchmark for a memory "
         "that must protect both bases; the X-basis rows are the fair comparison.")
    b2 = _load(O / "B2.json")
    sub["b2"] = "not run" if not b2 else table(
        ["Rounds", "Class", "Factor", "Accepted", "$P_L$", "Elasticity of rejection", "Elasticity of $P_L$"],
        [[r["rounds"], r["cls"], f"{r['factor']:g}", f"{r['acceptance']:.4f}", f"{e(r['logical_error'])} ± {e(r['logical_error_se'], 1)}",
          f"{r['elasticity_rejection']:.2f}", f"{r['elasticity_logical_error']:.2f}"] for r in b2["summary"]]) + \
        "\n\nElasticity = d log(quantity) / d log(factor), from the ×0.5 and ×2 points against the unscaled point."
    b3 = _load(O / "B3.json")
    sub["b3"] = "not run" if not b3 else table(
        ["Move (us)", "Imaging (us)", "T2 (s)", "Loss", "Duration, 2 rounds (ms)", "Accepted", "$P_L$", "Bare $P_L$"],
        [[f"{r['move_us']:g}", f"{r['imaging_us']:g}", f"{r['t2_us'] / 1e6:g}", "yes" if r["loss"] else "no", f"{r['duration_us'] / 1e3:.2f}",
          f"{r['acceptance']:.4f}", f"{e(r['logical_error'])} ± {e(r['logical_error_se'], 1)}", e(r["bare"]) if r["bare"] is not None else "–"]
         for r in b3["summary"]])
    b4 = _load(O / "B4.json")
    if b4:
        lf = sorted([r for r in b4["summary"]["rows"] if not r["loss"]], key=lambda r: r["logical_error"])
        ls = sorted([r for r in b4["summary"]["rows"] if r["loss"]], key=lambda r: -r["acceptance"])
        fmt_cat = lambda c: f"{c['layers']} verify {c['verify']}"
        sub["b4"] = (f"{b4['summary']['n_distance2']} of {b4['summary']['n_variants']} cat-state variants (every depth-2 CX tree × every verifier pair) "
                     "keep circuit distance 2. Best five by loss-free $P_L$ (2 rounds, Z) and by acceptance with loss:\n\n" +
                     table(["Variant", "$P_L$, loss-free"], [[fmt_cat(r["cat"]), f"{e(r['logical_error'])} ± {e(r['logical_error_se'], 1)}"] for r in lf[:5]]) + "\n\n" +
                     table(["Variant", "Accepted, with loss", "Duration (ms)"], [[fmt_cat(r["cat"]), f"{r['acceptance']:.4f}", f"{r['duration_us'] / 1e3:.2f}"] for r in ls[:5]]))
    else:
        sub["b4"] = "not run"
    b9 = _load(O / "B9.json")
    sub["b9"] = "B9 not run" if not b9 else (
        f"With feasible AOD passes (`aod_split`), the default tree takes {b9['summary']['default']['round_us'] / 1e3:.2f} ms per round and the fastest "
        f"variant {b9['summary']['screen_best'][0]['round_us'] / 1e3:.2f} ms. Memories with `aod_split`:\n\n" +
        table(["Variant", "Loss", "Round (ms)", "$P_L$ per round", "Acceptance per round", "$P_L$ at 4 rounds"],
              [[f"{r['cat']['layers']} verify {r['cat']['verify']}", "yes" if r["loss"] else "no", f"{r['round_us'] / 1e3:.2f}",
                f"{e(r['logical_error_per_round'])} ± {e(r['logical_error_per_round_se'], 1)}", f"{r['acceptance_per_round']:.4f}",
                f"{e(r['rounds_4']['logical_error'])} ± {e(r['rounds_4']['logical_error_se'], 1)}"] for r in b9["summary"]["rows"]]))
    b11 = _load(O / "B11.json")
    sub["b11"] = "B11 not run" if not b11 else (
        "Confirmation (B11): the variants picked from B4 rerun with fresh seeds and 5x the shots (2 rounds). The best of 96 noisy "
        "estimates is biased low, so the picks by $P_L$ regress towards the default:\n\n" +
        table(["Picked by", "Variant", "Basis", "Loss", "Accepted", "$P_L$"],
              [[r["chosen_by"], f"{r['cat']['layers']} verify {r['cat']['verify']}", r["basis"].upper(), "yes" if r["loss"] else "no",
                f"{r['acceptance']:.4f} ± {r['acceptance_se']:.4f}", f"{e(r['logical_error'])} ± {e(r['logical_error_se'], 1)}"]
               for r in sorted(b11["summary"], key=lambda r: (r["loss"], r["basis"], r["chosen_by"]))]) + "\n\n" + _b11_best(b11["summary"]))
    b10 = _load(O / "B10.json")
    sub["b10"] = "not run" if not b10 else table(
        ["Imaging dephasing", "Loss", "$P_L$ per round", "Acceptance per round"],
        [["on" if r["imaging_dephasing"] else "off", "yes" if r["loss"] else "no", f"{e(r['logical_error_per_round'])} ± {e(r['logical_error_per_round_se'], 1)}",
          f"{r['acceptance_per_round']:.4f}"] for r in b10["summary"]]) + \
        "\n\nRounds 1 to 4, Z basis, verifier on. With the option, atoms in R while another atom is imaged get `local_imaging_dephasing` scaled by their time in the field (04 section 3)."
    b8 = _load(O / "B8.json")
    if b8:
        h = b8.get("hook_check", {})
        sub["b8"] = ("The memory is compiled with `feedforward_wait` (each coupling waits for its verifier result; round "
                     f"{b8['round_time_us']['feedforward_wait'] / 1e3:.2f} ms instead of the static schedule's), and shots run op by op on PPVM's "
                     "GeneralizedTableau ([rus.py](../scripts/rus.py)). A failed verifier triggers another attempt of the stabilizer's cat block "
                     f"({b8['round_time_us']['block_us']:.0f} us, everyone else idling), up to k attempts in all. Checks: k = 1 reproduces "
                     f"run_gt_api (z {b8['k1_check']['z']['acceptance']:+.2f}, {b8['k1_check']['z']['logical_error']:+.2f}); a certain hook fault "
                     f"is caught and removed by one retry ({'pass' if h.get('ok') else 'not recorded'}).\n\n" +
                     table(["Rounds", "k", "Loss", "Accepted", "$P_L$", "Mean retries per shot"],
                           [[r["rounds"], r["k"], "yes" if r["loss"] else "no", f"{r['acceptance']:.4f}",
                             f"{e(r['logical_error'])} ± {e(r['logical_error_se'], 1)}", f"{r['mean_retries']:.3f}"]
                            for r in sorted(b8["rows"], key=lambda r: (r["loss"], r["rounds"], r["k"]))]))
    else:
        sub["b8"] = "not run"
    b5 = _load(O / "B5.json")
    sub["b5"] = "not run" if not b5 else table(
        ["Rounds", "CZ loss", "Only loss channels", "Accepted", "Exact (loss only)", "z"],
        [[r["r"], "correlated" if r["corr_loss"] else "independent", "yes" if r["loss_only"] else "no", f"{r['acceptance']:.4f} ± {r['acceptance_se']:.4f}",
          f"{r['exact']:.4f}" if "exact" in r else "–", f"{r['z']:+.2f}" if "z" in r else "–"] for r in b5["summary"]]) + \
        "\n\nThe exact loss-only acceptance does not depend on $p_2$ (the loss of the second atom given the first is lost), so this does not test $p_2 > 0$."
    b6 = _load(O / "B6.json")
    sub["b6"] = "not run" if not b6 else table(
        ["Profile, verifier, loss", "Round (ms)", "$P_L$ per round", "Acceptance per round", "$P_L$ at 4 rounds"],
        [[k.replace("_verify", ", verifier ").replace("_loss", ", loss "), f"{v['round_time_us'] / 1e3:.2f}",
          f"{e(v['logical_error_per_round'])} ± {e(v['logical_error_per_round_se'], 1)}", f"{v['acceptance_per_round']:.4f}",
          f"{e(v['rounds_4']['logical_error'])} ± {e(v['rounds_4']['logical_error_se'], 1)}"] for k, v in b6["summary"].items()])
    b7 = _load(O / "B7.json")
    sub["b7"] = "not run" if not b7 else table(
        ["Basis", "Rounds", "Accepted, postselect", "Accepted, erasure", "$P_L$, postselect", "$P_L$, erasure", "Erasures recovered"],
        [[r["basis"].upper(), r["rounds"], f"{r['acceptance_postselect']:.4f}", f"{r['acceptance_erasure']:.4f}",
          f"{e(r['logical_error_postselect'])} ± {e(r['logical_error_postselect_se'], 1)}", f"{e(r['logical_error_erasure'])} ± {e(r['logical_error_erasure_se'], 1)}",
          r["erasures_recovered"]] for r in b7["summary"]]) + "\n\nBoth decoders on the same shots."
    return sub


# ------------------------------------------------------------------ section 7: exact density matrix
MODE_NAMES = ("lindblad", "lindblad_rabi", "lindblad_xtalk")


def full_dm_sections() -> dict:
    D = _load(FULL_DM / "memory_422.json")
    keys = ("full_dm_ppvm", "full_dm_rabi", "full_dm_shifts", "full_dm_xtalk", "full_dm_t2star", "full_dm_draws", "full_dm_ground")
    if not D:
        return {k: "not run" for k in keys}
    sub = {}
    c = D["ppvm_comparison"]
    tw = sorted((r for r in D["rows"] if r["mode"] == "twirled"), key=lambda r: (r["basis"], not r["verify"], r["loss"], r["rounds"]))
    sub["full_dm_ppvm"] = (
        f"`twirled` uses each op's own Pauli and loss channels, the ones PPVM samples. Over {c['comparisons']} comparisons with "
        f"the PPVM rows of section 4.1 (acceptance and $P_L$, z = (PPVM − exact) / SE of PPVM), the largest |z| is "
        f"{c['max_abs_z']:.2f}, and {c['above_3']} are above 3. This checks PPVM, the lowering and the decoder on the full 9-atom program.\n\n"
        + table(["Basis", "Verifier", "Loss", "Rounds", "Accepted, exact", "Accepted, PPVM", "$P_L$, exact", "$P_L$, PPVM", "z ($P_L$)"],
                [[r["basis"].upper(), "on" if r["verify"] else "off", "yes" if r["loss"] else "no", r["rounds"],
                  f"{r['result']['acceptance']:.4f}", f"{r['ppvm']['acceptance']:.4f}", e(r["result"]["logical_error"]),
                  f"{e(r['ppvm']['logical_error'])} ± {e(r['ppvm']['logical_error_se'], 1)}", f"{r['ppvm']['z_logical_error']:+.2f}"]
                 for r in tw if "ppvm" in r]))
    sub["full_dm_rabi"] = f"$\\sigma$ = {D['rabi_rel_sigma']:g}, Gauss-Hermite"
    rows = {(r["rounds"], r["basis"], r["verify"], r["mode"]): r for r in D["rows"] if r["loss"]}
    sh = [s for s in D["shifts"] if s["mode"] in MODE_NAMES]
    sub["full_dm_shifts"] = table(
        ["Rounds", "Basis", "Verifier", "Mode", "Accepted", "Δ accepted", "$P_L$", "Δ $P_L$", "$P_L$ / twirled", "Above PPVM SE"],
        [[s["rounds"], s["basis"].upper(), "on" if s["verify"] else "off", f"`{s['mode']}`",
          f"{rows[(s['rounds'], s['basis'], s['verify'], s['mode'])]['result']['acceptance']:.4f}", f"{s['d_acceptance']:+.2e}",
          e(rows[(s["rounds"], s["basis"], s["verify"], s["mode"])]["result"]["logical_error"]), f"{s['d_logical_error']:+.2e}",
          f"{s['ratio_logical_error']:.3f}", "yes" if s["flagged"] else "no"]
         for s in sorted(sh, key=lambda s: (s["basis"], not s["verify"], s["rounds"], MODE_NAMES.index(s["mode"])))])
    xl = [L for r in D["rows"] if r["mode"] == "lindblad_xtalk" for L in r["result"].get("crosstalk_layers", [])]
    worst = max((L["max_pair_pair_infidelity"] for L in xl), default=0.0)
    lone = sum(len(L["lone_atoms_in_zone"]) for L in xl)
    sub["full_dm_xtalk"] = (f"The largest pair-pair crosstalk infidelity of a CZ layer is {worst:.1e} (two pairs at the zone pitch). "
                            f"{lone} unpaired atoms sit in a lit zone during a CZ layer.")
    sub["full_dm_t2star"] = f"{D['t2star_ground_us'] / 1e3:g}"
    sub["full_dm_draws"] = D["draws"]
    g = sorted((r for r in D["rows"] if r["mode"].startswith("ground_")), key=lambda r: (r["basis"], float(r["mode"].split("_")[1])))
    base = {r["basis"]: r["result"] for r in D["rows"] if r["mode"] == "lindblad_rabi" and r["rounds"] == 2 and r["verify"]}
    sub["full_dm_ground"] = table(
        ["Basis", "s", "Accepted", "$P_L$", "$P_L$ without detuning"],
        [[r["basis"].upper(), r["mode"].split("_")[1], f"{r['result']['acceptance']:.4f} ± {r['result']['acceptance_se']:.4f}",
          f"{e(r['result']['logical_error'])} ± {e(r['result']['logical_error_se'], 1)}", e(base[r["basis"]]["logical_error"])] for r in g])
    return sub


if __name__ == "__main__":
    main()
