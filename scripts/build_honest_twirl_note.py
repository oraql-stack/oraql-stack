# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Generate docs/honest_twirl.md and docs/honest_twirl_finding.md from their templates in design/templates/ and the results of
scripts.honest_records, scripts.check_honest, scripts.honest_twirl, scripts.honest_twirl_clusters and scripts.time_honest_ppvm.

Run: python -m scripts.build_honest_twirl_note
Placeholders in the templates are <<name>>; every number comes from the JSON files.
"""
from __future__ import annotations

import json
import re

from oraql.paths import DESIGN, ROOT, TEMPLATES

BENCH = ("GHZ-3 chain", "GHZ-4 chain", "GHZ-3 with a reset and reuse", "ancilla-reuse X memory, 2 rounds", "ancilla-reuse X memory, 4 rounds")
KINDS = ("twirl", "gain", "honest")


def e(x, d=1):
    return f"{x:.{d}e}".replace("e-0", "e-").replace("e+0", "e+")


def pct(x):
    return f"{x - 1:+.0%}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def load(name):
    return json.loads((DESIGN / name).read_text())


def channel_tables(HR):
    ch = HR["channels"]
    hon = []
    acc = []
    for name, r in ch.items():
        cells = [name]
        for k in KINDS:
            x = r[k]
            if k == "gain" and not x.get("g"):
                cells.append("no gain is honest")
                continue
            tag = f"g = {x['g']:.3g}: " if k == "gain" else (f"lam = {x['lam']:.3g}: " if k == "honest" else "")
            cells.append(f"{tag}{x['dishonest']}/{x['inputs']}, worst {x['worst_ratio']:.3f}, mean {x['haar_mean_ratio']:.3f}")
        hon.append(cells)
        row = [name, e(r["twirl"]["diamond_actual_ideal"], 2)]
        for k in KINDS:
            x = r[k]
            if k == "gain" and not x.get("g"):
                row.append("-")
                continue
            row.append(f"{e(x['mean_infidelity_to_actual'], 2)}; {x['accuracy_ratio_of_means']:.3g} ({x['accuracy_ratio']:.3g}); {e(x['diamond_record_actual'], 2)}, {e(x['diamond_record_ideal'], 2)}")
        acc.append(row)
    idle = [n for n in ch if "fit" in ch[n]]
    idle_rows = [[n, e(ch[n]["honest"]["mean_infidelity_to_actual"], 3), e(ch[n]["fit"]["mean_infidelity_to_actual"], 3),
                  f"{ch[n]['fit']['dishonest']}/{ch[n]['fit']['inputs']}"] for n in idle]
    ro = HR["readout"]
    return f"""**Honesty** (Eq. 13). Each cell: inputs on which the record is dishonest (D' < D by more than {HR['tol']:g}) out of the stabilizer, Bell and Haar states ({next(iter(ch.values()))['twirl']['inputs']} for one qubit, 2040 for two), the worst ratio D'/D and the ratio of the Haar means of D' and D. `twirl`: the default record; `gain`: the paper's family, the twirl's error probabilities times the smallest honest g; `honest`: `build_record(honest=True)` (lam: its factor on the twirl's departures). The CZ is shown as the record holds it: the pair, and the live atom of a CZ whose partner is gone, without a Pauli channel there (PPVM skips its two-qubit channel; only departures can make it honest) and with `p_lone_pauli`.

{table(["channel", "twirl", "gain", "honest"], hon)}

**Accuracy** (Eq. 14). Each cell: the Haar-mean infidelity of record to actual output; the accuracy ratio <D(ideal, actual)> / <D(actual, record)> (in brackets the paper's mean of ratios); half the diamond distance of the record to the actual channel and to the ideal gate. The second column is the actual channel's diamond distance to the ideal gate.

{table(["channel", "actual to ideal", "twirl", "gain", "honest"], acc)}

The idle and the transport in the record use the closed form; against the fitted optimum (Haar-mean infidelity to the actual output):

{table(["channel", "closed form", "fit", "fit dishonest on"], idle_rows)}

Readout: the two flips, {e(ro['p_flip_0to1'], 2)} (0 to 1) and {e(ro['p_flip_1to0'], 2)} (1 to 0), are the channel in every record, honest or not."""


def profile_table(CH):
    rows = []
    for conf, recs in CH.items():
        for rn, r in recs.items():
            g = r["gates"]
            h, p = r["circuits"]["honest"], r["circuits"]["plain"]
            rows.append([conf, rn, "ok" if r["ok"] else "**fails**", sum(x["dishonest"] for x in g.values()), f"{min(x['worst_ratio'] for x in g.values()):.3f}",
                         f"{r['pair_lam']:.3g}, {r['lone_lam']:.3g}", f"{h['under']['preserved']} ({p['under']['preserved']})", f"{h['under']['bias']} ({p['under']['bias']})",
                         " / ".join(pct(h["logical"][lab]) for lab in h["logical"]) + " (" + " / ".join(pct(p["logical"][lab]) for lab in p["logical"]) + ")"])
    return table(["configuration", "record", "gates", "dishonest inputs, all gates", "worst D'/D", "lam pair, lone", "circuits: preserved under (plain)",
                  "bias under (plain)", "P_L |00> / |11> vs exact (plain)"], rows) + """

Gate level, checked: every fitted channel of the honest record (four one-qubit pulses, the CZ pair, the CZ's live atom) on 500 Haar states per channel plus the stabilizer and Bell states and at the local search's worst input; and the same channel kinds and lengths as the plain record. Circuit level, reported: the benchmark circuits of `scripts.honest_twirl` against the untwirled pulse map in the density matrix (the averaged record with PPVM's `skip` semantics, `sd_lone` with the runner's), observables under-estimated in magnitude, split into decays of preserved observables (ideal value +-1, and survival) and biases of observables with ideal value 0; the postselected logical error of the repetition code."""


def main():
    HR, CH, HT, C = load("honest_records.json"), load("check_honest.json"), load("honest_twirl.json")["results"], load("honest_twirl_clusters.json")
    TM = load("time_honest_ppvm.json")
    CH = {k: v for k, v in CH.items() if k != "provenance"}
    ch = HR["channels"]
    cz, lone, lonep = ch["CZ pair"], ch["CZ lone, no lone Pauli (PPVM)"], ch["CZ lone, p_lone_pauli"]
    single = [n for n in ("rx", "ry", "r", "global_r") if n in ch]
    all_ok = all(r["ok"] for c in CH.values() for r in c.values())
    fits_ok = all(r["honest"]["dishonest"] == 0 and r["honest"]["max_violation"] <= HR["tol"] for r in ch.values())
    co, mx = C["coherent"], C["dephasing_mixing"]
    srcs = C["sources"]
    bench = lambda res: max(abs(res["circuits"][c]["sd_lone"]["largest"]) for c in BENCH)
    default_conf = next(iter(CH))
    d = CH[default_conf]
    runs = [(conf, rn, r["circuits"]) for conf, recs in CH.items() for rn, r in recs.items()]
    fewer = sum(c["honest"]["under"]["preserved"] < c["plain"]["under"]["preserved"] for _, _, c in runs)
    more = [f"{conf} ({rn})" for conf, rn, c in runs if c["honest"]["under"]["preserved"] > c["plain"]["under"]["preserved"]]
    low = [f"{conf} ({rn}, data {lab}: {pct(v)})" for conf, rn, c in runs for lab, v in c["honest"]["logical"].items() if v < 1]
    summary = f"""* **The default records are not honest.** On the default profile the CZ record claims a better fidelity than the gate has on {cz['twirl']['dishonest']} of {cz['twirl']['inputs']} inputs (worst ratio D'/D {cz['twirl']['worst_ratio']:.2f}), the one-qubit pulses on {min(ch[n]['twirl']['dishonest'] for n in single)} to {max(ch[n]['twirl']['dishonest'] for n in single)} of {ch[single[0]]['twirl']['inputs']} inputs (worst {min(ch[n]['twirl']['worst_ratio'] for n in single):.3f}), of which {sum(ch[n]['twirl']['dishonest_stabilizer'] for n in single)} are stabilizer states, the idle on every state with Bloch z < 0 (worst {ch['idle 1 ms']['twirl']['worst_ratio']:.2f}, at |1>), and a CZ's live atom whose partner is gone on {lone['twirl']['dishonest']} of {lone['twirl']['inputs']} (worst {lone['twirl']['worst_ratio']:.2f}) when the record has no Pauli channel there, as on PPVM's fast path.
* **`build_record(honest=True)` is honest and close.** Every channel is fitted to its actual Lindblad map by the convex problem of section 3; {'the fitted records are dishonest on no test input and the local search finds no violation above ' + format(HR['tol'], 'g') if fits_ok else 'some fitted records fail on test inputs (section 4)'}. The CZ pair's Haar-mean infidelity rises by {pct(cz['honest']['haar_mean_ratio'])} over the gate's own, against {pct(cz['gain']['haar_mean_ratio'])} for the paper's single gain (g = {cz['gain']['g']:.3g}); its record-to-actual infidelity is {e(cz['honest']['mean_infidelity_to_actual'], 2)} against {e(cz['gain']['mean_infidelity_to_actual'], 2)} with the gain and {e(cz['twirl']['mean_infidelity_to_actual'], 2)} for the (dishonest) twirl. For the one-qubit pulses the Haar-mean ratio is {min(ch[n]['honest']['haar_mean_ratio'] for n in single):.3f} to {max(ch[n]['honest']['haar_mean_ratio'] for n in single):.3f} (gain {min(ch[n]['gain']['haar_mean_ratio'] for n in single):.3f}).
* **Every profile.** {'On' if all_ok else 'Not on'} every L1 profile and the perturbed default (T2*, spacing, Rabi frequency, recalibration): {'every gate of both honest records is honest' if all_ok else 'see section 5 for the failures'}. The fit follows the physics: nothing in it is a constant of one profile.
* **Per gate, not per circuit.** Honesty is defined gate by gate (Eq. 13). In circuits the honest records under-estimate fewer observables than the plain ones (default profile, averaged record: {d['averaged']['circuits']['honest']['under']['preserved']} preserved observables against {d['averaged']['circuits']['plain']['under']['preserved']}; `sd_lone`: {d['sd_lone']['circuits']['honest']['under']['preserved']} against {d['sd_lone']['circuits']['plain']['under']['preserved']}), but not none: errors that add coherently over gates and the survivors' bias are outside a per-gate bound (section 6). Over all {len(runs)} runs the honest record under-estimates fewer preserved observables than the plain one in {fewer}{', more in ' + ', '.join(more) if more else ''}; the repetition code's logical error is at or above the exact one {'in every run' if not low else 'except in ' + '; '.join(low)}.
* **Recalibration is separate** (`recalibrate=True`). It changes the actual gate (the CZ's conditional phase set to pi on the noisy pulse), not the approximation; honesty and accuracy are measured against whichever gate is in use.
* **PPVM is unchanged.** Honest records have the same channel kinds and lengths; only the probabilities move, so nothing non-Clifford is added and the fast path stays. On PPVM's Stim-text fast path (the pinned PPVM, [[4,2,2]] memory, {TM['rounds']} rounds) the honest record samples at {TM['honest']['shots_per_s']:.3g} shots/s against {TM['plain']['shots_per_s']:.3g} for the plain one, with the same {TM['plain']['n_steps']} steps (`scripts/time_honest_ppvm.py`)."""

    circuit_text = f"""The per-gate guarantee is the paper's; a circuit is a different question, because errors of several gates can add coherently and because the survivors of state-dependent loss are biased. Section 5 lists, per configuration, the benchmark observables the record under-estimates and the logical error rate. Two things stand out:

* With the honest records the decays of preserved observables are under-estimated less often than with the plain ones in {fewer} of {len(runs)} runs{' (more often in ' + ', '.join(more) + ')' if more else ''}, and the logical error of the repetition code is at or above the exact one {'in every run' if not low else 'except in ' + '; '.join(low)} (section 5). Per-gate honesty makes this likely, not certain.
* Biases of observables whose ideal value is 0 (a single Z of a GHZ state, three-body products) are a different kind of error: they are not decays, a Pauli channel cannot make them, and the averaged record has no state dependence to make them either. A record can be accurate there (with `state_dependent`) but no per-gate bound makes it honest.

The default records' own circuit-level picture (`scripts.honest_twirl`, default profile): the CZ's diamond distance to the ideal gate is {e(HT['gate']['exact']['epsilon_diamond_lb'], 2)} for the actual pulse and {e(HT['gate']['averaged']['epsilon_diamond_lb'], 2)} for the averaged record, and `CZ^32` on |++> shows the coherent part adding up: its exact error is {abs(HT['circuits']['CZ^32 on |++>']['sd_lone']['error_exact'][0]) / abs(HT['circuits']['CZ^32 on |++>']['sd_lone']['error_model'][0]):.1f} times the twirled one. Per-gate fidelity honesty does not see this: the conditional-phase error costs only 3 phi^2/16 in fidelity per gate."""

    why_text = f"""Three physical effects, all in the pulse simulation, make the twirl claim more than the gate does (`scripts.honest_twirl_clusters`):

1. **State-dependent departures.** An atom in |1> is driven to the Rydberg state and leaves; one in |0> does not. The twirl averages the loss over the inputs, so it claims too high a fidelity for inputs in |1>: the CZ's worst input is |11>, and the honest fit raises the departures (lam = {cz['honest']['lam']:.3g} on the pair, {lone['honest']['lam']:.3g} on a lone atom without a Pauli channel).
2. **Decay towards one state.** Amplitude damping (the idle's T1, Rydberg decay back into the qubit) flips |1> more than |0>; the twirl's flip is the mean. This is the idle's factor 2.
3. **Dephasing that depends on the partner's state.** The quasi-static Rydberg detuning (T2*) shifts a coherence's phase by {mx['phase_slope_b_given_a0']:.3f} rad per rad/us when the partner is in |0> and {mx['phase_slope_b_given_a1']:.3f} when it is in |1> (the blockade freezes it), so the atom keeps coherence {mx['coherence_b_given_a0']:.4f} against {mx['coherence_b_given_a1']:.5f}; the twirl keeps the average (the PTM entry it drops, IX <- ZX: {e(mx['ptm_IX_from_ZX_predicted'], 3)} predicted from the noiseless slopes, {e(mx['ptm_IX_from_ZX_exact'], 3)} exact). It is a pair term no single-atom channel holds: switching T2* off takes the circuit residual of the state-dependent record from {e(bench(srcs['all sources']))} to {e(bench(srcs['without Rydberg T2*']))}.

The one-qubit pulses are dishonest for a fourth, simpler reason: a Pauli channel is unital and isotropic per axis, the pulse's errors are not, and the deficit shows only on non-stabilizer states."""

    recal_text = f"""The pulse's conditional phase is {co['noise_off']['conditional_phase_error_rad']:.4f} rad off pi with all noise off (finite blockade) and {co['noisy']['conditional_phase_error_rad']:.4f} rad with it; that costs {e(co['noise_off_process_infidelity'], 1)} in infidelity and {e(co['noise_off_epsilon_diamond_lb'], 2)} in diamond distance. `recalibrate=True` re-fits the protocol's `calibration_knob` (the phase jump of the two-pulse gate, the detuning otherwise) so the noisy conditional phase is pi, and takes the Z correction from the noisy pulse, as a lab calibrates the gate it runs. It is a change of the actual channel, so it is its own switch; with it the CZ's diamond distance to the ideal gate is {e(ch['CZ pair, recalibrated']['twirl']['diamond_actual_ideal'], 2)} instead of {e(cz['twirl']['diamond_actual_ideal'], 2)}, and the honest fit is made against the recalibrated gate (section 4, rows "recalibrated")."""

    limits = """* **Per gate.** Eq. 13 bounds each gate's fidelity for every pure input; it does not bound circuits in which errors add coherently, nor the survivors' bias (section 6). The paper checks honesty at the level of a QEC round as well; the benchmark circuits here are that check, reported rather than guaranteed.
* **Fit, not proof.** Honesty for every pure input is met by cutting planes and a local search with screening states; the test states of the tables are separate. A violation the search misses is possible in principle; none was found on any test state.
* **Objective.** Root fidelity instead of the paper's fidelity, for convexity. The departure factor is one number per channel, with the twirl's proportions between departure cells.
* **Idle.** A closed form, honest for every pure state, within the margin of the table in section 4 of the fitted optimum.
* **Not covered.** Spectators and crosstalk, moves beyond the idle and heating, the reset (no physical model), readout beyond the flip.

What feeds back to oraql-stack:

1. `build_record(honest=True)` and `recalibrate=True` (lab compile options `honest`, `recalibrate`); default off. Making `honest` the default changes every frozen reference.
2. The record says it is honest (`honest` in the contract), which `oraql.native.noise_for` reads for the idle (`honest_idle`, through `oraql.contracts.idle`, the one formula L2 and L3 share). The readout flip carries both directions, so it needs no honest form.
3. State-dependent departures and a state-dependent dephasing (a stochastic anti-controlled Z, a Clifford) on PPVM's fast path would make the record accurate as well as honest; that is QuEra's call (`docs/ppvm_quera_note.md`).
4. Earlier wording to correct: "the noiseless pulse equals the ideal CZ to 1e-4" holds for the infidelity only, and recalibration is not an approximation.
5. **To do, cache plus gain.** Fitting costs about a minute per parameter set (the CZ pair most of it), cached only per process. Fit and cache an honest and accurate channel once at a low-noise reference, then reach other noise levels with a gain towards or away from the identity instead of refitting. The gain does not preserve honesty by itself: the noise sources scale differently (Rabi noise as its variance, decay with the gate time, the coherent part not at all), so each gained record needs a check against the exact map at its noise level, or a gain range proven honest. It would also let the lab's `scale` work with `honest`."""

    subs = dict(summary=summary, channel_tables=channel_tables(HR), profile_table=profile_table(CH), circuit_text=circuit_text, why_text=why_text,
                recal_text=recal_text, limits=limits)
    text = re.sub(r"<<(\w+)>>", lambda m: subs[m.group(1)], (TEMPLATES / "honest_twirl.template.md").read_text())
    (ROOT / "docs" / "honest_twirl.md").write_text(text)
    fsub = dict(speed=f"{TM['honest']['shots_per_s']:.3g} against {TM['plain']['shots_per_s']:.3g} shots/s", cz_dis=f"{cz['twirl']['dishonest']} of {cz['twirl']['inputs']}", cz_worst=f"{cz['twirl']['worst_ratio']:.2f}",
                q1_worst=f"{min(ch[n]['twirl']['worst_ratio'] for n in single):.3f}", q1_stab=str(sum(ch[n]['twirl']['dishonest_stabilizer'] for n in single)), idle_worst=f"{ch['idle 1 ms']['twirl']['worst_ratio']:.2f}",
                lone_dis=f"{lone['twirl']['dishonest']} of {lone['twirl']['inputs']}", lone_worst=f"{lone['twirl']['worst_ratio']:.2f}",
                cz_h=pct(cz["honest"]["haar_mean_ratio"]), cz_g=pct(cz["gain"]["haar_mean_ratio"]), g=f"{cz['gain']['g']:.3g}",
                inf_h=e(cz["honest"]["mean_infidelity_to_actual"], 2), inf_g=e(cz["gain"]["mean_infidelity_to_actual"], 2),
                profiles="every L1 profile and the perturbed default" if all_ok else "not every configuration (see the full note)",
                lone_p=f"{lonep['honest']['lam']:.3g}", lone_np=f"{lone['honest']['lam']:.3g}", gamma=f"{co['noise_off']['conditional_phase_error_rad']:.4f}",
                pl=" / ".join(pct(d["averaged"]["circuits"]["honest"]["logical"][lab]) for lab in d["averaged"]["circuits"]["honest"]["logical"]),
                pl_all=("at or above the exact one in every run" if not low else "below the exact one in " + "; ".join(low)),
                pl_plain=" / ".join(pct(d["averaged"]["circuits"]["plain"]["logical"][lab]) for lab in d["averaged"]["circuits"]["plain"]["logical"]))
    ftext = re.sub(r"<<(\w+)>>", lambda m: fsub[m.group(1)], (TEMPLATES / "honest_twirl_finding.template.md").read_text())
    (ROOT / "docs" / "honest_twirl_finding.md").write_text(ftext)
    print("wrote docs/honest_twirl.md and docs/honest_twirl_finding.md")


if __name__ == "__main__":
    main()
