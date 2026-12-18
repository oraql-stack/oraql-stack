# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Fill the placeholders of physical.template.md and pulse.template.md -> design/02_physical.md, 03_pulse_calibration.md"""
import json
import re
from oraql.physical import physical as ph
from oraql.paths import DESIGN, SCHEMAS, TEMPLATES
T = open(TEMPLATES / "physical.template.md").read()
c = ph.counts(ph.DEFAULT)
T = T.replace("{{PARAM_TABLE}}", ph.markdown_table(ph.DEFAULT)).replace("{{N_ASSUMED}}", str(c["assumed"]))
T = T.replace("{{COUNTS}}", f"{c['entries']} entries, " + ", ".join(f"{c[s]} `{s}`" for s in ph.SOURCES))

# section 9: profiles
rows = ["| Profile | Species | Device | References | Entries | citation | computed | assumed |", "|---|---|---|---|---|---|---|---|"]
for pid, m in ph.PROFILES.items():
    k = ph.counts(pid)
    rows.append(f"| `{pid}`{' (default)' if pid == ph.DEFAULT else ''} | {m.SPECIES} | {m.TITLE} | {', '.join(r for r in m.REFERENCES if r.startswith('arXiv'))} | {k['entries']} | {k['citation']} | {k['computed']} | {k['assumed']} |")
T = T.replace("{{PROFILE_SUMMARY}}", "\n".join(rows))
pc = json.load(open(f"{DESIGN}/profile_checks.json")); pr = pc["profiles"]; bl = pc["bloqade"]; ids = list(pr)
hdr = "| Quantity | " + " | ".join(f"`{i}`" for i in ids) + f" | Bloqade {bl.get('version', '')} default |"
rows = [hdr, "|---" * (len(ids) + 2) + "|"]
def row(lab, f, b=""):
    rows.append(f"| {lab} | " + " | ".join(f(pr[i]) for i in ids) + f" | {b} |")
row("CZ $1-F$, model (%)", lambda r: f"{100 * (1 - r['cz']['F_avg_model']):.3f}")
row("CZ $1-F$, measured (%)", lambda r: f"{100 * (1 - r['cz']['F_measured']):.3f}")
row("CZ Pauli sum", lambda r: f"{r['cz']['pauli_sum']:.2e}", f"{bl.get('cz', 0):.2e}")
row("CZ loss per atom", lambda r: f"{r['cz']['p_loss_mean']:.2e}", f"{bl.get('cz_loss', 0):.1e}")
row("$V/\\Omega$ at gate spacing", lambda r: f"{r['cz']['V_over_omega']:.1f}")
row("CZ duration (us)", lambda r: f"{r['cz']['duration_us']:.4f}")
row("`rx` Pauli sum (+ loss)", lambda r: f"{r['rx']['pauli_sum']:.2e} (+{r['rx']['p_loss']:.1e})", f"{bl.get('rx', 0):.2e}")
row("`global_r` Pauli sum", lambda r: f"{r['global_r']['pauli_sum']:.2e}", f"{bl.get('global_r', 0):.2e}")
row("`move` Pauli sum (+ loss)", lambda r: f"{r['move']['pauli_sum']:.2e} (+{r['move']['p_loss']:.1e})", f"{bl.get('move', 0):.2e} (+{bl.get('move_loss', 0):.1e})")
row("idle loss per ms", lambda r: f"{r['idle_loss_per_ms']:.2e}")
T = T.replace("{{PROFILE_CHANNELS}}", "\n".join(rows))
T = T.replace("{{PROFILE_FINDING}}", pc.get("finding", ""))
rows = ["| Quantity | " + " | ".join(f"`{i}`" for i in ids) + " |", "|---" * (len(ids) + 1) + "|"]
dop = lambda lab, f: rows.append(f"| {lab} | " + " | ".join(f(pr[i]["doppler"]) for i in ids) + " |")
dop("Doppler width per atom (rad/us)", lambda d: f"{d['sigma_per_atom_rad_us']:.4f}")
dop("Doppler share of the $T_2^*$ variance", lambda d: f"{d['share']:.2f}")
dop("CZ $1-F$, common (%)", lambda d: f"{100 * (1 - d['F_avg_common']):.3f}")
dop("CZ $1-F$, per atom (%)", lambda d: f"{100 * (1 - d['F_avg_per_atom']):.3f}")
for k in ("IZ", "ZZ"):
    dop(f"$p_{{{k}}}$, common / per atom", lambda d, k=k: f"{d[f'p_{k}_common']:.2e} / {d[f'p_{k}_per_atom']:.2e}")
dop("CZ loss per atom, common / per atom", lambda d: f"{d['p_loss_common']:.3e} / {d['p_loss_per_atom']:.3e}")
T = T.replace("{{DOPPLER_SPLIT}}", "\n".join(rows))
ln = json.load(open(f"{DESIGN}/laser_noise.json"))
rows = ["| Profile | CZ protocol | no laser noise | at assumed values | measured | " + " | ".join(f"$\\sigma_\\Omega$ = {100 * s:g}%" for s in ln["sigmas"]) + " | "
        + " | ".join(f"{w:g} kHz" for w in ln["widths_khz"]) + " |", "|---" * (5 + len(ln["sigmas"]) + len(ln["widths_khz"])) + "|"]
for pid, r in ln["profiles"].items():
    rows.append(f"| `{pid}` | `{r['protocol']}` | {100 * r['no_laser_noise']:.3f} | {100 * r['at_profile']:.3f} | {100 * r['measured']:.3f} | "
                + " | ".join(f"{100 * e:.3f}" for e in r["sigma"]) + " | " + " | ".join(f"{100 * e:.3f}" for e in r["width"]) + " |")
T = T.replace("{{LASER_NOISE}}", "CZ error $1-F_{avg}$ in %:\n\n" + "\n".join(rows))
T = T.replace("{{ARC_TABLE}}", "".join(open(f"{DESIGN}/atomic_data.log").readlines()[1:]).strip())
apx = []
for pid, m in ph.PROFILES.items():
    if pid != ph.DEFAULT:
        apx.append(f"#### `{pid}`: {m.TITLE}\n\n{ph.markdown_table(pid)}")
T = T.replace("{{PROFILE_TABLES}}", "\n\n".join(apx))
open(f"{DESIGN}/02_physical.md", "w").write(T)

rec = json.load(open(f"{SCHEMAS}/examples/CalibrationRecord_rb87.json"))
chk = json.load(open(f"{DESIGN}/twirl_checks.json"))
rows = ["| Primitive | Duration (us) | $p_x$ | $p_y$ | $p_z$ | Loss per atom | Twirl residual |", "|---|---|---|---|---|---|---|"]
for p in rec["primitives"]:
    if p["primitive"] == "cz":
        czr = p
        rows.append(f"| `cz` | {p['duration_us']:.4f} | see 15 entries | | | {p['p_loss'][0]:.3e} | {p['twirl_residual']:.4f} |")
    else:
        q = p["pauli1"]
        rows.append(f"| `{p['primitive']}` | {p['duration_us']:g} | {q['px']:.2e} | {q['py']:.2e} | {q['pz']:.2e} | {p['p_loss'][0]:.2e} | {p.get('twirl_residual', 0):.1e} |")
i = rec["idle"]; r = rec["readout"]
tab = "\n".join(rows) + f"\n\nIdle: $T_1$ = {i['t1_us']:.3g} us, $T_2$ = {i['t2_us']:.3g} us, trap loss rate {i['loss_rate_per_us']:.2e} /us. Readout: flip 0 to 1 {r['p_flip_0to1']}, 1 to 0 {r['p_flip_1to0']}, loss {r['p_loss_readout']}, {r['duration_us']:g} us."
cz = chk["cz"]; b = chk["budget_pct"]
plug = re.fullmatch(r"F_avg (\S+) vs (\S+)", chk["pluggable protocol changes the record"]["detail"])      # the default and a detuned protocol
p2 = dict(zip("IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ".split(), czr["pauli2"]["p"]))
P = open(TEMPLATES / "pulse.template.md").read()
for k, v in {"{{CHANNEL_TABLE}}": tab, "{{SM_ERR}}": f"{100*(1-chk['smooth_phase']['F_avg']):.3f}%", "{{CZ_T}}": f"{cz['duration_us']:.4f}", "{{CZ_SUM}}": f"{cz['pauli2_sum']:.3e}",
             "{{CZ_LOSS}}": f"{cz['p_loss'][0]:.3e}", "{{CZ_LEAK}}": f"{czr['p_leak'][0]:.3e}",
             "{{CZ_IZ}}": f"{p2['IZ']:.2e}", "{{CZ_ZZ}}": f"{p2['ZZ']:.2e}", "{{CZ_OTHER}}": f"{p2['IX']:.1e}",
             "{{CZ_JOINT}}": f"{czr['p_loss_corr'][0] / (czr['p_loss_corr'][0] + czr['p_loss_corr'][1]):.0%}",
             "{{CZ_KL}}": f"{czr['p_out_joint'][4] + czr['p_out_joint'][6]:.2e}", "{{CZ_ERR}}": f"{100*(1-cz['F_avg']):.3f}%", "{{PLUG_FROM}}": plug[1], "{{PLUG_TO}}": plug[2],
             **{f"{{{{RP_LL{k[-1]}}}}}": f"{v['ll']:.2e}" for k, v in chk["rprime_sensitivity"].items()},
             "{{RP_KL}}": f"{chk['rprime_sensitivity']['1']['kl']:.2e}",
             "{{B_SC}}": f"{b['scattering']:.3f}", "{{B_T1}}": f"{b['Rydberg T1']:.3f}", "{{B_T2}}": f"{b['Rydberg T2*']:.3f}", "{{B_LI}}": f"{b['laser intensity']:.3f}", "{{B_LP}}": f"{b['laser phase noise']:.3f}",
             "{{B_BL}}": f"{b['finite blockade (noise off)']:.3f}", "{{B_PS}}": f"{b['position spread']:.3f}"}.items():
    P = P.replace(k, v)
assert "{{" not in P and "{{" not in T
open(f"{DESIGN}/03_pulse_calibration.md", "w").write(P)
print("written")
