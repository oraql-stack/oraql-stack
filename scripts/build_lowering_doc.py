# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Fill design/templates/ppvm_lowering.template.md into design/07_ppvm_lowering.md. Run from the repo root: python -m scripts.build_lowering_doc"""
import json
from oraql.backend import ppvm_lowering as L

from oraql.paths import TEMPLATES
from oraql.paths import DESIGN as D

WHAT = {
    "coherent_crosstalk": "unitary coupling of neighbours (spectator phase, blockade leakage) that L3 could not turn into Pauli noise",
    "coherent_error": "over or under rotation, residual ZZ phase, detuning offset, left over after the L2 twirl",
    "motional_heating": "heating that no Pauli channel carries: a motional state, or heating beyond the linear terms L3 folds into the `pauli1` (move) and `pauli2` (cz) channels (flagged by `L3-HEATING-RANGE` and `L3-CZ-HEATING-RANGE`)",
    "state_dependent_loss": "loss that depends on the qubit state and back-acts on survival",
    "leakage_coherence": "coherence between the qubit subspace and a leakage level, qudit dynamics",
    "pulse_shape": "continuous-time pulse dynamics inside a primitive",
    "non_markovian_noise": "noise with a finite correlation time across gates",
    "amplitude_damping_on_gt": "`amplitude_damping` on a tableau backend (PS and LPS only)",
    "asymmetric_loss_on_ps": "`asymmetric_loss` on the Heisenberg backends (GT only)",
    "loss_in_stim_text": "any loss or leakage channel when `emit_mode` is forced to `stim_text`",
    "joint_leak_loss_in_stim": "a `correlated_leak_loss` channel when `emit_mode` is `stim_extended` (PPVM has no joint leak/loss instruction)",
    "state_dependent_in_stim": "a `correlated_leak_loss` channel with the record's `p_depart_shape` when `emit_mode` is `stim_extended`",
    "lone_pauli_in_stim": "a `correlated_leak_loss` channel with the record's `p_lone_pauli` when `emit_mode` is `stim_extended`",
    "leak_visible_in_stim": "`leak_visible` when `emit_mode` is `stim_extended` (a leaked atom reads its pinned bit)",
    "loss_on_pauli_sum": "any loss channel on `PS` (needs `LPS`)",
    "leakage_on_pauli_sum": "a `leak` or `correlated_leak_loss` channel on `PS` or `LPS` (only the tableau's runners track leaked atoms)",
    "rotation_in_stim_text": "a rotation angle that is not a multiple of pi/2 in Stim text",
    "mid_circuit_measure_on_ps": "an op on an atom after its measurement, on `PS` or `LPS`",
    "reset_on_ps": "`reset` on `PS` or `LPS`",
    "feed_forward_on_ps": "a `feed_forward` statement on `PS` or `LPS`",
    "feed_forward_in_stim_text": "a `feed_forward` statement in Stim text (`CX rec[-1] q` is rejected by the parser)",
    "asymmetric_readout_in_stim": "a `readout_flip` whose two directions differ, in Stim text",
    "unknown_noise_kind": "a `NoiseChannel.kind` the lowering does not know",
    "unknown_native_op": "a native op name the lowering does not know",
}
OPEN = {"coherent_crosstalk", "coherent_error", "motional_heating", "state_dependent_loss", "leakage_coherence",
        "pulse_shape", "non_markovian_noise"}


def unsupported_table():
    rows = ["| Construct | Code | Layer | What it is | Reduction under `warn` | Hard | Tested |", "|---|---|---|---|---|---|---|"]
    log = (D / "ppvm_lowering_diagnostics.log").read_text()
    for c, (code, layer, hard, red) in L.UNSUPPORTED.items():
        tested = f"construct '{c}'" in log
        rows.append(f"| `{c}` | `{code}` | {layer} | {WHAT[c]} | {red or 'none'} | {'yes' if hard else 'no'} | {'yes' if tested else 'NO'} |")
    return "\n".join(rows)


def ghz():
    r = json.loads((D / "ghz_comparison.json").read_text())
    md = (D / "ghz_comparison.md").read_text()
    table = "\n".join(l for l in md.splitlines() if l.startswith("|"))
    rows = r["rows"]
    worst = max(rows, key=lambda x: abs(x["n_sigma"]))
    summ = (f"{len(rows)} comparisons at {r['shots']} shots each, {sum(x['passed'] for x in rows)} within 3 SE. "
            f"Largest deviation {worst['n_sigma']:+.2f} SE ({worst['observable']}, {worst['sampler']}, noise x {worst['noise_scale']:g}, "
            f"loss {'yes' if worst['loss'] else 'no'}). The deviations of the Stim-text and the Python-API tableau runs are independent samples, "
            f"so the sign pattern is random.")
    return table, summ


def main():
    t = (TEMPLATES / "ppvm_lowering.template.md").read_text()
    table, summ = ghz()
    t = t.replace("{{UNSUPPORTED_TABLE}}", unsupported_table()).replace("{{GHZ_TABLE}}", table).replace("{{GHZ_SUMMARY}}", summ)
    (D / "07_ppvm_lowering.md").write_text(t)
    print("written", D / "07_ppvm_lowering.md")


if __name__ == "__main__":
    main()
