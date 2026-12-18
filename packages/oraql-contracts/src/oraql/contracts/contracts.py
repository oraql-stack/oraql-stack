# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Single source of truth for the interface contracts of the neutral-atom DSL stack.

Everything else is generated from this module:
  - packages/oraql-contracts/src/oraql/contracts/data/schemas/*.json        (JSON Schema, draft 2020-12)
  - the contract tables in design/01_architecture.md
  - the dependency diagram (scripts/architecture_diagram.py)
Run `python -m scripts.build_architecture` from the repo root to regenerate.
"""
from __future__ import annotations
from dataclasses import dataclass

from oraql.contracts.versions import SCHEMA_VERSIONS, major_pattern

BASE_URI = "https://nadsl.local/schemas/"
UNIT_NONE = "1"


@dataclass
class F:
    """One typed field. type grammar: number | integer | string | boolean | enum:a|b|c |
    ref:Record | array<T> (T any of the above). n fixes an array length."""
    name: str
    type: str
    unit: str = UNIT_NONE
    rng: tuple | None = None
    desc: str = ""
    req: bool = True
    n: int | None = None


@dataclass
class Record:
    name: str
    file: str
    desc: str
    fields: list[F]


@dataclass
class Contract:
    name: str          # root record name, also the diagram node label
    file: str          # schema file
    layers: tuple      # (producer layer id, consumer layer id)
    pair: str          # interface it belongs to
    producer: str
    consumer: str
    status: str        # existing format / adapter / new
    reuse: str
    invariants: list[str]


LAYERS = {
    "L1": "Physical hardware and array",
    "L2": "Pulse and calibration",
    "L3": "Native gates and movement",
    "L4": "Circuit",
    "L5": "Logical / QEC",
    "B": "PPVM backend",
}

P = (0.0, 1.0)

RECORDS: list[Record] = [
    # ---------------------------------------------------------------- common
    Record("Diagnostic", "common.json", "A compile or validation message. Unsupported constructs are never dropped silently.", [
        F("code", "string", desc="stable id, for example `PPVM-UNSUPPORTED-COHERENT`"),
        F("severity", "enum:error|warning|info"),
        F("construct", "string", desc="name of the construct, for example `coherent_crosstalk`"),
        F("layer", "enum:L1|L2|L3|L4|L5|B", desc="layer that raised it"),
        F("message", "string"),
        F("location", "string", desc="op id, statement index or parameter name", req=False),
        F("reduction", "string", desc="approximation applied instead, when severity is warning", req=False),
    ]),
    Record("Pauli1Probs", "common.json", "Single-qubit Pauli channel, PPVM `pauli_error(p=[px,py,pz])`.", [
        F("px", "number", rng=P, desc="X error probability"),
        F("py", "number", rng=P, desc="Y error probability"),
        F("pz", "number", rng=P, desc="Z error probability"),
    ]),
    Record("Pauli2Probs", "common.json", "Two-qubit Pauli channel, PPVM `two_qubit_pauli_error(p=[...15])`.", [
        F("p", "array<number>", rng=P, n=15, desc="order IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ, identity is 1 minus the sum"),
    ]),
    Record("ApproximationNote", "common.json", "A recorded reduction of a physical effect to Pauli+loss.", [
        F("kind", "enum:coherent_error|leakage|leakage_as_loss|amplitude_damping_twirl|crosstalk|motional_heating|readout_flip|state_dependent_loss|other"),
        F("bound", "number", rng=(0.0, 1.0), desc="norm bound on what was discarded, dimensionless", req=False),
        F("note", "string"),
    ]),
    # ---------------------------------------------------------------- C1
    Record("PhysicalParameters", "physical_parameters.json", "Parameters of atoms, traps, interaction and hardware. Produced by L1, consumed by L2.", [
        F("schema_version", "string", desc="semver of this schema"),
        F("profile_id", "string", desc="named device profile, for example `rb87_evered2023`"),
        F("species", "string", desc="for example `Rb87`"),
        F("sites", "array<ref:Site>", desc="atom array geometry"),
        F("parameters", "array<ref:ParameterEntry>", desc="named parameters, names fixed in 02_physical.md"),
    ]),
    Record("Site", "physical_parameters.json", "One trap site.", [
        F("id", "integer", rng=(0, None), desc="atom or site index, unique"),
        F("x", "number", unit="um", desc="x position"),
        F("y", "number", unit="um", desc="y position"),
        F("zone", "string", desc="storage, entangling or readout zone name"),
        F("trap", "enum:slm|aod|tweezer_array"),
    ]),
    Record("ParameterEntry", "physical_parameters.json", "One physical parameter with its provenance.", [
        F("name", "string", desc="for example `t2_us`, `c6`, `blockade_radius_um`"),
        F("value", "number", unit="per entry `unit`", desc="value in the unit stated by `unit`"),
        F("unit", "string", desc="unit string, for example `us`, `um`, `MHz`, `rad/us*um^6`"),
        F("source", "enum:citation|computed|assumed|calibrated", desc="the `assumed` flag is mandatory for unsourced values"),
        F("citation", "string", desc="DOI or arXiv id, required when source is citation", req=False),
        F("method", "string", desc="package, version and call, required when source is computed", req=False),
        F("locator", "string", desc="figure, table or page in the cited work", req=False),
        F("note", "string", desc="free text: derivation, bound or reason for an assumption", req=False),
        F("uncertainty", "number", unit="per entry `unit`", rng=(0, None), desc="1 sigma", req=False),
        F("valid_lo", "number", unit="per entry `unit`", desc="lowest physical value", req=False),
        F("valid_hi", "number", unit="per entry `unit`", desc="highest physical value", req=False),
    ]),
    # ---------------------------------------------------------------- C2
    Record("CalibrationUpdate", "calibration_update.json", "Fitted result of one calibration experiment and the parameter updates it implies. Produced from L1 data, consumed by L2.", [
        F("schema_version", "string"),
        F("experiment_id", "string"),
        F("experiment_kind", "enum:ramsey_t2|rabi|t1|cz_benchmark|loss_scan|readout_histogram|other"),
        F("timestamp", "string", desc="ISO 8601, UTC"),
        F("data_ref", "string", desc="path or URI of raw data or the plot image (QCalEval style)", req=False),
        F("fits", "array<ref:FitResult>"),
        F("updates", "array<ref:ParameterUpdate>"),
    ]),
    Record("FitResult", "calibration_update.json", "One fitted quantity.", [
        F("name", "string", desc="must match a `ParameterEntry.name`"),
        F("value", "number", unit="per `unit`"),
        F("unit", "string"),
        F("stderr", "number", unit="per `unit`", rng=(0, None)),
        F("reduced_chi2", "number", rng=(0, None), desc="goodness of fit", req=False),
    ]),
    Record("ParameterUpdate", "calibration_update.json", "Change applied to a `PhysicalParameters` entry.", [
        F("name", "string"),
        F("old_value", "number", unit="per `unit`"),
        F("new_value", "number", unit="per `unit`"),
        F("unit", "string"),
        F("prior_weight", "number", rng=P, desc="weight of the old value in a Bayesian blend"),
    ]),
    # ---------------------------------------------------------------- C3
    Record("CalibrationRecord", "calibration_record.json", "Pauli+loss channels per native primitive, exactly as PPVM consumes them. Produced by L2, consumed by L3.", [
        F("schema_version", "string"),
        F("physical_ref", "string", desc="sha256 of the `PhysicalParameters` document it was derived from"),
        F("cz_protocol", "string", desc="pluggable CZ implementation id, default `time_optimal_two_pulse`"),
        F("generated_at", "string", desc="ISO 8601, UTC"),
        F("primitives", "array<ref:PrimitiveChannel>"),
        F("idle", "ref:IdleModel", desc="rates for spectators and waiting atoms"),
        F("readout", "ref:ReadoutModel"),
        F("approximations", "array<ref:ApproximationNote>", desc="everything the twirl discarded"),
        F("honest", "boolean", desc="optional: the record is honest (`build_record(honest=True)`): no channel claims a better fidelity to the ideal output than the actual one, for any pure input; consumers then take the idle as its honest channel (`oraql.contracts.idle.idle_pauli1(honest=True)`) and the readout flip as the larger of the two", req=False),
    ]),
    Record("PrimitiveChannel", "calibration_record.json", "Noise attached to one native primitive.", [
        F("primitive", "enum:rz|rx|ry|r|global_r|cz|move|reset", desc="native primitive name"),
        F("arity", "integer", rng=(1, 2)),
        F("duration_us", "number", unit="us", rng=(0, None)),
        F("pauli1", "ref:Pauli1Probs", desc="present when arity is 1, per target qubit", req=False),
        F("pauli2", "ref:Pauli2Probs", desc="present when arity is 2", req=False),
        F("p_loss", "array<number>", rng=P, desc="independent loss probability per target, length equals arity"),
        F("p_loss_corr", "array<number>", rng=P, n=3, desc="optional [p0,p1,p2] of `correlated_loss_channel`, arity 2 only", req=False),
        F("p_leak", "array<number>", rng=P, desc="part of `p_loss` per target that stays trapped in a non-qubit sublevel (leaked: dark to later gates until a reset, read as a classical bit); the rest is lost", req=False),
        F("p_out_joint", "array<number>", rng=P, n=8, desc="arity 2: joint probabilities of the two atoms ending in qubit (q), leaked (k) or lost (l), cells qk ql kq kk kl lq lk ll (first letter = first target); q,q is 1 minus the sum", req=False),
        F("p_out_alone", "array<number>", rng=P, n=2, desc="arity 2: [leaked, lost] of an atom whose partner is already gone (single-atom pulse); its sum is p2 of `p_loss_corr`", req=False),
        F("p_depart_shape", "array<number>", rng=P, n=6, desc="optional, arity 2, opt-in: how the probability that an atom leaves the qubit space depends on the qubit state, normalised to a maximum of 1. [a in |00>, |01>, |10>, |11> (the pair's computational input, a first), the lone atom in |0>, in |1>]. The scale factor of a state is its entry over the mean of the entries over the four pair inputs (or the two lone ones), so the mean departure rate of `p_loss` is unchanged", req=False),
        F("p_lone_pauli", "array<number>", rng=P, n=3, desc="optional, arity 2, opt-in: [px, py, pz] error on the live atom of a CZ whose partner is already lost or leaked (a dark atom and a lost one give the same), relative to the gate in which the calibrated Z rotation has removed the single-atom phase. PPVM's own two-qubit Pauli channel is skipped when an atom is gone, so this is not otherwise applied", req=False),
        F("single_atom_phase_rad", "number", rng=(-3.1416, 3.1416), unit="rad", desc="optional, with `p_lone_pauli`: the phase theta of |01> that the pulse leaves on each atom (the pair gate is Rz(theta) x Rz(theta) CZ) and that the calibrated Z rotation removes", req=False),
        F("twirl_residual", "number", rng=P, desc="norm of the discarded non-Pauli part of the simulated process", req=False),
        F("angle_rad", "number", rng=(0, 6.2832), unit="rad", desc="optional, one-qubit pulses (schema 0.3): the rotation angle of the pulse the entry is for, pi/2 (absent means pi/2). A rotation by theta at the same Rabi frequency lasts |theta|/angle_rad times `duration_us`, and every probability of the entry scales by the same factor (`oraql.contracts.rotation`)", req=False),
        F("target_cphase_rad", "number", rng=(-6.2832, 6.2832), unit="rad", desc="optional, arity 2 (schema 0.2): the conditional phase the pulse is designed and calibrated for (the protocol's `target_cphase`); every ideal gate the record is twirled against has it. Absent means pi. The L3 compiler lowers `cz` only from a record whose value is pi", req=False),
        F("epsilon_diamond", "number", rng=P, desc="optional, CZ of an honest record (`build_record(honest=True)`): half the diamond distance of the actual CZ (the pulse as calibrated) to the ideal CZ, with leaked and lost as outcomes (a lower bound, by maximisation over inputs)", req=False),
        F("heating_pauli1", "ref:Pauli1Probs", desc="optional, `move`, only in records before schema 0.8: the part of the move's error that is not waiting (a constant Z error per added quantum, since replaced by `IdleModel.thermal`). A consumer charges a move of duration t as the idle over t, echoed or not (`oraql.contracts.idle`), plus this; `pauli1` is that sum at `duration_us` with the echoed idle", req=False),
        F("transport", "ref:MoveTransport", desc="optional, `move` (schema 0.5): what a consumer needs to charge each move the motional quanta its own distance and duration add (`oraql.contracts.transport`)", req=False),
        F("heating", "ref:CZHeating", desc="optional, `cz` (schema 0.6): how the CZ's Pauli channel grows with the motional quanta its atoms' moves added since their last recooling, through the wider Doppler shift of a hotter atom (and, schema 0.7, its wider spread in position along the pair)", req=False),
        F("position_spread", "ref:CZPositionSpread", desc="optional, `cz` (schema 0.7): the entry's channels are averaged over the pair distance, which the atoms' thermal position spread makes uncertain; the nodes and weights of that average", req=False),
        F("virtual", "boolean", desc="optional, `rz` (schema 0.4): true, the rotation is a frame change with no duration and no error; false, a physical light-shift rotation with the entry's duration and channel (L1 `local_rz_duration_us`, `local_rz_error`). Absent means true", req=False),
    ]),
    Record("MoveTransport", "calibration_record.json", "The trap a move carries its atom in, for the motional quanta of each move: a harmonic trap carried with the sine-acceleration profile of L3 (`oraql.contracts.transport`).", [
        F("trap_freq_khz", "number", unit="kHz", rng=(0, None), desc="radial trap frequency of the moving tweezer (L1 `trap_freq_radial_khz`)"),
        F("atom_mass_amu", "number", unit="amu", rng=(0, None), desc="L1 `atom_mass_amu`"),
        F("heating_kappa", "number", rng=P, desc="only in records before schema 0.8: Z error probability per added quantum", req=False),
    ]),
    Record("CZHeating", "calibration_record.json", "The CZ's channel for atoms carrying added motional quanta: a hotter atom has a wider Doppler shift on the Rydberg transition (L1 `doppler_sigma_rad_us` with `move_k_share`) and, schema 0.7, a wider spread of the pair distance (`position_pauli2_per_quantum`). A consumer adds n_a times `pauli2_per_quantum` (plus `position_pauli2_per_quantum` when present) and n_b times its mirror (the two qubits exchanged) to `pauli2.p`, n_a and n_b the quanta of the first and second target.", [
        F("pauli2_per_quantum", "array<number>", n=15, desc="change of `pauli2.p` per quantum on the first target alone, order as `pauli2.p` (a finite difference of the pulse simulation at `step_quanta`)"),
        F("step_quanta", "number", rng=(0, None), desc="the quanta of the finite difference"),
        F("range_quanta", "number", rng=(0, None), desc="the largest quanta per atom at which the linear form is checked against the pulse simulation; beyond it a consumer warns"),
        F("position_pauli2_per_quantum", "array<number>", n=15, desc="optional (schema 0.7): change of `pauli2.p` per quantum on the first target alone from the wider spread of the pair distance (L1 `position_sigma_pair_um` with `move_pair_share`); a consumer adds it as `pauli2_per_quantum`, n_a times it and n_b times its mirror. The curvature of the channel in the distance from `position_spread`'s nodes, times the variance one quantum adds", req=False),
    ]),
    Record("CZPositionSpread", "calibration_record.json", "The average over the pair distance in a CZ entry: the atoms' thermal positions along the pair (L1 `position_sigma_um` per atom) spread the distance, quasi-static over a gate, and the entry's probabilities are the weighted mean of the pulse simulated at `spacing_um` (a three-node Gauss-Hermite rule, exact for a channel quadratic in the distance).", [
        F("pair_sigma_um", "number", unit="um", rng=(0, None), desc="rms spread of the pair distance of cold atoms (L1 `pair_distance_sigma_um`)"),
        F("spacing_um", "array<number>", unit="um", desc="the distances at which the pulse is simulated, the gate spacing and the gate spacing plus and minus sqrt(3) pair_sigma_um"),
        F("weights", "array<number>", desc="the weights of `spacing_um`, summing to 1"),
    ]),
    Record("IdleModel", "calibration_record.json", "Idle noise as a function of waiting time t. Consumers evaluate it at t with `oraql.contracts.idle`: amplitude damping (T1) and dephasing twirled, px = py = (1 - exp(-t/t1))/4 and pz = (1 - exp(-t/t2))/2 - px for an echoed wait, with the free-decay dephasing (1 - exp(-(t/t2star)^2))/2 for one that is not, or the honest channel when the record is `honest`; then trap loss.", [
        F("t1_us", "number", unit="us", rng=(0, None)),
        F("t2_us", "number", unit="us", rng=(0, None), desc="dephasing time of an echoed wait (L1 `t2_ground_us`)"),
        F("loss_rate_per_us", "number", unit="1/us", rng=(0, None), desc="trap lifetime loss, p_loss(t) = 1 - exp(-rate t)"),
        F("t2star_us", "number", unit="us", rng=(0, None), desc="optional (schema 0.4): free-decay (Ramsey) dephasing time of a wait with no echo (L1 `t2star_ground_us`), Gaussian decay. Absent: every wait is charged with `t2_us`", req=False),
        F("echo", "ref:EchoModel", desc="optional (schema 0.4): the echo L2 calibrated, and the wait from which it pays", req=False),
        F("thermal", "ref:ThermalShift", desc="optional (schema 0.8): how the motional quanta an atom's moves add dephase it while it waits, through the light shift of its trap", req=False),
    ]),
    Record("ThermalShift", "calibration_record.json", "The trap light shift of a moving atom's qubit (L1 `trap_light_shift_ratio`). N added quanta, shared by the two radial axes, add shift^2 ((2 cold_quanta + 1) N + N^2/2) to the variance of its detuning (`oraql.contracts.idle.heat_variance`; the cold atom's own spread is in T2*). A consumer charges it over the stretch of the atom between gates that rotate its Z, with the echo pulses' signs.", [
        F("shift_rad_us_per_quantum", "number", unit="rad/us", rng=(0, None), desc="shift of the qubit per radial quantum (L1 `trap_shift_rad_us`)"),
        F("cold_quanta", "number", rng=(0, None), desc="mean quanta per radial axis of the cold atom (L1 `cold_quanta`)"),
    ]),
    Record("EchoModel", "calibration_record.json", "The dynamical decoupling of a wait, and its crossover. L2 derives the crossover from L1's T2 and T2* and the record's own pulse; a circuit compiler may overrule it (`ProgramDocument.echo_min_us`).", [
        F("sequence", "enum:cpmg2", desc="`cpmg2`: two pi pulses half the wait apart (at 1/4 and 3/4 of one without moves); the compiler moves them to balance the whole stretch"),
        F("pulse", "enum:rx", desc="the primitive whose pi rotation is each echo pulse, charged with its own entry"),
        F("crossover_us", "number", unit="us", rng=(0, None), desc="the shortest wait whose unechoed idle error is at least its echoed idle error plus the error of the sequence's pulses (`oraql.contracts.idle.echo_crossover_us`), for an isolated wait of a cold atom: the record cannot see a stretch's other waits, whose static detuning adds to the wait's, or the quanta moves add. A compiler starts from it and chooses per stretch (`EchoPolicy.rule`)"),
    ]),
    Record("ReadoutModel", "calibration_record.json", "Measurement errors.", [
        F("p_flip_0to1", "number", rng=P, desc="P(report 1 given 0)"),
        F("p_flip_1to0", "number", rng=P, desc="P(report 0 given 1)"),
        F("p_loss_readout", "number", rng=P, desc="loss during imaging"),
        F("p_leak_reads_one", "number", rng=P, desc="probability that a leaked atom reads as 1", req=False),
        F("duration_us", "number", unit="us", rng=(0, None)),
    ]),
    # ---------------------------------------------------------------- C4
    Record("NativeProgram", "native_program.json", "Scheduled native ops, each with its noise attached. Produced by L3, consumed by the backend.", [
        F("schema_version", "string"),
        F("n_atoms", "integer", rng=(1, 2048), desc="PPVM `MAX_N_QUBITS` is 2048"),
        F("calibration_ref", "string", desc="sha256 of the `CalibrationRecord` used"),
        F("ops", "array<ref:NativeOpRecord>", desc="ordered by start_us, then op_id"),
        F("total_duration_us", "number", unit="us", rng=(0, None), desc="critical path of the schedule"),
        F("diagnostics", "array<ref:Diagnostic>", req=False),
        F("echo", "ref:EchoPolicy", desc="optional (schema 0.2): the echo policy the compiler applied", req=False),
        F("motion", "string", desc="optional (schema 1.1): the motion compiler that planned the moves, `lane` (the lane-routing motion compiler, which keeps the AOD rules and `r_move_min_um` on the way) or `straight`", req=False),
    ]),
    Record("EchoPolicy", "native_program.json", "Which waits were echoed, and who decided.", [
        F("enabled", "boolean", desc="false: no wait was echoed"),
        F("min_us", "number", unit="us", rng=(0, None), desc="the crossover; with `rule` `threshold`, waits at least this long were echoed, when `enabled`, except those whose moves leave an echo less to refocus than a balanced one of this length (`oraql.contracts.idle.refocuses`). The pulses of one stretch, between gates that do not commute with Z, are placed to balance it as a whole, and a shorter wait in it can count as echoed for that", req=False),
        F("source", "enum:record|program|none", desc="`record`: the CalibrationRecord's `idle.echo.crossover_us`; `program`: the ProgramDocument's `echo` or `echo_min_us`; `none`: neither says (a record without an echo model), no echo"),
        F("rule", "enum:threshold|stretch", desc="optional (schema 1.3), when `enabled`: `threshold`, every wait of at least `min_us` (the program's `echo_min_us`); `stretch` (the record's crossover), the threshold's choice is the start of a search over each stretch that keeps the echoed waits the compiler charges least: pulses, each piece's idle (T2 or T2*), the stretch's static detuning and the dephasing of its added quanta (`oraql.native.compile._choose_echoes`). Absent: `threshold`", req=False),
    ]),
    Record("NativeOpRecord", "native_program.json", "The native-op-with-noise record.", [
        F("op_id", "integer", rng=(0, None), desc="unique, increasing"),
        F("name", "enum:rz|rx|ry|r|global_r|cz|move|idle|measure|reset"),
        F("targets", "array<integer>", desc="atom ids"),
        F("params", "array<number>", unit="rad", desc="rotation angles, or move vector in um for `move`", req=False),
        F("start_us", "number", unit="us", rng=(0, None)),
        F("duration_us", "number", unit="us", rng=(0, None)),
        F("zone", "string", desc="zone in which the op acts", req=False),
        F("parallel_group", "integer", rng=(0, None), desc="ops with equal group run simultaneously", req=False),
        F("spectators", "array<integer>", desc="atoms that idle during this op and receive idle noise; of a CZ, the unpaired atoms in its zone, which its pulse drives alone (their channels follow the targets' in `noise`)", req=False),
        F("noise", "array<ref:NoiseChannel>", desc="channels applied after the ideal op, in order"),
        F("source_op", "integer", rng=(-1, None), desc="index of the circuit statement it came from, -1 if inserted by the scheduler"),
        F("measure_slot", "integer", rng=(0, None), desc="position in the measurement record, `measure` only", req=False),
        F("echoed", "boolean", desc="optional (schema 0.2), `idle` and `move`: the wait lies inside an echoed wait, so it is charged with the echoed T2 ; false, with T2*. The static detuning of a whole stretch between gates that do not commute with Z, beyond the T2* its ops carry, is one channel of origin `detuning:static` on its last idle, and the dephasing of its added motional quanta (`IdleModel.thermal`) one of origin `detuning:heat`", req=False),
        F("site_id", "string", desc="optional (schema 0.2): the trap site of the op's targets when they share one, `<zone>:<k>` (a gate site holds both partners of a CZ)", req=False),
        F("round_index", "integer", rng=(0, None), desc="optional (schema 0.2): the syndrome round of the statement the op came from, from the program's `round` annotations", req=False),
        F("added_quanta", "array<number>", desc="optional (schema 1.2), `cz`: the mean motional quanta each target carries into the gate, added by its moves since its last recooling (L1 heating per transfer plus each move's own motion); the CZ's pauli2 channel includes the record's `heating` for them", req=False),
        F("segment", "array<integer>", desc="optional (schema 1.1), `move`: [k, n], leg k of the n legs of one atom's routed transfer; the per-move loss and heating are on leg n, the earlier legs carry the idle over their duration", req=False),
    ]),
    Record("NoiseChannel", "native_program.json", "One PPVM channel. `p` has a fixed length per kind.", [
        F("kind", "enum:pauli1|pauli2|loss|correlated_loss|asymmetric_loss|reset_loss|amplitude_damping|readout_flip|leak|correlated_leak_loss",
          desc="p length: pauli1 3, pauli2 15, loss 1, correlated_loss 3, asymmetric_loss 2, reset_loss 0, amplitude_damping 1, readout_flip 2 ([P(report 1 | 0), P(report 0 | 1)], an X before the Z measurement with that state's probability), "
               "leak 2 ([p, p_reads_one]), correlated_leak_loss 11 (the 8 cells of `p_out_joint`, the 2 of `p_out_alone`, p_reads_one) or 14 (then the 3 entries of `p_lone_pauli`), 17 (then the 6 of `p_depart_shape`) or 20 (both). "
               "A leaked atom skips later gates like a lost one, a reset returns it to the qubit, and its measurement gives 1 with p_reads_one"),
        F("targets", "array<integer>", desc="atom ids, 1 or 2 depending on kind"),
        F("p", "array<number>", rng=P, desc="probabilities, see kind"),
        F("origin", "string", desc="optional (schema 0.2): where the channel comes from, for example `record:rx@pi`, `record:cz`, `idle:echoed`, `idle:unechoed`, `move:heating`, `detuning:static`, `detuning:heat`, `imaging`, `spectator:cz`, `readout`. Backends ignore it", req=False),
    ]),
    # ---------------------------------------------------------------- C5
    Record("CircuitLowering", "circuit_lowering.json", "Result of lowering a circuit to the native set. Produced by the L3 compiler from an L4 circuit.", [
        F("schema_version", "string"),
        F("circuit_ref", "string", desc="sha256 of the canonical `ProgramDocument` text"),
        F("native_target", "string", desc="native gate set id, for example `gemini_one_zone`"),
        F("calibration_ref", "string"),
        F("qubit_map", "array<ref:QubitPlacement>"),
        F("lowered", "array<ref:LoweredOp>"),
        F("scheduler", "enum:asap|alap|layered"),
        F("native_program_ref", "string", desc="sha256 of the resulting `NativeProgram`"),
        F("diagnostics", "array<ref:Diagnostic>"),
    ]),
    Record("QubitPlacement", "circuit_lowering.json", "Circuit qubit to atom.", [
        F("circuit_qubit", "integer", rng=(0, None)),
        F("atom_id", "integer", rng=(0, None), desc="`Site.id`"),
    ]),
    Record("LoweredOp", "circuit_lowering.json", "Provenance of one circuit statement.", [
        F("circuit_op", "integer", rng=(0, None), desc="statement index"),
        F("native_ops", "array<integer>", desc="`NativeOpRecord.op_id` list"),
        F("rule", "string", desc="rewrite rule id, for example `cx_to_h_cz_h`"),
        F("exact", "boolean", desc="equal to the source up to global phase"),
        F("approx_error", "number", rng=P, desc="unitary infidelity bound when not exact", req=False),
        F("feed_forward", "enum:none|outcome|loss_flag", desc="classical condition kept on the lowered ops"),
    ]),
    # ---------------------------------------------------------------- C6
    Record("LogicalLowering", "logical_lowering.json", "Logical program expanded to a physical circuit. Produced by L5, consumed by L4.", [
        F("schema_version", "string"),
        F("blocks", "array<ref:CodeBlock>"),
        F("detectors", "array<ref:Detector>"),
        F("observables", "array<ref:LogicalObservable>"),
        F("loss_policy", "enum:erasure_decode|postselect|ignore", desc="how LOST outcomes are used by the decoder"),
        F("circuit_ref", "string", desc="sha256 of the emitted physical `ProgramDocument`"),
    ]),
    Record("CodeBlock", "logical_lowering.json", "One code block.", [
        F("block_id", "integer", rng=(0, None)),
        F("code", "enum:repetition|css_4_2_2|bacon_shor|five_qubit|rotated_surface|unrotated_surface|surface_patch|distillation_15to1|other"),
        F("distance", "integer", rng=(1, None)),
        F("data_qubits", "array<integer>", desc="circuit qubit ids"),
        F("ancilla_qubits", "array<integer>", desc="circuit qubit ids"),
        F("rounds", "integer", rng=(0, None), desc="syndrome rounds"),
        F("stabilizers", "array<string>", desc="Pauli words over `data_qubits` positions, for example `ZZI`"),
    ]),
    Record("Detector", "logical_lowering.json", "Parity of measurement records that is deterministic without noise (Stim `DETECTOR`).", [
        F("id", "integer", rng=(0, None)),
        F("meas_indices", "array<integer>", desc="absolute indices into the measurement record"),
        F("coords", "array<number>", unit="um or round index", req=False),
    ]),
    Record("LogicalObservable", "logical_lowering.json", "Logical observable (Stim `OBSERVABLE_INCLUDE`).", [
        F("id", "integer", rng=(0, None)),
        F("meas_indices", "array<integer>"),
    ]),
    # ---------------------------------------------------------------- C7
    Record("ProgramDocument", "program_document.json", "Structured form of a DSL program. The builder produces it, the printer renders it, the parser reads it back. Lives at L4.", [
        F("format_version", "string", desc="semver of this schema (`versions.py`, `program_document.json`)"),
        F("dialect", "enum:nadsl|stim|bloqade_squin|openqasm3", desc="dialect of `text`"),
        F("n_qubits", "integer", rng=(1, 2048)),
        F("statements", "array<ref:Statement>"),
        F("text", "string", desc="canonical printed form, `parse(text)` reproduces `statements`"),
        F("echo", "boolean", desc="optional (format 0.2): echo long waits; absent means true when the CalibrationRecord has an echo model", req=False),
        F("echo_min_us", "number", unit="us", rng=(0, None), desc="optional (format 0.2): the circuit layer's echo crossover, overruling the record's `idle.echo.crossover_us`", req=False),
    ]),
    Record("Statement", "program_document.json", "One statement of the program. An `annotation` named `round` with `args` [r] (format 0.2) starts syndrome round r: the compiler tags the ops of the statements after it with `round_index` r.", [
        F("kind", "enum:gate|noise|loss|measure|reset|feed_forward|detector|observable|tick|repeat|annotation"),
        F("name", "string", desc="lower case op name, PPVM or Stim spelling"),
        F("targets", "array<integer>", desc="circuit qubit ids, or measurement offsets for detectors"),
        F("args", "array<number>", unit="rad for angles, 1 for probabilities", desc="arguments", req=False),
        F("condition", "string", desc="feed-forward predicate, for example `rec[-1]` or `lost(3)`", req=False),
        F("body", "array<integer>", desc="statement indices inside a `repeat`", req=False),
        F("repeat_count", "integer", rng=(1, None), req=False),
    ]),
    # ---------------------------------------------------------------- C8
    Record("BackendRequest", "backend_request.json", "What the backend is asked to compute. Produced by L3 or L4 drivers, consumed by the backend.", [
        F("schema_version", "string"),
        F("native_program_ref", "string", desc="sha256 of the `NativeProgram`"),
        F("backend", "enum:GT|GTS|PS|LPS", desc="PPVM class"),
        F("emit_mode", "enum:python_api|stim_text", desc="stim_text only if the program has no loss, rotations or feed-forward"),
        F("shots", "integer", rng=(1, None), desc="sampled backends only", req=False),
        F("seed", "integer", rng=(0, None), req=False),
        F("observable", "string", desc="Pauli word for PS and LPS, for example `Z0Z1`", req=False),
        F("truncation", "ref:Truncation"),
    ]),
    Record("Truncation", "backend_request.json", "PPVM truncation settings.", [
        F("min_abs_coeff", "number", rng=(0, None), desc="drop terms below this magnitude, PPVM default 1e-10"),
        F("max_pauli_weight", "integer", rng=(1, None), desc="PS and LPS only", req=False),
        F("max_loss_weight", "integer", rng=(0, None), desc="LPS only", req=False),
        F("preserve_strings", "array<string>", desc="Pauli words never truncated, PS and LPS only", req=False),
    ]),
    # ---------------------------------------------------------------- C9
    Record("BackendResult", "backend_result.json", "Outcome of a backend run. Produced by the backend, consumed by L4 and L5.", [
        F("schema_version", "string"),
        F("request_ref", "string", desc="sha256 of the `BackendRequest`"),
        F("backend", "enum:GT|GTS|PS|LPS"),
        F("outcomes", "array<array<integer>>", rng=(0, 2), desc="shots x measurements, 0 ZERO, 1 ONE, 2 LOST", req=False),
        F("measure_labels", "array<integer>", desc="`measure_slot` of each column", req=False),
        F("expectation", "number", desc="PS and LPS: overlap with |0..0>", req=False),
        F("std_error", "number", rng=(0, None), desc="sampled backends: standard error, PS and LPS: 0", req=False),
        F("lost_fraction", "array<number>", rng=P, desc="per measured atom", req=False),
        F("truncation_report", "ref:TruncationReport"),
        F("diagnostics", "array<ref:Diagnostic>"),
    ]),
    Record("TruncationReport", "backend_result.json", "Effect of truncation.", [
        F("n_terms", "integer", rng=(0, None), desc="Pauli terms at the end, PS and LPS", req=False),
        F("max_weight_seen", "integer", rng=(0, None), req=False),
        F("biased_low", "boolean", desc="true if any truncation was active, magnitudes are then underestimated"),
    ]),
    # ---------------------------------------------------------------- L2's gate response (oraql.pulse.response; not a diagram interface)
    Record("GateResponse", "gate_response.json", "How a gate's error depends on L1 inputs, tabulated by L2 so a consumer can price noise in those inputs without running L2.", [
        F("schema_version", "string", desc="semver of this schema"),
        F("physical_ref", "string", desc="16 hex digits of the sha256 of the sorted-key JSON of the `PhysicalParameters` document all other inputs are taken from"),
        F("profile_id", "string", desc="that document's `profile_id`"),
        F("gate", "enum:cz", desc="the gate whose error is tabulated"),
        F("cz_protocol", "string", desc="pulse protocol, as in `CalibrationRecord.cz_protocol`"),
        F("metric", "enum:one_minus_f_avg", desc="error measure: 1 minus the average gate fidelity"),
        F("generator", "string", desc="function and package version that computed the values"),
        F("curves", "array<ref:ResponseCurve>", desc="one curve per input, the others at the document's values"),
    ]),
    Record("ResponseCurve", "gate_response.json", "The error against one input, at nodes, with the interpolation the consumer must use.", [
        F("input", "string", desc="`ParameterEntry.name` of the input, for example `rabi_rel_sigma`"),
        F("unit", "string", desc="unit of the input; `1` for dimensionless"),
        F("interpolation", "enum:pchip_in_square", desc="`pchip_in_square`: monotone cubic (PCHIP) in the square of the input, constant beyond the last node"),
        F("nodes", "array<number>", unit="per `unit`", desc="input values, increasing"),
        F("values", "array<number>", rng=P, desc="the metric at each node"),
        F("max_interpolation_error", "number", rng=(0, None), desc="largest |interpolated - direct| at the probe points", req=False),
        F("probes", "array<number>", unit="per `unit`", desc="input values between nodes where the interpolation was checked", req=False),
    ]),
    # ---------------------------------------------------------------- results (oraql.lab.views; documented in docs/research.md, not a diagram interface)
    Record("ResultDocument", "result_document.json", "One result: tidy tables, Vega-Lite figures that draw them, and where the numbers come from. Produced by `oraql.lab.views`; read by the visualizer, `scripts.figure` and MCP tools.", [
        F("schema_version", "string", desc="semver of this schema"),
        F("id", "string", desc="stable id, for example `leakage`; a job's document is `job:<job id>`"),
        F("title", "string"),
        F("question", "string", desc="the question the result answers, shown as its heading"),
        F("provenance", "ref:ResultProvenance"),
        F("tables", "array<ref:ResultTable>"),
        F("figures", "array<ref:ResultFigure>"),
        F("notes", "array<string>", desc="how to read the result and what it leaves out", req=False),
    ]),
    Record("ResultProvenance", "result_document.json", "Where the numbers of a result come from.", [
        F("script", "string", desc="command that writes the sources, for example `python -m scripts.leakage_study`"),
        F("sources", "array<ref:ResultSource>", desc="files or jobs the tables are read from"),
        F("generated", "string", desc="ISO date, for documents not stored in the repository (jobs)", req=False),
        F("build", "object", desc="the software that produced the rows: the PPVM build (commit, patches with their sha256) and package versions (`oraql.lab.provenance.build`); for documents not stored in the repository, whose build is in `design/regenerate_receipt.json`", req=False),
    ]),
    Record("ResultSource", "result_document.json", "A source of a result and the hash of its contents.", [
        F("path", "string", desc="path relative to the repository root, or `job:<job id>`"),
        F("ref", "string", desc="16 hex digits of the sha256 of the sorted-key JSON of its contents"),
    ]),
    Record("ResultTable", "result_document.json", "Tidy rows: one value per cell and one unit per column. The standard error of column `x` is column `x_se`.", [
        F("name", "string", desc="unique within the document"),
        F("columns", "array<ref:ResultColumn>", desc="in display order; every row has exactly these keys"),
        F("rows", "array<object>"),
    ]),
    Record("ResultColumn", "result_document.json", "One column of a `ResultTable`.", [
        F("name", "string", desc="never `p_L` or `p_l`: a failure probability is `p_fail_any_observable` or `p_fail_per_observable` (`oraql.contracts.estimands`)"),
        F("unit", "string", desc="unit string, `1` for dimensionless numbers and labels"),
        F("description", "string", req=False),
    ]),
    Record("ResultFigure", "result_document.json", "A figure: a Vega-Lite spec that draws one table.", [
        F("id", "string", desc="unique within the document"),
        F("title", "string"),
        F("table", "string", desc="`ResultTable.name` of the rows it draws; a concat of panels may name further tables in their own `data`"),
        F("spec", "object", desc="Vega-Lite spec with data `{\"name\": table}` and no config (the theme is applied when rendered); checked against Vega-Lite's own schema by `oraql.lab.views`"),
    ]),
]

CONTRACTS: list[Contract] = [
    Contract("PhysicalParameters", "physical_parameters.json", ("L1", "L2"), "L1-L2", "L1 parameter store (ARC, literature, assumed)", "L2 twirl and calibration",
             "new", "values imported from ARC (Python API); Pulser `Register` JSON for `sites` import and export",
             ["Every `ParameterEntry` has a unit; `source=citation` requires `citation`; `source=assumed` is never promoted without a `CalibrationUpdate`.",
              "`valid_lo <= value <= valid_hi` when both are given.",
              "`Site.id` is unique and `Site` coordinates are in um."]),
    Contract("CalibrationUpdate", "calibration_update.json", ("L1", "L2"), "L1-L2", "calibration experiment fit (data from L1)", "L2 parameter store",
             "new", "plot and data references follow the QCalEval layout; fit result shape borrowed from Qibocal and Qiskit Experiments",
             ["`FitResult.name` matches a `ParameterEntry.name`; units agree.",
              "`ParameterUpdate.new_value` lies in `[valid_lo, valid_hi]` of that entry, or the update is rejected with a `Diagnostic`.",
              "Updates are append-only, `old_value` equals the value at the time."]),
    Contract("CalibrationRecord", "calibration_record.json", ("L2", "L3"), "L2-L3", "L2 Lindblad simulation plus Pauli twirl", "L3 scheduler",
             "adapter", "convertible to and from `GeminiNoiseModelABC` fields of bloqade-circuit (same 15-key two-qubit order as PPVM); `p` lists map one to one to PPVM `pauli_error`, `two_qubit_pauli_error`, `loss_channel`, `correlated_loss_channel`",
             ["All probabilities are in [0,1]; `px+py+pz <= 1`; the 15 entries of `pauli2.p` sum to at most 1.",
              "Two-qubit order is IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ.",
              "If `p_loss_corr = [p0,p1,p2]` is present then `p0 + 2*p1 <= 1`.",
              "`len(p_loss) == arity`; `p_leak`, when present, has the same length and `p_leak <= p_loss` per target.",
              "If `p_out_joint` is present then its sum is at most 1; its cells with both atoms out sum to `p0` of `p_loss_corr`, those with one out to `2*p1`.",
              "Pure dephasing reduces to `pz = (1 - exp(-t/t2))/2`, `px = py = 0` (checked in the 03 spec).",
              "Every discarded effect appears in `approximations`."]),
    Contract("NativeProgram", "native_program.json", ("L3", "B"), "L3-B", "L3 scheduler", "backend lowering",
             "adapter", "ops map to bloqade-lanes `.sst` and QMAP `.naviz` schedules for the ideal part; noise attaches in `NoiseChannel`",
             ["Ops with the same `parallel_group` have equal `start_us` and disjoint `targets`.",
              "No two ops on the same atom overlap in time: `start_us + duration_us <= next start_us` per atom.",
              "`total_duration_us == max(start_us + duration_us)`.",
              "`len(NoiseChannel.p)` equals the length stated for its `kind`; every channel is a valid distribution.",
              "Every spectator in `spectators` is not a target of any op in the same time slice.",
              "`measure` ops carry a unique `measure_slot`.",
              "`echoed` is set on every `idle` and `move` op when `echo` is present; an `idle` op is never split across an echoed and an unechoed wait."]),
    Contract("CircuitLowering", "circuit_lowering.json", ("L4", "L3"), "L3-L4", "L3 compiler", "L4 users and L3 scheduler",
             "adapter", "input is a `ProgramDocument` (Stim, OpenQASM 3, Qiskit, Cirq or Bloqade squin import); output feeds bloqade-lanes or QMAP when the placement is delegated",
             ["`qubit_map` is injective.",
              "Every circuit statement index appears in exactly one `LoweredOp`.",
              "If `exact` is false then `approx_error` is present.",
              "Every `native_ops` id exists in the referenced `NativeProgram`.",
              "A statement with `feed_forward != none` keeps its classical condition on every lowered op."]),
    Contract("LogicalLowering", "logical_lowering.json", ("L5", "L4"), "L4-L5", "L5 code library", "L4 circuit builder",
             "adapter", "emits Stim-compatible `DETECTOR` and `OBSERVABLE_INCLUDE` semantics (Stim, tqec); decoder input is a Stim DEM for PyMatching",
             ["Data and ancilla qubit ids are disjoint within a block and across blocks.",
              "`len(stabilizers[i]) == len(data_qubits)`; stabilizers commute.",
              "Each detector is deterministic in the noiseless circuit.",
              "Repetition code of distance d has d data, d-1 ancilla qubits and 2(d-1) CZ per round with a CZ-based syndrome extraction (counted in 06 spec).",
              "`loss_policy=erasure_decode` requires the backend to return `LOST` outcomes (backend GT)."]),
    Contract("ProgramDocument", "program_document.json", ("L4", "L3"), "L3-L4", "L4 builder or parser", "L3 compiler, printer, exporters",
             "existing", "text dialects `stim` (Stim text, loss rejected), `openqasm3`, `bloqade_squin` import and export; the `nadsl` dialect is Stim-like text extended with loss, rotations and feed-forward",
             ["Round trip: `parse(print(doc)).statements == doc.statements` for dialect `nadsl`.",
              "`n_qubits` bounds every target.",
              "A `loss` statement is never exported to dialect `stim`; the exporter raises a `Diagnostic` naming the construct.",
              "Feed-forward `condition` is `rec[-k]` or `lost(q)` and refers to an earlier measurement."]),
    Contract("BackendRequest", "backend_request.json", ("L3", "B"), "L3-B", "driver of L3 or L4", "backend lowering",
             "adapter", "PPVM Python API; Stim text via `StimProgram.parse` for the restricted subset",
             ["`backend=PS` or `LPS` requires `observable`; `backend=GT` or `GTS` requires `shots`.",
              "`backend=PS` rejects any loss channel in the program; `LPS` is needed.",
              "`emit_mode=stim_text` only if no `loss`, `r*` rotation, `u3`, `cz_block` or `feed_forward` statement exists.",
              "`max_loss_weight` is set only for `LPS`; `max_pauli_weight` and `preserve_strings` only for `PS` or `LPS`."]),
    Contract("BackendResult", "backend_result.json", ("B", "L4"), "L3-B", "backend", "L4 (feed-forward, analysis) and L5 (decoding)",
             "adapter", "`outcomes` equals the PPVM `sample_stim(as_numpy=True)` array layout (0 ZERO, 1 ONE, 2 LOST); Stim measurement record layout otherwise",
             ["`outcomes` columns equal the number of `measure` ops.",
              "`LOST` (2) is never reported as 0 or 1.",
              "Exactly one of `outcomes` or `expectation` is present.",
              "`truncation_report.biased_low` is true whenever `max_pauli_weight`, `max_loss_weight` or `min_abs_coeff > 0` removed a term."]),
]

PAIRS = [
    ("L1-L2", "L1 Physical", "L2 Pulse and calibration", ["PhysicalParameters", "CalibrationUpdate"]),
    ("L2-L3", "L2 Pulse and calibration", "L3 Native gates and movement", ["CalibrationRecord"]),
    ("L3-L4", "L3 Native gates and movement", "L4 Circuit", ["CircuitLowering", "ProgramDocument"]),
    ("L4-L5", "L4 Circuit", "L5 Logical", ["LogicalLowering"]),
    ("L3-B", "L3 Native gates and movement", "PPVM backend", ["NativeProgram", "BackendRequest", "BackendResult"]),
]

# ---------------------------------------------------------------------------
def record_by_name():
    return {r.name: r for r in RECORDS}


def _type_schema(f: F, rec_file: str, by_name: dict):
    t = f.type
    lo, hi = f.rng if f.rng else (None, None)

    def base(t, with_range):
        if t.startswith("enum:"):
            return {"enum": t[5:].split("|")}
        if t.startswith("ref:"):
            name = t[4:]
            target = by_name[name].file
            return {"$ref": (f"#/$defs/{name}" if target == rec_file else f"{target}#/$defs/{name}")}
        s = {"type": t}
        if with_range and t in ("number", "integer"):
            if lo is not None:
                s["minimum"] = lo
            if hi is not None:
                s["maximum"] = hi
        return s

    if t.startswith("array<array<"):
        inner = t[len("array<array<"):-2]
        s = {"type": "array", "items": {"type": "array", "items": base(inner, True)}}
    elif t.startswith("array<"):
        inner = t[6:-1]
        s = {"type": "array", "items": base(inner, True)}
        if f.n is not None:
            s["minItems"] = s["maxItems"] = f.n
    else:
        s = base(t, True)
    if f.unit != UNIT_NONE:
        s["x-unit"] = f.unit
    if f.desc:
        s["description"] = f.desc
    return s


def _field_schema(f: F, rec_file: str, by_name: dict, versions: dict):
    s = _type_schema(f, rec_file, by_name)
    if f.name in ("schema_version", "format_version") and rec_file in versions:
        s["pattern"] = major_pattern(versions[rec_file])   # readers accept the same major only (versions.py)
    return s


def record_schema(rec: Record, by_name: dict | None = None, versions: dict | None = None):
    by_name = record_by_name() if by_name is None else by_name
    versions = SCHEMA_VERSIONS if versions is None else versions
    return {
        "type": "object",
        "description": rec.desc,
        "properties": {f.name: _field_schema(f, rec.file, by_name, versions) for f in rec.fields},
        "required": [f.name for f in rec.fields if f.req],
        "additionalProperties": False,
    }


def build_schemas(records: list[Record] | None = None, versions: dict | None = None):
    """Return {filename: schema dict} for `records` (default: this package's). Another package that owns a contract
    passes its own records and versions; its fields may refer to records here."""
    records = RECORDS if records is None else records
    by_name = {**record_by_name(), **{r.name: r for r in records}}
    files = {}
    for rec in records:
        files.setdefault(rec.file, []).append(rec)
    out = {}
    for fn, recs in files.items():
        s = {"$schema": "https://json-schema.org/draft/2020-12/schema", "$id": BASE_URI + fn,
             "$defs": {r.name: record_schema(r, by_name, versions) for r in recs}}
        if fn != "common.json":
            s["title"] = recs[0].name
            s["$ref"] = f"#/$defs/{recs[0].name}"
        else:
            s["title"] = "Shared definitions"
        out[fn] = s
    return out


def type_label(f: F):
    t = f.type.replace("enum:", "enum ").replace("ref:", "").replace("|", " / ")
    t = t.replace("array<array<", "array of array of ").replace("array<", f"array{'[%d]' % f.n if f.n else ''} of ").replace(">", "")
    return t


def fmt_range(f: F):
    if not f.rng:
        return "-"
    lo, hi = f.rng
    return f"[{'-inf' if lo is None else lo}, {'inf' if hi is None else hi}]"


def record_table(rec: Record):
    rows = ["| Field | Type | Unit | Range | Req. | Meaning |", "|---|---|---|---|---|---|"]
    for f in rec.fields:
        u = "-" if f.unit == UNIT_NONE else f.unit
        rows.append(f"| `{f.name}` | {type_label(f)} | {u} | {fmt_range(f)} | {'yes' if f.req else 'no'} | {f.desc or '-'} |")
    return "\n".join(rows)
