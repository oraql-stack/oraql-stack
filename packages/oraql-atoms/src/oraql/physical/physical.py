# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""L1 physical parameter store: named device profiles with units and provenance.

Profiles live in packages/oraql-atoms/src/oraql/physical/profiles/ (one module per published device). Every entry has a unit and a source in
{citation, computed, assumed, calibrated}. `load(profile)` returns an immutable `Params`; every function takes it as
`params` (None: the default profile, rb87_evered2023). There is no module state: a calibration update returns a new
`Params` (`Params.replace`, `oraql.pulse.calibration.apply_updates`).
`python -m oraql.physical.physical` checks every profile, prints the C6/r^6 evaluation and writes
packages/oraql-contracts/src/oraql/contracts/data/schemas/examples/PhysicalParameters_<profile>.json (the default also as PhysicalParameters_rb87.json).
"""
from __future__ import annotations
import dataclasses, decimal, functools, json, math, hashlib
from oraql.contracts.versions import check_version, version
from oraql.physical.profiles._entry import P
from oraql.physical import derived as _derived
from oraql.physical import profiles as _profiles

# names the twirl, calibration and scheduler read; every profile must define all of them
CORE = [
    "hyperfine_splitting_mhz", "atom_mass_amu", "rydberg_n",
    "c6_ghz_um6", "gate_spacing_um", "rabi_two_photon_mhz", "rabi_lower_mhz", "rabi_upper_mhz", "intermediate_detuning_ghz",
    "rydberg_lower_wavelength_nm", "rydberg_upper_wavelength_nm", "rydberg_beam_angle_deg",
    "t2_ground_us", "t2star_ground_us", "t1_ground_us", "t2star_rydberg_us", "rydberg_lifetime_us", "intermediate_lifetime_ns",
    "rabi_rel_sigma", "laser_linewidth_khz",
    "rydberg_branch_loss", "rydberg_branch_to_1", "rydberg_branch_to_0",
    "intermediate_branch_loss", "intermediate_branch_to_1", "intermediate_branch_to_0", "leak_trapped_fraction", "leak_reads_one",
    "rydberg_branch_bbr_fraction", "rydberg_ejection_us",
    "trap_lifetime_s", "trap_depth_mk",
    "atom_temperature_uk", "move_duration_us", "move_loss_prob", "move_heating_quanta", "move_max_accel_um_us2",
    "move_min_duration_us", "reset_recools_motion", "feedforward_latency_us",
    "position_sigma_um",
    "zone_readout_y_um", "zone_storage_y_um", "zone_e1_y_um", "zone_e2_y_um", "zone_half_width_um", "site_pitch_um",
    "storage_pitch_um", "storage_offset_um",
    "global_pulse_duration_us", "local_pulse_duration_us", "single_qubit_depol_error", "raman_scattering_error",
    "readout_duration_us", "readout_fidelity", "readout_flip_0to1", "readout_flip_1to0", "readout_loss_prob", "reset_error",
    "local_imaging_dephasing", "cz_fidelity_measured",
    "reset_duration_us", "reset_loss_prob", "r_move_min_um", "transport_available", "readout_scope_local",      # PhysicalParameters 0.2
    "local_rz_duration_us", "local_rz_error",
    "raman_loss_fraction", "raman_dephasing_fraction", "rprime_blockade_factor",                                 # PhysicalParameters 0.3
    "move_partner_dip_frac",                                                                                      # PhysicalParameters 0.4
    "trap_freq_radial_khz",                                                                                       # PhysicalParameters 0.5
    "move_k_share",                                                                                               # PhysicalParameters 0.6
    "move_pair_share",                                                                                            # PhysicalParameters 0.7
    "tweezer_wavelength_nm", "trap_light_shift_ratio",                                                            # PhysicalParameters 0.8
    "trap_freq_axial_khz",                                                                                        # PhysicalParameters 0.9
]
FLAGS = ("transport_available", "readout_scope_local", "reset_recools_motion")       # 1 or 0
SOURCES = ("citation", "computed", "assumed", "calibrated")

PROFILES = {m.PROFILE_ID: m for m in _profiles.MODULES}
DEFAULT = _profiles.DEFAULT
TABLES = {pid: m.table() for pid, m in PROFILES.items()}



@dataclasses.dataclass(frozen=True, eq=False)
class Params:
    """One profile's parameter entries. Immutable: `replace` and `calibrated` return new objects. Equal and hashable by
    profile id and values, so it can key caches."""
    profile_id: str
    entries: tuple
    species: str = ""

    def __post_init__(self):
        object.__setattr__(self, "_by", {p.name: p for p in self.entries})

    def get(self, name: str) -> float:
        return self._by[name].value

    def entry(self, name: str) -> P:
        return dataclasses.replace(self._by[name])

    def replace(self, source: str | None = None, **values) -> "Params":
        """Copy with `values` ({name: value}) changed; `source` also sets their source (e.g. "calibrated")."""
        unknown = set(values) - set(self._by)
        if unknown:
            raise KeyError(f"not in profile {self.profile_id}: {sorted(unknown)}")
        new = tuple(dataclasses.replace(p, value=values[p.name], **({"source": source} if source else {})) if p.name in values else p
                    for p in self.entries)
        return Params(self.profile_id, new, self.species)

    def key(self) -> tuple:
        return (self.profile_id,) + tuple((p.name, p.value, p.source) for p in self.entries)

    def __eq__(self, other):
        return isinstance(other, Params) and self.key() == other.key()

    def __hash__(self):
        return hash(self.key())


@functools.cache
def _load(profile: str) -> Params:
    return Params(profile, tuple(dataclasses.replace(p) for p in TABLES[profile]), PROFILES[profile].SPECIES)


DERIVED = ("blockade_radius_um", "doppler_sigma_rad_us")     # in PhysicalParameters documents, computed from the entries, never read back
ADDED = ("leak_trapped_fraction", "leak_reads_one",     # CORE names added after 0.1.0; from_document fills them in
         "rydberg_branch_bbr_fraction", "rydberg_ejection_us",
         "zone_readout_y_um", "zone_storage_y_um", "zone_e1_y_um", "zone_e2_y_um", "zone_half_width_um", "site_pitch_um",
         "storage_pitch_um", "storage_offset_um",
         "rydberg_lower_wavelength_nm", "rydberg_upper_wavelength_nm", "rydberg_beam_angle_deg",
         "reset_duration_us", "reset_loss_prob", "r_move_min_um", "transport_available", "readout_scope_local",
         "local_rz_duration_us", "local_rz_error", "raman_loss_fraction", "raman_dephasing_fraction", "rprime_blockade_factor",
         "move_partner_dip_frac", "tweezer_wavelength_nm", "trap_light_shift_ratio", "trap_freq_axial_khz")
REMOVED = ("move_heating_kappa",)          # CORE names dropped in 0.8 (no source, replaced by the trap light shift); skipped in an older document


def from_document(doc: dict) -> Params:
    """Parameters from a PhysicalParameters document (e.g. a lab's measured values under its own profile id). Every
    CORE name must be present; derived entries are skipped. Validate the document against its schema first
    (oraql.contracts.schema). A document of another major schema version is rejected."""
    check_version(doc, "physical_parameters.json")
    fields = {f.name for f in dataclasses.fields(P)}
    entries = tuple(P(**{k: v for k, v in e.items() if k in fields}) for e in doc["parameters"] if e["name"] not in DERIVED + REMOVED)
    have = {e.name for e in entries}
    if any(n not in have for n in ADDED):              # documents written before these names existed
        base = next((pid for pid, m in PROFILES.items() if m.SPECIES == doc.get("species")), DEFAULT)
        entries += tuple(dataclasses.replace(load(base).entry(n), source="assumed",
                                             note=f"absent from the document; value of profile {base}")
                         for n in ADDED if n not in have)
    missing = [n for n in CORE if n not in {e.name for e in entries}]
    if missing:
        raise KeyError(f"PhysicalParameters document {doc.get('profile_id')!r} lacks {missing}")
    return Params(doc["profile_id"], entries, doc.get("species", ""))


def load(profile: str | None = None) -> Params:
    """Parameters of `profile` (default DEFAULT)."""
    return _load(profile or DEFAULT)


def resolve(params: Params | str | None) -> Params:
    """`params` as a Params: None is the default profile, a string a profile id."""
    if isinstance(params, Params):
        return params
    if params is not None and not isinstance(params, str):
        raise TypeError(f"params is a {type(params).__name__}, not a Params, profile id or None: for overrides use "
                        "load(profile).replace(**overrides), for a PhysicalParameters document from_document(doc)")
    return load(params)


def get(name: str, params: Params | None = None) -> float:
    return resolve(params).get(name)


# ---------------------------------------------------------------- derived quantities
def interaction_mhz(r_um: float, c6_ghz_um6: float | None = None, params: Params | None = None) -> float:
    """V(r)/2pi = C6/2pi / r^6 in MHz (C6 given in GHz um^6)."""
    c6 = get("c6_ghz_um6", params) if c6_ghz_um6 is None else c6_ghz_um6
    return c6 * 1e3 / r_um ** 6


def blockade_radius_um(c6_ghz_um6: float | None = None, omega_mhz: float | None = None, params: Params | None = None) -> float:
    """R_b = (C6/Omega)^(1/6), definition V(R_b) = Omega."""
    c6 = get("c6_ghz_um6", params) if c6_ghz_um6 is None else c6_ghz_um6
    om = get("rabi_two_photon_mhz", params) if omega_mhz is None else omega_mhz
    return (c6 * 1e3 / om) ** (1 / 6)


_KB, _AMU, _H = _derived.KB, _derived.AMU, _derived.H          # J/K, kg, J s (CODATA 2018)


def doppler_sigma_rad_us(params: Params | None = None, added_quanta: float = 0.0) -> float:
    """rms Doppler shift k_eff v of one atom on the two-photon transition, rad/us: k_eff = |k_lower + k_upper| of the two
    Rydberg beams at rydberg_beam_angle_deg (180 = counter-propagating), v the thermal velocity along k_eff,
    v ~ N(0, k_B T / m) at atom_temperature_uk. Quasi-static over a gate and independent per atom.

    `added_quanta`: mean motional quanta the atom's moves added along their axis (`oraql.contracts.transport`, L1's heating
    per transfer). Each adds h f_trap to m <v^2> along that axis (an oscillator's kinetic energy is half its hbar w per
    quantum, so m <v^2> grows by hbar w), of which the share `move_k_share` lies along k_eff."""
    g = resolve(params).get
    k1, k2 = (2 * math.pi / (g(n) * 1e-9) for n in ("rydberg_lower_wavelength_nm", "rydberg_upper_wavelength_nm"))
    k = math.sqrt(max(k1 ** 2 + k2 ** 2 + 2 * k1 * k2 * math.cos(math.radians(g("rydberg_beam_angle_deg"))), 0.0))
    mv2 = _KB * g("atom_temperature_uk") * 1e-6
    if added_quanta:
        mv2 += g("move_k_share") * added_quanta * _H * g("trap_freq_radial_khz") * 1e3
    v = math.sqrt(mv2 / (g("atom_mass_amu") * _AMU))
    return k * v * 1e-6


def zero_point_um(params: Params | None = None) -> float:
    """x0 = sqrt(hbar / (2 m w)), um: the ground state's rms position in a harmonic trap of trap_freq_radial_khz."""
    g = resolve(params).get
    return math.sqrt(_H / (2 * math.pi) / (2 * g("atom_mass_amu") * _AMU * 2 * math.pi * g("trap_freq_radial_khz") * 1e3)) * 1e6


# the L1 quantities derived from the entries live in oraql.physical.derived; these take a profile id or None as well
def cold_quanta(params: Params | None = None) -> float:
    """Mean quanta per radial axis of the cold atom (`oraql.physical.derived.cold_quanta`)."""
    return _derived.cold_quanta(resolve(params))


def trap_shift_rad_us(params: Params | None = None) -> float:
    """Shift of the qubit per radial motional quantum, rad/us (`oraql.physical.derived.trap_shift_rad_us`)."""
    return _derived.trap_shift_rad_us(resolve(params))


def thermal_t2star_us(params: Params | None = None) -> float:
    """T2* that the cold motion alone gives through the trap light shift, two radial axes and the axial one, us
    (`oraql.physical.derived.thermal_t2star_us`). L1's t2star_ground_us is the measured (or assumed) total and should not be longer."""
    return _derived.thermal_t2star_us(resolve(params))


def thermal_position_sigma_um(params: Params | None = None) -> float:
    """sqrt(k_B T / m) / w, um, the rms radial position of a thermal atom (`oraql.physical.derived.position_sigma_um`). L1's check
    compares position_sigma_um with it."""
    return _derived.position_sigma_um(resolve(params))


def position_sigma_pair_um(params: Params | None = None, added_quanta: float = 0.0) -> float:
    """rms position of one atom along its CZ pair's axis, um: L1's cold spread position_sigma_um (the radial spread, the same on
    every axis in the array plane), and for an atom whose moves added n mean quanta along their axis 2 x0^2 n more variance
    there (a thermal state's <x^2> = x0^2 (2 n + 1); a displacement of the same energy at an unknown phase gives the same), of
    which the share move_pair_share lies along the pair. Quasi-static over a gate (trap period >> gate)."""
    g = resolve(params).get
    var = g("position_sigma_um") ** 2
    if added_quanta:
        var += 2 * zero_point_um(params) ** 2 * g("move_pair_share") * added_quanta
    return math.sqrt(var)


def pair_distance_sigma_um(params: Params | None = None, added_quanta=(0.0, 0.0)) -> float:
    """rms spread of the distance between the two atoms of a CZ pair, um: their positions along the pair
    (`position_sigma_pair_um`, each with its own added quanta) are independent, so the variances add. Offsets across the pair
    change the distance only at second order ((dy^2 + dz^2) / 2R, under 1e-3 um at L1's spreads) and are left out."""
    return math.sqrt(sum(position_sigma_pair_um(params, n) ** 2 for n in added_quanta))


def detuning_noise(params: Params | None = None) -> dict:
    """Quasi-static detuning of |r> (rad/us, 1 sigma) by origin. `total` = sqrt(2)/t2star_rydberg_us, the measured
    ground-Rydberg T2* (coherence exp(-(t/T2*)^2)); `per_atom` = doppler_sigma_rad_us, independent on the two atoms of a
    pair; `common` = the rest of the measured T2* (laser frequency and light-shift noise, the same on both atoms of a pair).
    When the Doppler width alone exceeds the measured T2*, `common` is 0 and `excess` = per_atom^2 / total^2 - 1 > 0 says
    by how much: the entries disagree (within their errors, or the T2* has a part the model does not have)."""
    total = math.sqrt(2) / get("t2star_rydberg_us", params)
    per = doppler_sigma_rad_us(params)
    return dict(total=total, per_atom=per, common=math.sqrt(max(total ** 2 - per ** 2, 0.0)),
                excess=max(per ** 2 / total ** 2 - 1, 0.0))


def rates(params: Params | None = None) -> dict:
    """Effective rates in 1/us derived from the profile (used by oraql.pulse.twirl)."""
    get = resolve(params).get
    d = {}
    d["gamma_r"] = 1.0 / get("rydberg_lifetime_us")
    d["gamma_phi_r"] = 1.0 / get("t2star_rydberg_us")          # exponential stand-in for quasi-static noise
    tau_e = get("intermediate_lifetime_ns") * 1e-3
    D = get("intermediate_detuning_ghz") * 1e3
    d["gamma_sc_1"] = (get("rabi_lower_mhz") / (2 * D)) ** 2 / tau_e   # bright-state admixture x Gamma_e, 1/us
    d["gamma_sc_r"] = (get("rabi_upper_mhz") / (2 * D)) ** 2 / tau_e
    d["gamma_phi_g"] = 1.0 / get("t2_ground_us")
    d["gamma_1_g"] = 1.0 / get("t1_ground_us")
    d["gamma_laser"] = 2 * math.pi * get("laser_linewidth_khz") * 1e-3   # white frequency noise, FWHM -> |r> dephasing rate
    d["omega_rad_us"] = 2 * math.pi * get("rabi_two_photon_mhz")
    d["V_rad_us"] = 2 * math.pi * interaction_mhz(get("gate_spacing_um"), get("c6_ghz_um6"))
    return d


def _entry(p: P) -> dict:
    e = {"name": p.name, "value": p.value, "unit": p.unit, "source": p.source}
    for k in ("citation", "method", "locator", "note"):
        if getattr(p, k):
            e[k] = getattr(p, k)
    if p.valid_lo is not None: e["valid_lo"] = p.valid_lo
    if p.valid_hi is not None: e["valid_hi"] = p.valid_hi
    return e


def to_document(params: Params | str | None = None, *, sites: list | None = None) -> dict:
    """The `PhysicalParameters` contract document of `params` (a Params, a profile id or None for the default). `sites`
    (keyword only): a list of site dicts {id, x, y, zone, trap}; None gives the two partner sites at gate_spacing_um."""
    if sites is not None and not (isinstance(sites, list) and all(isinstance(s, dict) for s in sites)):
        raise TypeError(f"sites must be a list of site dicts, not {type(sites).__name__}")
    pr = resolve(params)
    s = pr.get("gate_spacing_um")
    sites = sites or [{"id": 0, "x": 0.0, "y": 0.0, "zone": "entangling", "trap": "tweezer_array"},
                      {"id": 1, "x": s, "y": 0.0, "zone": "entangling", "trap": "tweezer_array"}]
    ents = [_entry(p) for p in pr.entries]
    rb = P("blockade_radius_um", round(blockade_radius_um(params=pr), 4), "um", "computed", note="derived, never stored: V(R_b) = Omega",
           valid_lo=1, valid_hi=20, method="oraql.physical.physical.blockade_radius_um: (C6/Omega)^(1/6)")
    sd = P("doppler_sigma_rad_us", round(doppler_sigma_rad_us(params=pr), 6), "rad/us", "computed",
           note="derived, never stored: rms Doppler detuning of one atom, independent per atom; oraql.pulse.twirl option doppler='per_atom'",
           valid_lo=0, valid_hi=10, method="oraql.physical.physical.doppler_sigma_rad_us: k_eff sqrt(k_B T / m)")
    ents += [_entry(rb), _entry(sd)]
    return {"schema_version": version("physical_parameters.json"), "profile_id": pr.profile_id, "species": pr.species or (PROFILES[pr.profile_id].SPECIES if pr.profile_id in PROFILES else ""), "sites": sites, "parameters": ents}


def doc_hash(doc: dict) -> str:
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def counts(profile: str | None = None) -> dict:
    t = TABLES[profile or DEFAULT]
    return {s: sum(p.source == s for p in t) for s in SOURCES} | {"entries": len(t)}


def markdown_table(profile: str | None = None) -> str:
    """One row per entry of to_document(), including the derived blockade radius."""
    rows = ["| Name | Value | Unit | Source | Citation or method, locator, note |", "|---|---|---|---|---|"]
    for e in to_document(params=profile)["parameters"]:
        ref = e.get("citation", "") if e["source"] == "citation" else e.get("method", "")
        loc = f" ({e['locator']})" if e.get("locator") else ""
        c = (ref + loc + (". " if ref and e.get("note") else "") + e.get("note", "")).replace("|", "/")
        rows.append(f"| `{e['name']}` | {e['value']:g} | {e['unit']} | {e['source']} | {c} |")
    return "\n".join(rows)


def _decimals(x: float) -> int:
    """Decimal places of `x` as written (repr): 104.2 -> 1, 0.0496 -> 4, 1.23e-05 -> 7."""
    return max(-decimal.Decimal(repr(float(x))).as_tuple().exponent, 0)


def stale(params: Params | str | None = None) -> list[str]:
    """`computed` entries that do not follow from the others: each needs a function in `oraql.physical.derived.DERIVED`, and its
    stored value must equal that function's, rounded to as many decimals as the stored value has. A copy whose inputs changed
    (`Params.replace`) while a computed entry kept its value is flagged."""
    pr = resolve(params)
    bad = []
    for p in pr.entries:
        if p.source != "computed":
            continue
        fn = _derived.DERIVED.get(p.name)
        if fn is None:
            bad.append(f"{p.name}: computed, but oraql.physical.derived.DERIVED has no function for it")
            continue
        try:
            want = fn(pr)
        except KeyError as e:
            bad.append(f"{p.name}: computed, but its inputs are not in the parameters ({e})")
            continue
        if round(want, _decimals(p.value)) != p.value:
            bad.append(f"{p.name}: stored {p.value!r} is not what its inputs give, {want:.6g} (oraql.physical.derived.{fn.__name__})")
    return bad


POSITION_TOL = 0.25     # position_sigma_um against the thermal spread of L1's temperature and trap frequency (Cs: n = 0.49(22) is +-15%)


def check(profile: str) -> list[str]:
    """Rule checks for one profile; returns failure messages (empty = pass)."""
    bad = []
    t = TABLES[profile]
    names = [p.name for p in t]
    bad += [f"missing core name {n}" for n in CORE if n not in names]
    bad += [f"unexpected name {n}" for n in names if n not in CORE]
    bad += [f"duplicate name {n}" for n in set(names) if names.count(n) > 1]
    for p in t:
        if not p.unit: bad.append(f"{p.name}: no unit")
        if p.source not in SOURCES: bad.append(f"{p.name}: source {p.source}")
        if p.source == "citation" and not p.citation: bad.append(f"{p.name}: citation missing")
        if p.source == "computed" and not p.method: bad.append(f"{p.name}: method missing")
        if p.source == "assumed" and not p.note: bad.append(f"{p.name}: assumed without a reason")
        if p.valid_lo is not None and not (p.valid_lo <= p.value <= p.valid_hi): bad.append(f"{p.name}: {p.value} outside [{p.valid_lo}, {p.valid_hi}]")
    bad += stale(load(profile))
    get = load(profile).get
    for pre in ("rydberg", "intermediate"):
        s = sum(get(f"{pre}_branch_{k}") for k in ("loss", "to_1", "to_0"))
        if abs(s - 1) > 1e-3: bad.append(f"{pre} branching sums to {s}")
    f = get("readout_fidelity"); fl = get("readout_flip_0to1") + get("readout_flip_1to0")
    if abs((1 - f) - fl) > 1e-6: bad.append(f"readout flips {fl} != 1 - F = {1 - f}")
    bad += [f"{n} is a flag, 1 or 0, not {get(n)}" for n in FLAGS if get(n) not in (0.0, 1.0)]
    if get("r_move_min_um") > get("gate_spacing_um") + 1e-9:
        bad.append(f"r_move_min_um {get('r_move_min_um')} > gate_spacing_um {get('gate_spacing_um')}: no CZ partner could approach")
    if not 0 <= get("move_partner_dip_frac") < 1:
        bad.append(f"move_partner_dip_frac {get('move_partner_dip_frac')} is a fraction of a pair's spacing, in [0, 1)")
    if get("position_sigma_um") > 0 and abs(get("position_sigma_um") / thermal_position_sigma_um(load(profile)) - 1) > POSITION_TOL:
        bad.append(f"position_sigma_um {get('position_sigma_um')} um is more than {POSITION_TOL:.0%} from the thermal spread "
                   f"{thermal_position_sigma_um(load(profile)):.4f} um of atom_temperature_uk and trap_freq_radial_khz")
    if get("t2star_ground_us") > thermal_t2star_us(load(profile)):
        bad.append(f"t2star_ground_us {get('t2star_ground_us'):.6g} us is longer than the {thermal_t2star_us(load(profile)):.6g} us that the cold "
                   "motion alone allows through the trap light shift (thermal_t2star_us): T2* is the total of every static detuning")
    if (get("local_rz_duration_us") == 0) != (get("local_rz_error") == 0):
        bad.append("local_rz_duration_us and local_rz_error are both 0 (a virtual rz) or both positive (a physical one)")
    return bad
