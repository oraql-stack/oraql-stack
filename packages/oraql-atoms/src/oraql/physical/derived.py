# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""L1 quantities that are derived rather than given: one pure function of `params` each.

`params` is anything with `get(name) -> float` and a `species` attribute: an `oraql.physical.physical.Params`, or `view(entries,
species)` over a profile's entries while its table is being built (the profiles call these functions for their `computed` entries,
so the number in the table and the one L1's check recomputes come from the same code). Nothing here resolves a profile id or
None; `oraql.physical.physical` re-exports the functions its callers use with that resolution.

`DERIVED` maps every entry name that a profile may mark `computed` to its function. L1's check (`physical.check`) requires every
`computed` entry to have one and to match it to the entry's stored rounding, so an entry whose inputs changed cannot stay stale.
"""
from __future__ import annotations
import math

from oraql.contracts.idle import decay
from oraql.physical import atomic_data as AD

KB, AMU, H = 1.380649e-23, 1.66053906660e-27, 6.62607015e-34          # J/K, kg, J s (CODATA 2018)
HBAR = H / (2 * math.pi)
C = 299792458.0                                                        # m/s

D_LINES_NM = {"Rb87": (794.979, 780.241), "Cs133": (894.593, 852.347)}        # D1, D2 in vacuum: Steck, "Rubidium 87 / Cesium D Line Data"


class _View:
    """Read-only `get` over a list of entries, for a profile computing an entry from the ones before it."""

    def __init__(self, entries, species: str):
        self._by = {p.name: p.value for p in entries}
        self.species = species

    def get(self, name: str) -> float:
        return self._by[name]


def view(entries, species: str) -> _View:
    """`params` over `entries` (a profile's list of `P` so far) of `species`."""
    return _View(entries, species)


# ---------------------------------------------------------------- the trap
def light_shift_ratio(hyperfine_mhz: float, d1_nm: float, d2_nm: float, trap_nm: float) -> float:
    """Differential over mean light shift of a hyperfine qubit in a tweezer red of the D lines: hyperfine splitting x sum(g / D^2) /
    sum(g / D), g = 1, 2 for D1, D2 and D the detuning of the trap light from the line (scalar shift; a linearly polarised trap has
    no vector shift, and an mF = 0 pair feels none to first order). Rounded to 6 significant digits."""
    det = [(C / (d * 1e-9) - C / (trap_nm * 1e-9), g) for d, g in ((d1_nm, 1), (d2_nm, 2))]
    return float(f"{hyperfine_mhz * 1e6 * sum(g / x ** 2 for x, g in det) / sum(g / x for x, g in det):.6g}")


def trap_light_shift_ratio(params) -> float:
    """`light_shift_ratio` of the profile's hyperfine splitting, its species' D lines and tweezer_wavelength_nm."""
    g = params.get
    return light_shift_ratio(g("hyperfine_splitting_mhz"), *D_LINES_NM[params.species], g("tweezer_wavelength_nm"))


def tweezer_waist_um(params) -> float:
    """1/e^2 intensity radius w0 of a Gaussian tweezer of depth U = trap_depth_mk and radial frequency trap_freq_radial_khz, um:
    m w_r^2 = 4 U / w0^2, so w0 = sqrt(4 U / m) / (2 pi f_r)."""
    g = params.get
    u = KB * g("trap_depth_mk") * 1e-3
    return math.sqrt(4 * u / (g("atom_mass_amu") * AMU)) / (2 * math.pi * g("trap_freq_radial_khz") * 1e3) * 1e6


def trap_freq_axial_khz(params) -> float:
    """Axial (along the beam) trap frequency of the same Gaussian tweezer, kHz: m w_z^2 = 2 U / z_R^2 with z_R = pi w0^2 / lambda, so
    f_z = f_r w0 / (sqrt(2) z_R) = f_r lambda / (sqrt(2) pi w0), lambda = tweezer_wavelength_nm (paraxial; a tight focus is stiffer)."""
    g = params.get
    return g("trap_freq_radial_khz") * g("tweezer_wavelength_nm") * 1e-3 / (math.sqrt(2) * math.pi * tweezer_waist_um(params))


def position_sigma_um(params) -> float:
    """sqrt(k_B T / m) / w_r, um: the rms radial position of a thermal atom at atom_temperature_uk in the trap of trap_freq_radial_khz,
    x0 sqrt(2 n + 1) with n + 1/2 = k_B T / (h f) in the classical limit."""
    g = params.get
    w = 2 * math.pi * g("trap_freq_radial_khz") * 1e3
    return math.sqrt(KB * g("atom_temperature_uk") * 1e-6 / (g("atom_mass_amu") * AMU)) / w * 1e6


# ---------------------------------------------------------------- the cold motion's light-shift dephasing
def _bose(f_khz: float, t_uk: float) -> float:
    d = decay(H * f_khz * 1e3 / (KB * t_uk * 1e-6))     # 1 - exp(-x), the same bits everywhere
    return (1.0 - d) / d


def cold_quanta(params) -> float:
    """Mean quanta per radial axis of an atom at atom_temperature_uk in the trap of trap_freq_radial_khz, 1 / (exp(h f / k_B T) - 1)
    (Cs: 0.48, against the 0.49(22) its sidebands gave)."""
    return _bose(params.get("trap_freq_radial_khz"), params.get("atom_temperature_uk"))


def cold_quanta_axial(params) -> float:
    """Mean quanta of the axial mode (trap_freq_axial_khz) at atom_temperature_uk."""
    return _bose(params.get("trap_freq_axial_khz"), params.get("atom_temperature_uk"))


def trap_shift_rad_us(params) -> float:
    """How far one radial motional quantum shifts the qubit in its tweezer, rad/us: trap_light_shift_ratio times half the quantum's
    energy, its mean potential energy in a harmonic trap (the mean shift of the cold atom is in the qubit's frame, its spread in T2*)."""
    return params.get("trap_light_shift_ratio") * math.pi * params.get("trap_freq_radial_khz") * 1e-3


def axial_shift_rad_us(params) -> float:
    """`trap_shift_rad_us` for one quantum of the axial mode."""
    return params.get("trap_light_shift_ratio") * math.pi * params.get("trap_freq_axial_khz") * 1e-3


def thermal_shift_variance(params) -> float:
    """Variance of the cold atom's light shift, rad^2/us^2: sum over the modes of s_i^2 n_i (n_i + 1), the two radial axes
    (s = trap_shift_rad_us, n = cold_quanta) and the axial one (s_z = axial_shift_rad_us, n_z = cold_quanta_axial). In the classical
    limit each mode gives (eta k_B T / 2 hbar)^2, whatever its frequency."""
    s, n = trap_shift_rad_us(params), cold_quanta(params)
    sz, nz = axial_shift_rad_us(params), cold_quanta_axial(params)
    return 2 * s * s * n * (n + 1) + sz * sz * nz * (nz + 1)


def thermal_t2star_us(params) -> float:
    """T2* that the cold motion alone gives through the trap light shift, us: sqrt(2) over the rms shift of the three thermal modes
    (`thermal_shift_variance`), a Gaussian approximation with the thermal shape's variance. Kuhr et al. (PRA 72, 023406 (2005)) give
    the classical shape, coherence (1 + (eta k_B T t / 2 hbar)^2)^(-3/2), whose 1/e time 0.97 x 2 hbar / (eta k_B T) is
    0.9735 / sqrt(2/3) = 1.19 times this one. L1's t2star_ground_us is the measured (or assumed) total and should not be longer."""
    return math.sqrt(2) / math.sqrt(thermal_shift_variance(params))


# ---------------------------------------------------------------- atomic data (ARC, oraql/physical/data/atomic_data.json)
def _arc_state(params) -> str:
    return f"{params.species}_{int(params.get('rydberg_n'))}S"


def rydberg_lifetime_us(params) -> float:
    """Lifetime of the Rydberg state at 300 K, radiative plus black-body, us (ARC)."""
    return AD.value(_arc_state(params), "rydberg_lifetime_us")[0]


def intermediate_lifetime_ns(params) -> float:
    """Lifetime of the intermediate state of the two-photon excitation, ns (ARC)."""
    return AD.value(_arc_state(params), "intermediate_lifetime_ns")[0]


def rydberg_branch_bbr_fraction(params) -> float:
    """Share of rydberg_branch_loss that is black-body transfer to other Rydberg states: of all Rydberg decay, black-body is
    1 - tau_300K / tau_0K (tau_300K = rydberg_lifetime_us, tau_0K the radiative lifetime from ARC), divided by the branch."""
    tau0 = AD.value(_arc_state(params), "rydberg_lifetime_rad_us")[0]
    return (1 - params.get("rydberg_lifetime_us") / tau0) / params.get("rydberg_branch_loss")


DERIVED = {
    "trap_light_shift_ratio": trap_light_shift_ratio,
    "trap_freq_axial_khz": trap_freq_axial_khz,
    "position_sigma_um": position_sigma_um,
    "rydberg_lifetime_us": rydberg_lifetime_us,
    "intermediate_lifetime_ns": intermediate_lifetime_ns,
    "rydberg_branch_bbr_fraction": rydberg_branch_bbr_fraction,
}
