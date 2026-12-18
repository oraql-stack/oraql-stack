# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The idle channel has one definition, the record's `IdleModel` at t (`oraql.contracts.idle`), which L2 writes and L3 reads
(bug-fix plan 2026-11, item 9: L3's plain idle had dropped T1, and L3 and full_dm had their own copies of the formulas)."""
import pytest

from oraql.contracts import resources as R
from oraql.native import noise as NZ
from oraql.physical import physical as ph
from oraql.pulse import honest as H
from oraql.pulse import twirl as T

TIMES = (0.0, 200.0, 1e5, 3e7)


@pytest.mark.parametrize("t", TIMES)
def test_l3_idle_is_l2_idle_with_t1(t):
    rec = R.example("CalibrationRecord_rb87")
    l2 = T.idle_pauli1(t, rec["idle"]["t1_us"], rec["idle"]["t2_us"])
    assert NZ.idle_pauli1(t, rec) == pytest.approx([l2["px"], l2["py"], l2["pz"]], abs=1e-15)
    honest = dict(rec, honest=True)
    h = H.honest_idle(t, rec["idle"]["t1_us"], rec["idle"]["t2_us"])
    assert NZ.idle_pauli1(t, honest) == pytest.approx([h["px"], h["py"], h["pz"]], abs=1e-15)
    if t > 0:
        assert NZ.idle_channels(0, t, rec)[0]["p"][0] > 0                   # the T1 bit flip reaches the native program


def test_idle_values_come_from_l1():
    pr = ph.load()
    rec = R.example("CalibrationRecord_rb87")
    assert rec["idle"]["t1_us"] == pr.get("t1_ground_us") and rec["idle"]["t2_us"] == pr.get("t2_ground_us")
    assert NZ.idle_loss(1e6, rec) == pytest.approx(1 - 2.718281828459045 ** (-1e6 / (pr.get("trap_lifetime_s") * 1e6)))


def test_a_move_is_its_wait_and_its_heat_dephases_later():
    rec = R.example("CalibrationRecord_rb87")
    move = NZ.primitives(rec)["move"]
    assert "heating_pauli1" not in move and "heating_kappa" not in move["transport"]
    assert NZ.move_heating(rec) == [0.0, 0.0, 0.0] and NZ.move_motion(80.0, 200.0, rec) == 0.0
    for t in (50.0, 400.0):
        assert NZ.move_pauli1(t, rec) == NZ.idle_pauli1(t, rec)
    old = {"primitives": [dict(move, heating_pauli1={"px": 0.0, "py": 0.0, "pz": 2e-4})], "idle": {k: v for k, v in rec["idle"].items() if k != "thermal"}}
    assert NZ.move_heating(old) == [0.0, 0.0, 2e-4]                    # a record before schema 0.8 charges its move


def test_the_heat_variance_is_the_thermal_one_of_the_trap_light_shift():
    """Two radial axes of a thermal oscillator, each quantum shifting the qubit by s: the variance of the shift, from the distribution."""
    import numpy as np
    from oraql.contracts import idle as IDLE
    for profile in ph.PROFILES:
        pr = ph.load(profile)
        th = dict(shift_rad_us_per_quantum=ph.trap_shift_rad_us(pr), cold_quanta=ph.cold_quanta(pr))
        k = np.arange(6000)

        def var(n):
            w = (n / (n + 1)) ** k / (n + 1)
            m = (w * k).sum()
            return 2 * ((w * k * k).sum() - m * m) * th["shift_rad_us_per_quantum"] ** 2
        for add in (0.1, 1.0, 5.0):
            assert IDLE.heat_variance(add, th) == pytest.approx(var(th["cold_quanta"] + add / 2) - var(th["cold_quanta"]), rel=1e-9)
        assert IDLE.heat_variance(0.0, th) == 0.0
    x = IDLE.heat_variance(1.0, th) * 1000.0 ** 2 / 2                   # the phase over 1 ms
    assert IDLE.heat_pz(x) == pytest.approx((1 - np.exp(-x)) / 2, rel=1e-12)


def test_the_gaussian_heat_charge_is_close_to_the_thermal_shape_and_never_below_it():
    """F2 of the thermal bug-fix pass (2026-11-26). The exact coherence of a thermal (Bose-Einstein) atom, from the distribution, against
    the Gaussian `heat_pz`: the Gaussian charges more, by at most about n (n + 1) (s B)^2, and by under 2% up to B = 500 us."""
    import numpy as np
    from oraql.contracts import idle as IDLE
    k = np.arange(4000)
    for profile in ph.PROFILES:
        pr = ph.load(profile)
        s, n0 = ph.trap_shift_rad_us(pr), ph.cold_quanta(pr)
        th = dict(shift_rad_us_per_quantum=s, cold_quanta=n0)

        def coh(n, b):                                                   # two radial axes, each thermal at mean n
            w = (n / (n + 1)) ** k / (n + 1)
            return abs((w * np.exp(-1j * s * k * b)).sum()) ** 2
        for b in (100.0, 500.0, 1000.0, 2000.0, 4000.0):
            for add in (0.1, 1.0, 5.0):
                gauss = IDLE.heat_pz(IDLE.heat_variance(add, th) * b * b / 2)
                exact = (1 - coh(n0 + add / 2, b) / coh(n0, b)) / 2
                nh = n0 + add / 2
                assert exact <= gauss <= exact * (1 + 1.05 * nh * (nh + 1) * (s * b) ** 2)
                if b <= 500.0:
                    assert gauss <= 1.02 * exact


def test_the_light_shift_is_kuhrs_in_the_classical_limit():
    """C7. Kuhr et al., PRA 72, 023406 (2005): a thermal atom in a 3D harmonic trap, its shift eta E / 2 hbar for energy E, has the
    coherence (1 + (eta k_B T t / 2 hbar)^2)^(-3/2), whose 1/e time is 0.97 x 2 hbar / (eta k_B T). In the classical limit (high T)
    each of our three modes gives the variance (eta k_B T / 2 hbar)^2, whatever its frequency, and our Gaussian T2* of that variance is
    sqrt(2/3) / 0.9735 of Kuhr's 1/e time (0.9735 = sqrt(e^(2/3) - 1), which Kuhr round to 0.97)."""
    import math
    from oraql.physical import derived as D
    x_e = math.sqrt(math.exp(2 / 3) - 1)
    assert round(x_e, 2) == 0.97
    for profile in ph.PROFILES:
        hot = ph.load(profile).replace(atom_temperature_uk=2000.0)          # n ~ 400 radial, ~ 2000 axial
        eta, kt = hot.get("trap_light_shift_ratio"), D.KB * hot.get("atom_temperature_uk") * 1e-6
        a = eta * kt / (2 * D.HBAR) * 1e-6                                   # rad/us
        assert D.thermal_shift_variance(hot) == pytest.approx(3 * a * a, rel=1e-4)
        kuhr = x_e / a                                                       # Kuhr's 1/e time, us
        assert ph.thermal_t2star_us(hot) == pytest.approx(math.sqrt(2 / 3) / x_e * kuhr, rel=1e-4)
        # and the thermal shape itself: the three modes' exact Bose-Einstein coherences multiply to Kuhr's at his 1/e time
        coh = 1.0
        for s, n in ((D.trap_shift_rad_us(hot), D.cold_quanta(hot)),) * 2 + ((D.axial_shift_rad_us(hot), D.cold_quanta_axial(hot)),):
            coh *= 1 / math.sqrt(1 + 4 * n * (n + 1) * math.sin(s * kuhr / 2) ** 2)
        assert coh == pytest.approx(math.exp(-1), rel=1e-3)


def test_the_light_shift_next_to_radnaevs_temperature_limit(record_property):
    """Radnaev et al. quote T2* ~ 42 ms from the temperature alone (p.4). Ours, with the axial mode, is shorter (about 34 ms); the
    number is recorded next to theirs, not held to it: their estimate's model is not given. Both are longer than the measured 12.7 ms."""
    cs = ph.load("cs133_radnaev2024")
    ours = ph.thermal_t2star_us(cs)
    record_property("cs_thermal_t2star_ms", round(ours / 1e3, 1))
    record_property("radnaev_temperature_limit_ms", 42.0)
    assert cs.get("t2star_ground_us") < ours < 42e3
    assert ph.cold_quanta(cs) == pytest.approx(0.49, abs=0.22)          # the sidebands' n (p.13)


def test_decay_is_one_minus_exp_to_a_few_ulp_with_platform_independent_bits():
    """`idle.decay` replaces 1 - exp(-x), whose last bits differ between platforms' libm (CI rebuilds stored programs on
    Linux and compares them byte for byte); it uses IEEE arithmetic only."""
    import math
    import random
    from oraql.contracts.idle import decay
    rng = random.Random(1)
    for _ in range(20000):
        x = 10 ** rng.uniform(-12, 2.8)
        assert decay(x) == pytest.approx(-math.expm1(-x), rel=1e-15)
    assert decay(0.0) == 0.0 and math.copysign(1, decay(0.0)) == 1 and decay(1000.0) == 1.0
    assert decay(0.0001368690028) == 0.0001368596366653523 and decay(0.37) == 1 - 0.6907343306373547   # pinned bits, checked on CI too
    with pytest.raises(ValueError):
        decay(-1.0)


def test_honest_idle_domain_is_t1_ln3():
    """The honest idle is a distribution exactly while 1 - e^(-t/T1) <= 2/3 for saturated dephasing (round 2, I:NOISE-07):
    below T1 ln 3 its probabilities sum to at most 1 for every T2, beyond it L3 refuses the idle."""
    import math

    from oraql.contracts import idle as IDLE
    rec = dict(R.example("CalibrationRecord_rb87"), honest=True)
    t1 = rec["idle"]["t1_us"]
    edge = t1 * math.log(3)
    for t2 in (1.0, 1e3, rec["idle"]["t2_us"], 2 * t1):
        for t in (1e3, 0.5 * edge, 0.999 * edge):
            assert sum(IDLE.idle_pauli1(t, dict(rec["idle"], t2_us=t2), honest=True)) <= 1.0
    assert sum(IDLE.idle_pauli1(10 * t1, dict(rec["idle"], t2_us=1.0), honest=True)) == pytest.approx(1.25, abs=1e-4)
    NZ.idle_pauli1(0.999 * edge, dict(rec, idle=dict(rec["idle"], t2_us=1.0)))
    with pytest.raises(ValueError, match="honest idle"):
        NZ.idle_pauli1(1.01 * edge, dict(rec, idle=dict(rec["idle"], t2_us=1.0)))


def test_unechoed_idle_around_the_gaussian_cutoff():
    """T1 with a Gaussian total coherence is completely positive only for t >= T2*^2 / (2 T1) (round 3, I:NOISE-07): the shortest
    waits clamp pz at 0, a documented model choice, and only those do."""
    from oraql.contracts import idle as IDLE
    rec = R.example("CalibrationRecord_rb87")
    idle = rec["idle"]
    cut = idle["t2star_us"] ** 2 / (2 * idle["t1_us"])
    assert cut == pytest.approx(0.833333, abs=1e-6)
    for f in (0.01, 0.24, 0.5, 0.99, 1.01, 2.0, 100.0):
        t = f * cut
        g, d = IDLE.decay(t / idle["t1_us"]), IDLE.decay((t / idle["t2star_us"]) ** 2)          # c = 1 - d
        cp = 2 * d - d * d >= g                                                                  # c^2 <= 1 - g, without cancellation
        assert cp == (f > 1)
        for honest in (False, True):
            p = IDLE.idle_pauli1(t, idle, honest=honest, echoed=False)
            assert p[0] == p[1] == (g / 2 if honest else g / 4)
            assert (p[2] == 0.0) == (f < 1) and p[2] >= 0 and p[2] == max(d / 2 - g / 4, 0.0)
            assert NZ.idle_pauli1(t, dict(rec, honest=honest), echoed=False) == p                # L3 takes it as it is
        assert 0 <= g / 2 - d <= g / 2 if f < 1 else d >= g / 2 * (1 - 1e-6)                     # the clamp's excess dephasing: at most g/2


def test_l3_refuses_t2_above_twice_t1():
    """An echoed coherence e^(-t/T2) with T2 > 2 T1 has no completely positive idle: the formula returns a negative pz, and L3
    raises on it. T2 = 2 T1 exactly is allowed (pz is 0 up to rounding)."""
    from oraql.contracts import idle as IDLE
    rec = R.example("CalibrationRecord_rb87")
    t1 = rec["idle"]["t1_us"]
    with_t2 = lambda t2: dict(rec, idle=dict(rec["idle"], t2_us=t2))
    for t2 in (2.001 * t1, 5 * t1):
        bad = with_t2(t2)
        for t in (1e-3, 1.0, 1e3):                  # short waits: at long ones the twirl can be a distribution though the map is not CP
            assert IDLE.idle_pauli1(t, bad["idle"])[2] < 0
            with pytest.raises(ValueError, match="more than 2 T1"):
                NZ.idle_pauli1(t, bad)
        with pytest.raises(ValueError, match="more than 2 T1"):
            NZ.idle_channels(0, 100.0, bad)                                                     # what the compiler attaches
        assert min(NZ.idle_pauli1(100.0, dict(bad, honest=True))) >= 0                           # honest: clamped (documented)
        assert min(NZ.idle_pauli1(100.0, bad, echoed=False)) >= 0                                # T2 is not read
    for t2 in (2 * t1, 1.999 * t1, rec["idle"]["t2_us"]):
        for t in (0.0, 1e-3, 0.37, 1.0, 137.0, 1e5, 0.2 * t1, 3 * t1):
            assert min(NZ.idle_pauli1(t, with_t2(t2))) >= 0


def test_l3_sum_guard_is_on_the_values():
    """At t = T1 ln 3 the honest idle with saturated dephasing sums to 1: L3 accepts it there and refuses it just beyond. With
    slow dephasing the sum stays below 1 there, so T1 ln 3 is a sufficient bound, not the guard."""
    import math

    from oraql.contracts import idle as IDLE
    rec = dict(R.example("CalibrationRecord_rb87"), honest=True)
    t1 = rec["idle"]["t1_us"]
    edge = t1 * math.log(3)
    fast, slow = (dict(rec, idle=dict(rec["idle"], t2_us=t2)) for t2 in (1.0, 2 * t1))
    assert sum(IDLE.idle_pauli1(edge, fast["idle"], honest=True)) == pytest.approx(1.0, abs=1e-15)
    for f in (1 - 1e-12, 1 - 1e-6):
        assert sum(NZ.idle_pauli1(f * edge, fast)) <= 1.0
    for f in (1 + 1e-12, 1 + 1e-6, 1.2):
        with pytest.raises(ValueError, match="sum to"):
            NZ.idle_pauli1(f * edge, fast)
        assert sum(NZ.idle_pauli1(f * edge, slow)) < 1.0
