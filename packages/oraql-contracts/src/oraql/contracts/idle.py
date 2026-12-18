# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The idle channel of a CalibrationRecord's `IdleModel` at a waiting time t (the one definition of it).

The record says "consumers evaluate it at t"; this is that evaluation, so the producer (L2, `oraql.pulse.twirl.idle_pauli1` and
`oraql.pulse.honest.honest_idle`) and every consumer (L3 `oraql.native.noise`, `oraql.lab.full_dm`) read the same formula. The
physics is in the record's values (T1, T2, T2* and the trap loss rate, which L2 takes from L1); this module only maps them to
probabilities at t, and gives the one definition of the echo crossover L2 publishes (`echo_crossover_us`). Bug-fix plan
2026-11, item 9: L3 had its own copies, and its plain idle dropped T1.
"""
from __future__ import annotations

import math

from oraql.contracts import rotation as ROT

_LN2_HI, _LN2_LO = 6.93147180369123816490e-01, 1.90821492927058770002e-10    # ln 2 split so k * _LN2_HI is exact (fdlibm)


def decay(x: float) -> float:
    """1 - exp(-x) for x >= 0, with the same bits on every platform. Stored channels are compared byte for byte (CI rebuilds
    them on Linux), and libm's exp and expm1 differ between platforms in the last bit, which 1 - exp(-x) amplifies to 1e-12
    for small x. This uses only IEEE arithmetic and `ldexp`: a reduction x = k ln 2 + r, |r| <= ln 2 / 2, and a 27-term
    Taylor series of expm1(-r), accurate to a few ulp."""
    if x < 0:
        raise ValueError(f"decay({x}): x must be at least 0")
    if x > 745.0:
        return 1.0
    k = int(x / 0.6931471805599453 + 0.5)
    r = (x - k * _LN2_HI) - k * _LN2_LO
    term, s = 1.0, 0.0                     # expm1(-r) = sum_{n>=1} (-r)^n / n!, summed from the smallest term
    terms = []
    for n in range(1, 28):
        term = term * -r / n
        terms.append(term)
    for t in reversed(terms):
        s += t
    if k == 0:
        return 0.0 - s                     # not -s: decay(0) is +0.0
    return 1.0 - math.ldexp(1.0 + s, -k)


def idle_pauli1(t_us: float, idle: dict, honest: bool = False, echoed: bool = True) -> list:
    """[px, py, pz] of an idle of `t_us` under `idle` (`t1_us`, `t2_us`, optional `t2star_us`): amplitude damping towards |0> (T1)
    and dephasing. An `echoed` wait (the default) dephases with the echoed T2, exp(-t/T2); one that is not, with the free-decay
    T2*, a Gaussian exp(-(t/T2*)^2) (a quasi-static detuning, Ramsey). A record without `t2star_us` charges every wait with T2.

    Plain (`honest` False): px = py = (1 - e^(-t/T1)) / 4, pz = (1 - c(t)) / 2 - px with c the coherence above, the total one
    (a measured T2 or T2* contains T1's share). For an echoed wait with T2 <= 2 T1 this is the Pauli twirl of that Lindblad idle,
    exact for it (03 spec, section 4).
    Honest (a record with `honest`): twice the twirl's bit flip, px = py = (1 - e^(-t/T1)) / 2, and pz = (1 - c(t)) / 2 - px / 2,
    at least 0. On a pure state with Bloch z and gamma = 1 - e^(-t/T1) the twirl's fidelity misses gamma z (z + 1) / 2, which is
    negative for -1 < z < 0; this is the smallest change of the twirl that covers it for every z (scripts/honest_records.py),
    where pz is not clamped (below).

    Where T1 and c(t) do not go together (round 3, I:NOISE-07). Amplitude damping g = 1 - e^(-t/T1) with total coherence c is
    completely positive (CP) only if c^2 <= 1 - g, and the formulas above do not enforce it:
      unechoed, c = exp(-(t/T2*)^2): fails for 0 < t < T2*^2 / (2 T1) (0.833 us at the default T1 = 60 s, T2* = 10 ms), since a
        Gaussian starts flat and T1's share is linear in t. There pz = (1 - c) / 2 - g/4 is negative (from that cutoff down, up to
        a relative shift of order g) and is set to 0. The clamp is a model choice, not a twirl of a CP map: the channel keeps T1's
        bit flips, so its coherence is 1 - g/2 <= c, an excess dephasing of at most g/2 (7e-9 at the cutoff with the defaults).
      echoed, c = e^(-t/T2): fails at every t if T2 > 2 T1, and the plain pz is negative at short t. It is returned as it is, not
        clamped: such values are a wrong input, and `oraql.native.noise.idle_pauli1` raises on them. (At long t the twirl can be a
        distribution again; nothing checks T2 <= 2 T1 there.) Honest: pz is clamped at 0, so nothing raises, but the channel is
        no better founded than its T1 and T2.
    A strictly CP form, c = sqrt(1 - g) c_deph, would read T2* as pure dephasing, which a Ramsey decay does not measure, and would
    change every stored unechoed idle; it is not used.

    The honest channel is a distribution while px + py + pz = g + max(c' - g/4, 0) <= 1 (c' the dephasing half above, at most
    1/2): for every T2 that holds when g <= 2/3, t <= T1 ln 3 (66 s for the default T1 of 60 s); beyond, the sum reaches 5/4.
    This function returns the formula as it is; `oraql.native.noise.idle_pauli1`, which every compiled idle goes through, raises
    if the sum is above 1 or a probability is negative. That check is on the values: T1 ln 3 is sufficient for every T2, not the
    point where a given record's sum reaches 1."""
    g = decay(t_us / idle["t1_us"])                       # `decay`: the same bits on every platform
    if echoed or "t2star_us" not in idle:
        dephase = decay(t_us / idle["t2_us"]) / 2
    else:
        q = t_us / idle["t2star_us"]
        dephase = decay(q * q) / 2                                # q * q, not q ** 2 (libm pow)
    if honest:
        return [g / 2, g / 2, max(dephase - g / 4, 0.0)]
    return [g / 4, g / 4, dephase - g / 4 if echoed else max(dephase - g / 4, 0.0)]


ECHO_PULSES = {"cpmg2": 2}          # pi pulses per sequence


def echo_crossover_us(idle: dict, pulse_entry: dict, sequence: str = "cpmg2", honest: bool = False) -> float:
    """The shortest wait at which echoing pays: the unechoed idle error (T2*) is at least the echoed one (T2) plus the error of the
    sequence's pi pulses, each the record's one-qubit `pulse_entry` at angle pi (`oraql.contracts.rotation`, Pauli plus loss). Errors
    are the sums of the Pauli probabilities; trap loss is the same either way. The first sign change on a grid of 20 points per
    decade over [1e-3, 1e8] us, then bisection in log t to 1e-9 relative (at long waits both dephasings saturate, so the gain
    turns negative again). L2 publishes it as `IdleModel.echo.crossover_us`; raises ValueError if `idle` has no `t2star_us` or echoing never pays."""
    if "t2star_us" not in idle:
        raise ValueError("the IdleModel has no t2star_us: without the free-decay dephasing there is no echo trade-off")
    pi = ROT.at_angle(pulse_entry, math.pi)
    cost = ECHO_PULSES[sequence] * (sum(pi["pauli1"][k] for k in ("px", "py", "pz")) + pi["p_loss"][0])
    gain = lambda t: sum(idle_pauli1(t, idle, honest, echoed=False)) - sum(idle_pauli1(t, idle, honest)) - cost
    grid = [10 ** (k / 20) for k in range(-60, 161)]          # 1e-3 to 1e8 us, 20 points per decade
    if gain(grid[0]) >= 0:
        return grid[0]
    k = next((k for k, t in enumerate(grid) if gain(t) >= 0), None)
    if k is None:
        raise ValueError(f"echoing never pays below {grid[-1]:g} us: the unechoed idle error stays below the echoed one plus {cost:.3g}")
    lo, hi = grid[k - 1], grid[k]
    while hi / lo > 1 + 1e-9:
        m = math.sqrt(lo * hi)
        lo, hi = (m, hi) if gain(m) < 0 else (lo, m)
    return hi


def unrefocused_us(wait_us: float, separation_us: float) -> float:
    """How much of a CPMG-2 echoed wait a static detuning still acts on: before the first pulse, minus between, plus after the
    second, |wait - 2 separation| with `separation_us` the time between the two pulses' centres. Only the separation counts:
    half the wait refocuses it, wherever the pair sits."""
    return abs(wait_us - 2 * separation_us)


def refocuses(wait_us: float, b_us: float, min_us: float) -> bool:
    """Whether an echo that leaves `b_us` of a wait unrefocused is worth its pulses, `min_us` the wait from which a balanced one is (the
    crossover): wait^2 - b^2 >= min^2, since the static dephasing it removes goes as the wait squared minus b squared, to first order.
    A balanced echo (b = 0, to 1e-6 us) pays from `min_us` on exactly."""
    if b_us <= 1e-6:
        return wait_us >= min_us
    return wait_us * wait_us - b_us * b_us >= min_us * min_us


def detuning_pz(extra_us2: float, idle: dict) -> float:
    """Z probability that multiplies an atom's coherence by exp(-extra_us2 / T2*^2). A static detuning of the Gaussian spread that
    makes T2* acts over a whole stretch between gates that do not commute with Z, for the signed time B (an echo pulse flips the
    sign), so the coherence is exp(-(B / T2*)^2); each unechoed op already has its own exp(-(t / T2*)^2), so the stretch's
    `extra_us2` is B^2 - sum(t^2). A Gaussian phase is exactly a Z channel, so a plain and an honest record charge the same. 0
    without `t2star_us`: such a record has no static part. `extra_us2` must be at least 0 (`decay` refuses less); L3's
    `noise.detuning` passes nothing below its `DETUNING_MIN_US2`."""
    if "t2star_us" not in idle:
        return 0.0
    return decay(extra_us2 / (idle["t2star_us"] * idle["t2star_us"])) / 2


def heat_variance(quanta: float, thermal: dict) -> float:
    """What `quanta` added motional quanta, shared by the two radial axes, add to the variance of an atom's detuning, rad^2/us^2:
    s^2 ((2 n0 + 1) N + N^2 / 2), `thermal` the record's `IdleModel.thermal` (s the shift per quantum, n0 the cold quanta per axis).
    The energy added is taken as thermal; a pure displacement would give the first term alone. The charge treats the detuning as
    Gaussian (`heat_pz`); see there for how far that is from the thermal shape. A move heats the radial axes only, in the array
    plane: the tweezer's axial mode enters only the cold variance, L1's `thermal_t2star_us`, and so only the measured T2*."""
    s = thermal["shift_rad_us_per_quantum"]
    return s * s * ((2 * thermal["cold_quanta"] + 1) * quanta + quanta * quanta / 2)


def heat_pz(half_phase_variance: float) -> float:
    """Z probability of a Gaussian phase of variance 2 x `half_phase_variance`: coherence exp(-that).

    The quanta of a thermal atom are Bose-Einstein, not Gaussian: at mean n per radial axis over a signed time B the exact
    coherence is 1 / (1 + 4 n (n + 1) sin^2(s B / 2)), whose tail is longer. For a phase s B the two agree to about
    n (n + 1) (s B)^2, and the Gaussian is the larger charge, so it is conservative: on the compiled programs it charges 0.1 to 4%
    more heat Z than the thermal shape (12% on the worst stretch) (scripts/heat_shape.py, design/heat_shape.json; tests/test_idle.py). It is kept because
    it adds over the steps of a stretch, which the thermal shape does without a model of how the added quanta are spread."""
    return decay(half_phase_variance) / 2


def idle_loss(t_us: float, idle: dict) -> float:
    """Trap-lifetime loss over `t_us`, p_loss(t) = 1 - exp(-rate t) (`IdleModel.loss_rate_per_us`)."""
    return decay(idle["loss_rate_per_us"] * t_us)
