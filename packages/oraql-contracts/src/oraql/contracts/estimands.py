# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""The quantities a result reports about logical failure, by name (round 4 review, C4).

Two quantities were both called "P_L": the probability that *any* logical observable is wrong and the probability that
*each* one is (on a code with several observables, their mean is smaller than the first). Results name them explicitly:

- `p_fail_any_observable`: at least one observable wrong, among accepted shots. The runners' `logical_error` field is this
  quantity (oraql.logical.decoders, oraql.lab.full_dm, oraql.lab.experiment), and keeps its name.
- `p_fail_per_observable`: each observable's own error, among accepted shots, observable 0 first. The runners'
  `logical_error_per_observable` field is this quantity.
- `acceptance`: the fraction of shots the decoder keeps.

On a code with one observable the first two agree. A result document never has a column named `p_L` or `p_l`
(`check_column`, called by `oraql.lab.views.check`).
"""
from __future__ import annotations

P_FAIL_ANY = "p_fail_any_observable"
P_FAIL_PER = "p_fail_per_observable"
ACCEPTANCE = "acceptance"

DESCRIPTIONS = {
    P_FAIL_ANY: "probability that at least one logical observable is wrong, among accepted shots",
    P_FAIL_PER: "probability that each logical observable is wrong, among accepted shots (observable 0 first)",
    ACCEPTANCE: "fraction of the shots the decoder accepts",
}

FIELDS = {"logical_error": P_FAIL_ANY, "logical_error_per_observable": P_FAIL_PER, "acceptance": ACCEPTANCE}
"""Field of the runners' result dicts -> the estimand it holds."""

FORBIDDEN = frozenset({"p_L", "p_l", "P_L", "pL", "p_L_se", "p_l_se"})


def describe(field: str) -> str:
    """Description of a runner field or an estimand, naming the estimand: `logical_error` -> "probability that at least
    one ... (p_fail_any_observable)"."""
    name = FIELDS.get(field, field)
    return DESCRIPTIONS[name] + ("" if name == field else f" ({name})")


def check_column(name: str) -> None:
    """Raise ValueError for an ambiguous column name (`p_L`, `p_l` and their `_se`)."""
    if name in FORBIDDEN:
        raise ValueError(f"column {name!r} is ambiguous: name the estimand, {P_FAIL_ANY!r} or {P_FAIL_PER!r} "
                         "(oraql.contracts.estimands)")
