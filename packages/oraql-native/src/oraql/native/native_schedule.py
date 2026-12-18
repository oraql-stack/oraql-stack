# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Minimal ASAP scheduler of 04_native_gates_movement.md (section 6).

Schedules a list of native ops with per-op duration, parallel groups (common start) and explicit precedence, and
computes start times, critical path, slack and idle times. The worked 4-atom example of 04 section 8 is in
scripts/native_example.py.
"""


def schedule(durations, ops, groups=None, after=None, n_atoms=None, op_durations=None):
    """ASAP per atom. `ops` is a list of (name, targets); `groups` maps op index -> parallel group (common start);
    `after` maps op index -> op indices it must follow (zone exclusivity), each an index or (index, delay_us) for a
    minimum gap after that op ends (feed-forward latency). `durations` gives the duration per op name; `op_durations`
    (op index -> us) overrides it for single ops (moves timed by their distance)."""
    op_durations = op_durations or {}
    groups, after = groups or {}, after or {}

    def ready(k):                                # earliest start allowed by one precedence entry
        j, delay = (k, 0.0) if isinstance(k, int) else k
        return rec[j]['start_us'] + rec[j]['duration_us'] + delay
    n_atoms = n_atoms if n_atoms is not None else 1 + max(a for _, tg in ops for a in tg)
    free = {a: 0.0 for a in range(n_atoms)}     # time at which each atom is free
    rec = []
    gstart = {}                                  # group id -> common start time
    for i, (name, tg) in enumerate(ops):
        start = max([free[a] for a in tg] + [ready(k) for k in after.get(i, [])])
        if i in groups:                          # equal start inside a group (barrier on the group)
            g = groups[i]
            if g not in gstart:                  # mates' atoms and their explicit predecessors (already scheduled)
                mates = [j for j, gg in groups.items() if gg == g]
                gstart[g] = max(max([free[a] for a in ops[j][1]] + [ready(k) for k in after.get(j, [])]) for j in mates)
            start = gstart[g]
        d = op_durations.get(i, durations[name])
        rec.append(dict(op_id=i, name=name, targets=tg, start_us=start, duration_us=d))
        for a in tg:
            free[a] = start + d
    return rec

def analyse(rec, after=None, n_atoms=None):
    after = after or {}
    n_atoms = n_atoms if n_atoms is not None else 1 + max(a for r in rec for a in r["targets"])
    total = max(r["start_us"] + r["duration_us"] for r in rec)
    # backward pass for latest start (slack), per-atom precedence
    late = {}
    nxt = {a: total for a in range(n_atoms)}
    for r in reversed(rec):
        i = r["op_id"]
        lim = [nxt[a] for a in r["targets"]] + [late[k] for k, v in after.items() if i in [x if isinstance(x, int) else x[0] for x in v]]
        ls = min(lim) - r["duration_us"]
        late[i] = ls
        for a in r["targets"]:
            nxt[a] = ls
    for r in rec:
        r["slack_us"] = round(late[r["op_id"]] - r["start_us"], 9)
    busy = {a: sum(r["duration_us"] for r in rec if a in r["targets"]) for a in range(n_atoms)}
    idle = {a: total - busy[a] for a in busy}
    return total, busy, idle
