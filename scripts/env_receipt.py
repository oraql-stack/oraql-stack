# SPDX-FileCopyrightText: 2026 Jacob M. Taylor
# SPDX-License-Identifier: Apache-2.0
"""Write design/env_receipt_v020.json: the build and machine of this checkout, for citing next to the historical receipt
(round 5: ACT-35, OQ-03, G4-T14).

Run: python -m scripts.env_receipt [--allow-dirty]

design/regenerate_receipt.json records the commits and builds the committed results were made with, but not the bytes of
the PPVM extension, the machine, or what an uncommitted tree held. This writes those for the environment as it is now:
the commit (refused on a dirty tree unless --allow-dirty, which records the diff's sha256), the identity regenerate would
stamp, the sha256 of the loaded PPVM extension checked against its install RECORD, the build stamp, the deposited joint
patch checked against the stamp, the runtime (Python, OS, NumPy and its BLAS, thread settings) and a count of the
historical receipt's jobs by commit. It identifies today's binary; it cannot authenticate the one an earlier run used,
and says so in `scope`. No time of this run is stored; the build stamp's own build time is kept, since it names the build.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys

from oraql.backend import ppvm_env
from oraql.lab import provenance, publish
from oraql.paths import DESIGN, ROOT
from scripts import regenerate as RG

OUT = DESIGN / "env_receipt_v020.json"
PATCH = ROOT / "docs" / "notes" / "ppvm_upstream" / "patches" / "0001-feat-stim-I_ERROR-leak_loss_joint-joint-leak-loss-channel.patch"

SCOPE = ("This receipt identifies the environment of this checkout when it was written: the commit, the PPVM extension's "
         "bytes and the machine. The committed results under design/ were made earlier, on the commits and builds that "
         "design/regenerate_receipt.json lists (`historical_receipt`); that receipt names their PPVM by source commit and "
         "patch digest, not by binary digest, so this file does not authenticate the binary those runs used. `identity_vs_historical` "
         "compares this identity with each historical one, field by field: `ppvm` (the build's source commit and patch "
         "digests) is what the two can share; `ppvm_binary` is new here, and `source` moves with any change to the library.")


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def historical() -> dict:
    doc = json.loads(RG.RECEIPT.read_text())
    tally = collections.Counter((e["commit"], e["dirty"]) for e in doc["jobs"].values())
    epochs = [{"commit": c, "dirty": d, "jobs": n,
               "names": sorted(k for k, e in doc["jobs"].items() if (e["commit"], e["dirty"]) == (c, d)) if n < 5 else None}
              for (c, d), n in sorted(tally.items(), key=lambda kv: -kv[1])]
    return {"file": RG.RECEIPT.relative_to(ROOT).as_posix(), "sha256": sha256(RG.RECEIPT), "jobs": len(doc["jobs"]),
            "epochs": epochs}


def build(allow_dirty: bool = False) -> dict:
    if (dirt := RG.unclean()) and not allow_dirty:
        raise SystemExit(f"{len(dirt)} change(s) to packages/ or scripts/ against HEAD; commit them first "
                         "(or --allow-dirty, which records the diff's digest):\n  " + "\n  ".join(dirt))
    ok, msg = ppvm_env.status()
    if not ok:
        raise SystemExit(msg)
    ident = RG.identity()
    stamp = ppvm_env.build_info() or {}
    stamped = {p["name"]: p.get("sha256") for p in stamp.get("patches") or [] if isinstance(p, dict)}
    patch = {"file": PATCH.relative_to(ROOT).as_posix(), "sha256": sha256(PATCH)}
    patch["matches_stamp"] = stamped.get(PATCH.name) == patch["sha256"]
    old = json.loads(RG.RECEIPT.read_text())
    against = {r: {"jobs": sum(e["identity"] == r for e in old["jobs"].values()),
                   "same": sorted(k for k in i if i[k] == ident.get(k)),
                   "differs": sorted(k for k in set(i) | set(ident) if i.get(k) != ident.get(k))}
               for r, i in old["identities"].items()}
    return {"scope": SCOPE, "git": RG.head(), "pinned_ppvm_commit": ppvm_env.pinned_commit(),
            "ppvm_binary": ppvm_env.binary(), "ppvm_stamp": stamp, "joint_patch": patch,
            "identity": ident, "identity_ref": RG.ref(ident), "identity_vs_historical": against,
            "runtime": provenance.runtime(), "historical_receipt": historical()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--allow-dirty", action="store_true", help="write it on a dirty tree, recording the diff's sha256")
    doc = build(ap.parse_args(argv).allow_dirty)
    publish.write_atomic(OUT, doc)
    b = doc["ppvm_binary"]
    print(f"wrote {OUT.relative_to(ROOT)}: commit {doc['git']['commit'][:12]}{' (dirty)' if doc['git']['dirty'] else ''}, "
          f"{b['file']} sha256 {b['sha256'][:16]} (RECORD {'agrees' if b['matches_record'] else 'DISAGREES or missing'}), "
          f"patch {'matches' if doc['joint_patch']['matches_stamp'] else 'DOES NOT match'} the stamp, "
          f"PPVM source identity shared with {sum(v['jobs'] for v in doc['identity_vs_historical'].values() if 'ppvm' in v['same'])}"
          f" of {doc['historical_receipt']['jobs']} historical jobs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
