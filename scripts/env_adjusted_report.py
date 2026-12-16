"""Environment-adjusted resolution: ignore tests that also fail for the reference patch in our evaluation environment.

The reference patches are only scored to validate the local harness (they are never shown to any agent). A test that
fails with the reference patch locally (network-dependent examples, resource limits) cannot discriminate between
systems, so it is removed from FAIL_TO_PASS / PASS_TO_PASS for every system alike.

usage: python scripts/env_adjusted_report.py --gold logs/run_evaluation/<gold_run>/gold \
           --run logs/run_evaluation/p3_lsa/<model>[,<rerun dir>...] --out adjusted_lsa.json [--ids-from preds.json,...]
"""

from __future__ import annotations

import argparse
import glob
import json
import os


def load_status(roots: str) -> dict[str, dict]:
    """roots: comma-separated report directories; later ones override earlier ones (e.g. reruns)."""
    out = {}
    paths = [p for root in roots.split(",") for p in glob.glob(os.path.join(root, "*", "report.json"))]
    for path in paths:
        iid = os.path.basename(os.path.dirname(path))
        try:
            out[iid] = json.load(open(path))[iid]
        except Exception:  # noqa: BLE001
            continue
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids-from", default="", help="preds.json; ids without a report count as unresolved")
    args = ap.parse_args()
    gold, run = load_status(args.gold), load_status(args.run)
    ids = sorted({i for f in args.ids_from.split(",") for i in json.load(open(f))}) if args.ids_from else sorted(run)
    resolved, unresolvable, changed = [], [], []
    for iid in ids:
        g = gold.get(iid)
        r = run.get(iid)
        if g is None:
            unresolvable.append(iid)
        broken = set()
        if g is not None:
            gs = g["tests_status"]
            broken = set(gs["FAIL_TO_PASS"]["failure"]) | set(gs["PASS_TO_PASS"]["failure"])
            if not gs["FAIL_TO_PASS"]["success"]:
                unresolvable.append(iid)
        if r is None or not r.get("patch_successfully_applied", True):
            continue
        ts = r.get("tests_status") or {}
        if not ts:
            continue
        f2p_fail = set(ts["FAIL_TO_PASS"]["failure"]) - broken
        p2p_fail = set(ts["PASS_TO_PASS"]["failure"]) - broken
        f2p_ok = set(ts["FAIL_TO_PASS"]["success"]) - broken
        ok = not f2p_fail and not p2p_fail and bool(f2p_ok)
        if ok:
            resolved.append(iid)
            if not r.get("resolved"):
                changed.append(iid)
    report = {
        "resolved_ids": resolved,
        "submitted_ids": ids,
        "resolved_instances": len(resolved),
        "submitted_instances": len(ids),
        "newly_resolved_by_adjustment": changed,
        "gold_unresolvable_ids": sorted(set(unresolvable)),
    }
    json.dump(report, open(args.out, "w"), indent=1)
    print(f"{len(resolved)}/{len(ids)} resolved (adjustment added {len(changed)}); "
          f"{len(set(unresolvable))} instances unresolvable even with the reference patch")


if __name__ == "__main__":
    main()
