"""Collect visual contracts recorded in trajectories (info.visual_contract) into {instance_id: contract}.

usage: python scripts/extract_contracts.py --out contracts.json runs/p1_visual ...
Earlier directories take precedence.
"""

import argparse
import glob
import json
import os


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("dirs", nargs="+")
    args = ap.parse_args()
    out: dict[str, str] = {}
    for d in args.dirs:
        for path in glob.glob(os.path.join(d, "*", "*.traj.json")):
            iid = os.path.basename(os.path.dirname(path))
            if iid in out:
                continue
            try:
                contract = json.load(open(path)).get("info", {}).get("visual_contract") or ""
            except Exception:  # noqa: BLE001
                continue
            if isinstance(contract, dict):
                contract = contract.get("text") or json.dumps(contract)
            if contract:
                out[iid] = contract
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"{len(out)} contracts -> {args.out}")


if __name__ == "__main__":
    main()
