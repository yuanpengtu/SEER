"""Resolved counts (raw and environment-adjusted) plus exact McNemar tests between systems.

usage: python scripts/paired_table.py --gold G1,G2 --ids ids.txt [--out labels.json] \
           M0=logs/run_evaluation/<run_id>/<model_dir>[,<more report dirs>] \
           M4g=...
Report directories are swebench per-instance log roots (<root>/<instance>/report.json); later roots override earlier.
An instance without a report (harness error, missing prediction) counts as unresolved.
"""

from __future__ import annotations

import argparse
import itertools
import json
from math import comb

from env_adjusted_report import load_status


def adjusted_ok(r: dict | None, g: dict | None) -> bool:
    if r is None or not r.get("tests_status"):
        return False
    broken = set()
    if g is not None and g.get("tests_status"):
        gs = g["tests_status"]
        broken = set(gs["FAIL_TO_PASS"]["failure"]) | set(gs["PASS_TO_PASS"]["failure"])
    ts = r["tests_status"]
    f2p_ok = set(ts["FAIL_TO_PASS"]["success"]) - broken
    return not (set(ts["FAIL_TO_PASS"]["failure"]) - broken) and not (set(ts["PASS_TO_PASS"]["failure"]) - broken) \
        and bool(f2p_ok)


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--ids", required=True, help="whitespace/comma separated instance ids file")
    ap.add_argument("--out", default="paired_table_adjusted.json", help="adjusted labels: {system: [resolved ids]}")
    ap.add_argument("systems", nargs="+")
    args = ap.parse_args()
    ids = sorted(set(open(args.ids).read().replace(",", " ").split()))
    gold = load_status(args.gold)
    gold_ok = {i for i in ids if i in gold and gold[i].get("resolved")}
    res_raw, res_adj = {}, {}
    for spec in args.systems:
        name, roots = spec.split("=", 1)
        st = load_status(roots)
        res_raw[name] = {i for i in ids if (st.get(i) or {}).get("resolved")}
        res_adj[name] = {i for i in ids if adjusted_ok(st.get(i), gold.get(i))}
    n = len(ids)
    print(f"instances {n}; reference patch resolves {len(gold_ok)} (raw)")
    for name in res_raw:
        print(f"{name:10s} raw {len(res_raw[name]):4d} ({100 * len(res_raw[name]) / n:.2f}%)  "
              f"adjusted {len(res_adj[name]):4d} ({100 * len(res_adj[name]) / n:.2f}%)")
    for a, b in itertools.combinations(res_adj, 2):
        x, y = res_adj[a], res_adj[b]
        print(f"{a} vs {b}: {len(x - y)}-{len(y - x)}  McNemar p={mcnemar(len(x - y), len(y - x)):.4f}")
    json.dump({k: sorted(v) for k, v in res_adj.items()}, open(args.out, "w"))


if __name__ == "__main__":
    main()
