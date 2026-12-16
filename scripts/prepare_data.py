"""Write the files the scoring and election steps read, from a local copy of SWE-bench Multimodal.

usage: python scripts/prepare_data.py --dataset data/mm --split test
writes data/mm_<split>.json (harness dataset), data/problems_<split>.json ({instance_id: problem_statement},
the judge's only input besides the diffs), data/ids_<split>.txt (instance ids, for paired_table.py) and
data/gold_<split>.json (reference patches as predictions, scored once for the environment adjustment; never read
by any agent or by the judge)."""
import argparse
import json
from pathlib import Path

from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="data/mm")
ap.add_argument("--split", default="test")
ap.add_argument("--out-dir", default="data")
args = ap.parse_args()
rows = [dict(r) for r in load_dataset(args.dataset, split=args.split)]
out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
json.dump(rows, open(out / f"mm_{args.split}.json", "w"), default=str)
json.dump({r["instance_id"]: r["problem_statement"] for r in rows}, open(out / f"problems_{args.split}.json", "w"))
json.dump({r["instance_id"]: {"instance_id": r["instance_id"], "model_name_or_path": "gold", "model_patch": r["patch"]}
           for r in rows}, open(out / f"gold_{args.split}.json", "w"))
(out / f"ids_{args.split}.txt").write_text("\n".join(sorted(r["instance_id"] for r in rows)) + "\n")
print(f"{len(rows)} instances -> {out}/mm_{args.split}.json, problems_{args.split}.json, ids_{args.split}.txt, gold_{args.split}.json")
