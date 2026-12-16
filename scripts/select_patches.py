"""Pick one patch per instance from several runs' predictions (test-time selection).

Uses only public inputs: the issue text and the candidate diffs. Never reads hidden
tests or gold patches.

  1. Normalize each candidate diff; drop empty ones.
  2. If one normalized patch is produced by a strict majority of runs, take it.
  3. Otherwise ask an LLM judge to choose the candidate most likely to fully fix the issue.

usage: python scripts/select_patches.py --problems problems.json --out preds.json \
           NAME=preds1.json[,more.json] NAME2=... [--workers 16]
problems.json: {instance_id: problem_statement}
Env: OPENAI_COMPATIBLE_BASE_URL, OPENAI_COMPATIBLE_API_KEY, JUDGE_MODEL (default claude-opus-5-5).
"""

import argparse
import concurrent.futures as cf
import json
import os
import re
from collections import Counter

import base64

import httpx

JUDGE_PROMPT = """You are reviewing candidate patches for a GitHub issue. Exactly one patch will be merged.
Pick the candidate most likely to completely and correctly resolve the issue, including all the code paths
the issue implies, without breaking existing behavior. Prefer patches that change the code owning the
behavior, handle every case named in the issue, and keep public APIs compatible. Ignore style.

<issue>
{issue}
</issue>
{contract}
{candidates}

Think briefly, then end your answer with a final line of the form: CHOICE: <number>"""


CLEAN = False  # set by --clean
IMAGES = ""  # set by --images
VIEW = "raw"  # set by --view


def issue_images(iid: str, limit: int = 4) -> list[dict]:
    """The issue's own screenshots (public problem-statement content) as image parts for the judge."""
    if not IMAGES or not os.path.isdir(IMAGES):
        return []
    names = sorted(n for n in os.listdir(IMAGES) if n.lower().startswith(iid.lower() + "__"))[:limit]
    return [{"type": "image_url", "image_url": {"url": "data:image/png;base64,"
             + base64.b64encode(open(os.path.join(IMAGES, n), "rb").read()).decode()}} for n in names]


def file_sections(diff: str) -> list[str]:
    """Split a unified diff into per-file sections, dropping sections that only change file modes."""
    parts = re.split(r"(?m)^(?=diff --git )", diff or "")
    keep = []
    for part in parts:
        if not part.strip():
            continue
        if part.startswith("diff --git") and "\n@@" not in part and "Binary files" not in part \
                and "rename from" not in part and "new file" not in part and "deleted file" not in part:
            continue  # mode-only change, e.g. 100644 -> 100755 from the container's file system
        keep.append(part)
    return keep


def normalize(diff: str) -> str:
    text = "".join(file_sections(diff)) if CLEAN else (diff or "")
    lines = [ln.rstrip() for ln in text.splitlines() if not ln.startswith("index ")]
    return "\n".join(lines).strip()


def for_judge(diff: str, per_file: int = 4000, total: int = 24000) -> str:
    """Show every changed file to the judge: drop mode-only sections and truncate long files individually."""
    out = []
    for sec in file_sections(diff):
        if len(sec) > per_file:
            rest = sec[per_file:].count("\n")
            sec = sec[:per_file] + f"\n... [{rest} more lines in this file]\n"
        out.append(sec)
    text = "".join(out)
    return text if len(text) <= total else text[:total] + "\n... [truncated]\n"


def summarized(diff: str, per_file: int = 3000, total: int = 24000) -> str:
    """Judge view: a list of changed files with line counts, then every changed file (mode-only sections dropped),
    each truncated on its own, so a long or noisy file cannot hide the others."""
    secs = file_sections(diff)
    head = []
    for sec in secs:
        m = re.match(r"diff --git a/(\S+)", sec)
        add = sum(1 for ln in sec.splitlines() if ln.startswith("+") and not ln.startswith("+++"))
        rem = sum(1 for ln in sec.splitlines() if ln.startswith("-") and not ln.startswith("---"))
        head.append(f"{m.group(1) if m else '?'} (+{add} -{rem})")
    body = for_judge(diff, per_file=per_file, total=total)
    return "Changed files: " + ", ".join(head) + "\n" + body


def load_runs(specs: list[str]) -> dict[str, dict[str, str]]:
    runs = {}
    for spec in specs:
        name, paths = spec.split("=", 1)
        merged: dict[str, str] = {}
        for path in paths.split(","):
            for iid, rec in json.load(open(path)).items():
                merged[iid] = rec.get("model_patch") or ""
        runs[name] = merged
    return runs


CONTRACT_BLOCK = """
The issue's screenshots were transcribed into the visual contract below (observed defect, expected appearance and
checkable assertions). Prefer the candidate whose behavior would satisfy every assertion.
<visual_contract>
{contract}
</visual_contract>
"""


def judge(issue: str, cands: list[str], model: str, contract: str = "", images: list | None = None) -> tuple[int, str]:
    show = (lambda c: summarized(c)) if VIEW == "clean" else (lambda c: for_judge(c) if CLEAN else c[:12000])
    blocks = "\n\n".join(f"<candidate {i + 1}>\n{show(c)}\n</candidate {i + 1}>" for i, c in enumerate(cands))
    prompt = JUDGE_PROMPT.format(issue=issue[:12000], candidates=blocks,
                                 contract=CONTRACT_BLOCK.format(contract=contract[:6000]) if contract else "")
    if images:
        prompt = [{"type": "text", "text": prompt + "\n\nThe screenshots attached to the issue follow."}, *images]
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 4000,
        "temperature": 0,
    }
    headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_COMPATIBLE_API_KEY', '')}"}
    for _ in range(3):
        try:
            r = httpx.post(f"{os.environ['OPENAI_COMPATIBLE_BASE_URL'].rstrip('/')}/chat/completions", json=body, headers=headers, timeout=300)
            text = r.json()["choices"][0]["message"]["content"] or ""
            m = re.findall(r"CHOICE:\s*(\d+)", text)
            if m and 1 <= int(m[-1]) <= len(cands):
                return int(m[-1]) - 1, text[-400:]
        except Exception as exc:  # noqa: BLE001
            text = f"error: {exc}"
    return 0, text[-400:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--contracts", default="", help="json {instance_id: visual contract} from scripts/extract_contracts.py")
    ap.add_argument("--votes", type=int, default=1,
                    help="judge calls per instance, each with the candidate order rotated; the most-voted candidate wins; "
                         "0 = one call per candidate position (full rotation)")
    ap.add_argument("--view", default="raw", choices=["raw", "clean"],
                    help="how candidates are shown to the judge (majority detection is unchanged): raw = first 12k "
                         "characters; clean = file list, mode-only sections dropped, each file truncated separately")
    ap.add_argument("--images", default="", help="directory of issue screenshots (<instance_id>__<k>.png) shown to the judge")
    ap.add_argument("--clean", action="store_true", help="show the judge every changed file (mode-only changes dropped)")
    ap.add_argument("--require-diff", action="store_true", help="discard candidates that are not unified diffs")
    ap.add_argument("--families", default="",
                    help="name=family,...: a strict majority counts only if its supporters span at least two families "
                         "(samples of one agent are one family); default: every run is its own family")
    ap.add_argument("--reuse", default="", help="previous selection json: keep its decision wherever the rule above "
                                               "does not change it, and re-decide only the affected instances")
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    global CLEAN, IMAGES, VIEW
    CLEAN, IMAGES, VIEW = args.clean, args.images, args.view
    problems = json.load(open(args.problems))
    contracts = json.load(open(args.contracts)) if args.contracts else {}
    runs = load_runs(args.runs)
    names = list(runs)
    model = os.environ.get("JUDGE_MODEL", "claude-opus-5-5")
    ids = sorted(set().union(*(set(r) for r in runs.values())))
    out, log = {}, {}
    family = {n: n for n in names}
    for kv in filter(None, args.families.split(",")):
        k, v = kv.split("=")
        family[k] = v
    prev, prev_log = {}, {}
    if args.reuse:
        prev = json.load(open(args.reuse))
        prev_log = json.load(open(args.reuse + ".selection_log.json"))

    def decide(iid: str):
        cands = []  # unique normalized patches, keeping first raw form and supporters
        support: Counter = Counter()
        backers: dict[str, set] = {}
        raw: dict[str, str] = {}
        for name in names:
            patch = runs[name].get(iid, "")
            norm = normalize(patch)
            if not norm or (args.require_diff and not norm.lstrip().startswith("diff --git")):
                continue
            support[norm] += 1
            backers.setdefault(norm, set()).add(family[name])
            raw.setdefault(norm, patch)
            if norm not in cands:
                cands.append(norm)
        if not cands:
            return iid, "", {"how": "none"}
        top, votes = support.most_common(1)[0]
        if len(cands) == 1 or (votes * 2 > len(names) and len(backers[top]) >= 2):
            return iid, raw[top], {"how": "majority" if len(cands) > 1 else "unique", "votes": votes}
        if iid in prev and prev_log.get(iid, {}).get("how") == "judge":
            return iid, prev[iid].get("model_patch", ""), dict(prev_log[iid], reused=True)
        n = len(cands)
        tally: Counter = Counter()
        whys = []
        imgs = issue_images(iid)
        for v in range(args.votes or n):
            order = [(v + j) % n for j in range(n)]  # rotate so every candidate takes every position
            k, why = judge(problems.get(iid, ""), [raw[cands[o]] for o in order], model, contracts.get(iid, ""), imgs)
            tally[order[k]] += 1
            whys.append(why)
        best = max(tally.values())
        idx = min(i for i, c in tally.items() if c == best)  # ties go to the higher-priority configuration
        return iid, raw[cands[idx]], {"how": "judge", "choice": idx, "n": n, "tally": dict(tally), "why": whys[0]}

    with cf.ThreadPoolExecutor(args.workers) as pool:
        for iid, patch, meta in pool.map(decide, ids):
            out[iid] = {"instance_id": iid, "model_name_or_path": "selected:" + "+".join(names), "model_patch": patch}
            log[iid] = meta
    json.dump(out, open(args.out, "w"), indent=1)
    json.dump(log, open(args.out + ".selection_log.json", "w"), indent=1)
    print(Counter(m["how"] for m in log.values()))


if __name__ == "__main__":
    main()
