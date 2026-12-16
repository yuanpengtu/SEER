"""BCS: Behavioral Consensus Selection.

Motivation (from this repo's own measurements):
  - FGPS exact-value self-test oracle: recall ~0.08 (a correct patch rarely flips a
    single self-written exact-value assertion -- the solver guesses the wrong value).
  - Metamorphic relation oracle: recall ~0.92 but TN=0 -- it CANNOT reject a
    confidently-wrong patch, because a wrong SWE-bench patch usually still stops the
    reported crash / satisfies the loose relation.

Neither single self-written test can BOTH confirm correct patches AND reject wrong
ones. The missing discriminative signal is AGREEMENT ACROSS INDEPENDENTLY-DERIVED
CANDIDATES: multiple correct patches (from different fix strategies) converge to the
SAME fixed behavior, while a wrong patch is wrong in its own idiosyncratic way -> it is
a behavioral OUTLIER on at least some inputs.

BCS therefore:
  1. synthesizes a set of BEHAVIORAL PROBES -- inputs that exercise the buggy code
     path + edge cases from the issue. Probes OBSERVE behavior (return repr / exception
     type); they do NOT assert an expected value (that was FGPS's recall-killer).
  2. runs the probe script on the unpatched BASE and on every candidate (clean
     containers), parsing per-probe observable outputs into a behavioral signature.
  3. scores each candidate by CONSENSUS: per probe, the majority output among
     candidates is the consensus behavior; a candidate's consensus score = number of
     probes where it matches the majority (restricted to probes where it differs from
     base, i.e. where the patch actually did something).
  4. selects the max-consensus candidate that changed behavior vs base and has no
     touched-module regression. Tie-break: metamorphic-fixed, then heuristic score.

Nothing here reads the hidden FAIL_TO_PASS/PASS_TO_PASS. Probes are synthesized from
the public issue + repo only.
"""
from __future__ import annotations

import base64
import collections
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from minisweagent.agents.fgps import _conda_prefix, _run_rc, _shq, _write_file_cmd  # noqa: F401

PROBE_SYSTEM = """You write ONE self-contained Python script that OBSERVES the behavior of the code involved in a bug report, across several inputs, WITHOUT asserting any expected value.

Goal: characterize what the code DOES (so two different fixes can be compared by behavior). Pick 4-8 small, deterministic probe inputs that exercise the buggy operation AND nearby edge cases the issue implies (boundary values, empty/None, special types, the exact reported input).

Rules:
- Use only the project's public API + Python stdlib. No network, no new deps, no randomness, no timestamps.
- For each probe, compute the observable result and print EXACTLY one line:
      BCS[<probe_name>]=<repr-of-result>
  where <probe_name> is a short stable identifier you choose.
- If a probe raises, catch it and print:  BCS[<probe_name>]=EXC:<ExceptionClassName>
- Make the printed value canonical and stable (e.g. repr of a sorted structure, or
  str of a number rounded to a fixed precision). Do NOT print object addresses, memory
  ids, file paths, or anything nondeterministic.
- Wrap EVERYTHING so the script ALWAYS exits 0 and always prints every BCS[...] line.
Return ONLY the script in one ```python block, then a final line:  RUN: <python invocation>"""

PROBE_INSTANCE = """Repository: {repo}
Write the behavioral probe script as `{path}`.

ISSUE / PROBLEM STATEMENT:
{problem_statement}

Output the ```python block and the final `RUN:` line. Emit one BCS[name]=value line per probe; observe behavior, do NOT assert expected values."""

DIFF_PROBE_SYSTEM = """You write ONE self-contained Python script whose job is to EXPOSE BEHAVIORAL DIFFERENCES between several candidate patches that all claim to fix the same bug.

You are shown the bug report AND the candidate patches (labeled A, B, C, ...). The candidates implement DIFFERENT fixes; at most one family is correct. Your script must probe inputs that make their differing implementations produce DIFFERENT observable results -- so that running it under each candidate reveals which candidates agree.

Strategy:
- Read the diffs. Identify the exact functions/branches/conditions the candidates change DIFFERENTLY (different boundary, different default, different code path, off-by-one, different exception handling).
- Choose 4-10 probe inputs that land precisely on those points of divergence AND on the bug's own reported input, including boundary/empty/None/special-type cases the differing code would treat differently.
- For each probe compute the observable result and print EXACTLY one line:
      BCS[<probe_name>]=<canonical-repr>
  If it raises:  BCS[<probe_name>]=EXC:<ExceptionClassName>
- Use only the project's public API + stdlib. No network, no new deps, no randomness, no timestamps, no addresses/paths. Make values canonical & deterministic.
- Wrap everything so the script ALWAYS exits 0 and always prints every BCS[...] line.
Return ONLY the script in one ```python block, then a final line:  RUN: <python invocation>"""

DIFF_PROBE_INSTANCE = """Repository: {repo}
Write the differential probe script as `{path}`.

ISSUE / PROBLEM STATEMENT:
{problem_statement}

CANDIDATE PATCHES (each attempts to fix the issue differently):
{candidates}

Output the ```python block and final `RUN:` line. Target inputs where these candidates DIVERGE; observe behavior, do NOT assert expected values."""

_PY_BLOCK = re.compile(r"```python\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
_RUN_LINE = re.compile(r"^RUN:\s*(.+)$", re.MULTILINE)
_BCS_LINE = re.compile(r"^BCS\[([^\]]+)\]=(.*)$", re.MULTILINE)


def _fmt_candidates(patches: list[str], max_each: int = 2600) -> str:
    out = []
    for i, p in enumerate(patches):
        label = chr(ord("A") + i)
        body = (p or "").strip()
        if len(body) > max_each:
            body = body[:max_each] + "\n... (truncated)"
        out.append(f"--- Candidate {label} ---\n{body}")
    return "\n\n".join(out)


@dataclass
class Probe:
    path: str
    code: str
    run_cmd: str
    base_sig: dict[str, str] = field(default_factory=dict)  # probe_name -> observed value on base
    attempts: int = 0
    raw: str = ""


@dataclass
class CandidateBehavior:
    applied: bool = False
    sig: dict[str, str] = field(default_factory=dict)       # probe_name -> observed value
    changed_vs_base: int = 0                                 # # probes where this patch changed behavior
    regressions: int = 0
    touched_tests_ran: int = 0
    consensus_score: float = 0.0                             # filled in by select()
    detail: dict[str, Any] = field(default_factory=dict)


def _extract(text: str, default_path: str) -> tuple[str, str]:
    m = _PY_BLOCK.search(text or "")
    code = m.group(1).strip() if m else ""
    r = _RUN_LINE.search(text or "")
    run = r.group(1).strip() if r else f"python {default_path}"
    return code, run


def _parse_sig(output: str) -> dict[str, str]:
    sig: dict[str, str] = {}
    for name, val in _BCS_LINE.findall(output or ""):
        sig[name.strip()] = val.strip()
    return sig


def synthesize_probe(
    *,
    complete: Callable[[list[dict]], str],
    repo: str,
    problem_statement: str,
    make_base_env: Callable[[], Any],
    path: str = "bcs_probe.py",
    max_attempts: int = 2,
    cmd_timeout: int = 420,
    log: Callable[[str], None] = lambda _m: None,
) -> Optional[Probe]:
    """Ask for a behavioral probe script and capture its signature on the unpatched base.

    A probe is usable if it emits >=2 BCS[...] lines on the base commit (so candidates
    can be differentiated). We do NOT require it to "fail" -- it merely observes.
    """
    messages = [
        {"role": "system", "content": PROBE_SYSTEM},
        {"role": "user", "content": PROBE_INSTANCE.format(
            repo=repo, path=path, problem_statement=problem_statement[:8000])},
    ]
    probe: Optional[Probe] = None
    for attempt in range(1, max_attempts + 1):
        text = complete(messages) or ""
        code, run_cmd = _extract(text, path)
        if not code:
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": "No ```python block found. Output the script in a ```python block and a final RUN: line."}]
            continue
        env = make_base_env()
        try:
            env.execute({"command": "bash -lc " + _shq(_write_file_cmd(path, code))})
            _, out = _run_rc(env, run_cmd, cmd_timeout)
        finally:
            try:
                env.cleanup()
            except Exception:  # noqa: BLE001
                pass
        sig = _parse_sig(out)
        probe = Probe(path=path, code=code, run_cmd=run_cmd, base_sig=sig, attempts=attempt, raw=text)
        log(f"[bcs] probe attempt {attempt}: {len(sig)} BCS lines on base")
        if len(sig) >= 2:
            return probe
        messages += [{"role": "assistant", "content": text},
                     {"role": "user", "content": "Your script printed fewer than 2 BCS[...] lines on the base code. Emit at least 4 distinct BCS[name]=value probe lines covering the buggy operation and edge cases. Return the corrected ```python block and a final RUN: line."}]
    return probe


def synthesize_differential_probe(
    *,
    complete: Callable[[list[dict]], str],
    repo: str,
    problem_statement: str,
    candidate_patches: list[str],
    make_base_env: Callable[[], Any],
    path: str = "bcs_probe.py",
    max_attempts: int = 2,
    cmd_timeout: int = 420,
    log: Callable[[str], None] = lambda _m: None,
) -> Optional[Probe]:
    """Candidate-AWARE probe synthesis: show the model the K candidate diffs and ask
    for inputs that EXPOSE where the candidates' implementations diverge. This targets
    the discriminating inputs a blind, issue-only probe usually misses (the cause of
    'degenerate' all-candidates-agree probes). Legitimate: a developer comparing
    candidate fixes; never reads hidden tests.
    """
    messages = [
        {"role": "system", "content": DIFF_PROBE_SYSTEM},
        {"role": "user", "content": DIFF_PROBE_INSTANCE.format(
            repo=repo, path=path, problem_statement=problem_statement[:6000],
            candidates=_fmt_candidates(candidate_patches))},
    ]
    probe: Optional[Probe] = None
    for attempt in range(1, max_attempts + 1):
        text = complete(messages) or ""
        code, run_cmd = _extract(text, path)
        if not code:
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": "No ```python block found. Output the script in a ```python block and a final RUN: line."}]
            continue
        env = make_base_env()
        try:
            env.execute({"command": "bash -lc " + _shq(_write_file_cmd(path, code))})
            _, out = _run_rc(env, run_cmd, cmd_timeout)
        finally:
            try:
                env.cleanup()
            except Exception:  # noqa: BLE001
                pass
        sig = _parse_sig(out)
        probe = Probe(path=path, code=code, run_cmd=run_cmd, base_sig=sig, attempts=attempt, raw=text)
        log(f"[bcs] diff-probe attempt {attempt}: {len(sig)} BCS lines on base")
        if len(sig) >= 2:
            return probe
        messages += [{"role": "assistant", "content": text},
                     {"role": "user", "content": "Your script printed fewer than 2 BCS[...] lines on the base code. Emit at least 4 distinct BCS[name]=value probe lines targeting where the candidates diverge. Return the corrected ```python block and a final RUN: line."}]
    return probe


def observe_candidate(
    *,
    patch: str,
    probe: Optional[Probe],
    touched_test_cmds: list[str],
    make_base_env: Callable[[], Any],
    cmd_timeout: int = 600,
    log: Callable[[str], None] = lambda _m: None,
) -> CandidateBehavior:
    """Apply one candidate in a clean base container and record its behavioral signature."""
    cb = CandidateBehavior()
    if probe is None:
        cb.detail["reason"] = "no probe"
        return cb
    env = make_base_env()
    try:
        base_reg = {c: _run_rc(env, c, cmd_timeout)[0] for c in touched_test_cmds[:3]}
        b64 = base64.b64encode((patch or "").encode()).decode()
        ap = env.execute({"command": "bash -lc " + _shq(
            f"cd /testbed && echo {b64} | base64 -d > /tmp/bcs.patch && "
            f"(git apply /tmp/bcs.patch && echo BCS_OK) || (git apply -3 /tmp/bcs.patch && echo BCS_OK) || "
            f"(patch -p1 --fuzz=3 < /tmp/bcs.patch && echo BCS_OK) || echo BCS_FAIL")})
        cb.applied = "BCS_OK" in str(ap.get("output", ""))
        if not cb.applied:
            cb.detail["reason"] = "patch did not apply"
            return cb
        env.execute({"command": "bash -lc " + _shq(_write_file_cmd(probe.path, probe.code))})
        _, out = _run_rc(env, probe.run_cmd, cmd_timeout)
        cb.sig = _parse_sig(out)
        cb.changed_vs_base = sum(
            1 for k, v in cb.sig.items() if k in probe.base_sig and v != probe.base_sig[k]
        )
        reg = 0
        for c, rc0 in base_reg.items():
            if rc0 == 0:
                rc1, _ = _run_rc(env, c, cmd_timeout)
                cb.touched_tests_ran += 1
                if rc1 != 0:
                    reg += 1
        cb.regressions = reg
        log(f"[bcs] candidate: applied={cb.applied} probes={len(cb.sig)} changed_vs_base={cb.changed_vs_base} reg={cb.regressions}")
        return cb
    finally:
        try:
            env.cleanup()
        except Exception:  # noqa: BLE001
            pass


def consensus_scores(probe: Probe, behaviors: list[CandidateBehavior]) -> None:
    """Fill behaviors[i].consensus_score in place.

    For each probe key, restricted to candidates that CHANGED that key vs base (the
    patch actually affected it), the majority observed value is the consensus. A
    candidate earns +1 per key where it matches that majority. This rewards patches
    that agree with the bulk of independently-derived fixes and penalizes outliers,
    while ignoring keys a patch left at base value (it did nothing there).
    """
    if not behaviors:
        return
    applied = [b for b in behaviors if b.applied and b.sig]
    keys = set(probe.base_sig)
    for b in applied:
        keys |= set(b.sig)
    for b in applied:
        score = 0.0
        for k in keys:
            base_v = probe.base_sig.get(k)
            # consider only candidates that changed this key away from base
            changed = [c for c in applied if c.sig.get(k) is not None and c.sig.get(k) != base_v]
            if len(changed) < 2:
                continue  # no consensus possible / nobody changed it
            counts = collections.Counter(c.sig.get(k) for c in changed)
            majority_val, majority_n = counts.most_common(1)[0]
            if majority_n < 2:
                continue  # all distinct -> no agreement signal on this key
            if b.sig.get(k) == majority_val and b.sig.get(k) != base_v:
                score += 1.0
        b.consensus_score = score


def selection_key(cb: CandidateBehavior, mm_fixed: int, heuristic_score: int) -> tuple:
    """Higher is better. Behavioral-consensus first, then changed-something, then
    fewer regressions, applied, metamorphic-fixed, heuristic."""
    return (
        cb.consensus_score,                 # agree with the majority of fixes
        int(cb.changed_vs_base > 0),        # a fix must change observable behavior
        -int(cb.regressions),               # no touched-module regression
        int(cb.applied),
        int(mm_fixed),                      # metamorphic relation restored
        int(heuristic_score),
    )
