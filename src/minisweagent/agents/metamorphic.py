"""Metamorphic / differential patch verification.

Motivation (from this repo's own measurements): self-synthesized *exact-value*
reproduction tests are an unreliable oracle for SWE-bench patches — recall ~1/12
with false positives — because the solver frequently asserts the WRONG expected
value, so a correct patch fails to flip the test.

This module replaces "assert the exact correct output" with "assert a BEHAVIORAL
RELATION the bug report implies", which can be checked WITHOUT knowing the exact
correct value:
  - no-crash:      the reported operation no longer raises the reported error
  - consistency:   two operations that should agree produce equal results
  - round-trip:    encode->decode (or inverse pair) returns the original
  - invariant:     idempotence / ordering / type / length the issue requires

A check is trusted only if it is *bug-witnessing*: it reports VIOLATED on the
unpatched base commit. A candidate patch is "metamorphically fixed" iff, in a clean
container, the check flips VIOLATED(base) -> HOLDS(patched) AND the touched modules'
existing tests stay green. Nothing here reads the hidden FAIL_TO_PASS/PASS_TO_PASS.

Verdict tokens are parsed from stdout (not return code), so piping/exit-code quirks
don't corrupt the signal.
"""
from __future__ import annotations

import base64
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from minisweagent.agents.fgps import _conda_prefix, _run_rc, _shq, _write_file_cmd

MM_SYSTEM = """You write ONE self-contained Python script that CHECKS A BEHAVIORAL RELATION implied by a bug report, WITHOUT hardcoding the exact correct output value.

Choose a relation that is TRUE of correct code and FALSE under the bug, e.g.:
- no-crash: the reported operation completes without raising the reported exception
- consistency: two operations that should agree produce equal results
- round-trip / inverse: f then g returns the original input
- invariant: idempotence, ordering, type, or length the issue requires
Avoid asserting a specific numeric/string output UNLESS the issue states it verbatim.

The script MUST:
- use only the project's public API + Python stdlib; no network, no new deps
- wrap everything in try/except and ALWAYS exit 0
- treat the reported exception as a relation violation
- print EXACTLY one of these as the FINAL line (nothing after it):
    MM_HOLDS      (correct-behavior relation satisfied)
    MM_VIOLATED   (relation broken; i.e. the bug is present)
Return ONLY the script in one ```python block, then a final line:  RUN: <python invocation>"""

MM_INSTANCE = """Repository: {repo}
Write the metamorphic check as `{path}`.

ISSUE / PROBLEM STATEMENT:
{problem_statement}

Output the ```python block and the final `RUN:` line. Remember: assert a RELATION, not an exact value; print MM_HOLDS or MM_VIOLATED as the last line."""

MM_REVISE = """On the current (buggy) base code your check did NOT print MM_VIOLATED (it printed: {verdict}). To be a valid bug witness it must report MM_VIOLATED on the buggy code. Observed tail:
{output}
Revise the relation so the CURRENT bug makes it print MM_VIOLATED (e.g. catch the reported exception as a violation, or compare against a consistency/invariant that the bug breaks). Return the corrected ```python block and a final RUN: line."""

_PY_BLOCK = re.compile(r"```python\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
_RUN_LINE = re.compile(r"^RUN:\s*(.+)$", re.MULTILINE)


@dataclass
class MetamorphicCheck:
    path: str
    code: str
    run_cmd: str
    base_verdict: str = ""          # "VIOLATED" / "HOLDS" / "UNKNOWN"
    base_witnessing: bool = False    # base_verdict == VIOLATED
    attempts: int = 0
    raw: str = ""


@dataclass
class MMVerdict:
    applied: bool = False
    patched_verdict: str = "UNKNOWN"
    metamorphic_fixed: bool = False   # base VIOLATED -> patched HOLDS
    regressions: int = 0
    touched_tests_ran: int = 0
    detail: dict[str, Any] = field(default_factory=dict)


def _verdict_of(output: str) -> str:
    """Last MM_ token wins; default UNKNOWN."""
    last = "UNKNOWN"
    for m in re.finditer(r"MM_(HOLDS|VIOLATED)", output or ""):
        last = m.group(1)
    return last


def _extract(text: str, default_path: str) -> tuple[str, str]:
    m = _PY_BLOCK.search(text or "")
    code = m.group(1).strip() if m else ""
    r = _RUN_LINE.search(text or "")
    run = r.group(1).strip() if r else f"python {default_path}"
    return code, run


def synthesize_metamorphic_check(
    *,
    complete: Callable[[list[dict]], str],
    repo: str,
    problem_statement: str,
    make_base_env: Callable[[], Any],
    path: str = "mm_check.py",
    max_attempts: int = 3,
    cmd_timeout: int = 420,
    log: Callable[[str], None] = lambda _m: None,
) -> Optional[MetamorphicCheck]:
    """Ask for a relation-based check, then validate it reports VIOLATED on base."""
    messages = [
        {"role": "system", "content": MM_SYSTEM},
        {"role": "user", "content": MM_INSTANCE.format(repo=repo, path=path, problem_statement=problem_statement[:8000])},
    ]
    check: Optional[MetamorphicCheck] = None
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
        v = _verdict_of(out)
        check = MetamorphicCheck(path=path, code=code, run_cmd=run_cmd, base_verdict=v,
                                 base_witnessing=(v == "VIOLATED"), attempts=attempt, raw=text)
        log(f"[mm] attempt {attempt}: base verdict={v} ({'WITNESS' if v == 'VIOLATED' else 'not-witnessing'})")
        if v == "VIOLATED":
            return check
        messages += [{"role": "assistant", "content": text},
                     {"role": "user", "content": MM_REVISE.format(verdict=v, output=(out or "")[-1200:])}]
    return check


def verify_candidate(
    *,
    check: Optional[MetamorphicCheck],
    patch: str,
    touched_test_cmds: list[str],
    make_base_env: Callable[[], Any],
    cmd_timeout: int = 600,
    log: Callable[[str], None] = lambda _m: None,
) -> MMVerdict:
    """Apply patch in a clean container; the check must flip VIOLATED->HOLDS, no regression."""
    v = MMVerdict()
    if check is None or not check.base_witnessing:
        v.detail["reason"] = "no bug-witnessing metamorphic check"
    env = make_base_env()
    try:
        base_reg = {c: _run_rc(env, c, cmd_timeout)[0] for c in touched_test_cmds[:3]}
        b64 = base64.b64encode((patch or "").encode()).decode()
        ap = env.execute({"command": "bash -lc " + _shq(
            f"cd /testbed && echo {b64} | base64 -d > /tmp/mm.patch && "
            f"(git apply /tmp/mm.patch && echo MM_OK) || (git apply -3 /tmp/mm.patch && echo MM_OK) || "
            f"(patch -p1 --fuzz=3 < /tmp/mm.patch && echo MM_OK) || echo MM_FAIL")})
        v.applied = "MM_OK" in str(ap.get("output", ""))
        if not v.applied:
            return v
        if check is not None and check.base_witnessing:
            env.execute({"command": "bash -lc " + _shq(_write_file_cmd(check.path, check.code))})
            _, out = _run_rc(env, check.run_cmd, cmd_timeout)
            v.patched_verdict = _verdict_of(out)
            v.metamorphic_fixed = (v.patched_verdict == "HOLDS")
        reg = 0
        for c, rc0 in base_reg.items():
            if rc0 == 0:
                rc1, _ = _run_rc(env, c, cmd_timeout)
                v.touched_tests_ran += 1
                if rc1 != 0:
                    reg += 1
        v.regressions = reg
        log(f"[mm] candidate: applied={v.applied} patched={v.patched_verdict} fixed={v.metamorphic_fixed} reg={v.regressions}")
        return v
    finally:
        try:
            env.cleanup()
        except Exception:  # noqa: BLE001
            pass


def selection_key(verdict: MMVerdict, heuristic_score: int) -> tuple:
    return (
        int(verdict.metamorphic_fixed),   # relation restored = strongest signal
        -int(verdict.regressions),
        int(verdict.applied),
        int(heuristic_score),
    )
