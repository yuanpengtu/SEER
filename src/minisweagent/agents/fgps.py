"""FGPS: Falsification-Grounded Patch Selection.

Core, model/env-agnostic helpers for:
  1. synthesizing an EXECUTABLE reproduction test from an issue,
  2. validating it is *bug-witnessing* (fails on the unpatched base commit),
  3. probing a candidate patch by fresh execution (repro flips fail->pass, no
     regression in touched-module existing tests),
  4. selecting among candidates by execution evidence (+ consensus).

Nothing here reads the hidden FAIL_TO_PASS / PASS_TO_PASS. The only test signals
are (a) a test the solver itself writes from the public issue and (b) tests that
already exist in the repository.
"""
from __future__ import annotations

import base64
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

REPRO_SYNTH_SYSTEM = """You write a single self-contained reproduction test or script that DEMONSTRATES a reported bug.
Rules:
- The test MUST FAIL on the current (buggy) code and PASS only once the bug is fixed.
- Assert the CORRECT expected behavior described in the issue (not the current buggy behavior).
- Use only the project's own public API and existing native test tooling. No network, no new deps.
- Use pytest only when the repository already uses pytest. For Django, prefer adding a tiny test module under the relevant existing test app and running it with `python tests/runtests.py ...`, or write a small Python script if it can initialize settings safely.
- If the issue reports a crash, a valid witness may simply execute the exact public snippet and assert it does not raise.
- If the issue/hints describe wrong SQL, aliasing, result shape, warning text, exception type, ordering, or serialization, assert that observable contract directly rather than only checking "no crash".
- Keep it minimal and deterministic. Put everything in ONE file.
- Do NOT reference or guess the project's hidden grading tests.
Return ONLY the test file content inside a single ```python fenced block, plus a final line
`RUN: <command>` giving the exact command to run just this reproduction."""

REPRO_SYNTH_INSTANCE = """Repository: {repo}
Write the reproduction test as `{test_path}`.

ISSUE / PROBLEM STATEMENT:
{problem_statement}

Output the ```python file content and the final `RUN:` line."""

REPRO_REVISE = """Your reproduction test did NOT fail on the buggy base code (it should fail there to be a valid bug witness).
Observed output (tail):
{output}
Revise it so it FAILS on the current buggy code by asserting the correct behavior the issue requires.
Return the corrected ```python file content and a final `RUN:` line."""

_PY_BLOCK = re.compile(r"```python\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
_RUN_LINE = re.compile(r"^RUN:\s*(.+)$", re.MULTILINE)


@dataclass
class Repro:
    test_path: str
    code: str
    run_cmd: str
    base_failed: bool = False
    attempts: int = 0
    raw: str = ""


@dataclass
class CandidateVerdict:
    applied: bool = False
    repro_flipped: bool = False
    regressions: int = 0
    touched_tests_ran: int = 0
    detail: dict[str, Any] = field(default_factory=dict)


def _extract(text: str, default_path: str) -> tuple[str, str]:
    m = _PY_BLOCK.search(text or "")
    code = m.group(1).strip() if m else ""
    r = _RUN_LINE.search(text or "")
    run = r.group(1).strip() if r else f"python -m pytest -q {default_path}"
    return code, run


def _conda_prefix() -> str:
    # swebench images keep the project env in conda `testbed`
    return "source /opt/miniconda3/bin/activate testbed 2>/dev/null || source /opt/conda/bin/activate testbed 2>/dev/null || true; cd /testbed && "


def _write_file_cmd(path: str, code: str) -> str:
    b64 = base64.b64encode(code.encode()).decode()
    return f"mkdir -p $(dirname {path}) 2>/dev/null; echo {b64} | base64 -d > {path}"


def _run_rc(env, command: str, timeout: int) -> tuple[int, str]:
    # real returncode via pipefail; never mask with a trailing pipe
    full = "bash -o pipefail -lc " + _shq(_conda_prefix() + command)
    out = env.execute({"command": full}, timeout=timeout)
    return int(out.get("returncode", 1)), str(out.get("output", ""))


def _shq(s: str) -> str:
    return "'" + s.replace("'", "'\"'\"'") + "'"


def synthesize_repro(
    *,
    complete: Callable[[list[dict]], str],
    repo: str,
    problem_statement: str,
    make_base_env: Callable[[], Any],
    test_path: str = "fgps_repro_test.py",
    max_attempts: int = 3,
    cmd_timeout: int = 420,
    log: Callable[[str], None] = lambda _m: None,
) -> Optional[Repro]:
    """Ask the model for a repro, then VALIDATE it fails on the unpatched base.

    `complete(messages) -> str` is a RAW chat completion (no tools); LitellmModel.query
    cannot be used here because it forces a bash tool call.
    `make_base_env` returns a fresh container at the base commit.
    Returns a validated bug-witnessing Repro, or None if it never failed on base.
    """
    messages = [
        {"role": "system", "content": REPRO_SYNTH_SYSTEM},
        {"role": "user", "content": REPRO_SYNTH_INSTANCE.format(
            repo=repo, test_path=test_path, problem_statement=problem_statement[:8000])},
    ]
    repro: Optional[Repro] = None
    for attempt in range(1, max_attempts + 1):
        text = complete(messages) or ""
        code, run_cmd = _extract(text, test_path)
        if not code:
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user", "content": "No ```python block found. Output the test file in a ```python block and a final RUN: line."})
            continue
        env = make_base_env()
        try:
            env.execute({"command": "bash -lc " + _shq(_write_file_cmd(test_path, code))})
            rc, out = _run_rc(env, run_cmd, cmd_timeout)
        finally:
            try:
                env.cleanup()
            except Exception:  # noqa: BLE001
                pass
        repro = Repro(test_path=test_path, code=code, run_cmd=run_cmd, base_failed=(rc != 0), attempts=attempt, raw=text)
        log(f"[fgps] repro attempt {attempt}: base rc={rc} ({'WITNESS' if rc != 0 else 'not-witnessing'})")
        if rc != 0:
            return repro  # bug-witnessing: fails on base
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content": REPRO_REVISE.format(output=out[-1500:])})
    return repro  # last attempt (may be non-witnessing); caller decides


def probe_candidate(
    *,
    patch: str,
    repro: Optional[Repro],
    touched_test_cmds: list[str],
    make_base_env: Callable[[], Any],
    cmd_timeout: int = 600,
    log: Callable[[str], None] = lambda _m: None,
) -> CandidateVerdict:
    """Fresh execution probe of one candidate patch in a clean base container."""
    v = CandidateVerdict()
    env = make_base_env()
    try:
        # baseline regression status (before patch)
        base_reg = {c: _run_rc(env, c, cmd_timeout)[0] for c in touched_test_cmds[:3]}
        # apply candidate
        b64 = base64.b64encode((patch or "").encode()).decode()
        ap = env.execute({"command": "bash -lc " + _shq(
            f"cd /testbed && echo {b64} | base64 -d > /tmp/fgps.patch && "
            f"(git apply /tmp/fgps.patch && echo FGPS_OK) || "
            f"(git apply -3 /tmp/fgps.patch && echo FGPS_OK) || "
            f"(patch -p1 --fuzz=3 < /tmp/fgps.patch && echo FGPS_OK) || echo FGPS_FAIL")})
        v.applied = "FGPS_OK" in str(ap.get("output", ""))
        if not v.applied:
            return v
        # repro must flip fail->pass
        if repro is not None and repro.base_failed:
            env.execute({"command": "bash -lc " + _shq(_write_file_cmd(repro.test_path, repro.code))})
            rc_after, _ = _run_rc(env, repro.run_cmd, cmd_timeout)
            v.repro_flipped = (rc_after == 0)
        # regressions: previously-green touched tests must stay green
        reg = 0
        for c, rc0 in base_reg.items():
            if rc0 == 0:
                rc1, _ = _run_rc(env, c, cmd_timeout)
                v.touched_tests_ran += 1
                if rc1 != 0:
                    reg += 1
        v.regressions = reg
        log(f"[fgps] candidate: applied={v.applied} repro_flip={v.repro_flipped} regressions={v.regressions}")
        return v
    finally:
        try:
            env.cleanup()
        except Exception:  # noqa: BLE001
            pass


def selection_key(verdict: CandidateVerdict, heuristic_score: int) -> tuple:
    return (
        int(verdict.repro_flipped),       # execution-proven fix first
        -int(verdict.regressions),        # fewer regressions
        int(verdict.applied),
        int(heuristic_score),             # tie-break on the old heuristic
    )
