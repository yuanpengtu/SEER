"""Generic-only variant of the multi-agent SWE workflow.

This subclass keeps the multi-role control flow of `MultiAgentResearchAgent` (scouts, executor
attempts, reviewers, best-effort recovery) and replaces the base class's repository- and task-specific
heuristics, which were developed on SWE-bench Verified, with repository-agnostic behavior.

Two optional, generic submission checks can be enabled for ablations:

- ``enable_test_tamper_guard``: veto (once) when the executor edited lines of
  pre-existing test files. Hidden evaluation runs the original tests, so a patch
  that only passes after rewriting existing assertions is usually wrong.
- ``enable_reference_sweep``: before the first submission, show the executor
  the other non-test references to the functions/classes it changed, so it can
  check sibling call sites it may have missed.

Visual issue grounding (for issues with screenshots, e.g. SWE-bench Multimodal):

- ``enable_visual_grounding``: before the workflow starts, a vision call turns the
  issue screenshots into a textual "visual contract" (observed defect, expected
  appearance, transcribed text/values, involved UI elements, checkable
  assertions) that is appended to the task every role sees.
- ``enable_visual_contract_gate``: at the first submission, a vision reviewer
  checks the diff against the screenshots and the contract, and vetoes once with
  the items it finds unaddressed.
"""

from __future__ import annotations

import base64
import os
import re
import shlex
import tempfile
from typing import Any

from minisweagent.agents.multi_agent import (
    MultiAgentResearchAgent,
    MultiAgentResearchConfig,
    _diff_hunks_look_complete,
)

# Prompt bullets that reference a specific library, API, or benchmark artifact.
_SPECIFIC_BULLET_RE = re.compile(
    r"django|renameindex|prefetch|migration|autodetector|modelform|formfield|cookie|samesite|"
    r"query/compiler|compiler|serializer|pickle|widget|lazy/proxy|subprocess|sympy|astropy|matplotlib|"
    r"sphinx|pylint|xarray|requests|pytest-dev|window-function|schema-editor|through model|"
    r"notimplemented|deprecation|header row|row number|border line|start-line|"
    r"fail_to_pass|pass_to_pass|benchmark-provided|mswea-web|web-search|web-fetch|web research",
    re.IGNORECASE,
)
_BENCHMARK_TESTS_BLOCK_RE = re.compile(
    r"<benchmark_tests>.*?</benchmark_tests>\s*|[^\n]*(?:FAIL_TO_PASS|PASS_TO_PASS)[^\n]*:\n\{\{.*?\}\}\n\n?",
    re.DOTALL,
)
_DEF_RE = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
_HUNK_CONTEXT_RE = re.compile(r"^@@[^@]*@@\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
_GENERIC_NAMES = {"__init__", "__call__", "__repr__", "__str__", "__eq__", "__hash__", "run", "main", "get", "set"}


def sanitize_prompt(text: str) -> str:
    """Drop benchmark-tests blocks and every bullet line naming a specific library/API."""
    text = _BENCHMARK_TESTS_BLOCK_RE.sub("", text or "")
    kept = [line for line in text.split("\n") if not (line.lstrip().startswith("- ") and _SPECIFIC_BULLET_RE.search(line))]
    return "\n".join(kept)


VISUAL_CONTRACT_PROMPT = """You are the visual-grounding member of a software-repair team. Below is a bug report
from a code repository together with the screenshots attached to it. The rest of the team can only read
text, so translate what the images show into a precise, checkable contract.

<issue>
{issue}
</issue>

Write the contract with exactly these headings:
OBSERVED_DEFECT: what is visibly wrong in the screenshots (be concrete: which element, where, how).
EXPECTED_APPEARANCE: what the correct rendering/behavior should look like, as implied by the issue and images.
VISIBLE_TEXT_AND_VALUES: transcribe labels, numbers, error messages, colors, sizes, counts or code shown in the images.
UI_ELEMENTS: components, options, props, CSS classes or API names that the images suggest are involved.
CHECKABLE_ASSERTIONS: 3-8 bullet points, each a property a test could assert on the code's output
(DOM structure, attributes, computed values, emitted data, rendered geometry, parser output), not on pixels.
UNCERTAIN: anything in the images you cannot interpret reliably.
Only describe what is supported by the issue and the images; do not guess a fix."""

VISUAL_GATE_PROMPT = """You review a candidate patch for a visual bug report. Compare the patch against the
visual contract derived from the issue screenshots (the screenshots are attached again).

<issue>
{issue}
</issue>

<visual_contract>
{contract}
</visual_contract>

<patch>
{patch}
</patch>

For each CHECKABLE_ASSERTION and the EXPECTED_APPEARANCE, state ADDRESSED, NOT_ADDRESSED or UNCLEAR with a
one-line reason grounded in the patch. Then give a final line exactly `VERDICT: PASS` if the patch plausibly
produces the expected appearance in every case the images show, otherwise `VERDICT: FAIL` followed by a
line `MISSING:` listing what still needs to change."""


LOOK_TOOL_INSTRUCTIONS = """<visual_tools>
You cannot see images directly, but you can render your work and have it looked at:
1. Write a small HTML page (or script) that exercises the code path from the issue with your current changes,
   e.g. load the built library and draw the example from the issue.
2. Screenshot it with headless Chrome, for example:
   `$CHROME_BIN --headless=new --no-sandbox --disable-gpu --hide-scrollbars --window-size=1000,800 --screenshot=/tmp/look.png file:///tmp/page.html`
   (if $CHROME_BIN is unset, try `google-chrome` or `chromium`; skip this step if no browser exists).
3. Run `mswea-look /tmp/look.png "<what you want checked>"`. A vision model compares your PNG with the issue
   screenshots and answers in text. Use it to confirm the rendered result matches the expected appearance.
Each look is expensive; use it a few times at most, after you have a candidate fix.
</visual_tools>"""

LOOK_PROMPT = """You are the eyes of a coding agent fixing a visual bug. The first {n_issue} image(s) are the
screenshots attached to the bug report; the LAST image is a rendering the agent produced from its current code.

<issue>
{issue}
</issue>

<visual_contract>
{contract}
</visual_contract>

The agent asks: {question}

Describe concisely what the agent's rendering shows, then compare it with the expected appearance from the issue
(not with the buggy screenshot's defect). State clearly whether the defect is still visible, fixed, or whether
the rendering does not exercise the relevant case. Mention concrete visual differences (positions, shapes,
colors, text, counts). Do not suggest code.{coverage}"""

LOOK_COVERAGE_SUFFIX = """

Finally, list every case the issue (and the visual contract) asks for that this rendering does NOT demonstrate,
e.g. other variants, the regression case the issue mentions, the triggering interaction or input that cannot be
confirmed from the image. End your answer with exactly these two lines:
VERDICT: fixed | still_broken | not_exercised
UNVERIFIED: <semicolon-separated cases not demonstrated by this rendering, or none>"""


class CleanMultiAgentConfig(MultiAgentResearchConfig):
    agent_class: str = "clean_multi_agent"
    enable_test_tamper_guard: bool = False
    enable_reference_sweep: bool = False
    max_unrecovered_failure_vetoes: int = 1
    reference_sweep_max_sites: int = 25
    # Visual issue grounding: translate issue screenshots into a textual, checkable contract.
    enable_visual_grounding: bool = False
    enable_visual_contract_gate: bool = False
    visual_assets_dir: str = ""
    max_visual_images: int = 6
    # Render-in-the-loop: `mswea-look <png> "<question>"` returns a vision comparison with the issue screenshots.
    enable_visual_look_tool: bool = False
    max_visual_looks: int = 6
    # Veto the first submission once if the executor never looked at a rendering of its fix.
    require_visual_look: bool = False
    # Coverage feedback: looks report undemonstrated cases; the first submission is vetoed once while gaps remain.
    require_look_coverage: bool = False
    # Ablation: attach the raw screenshots to every model request instead of building a contract.
    enable_visual_raw_images: bool = False


class CleanMultiAgentResearchAgent(MultiAgentResearchAgent):
    def __init__(self, model, env, *, config_class=CleanMultiAgentConfig, **kwargs):
        super().__init__(model, env, config_class=config_class, **kwargs)
        updates = {
            name: sanitize_prompt(value)
            for name, value in self.config.model_dump().items()
            if name.endswith("_template") and isinstance(value, str)
        }
        self.config = self.config.model_copy(update=updates)
        self._clean_gate_counts = {"tamper": 0, "sweep": 0, "unrecovered": 0, "visual": 0, "look": 0, "look_coverage": 0}
        self._clean_gate_events: list[str] = []
        self._visual_issue = ""
        self._visual_images: list[str] = []
        self._visual_contract = ""
        self._visual_gate_log: list[str] = []
        self._visual_look_log: list[dict[str, str]] = []

    # ------------------------------------------------------------------
    # Benchmark-derived heuristics -> generic behavior
    # ------------------------------------------------------------------

    def _task_risk_categories(self, *args: Any, **kwargs: Any) -> list[str]:
        return []

    def _counterexample_checks_for_categories(self, **kwargs: Any) -> list[str]:
        return []

    def _forbidden_shortcuts_for_categories(self, categories: list[str]) -> list[str]:
        return []

    def _search_hints_for_categories(self, categories: list[str]) -> list[str]:
        return []

    def _verify_commands_for_categories(self, categories: list[str]) -> list[str]:
        return []

    def _infer_semantic_owner(self, *, categories: list[str], surfaces: list[str], text: str) -> str:
        return "repository-local behavior owner identified from current-run code evidence"

    def _owner_boundary_guidance(self, owner: str) -> str:
        return (
            "Change the narrowest implementation boundary that owns the behavior, then inspect its direct callers "
            "and sibling implementations for the same invariant."
        )

    def _instance_specific_guardrails(self, instance_id: str) -> list[str]:
        return []

    def _distilled_repo_skill_guardrails(self) -> list[str]:
        return []

    def _memory_backed_instance_strategy(self, instance_id: str) -> dict[str, list[str]]:
        return {"preferred_source_files": [], "avoid_files": [], "notes": []}

    def _metadata_solver_strategy(self) -> dict[str, list[str]]:
        return {"preferred_source_files": [], "avoid_files": [], "notes": []}

    def _instance_solver_strategy(self, instance_id: str) -> dict[str, list[str]]:
        return {"preferred_source_files": [], "avoid_files": [], "notes": []}

    def _contract_metadata_context(self, **kwargs: Any) -> str:
        return ""

    def _legacy_generic_bad_submission_shape_reason(self, *, task: str, submission: str) -> str:
        return ""

    def _generic_bad_submission_shape_reason(self, *, task: str, submission: str) -> str:
        # The inherited "known-bad patch shape" evaluators were mined from earlier benchmark runs; disable them.
        return ""

    def _build_task_guardrails(self, task: str, execution_brief: str, key_file_hints: str) -> str:
        return "\n".join(
            (
                "- Use only the issue, the current checkout, and commands executed in this run as evidence.",
                "- Fix the narrow behavior owner and inspect direct callers or sibling implementations before broadening.",
                "- Keep the submitted diff source-only, complete, and applicable.",
                "- Do not change existing test expectations to match new behavior unless the issue explicitly says they are wrong.",
                "- Run a focused check of the issue's example and the existing tests of the modified module after the final edit.",
            )
        )

    # ------------------------------------------------------------------
    # Generic submission gate
    # ------------------------------------------------------------------

    def _submission_gate_verdict(self, messages: list[dict], *, exit_status: str, submission: str) -> tuple[bool, str]:
        if exit_status != "Submitted":
            return True, ""
        submission = submission or ""
        if not submission.strip():
            return False, (
                "ROOT_CAUSE:\n- The submitted patch is empty.\n"
                "RETRY_FOCUS:\n- Make a minimal source edit that implements the issue, verify it, then submit `git diff`."
            )
        if "diff --git" in submission and not _diff_hunks_look_complete(submission):
            return False, (
                "ROOT_CAUSE:\n- The submitted patch is an incomplete or corrupt unified diff.\n"
                "RETRY_FOCUS:\n- Regenerate the patch with `git diff -- <files>` from the workspace and submit it unchanged."
            )
        changed = self._diff_files(submission)
        if changed and all(self._is_test_file(path) for path in changed):
            return False, (
                "ROOT_CAUSE:\n- The patch only changes test files; the evaluation needs a source change.\n"
                "RETRY_FOCUS:\n- Implement the behavior in the source code, then submit a diff that includes it."
            )
        for check in (self._tamper_guard_reason, self._unrecovered_failure_reason, self._reference_sweep_reason):
            reason = check(messages)
            if reason:
                return False, reason
        reason = self._visual_look_gate_reason()
        if reason:
            return False, reason
        reason = self._visual_contract_gate_reason(submission)
        if reason:
            return False, reason
        return True, ""

    def _visual_look_gate_reason(self) -> str:
        if not (self.config.enable_visual_look_tool and self.config.require_visual_look and self._visual_images):
            return ""
        if self._visual_look_log:
            return self._look_coverage_gate_reason()
        if self._clean_gate_counts["look"] >= 1:
            return ""
        self._clean_gate_counts["look"] += 1
        self._clean_gate_events.append("visual_look_gate")
        return (
            "ROOT_CAUSE:\n- The issue is reported with screenshots, but the fix was never rendered and compared with them.\n"
            "RETRY_FOCUS:\n- Keep your current patch. Build the code if needed, write a minimal page that reproduces the "
            "issue scenario with your fix, screenshot it with headless Chrome and run "
            '`mswea-look /tmp/look.png "<what should be visible>"`.\n'
            "- Adjust the patch if the look reports a mismatch with the expected appearance, then submit `git diff` again.\n"
            "- If the scenario cannot be rendered (no browser, or the behavior is not visible in a static screenshot), "
            "say so in one line and resubmit the same patch."
        )

    def _look_coverage_gate_reason(self) -> str:
        """Veto once if the latest look reports that the rendering leaves required cases undemonstrated."""
        if not self.config.require_look_coverage or self._clean_gate_counts["look_coverage"] >= 1:
            return ""
        if len(self._visual_look_log) >= self.config.max_visual_looks:
            return ""
        last = self._visual_look_log[-1]
        verdict, unverified = last.get("verdict", ""), last.get("unverified", "")
        gaps = unverified if unverified and unverified.lower().rstrip(".") not in ("none", "n/a", "nothing") else ""
        if verdict == "fixed" and not gaps:
            return ""
        self._clean_gate_counts["look_coverage"] += 1
        self._clean_gate_events.append("visual_look_coverage_gate")
        status = {"still_broken": "still shows the defect", "not_exercised": "does not exercise the reported case"}.get(
            verdict, "leaves required cases unverified")
        return (
            f"ROOT_CAUSE:\n- Your last look says the rendering {status}."
            + (f"\n- Cases not demonstrated yet: {gaps[:600]}" if gaps else "")
            + "\nRETRY_FOCUS:\n- Extend your reproduction so that it exercises these cases (including any regression "
            "variant the issue mentions), fix the patch if one of them is wrong, and run `mswea-look` again.\n"
            "- If a case cannot be shown in a static screenshot (e.g. an input event), verify it with a script that "
            "prints the relevant output instead, then resubmit `git diff`."
        )

    # ------------------------------------------------------------------
    # Visual issue grounding
    # ------------------------------------------------------------------

    def _visual_image_paths(self) -> list[str]:
        root = self.config.visual_assets_dir
        iid = self._current_instance_id().lower()
        if not root or not iid or not os.path.isdir(root):
            return []
        paths = sorted(
            os.path.join(root, name) for name in os.listdir(root) if name.lower().startswith(iid + "__")
        )
        return paths[: self.config.max_visual_images]

    def _vision_completion(self, text: str, images: list[str], *, max_tokens: int = 3000) -> str:
        import litellm

        content: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for path in images:
            with open(path, "rb") as fh:
                data = base64.b64encode(fh.read()).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}})
        cfg = self.model.config
        kwargs = {
            k: v
            for k, v in (getattr(cfg, "model_kwargs", None) or {}).items()
            if k in ("api_base", "api_key", "custom_llm_provider")
        }
        response = litellm.completion(
            model=cfg.model_name,
            messages=[{"role": "user", "content": content}],
            max_tokens=max_tokens,
            temperature=0,
            timeout=300,
            num_retries=4,
            **kwargs,
        )
        return response.choices[0].message.content or ""

    def _augment_task_with_visual_contract(self, task: str) -> str:
        if not self.config.enable_visual_grounding:
            return task
        self._visual_issue = task
        self._visual_images = self._visual_image_paths()
        if not self._visual_images:
            return task
        try:
            self._visual_contract = self._vision_completion(
                VISUAL_CONTRACT_PROMPT.format(issue=task[:12000]), self._visual_images
            ).strip()
        except Exception as exc:  # noqa: BLE001
            self._clean_gate_events.append(f"visual_contract_error:{type(exc).__name__}")
            return task
        if not self._visual_contract:
            return task
        augmented = (
            f"{task}\n\n<visual_contract>\nThe issue includes {len(self._visual_images)} screenshot(s). A teammate "
            "who can see them translated them into this contract. Treat it as part of the issue; turn the "
            f"CHECKABLE_ASSERTIONS into a reproduction test where possible.\n\n{self._visual_contract}\n</visual_contract>"
        )
        if self.config.enable_visual_look_tool:
            augmented += "\n\n" + LOOK_TOOL_INSTRUCTIONS
        return augmented

    def _executor_action_veto_result(self, action: dict[str, Any]) -> dict[str, Any] | None:
        command = str(action.get("command") or "").strip()
        if self.config.enable_visual_look_tool and re.match(r"^(cd [^;&]+&&\s*)?mswea-look\b", command):
            return self._run_look_tool(command)
        if self.config.enable_visual_look_tool and re.search(r"(&&|;|\n)\s*mswea-look\b", command):
            # Chained call (e.g. render && mswea-look ...): run the prefix in the shell, then the look.
            idx = re.search(r"(&&|;|\n)\s*mswea-look\b", command)
            prefix, look = command[: idx.start()], command[idx.start() + len(idx.group(1)) :].strip()
            out = self._workspace_command(f"{{ {prefix} ; }} 2>&1 | tail -c 3000")
            res = self._run_look_tool(look)
            res["output"] = (out.strip() + "\n" if out.strip() else "") + res["output"]
            return res
        return super()._executor_action_veto_result(action)

    def _run_look_tool(self, command: str) -> dict[str, Any]:
        try:
            return self._run_look_tool_unsafe(command)
        except Exception as exc:  # noqa: BLE001
            self._clean_gate_events.append(f"visual_look_error:{type(exc).__name__}")
            return {"output": f"mswea-look failed ({type(exc).__name__}); continue without it.", "returncode": 1,
                    "exception_info": ""}

    def _run_look_tool_unsafe(self, command: str) -> dict[str, Any]:
        def result(text: str, rc: int = 0) -> dict[str, Any]:
            return {"output": text, "returncode": rc, "exception_info": ""}

        if not self._visual_images:
            return result("mswea-look: no issue screenshots are available for this task.", 1)
        if len(self._visual_look_log) >= self.config.max_visual_looks:
            return result(f"mswea-look: limit of {self.config.max_visual_looks} looks reached.", 1)
        try:
            args = shlex.split(command.split("mswea-look", 1)[1])
        except ValueError:
            args = command.split("mswea-look", 1)[1].split()
        if not args:
            return result('usage: mswea-look <image.png> "<question>"', 2)
        path, question = args[0], " ".join(args[1:]) or "Does the rendering show the expected appearance?"
        encoded = self._workspace_command(f"test -s {shlex.quote(path)} && base64 -w0 {shlex.quote(path)}")
        try:
            raw = base64.b64decode(encoded.strip(), validate=True)
        except Exception:  # noqa: BLE001
            raw = b""
        if not raw.startswith(b"\x89PNG"):
            return result(f"mswea-look: {path} is missing or not a PNG screenshot.", 1)
        fd, tmp = tempfile.mkstemp(prefix="mswea_look_", suffix=".png")
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
        try:
            answer = self._vision_completion(
                LOOK_PROMPT.format(
                    n_issue=len(self._visual_images),
                    issue=self._visual_issue[:6000],
                    contract=self._visual_contract[:4000],
                    question=question[:500],
                    coverage=LOOK_COVERAGE_SUFFIX if self.config.require_look_coverage else "",
                ),
                [*self._visual_images, tmp],
                max_tokens=1200,
            ).strip()
        except Exception as exc:  # noqa: BLE001
            return result(f"mswea-look: vision call failed ({type(exc).__name__}); continue without it.", 1)
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        entry = {"question": question, "answer": answer}
        if self.config.require_look_coverage:
            verdict = re.findall(r"^\W*VERDICT:\W*([a-z_]+)", answer, re.M | re.I)
            unverified = re.findall(r"^\W*UNVERIFIED:\s*(.+)$", answer, re.M | re.I)
            entry["verdict"] = verdict[-1].lower() if verdict else ""
            entry["unverified"] = unverified[-1].strip().strip("*").strip() if unverified else ""
        self._visual_look_log.append(entry)
        self._clean_gate_events.append("visual_look")
        return result(answer)

    def _visual_contract_gate_reason(self, submission: str) -> str:
        if not (self.config.enable_visual_contract_gate and self._visual_contract and self._visual_images):
            return ""
        if self._clean_gate_counts["visual"] >= 1:
            return ""
        self._clean_gate_counts["visual"] += 1
        try:
            review = self._vision_completion(
                VISUAL_GATE_PROMPT.format(
                    issue=self._visual_issue[:8000], contract=self._visual_contract[:6000], patch=submission[:15000]
                ),
                self._visual_images,
                max_tokens=2500,
            )
        except Exception as exc:  # noqa: BLE001
            self._clean_gate_events.append(f"visual_gate_error:{type(exc).__name__}")
            return ""
        self._visual_gate_log.append(review)
        if "VERDICT: FAIL" not in review:
            self._clean_gate_events.append("visual_gate_pass")
            return ""
        self._clean_gate_events.append("visual_gate_fail")
        missing = review.split("VERDICT: FAIL", 1)[1].strip()
        return (
            "VISUAL_CONTRACT_CHECK (one-time): a reviewer compared your patch with the issue screenshots and "
            "found parts of the expected appearance that the patch does not seem to produce:\n"
            f"{self._shorten_text(missing, max_chars=1500)}\n"
            "RETRY_FOCUS:\n- Check these points against the code path that renders them, extend your "
            "reproduction test to cover them, fix what is really missing, and resubmit. If you are confident "
            "the patch already covers them, resubmit unchanged."
        )

    def _unrecovered_failure_reason(self, messages: list[dict]) -> str:
        if self._clean_gate_counts["unrecovered"] >= self.config.max_unrecovered_failure_vetoes:
            return ""
        failure = self._latest_unrecovered_failed_verification(messages)
        if not failure:
            return ""
        self._clean_gate_counts["unrecovered"] += 1
        self._clean_gate_events.append("unrecovered_failure")
        command = self._shorten_text(str(failure.get("command") or ""), max_chars=300)
        output = self._shorten_text(str(failure.get("output") or ""), max_chars=1200)
        return (
            "ROOT_CAUSE:\n- Your most recent verification command failed and no later run of it passed:\n"
            f"  `{command}`\n{output}\n"
            "RETRY_FOCUS:\n- Determine whether the failure is caused by your change. Fix it, or explain why it is "
            "unrelated (pre-existing) and resubmit."
        )

    def _tamper_guard_reason(self, messages: list[dict]) -> str:
        if not self.config.enable_test_tamper_guard or self._clean_gate_counts["tamper"] >= 1:
            return ""
        diff = self._workspace_command("git diff HEAD -U0 --diff-filter=M")
        tampered: dict[str, list[str]] = {}
        current = ""
        for line in diff.splitlines():
            if line.startswith("diff --git "):
                parts = line.split(" b/", 1)
                current = parts[1].strip() if len(parts) == 2 else ""
            elif current and self._is_test_file(current) and line.startswith("-") and not line.startswith("---"):
                if line[1:].strip():
                    tampered.setdefault(current, []).append(line[1:].strip())
        if not tampered:
            return ""
        self._clean_gate_counts["tamper"] += 1
        self._clean_gate_events.append("test_tamper")
        listing = "\n".join(
            f"- {path}: " + " | ".join(self._shorten_text(item, max_chars=120) for item in lines[:3])
            for path, lines in list(tampered.items())[:5]
        )
        return (
            "ROOT_CAUSE:\n- You modified or removed lines of pre-existing tests. Evaluation runs the ORIGINAL tests, "
            "so test edits are discarded and the existing expectations still apply:\n"
            f"{listing}\n"
            "RETRY_FOCUS:\n- Restore those test files (`git checkout -- <file>`), rerun them against your source change, "
            "and make the source satisfy the original expectations. Only keep a changed expectation if the issue "
            "explicitly states the old expected value is wrong; in that case say so and resubmit. New tests in new "
            "files or appended test functions are fine."
        )

    def _reference_sweep_reason(self, messages: list[dict]) -> str:
        if not self.config.enable_reference_sweep or self._clean_gate_counts["sweep"] >= 1:
            return ""
        diff = self._workspace_command("git diff HEAD")
        names: list[str] = []
        current = ""
        for line in diff.splitlines():
            if line.startswith("diff --git "):
                parts = line.split(" b/", 1)
                current = parts[1].strip() if len(parts) == 2 else ""
                continue
            if not current.endswith(".py") or self._is_test_file(current):
                continue
            match = _HUNK_CONTEXT_RE.match(line) or (
                _DEF_RE.match(line[1:]) if line[:1] in "+-" and not line.startswith(("+++", "---")) else None
            )
            if match and match.group(1) not in _GENERIC_NAMES and match.group(1) not in names:
                names.append(match.group(1))
        if not names:
            return ""
        sites: list[str] = []
        for name in names[:6]:
            output = self._workspace_command(
                f"git grep -n -w {shlex.quote(name)} -- '*.py' ':(exclude)*tests/*' ':(exclude)*test_*.py' "
                f"':(exclude)*/testing/*' | grep -v -E '^[^:]+:[0-9]+:\\s*(async\\s+)?(def|class)\\s+{name}\\b' | head -40"
            )
            sites.extend(f"[{name}] {line.strip()}" for line in output.splitlines() if line.strip())
        self._clean_gate_counts["sweep"] += 1
        if not sites or len(sites) > self.config.reference_sweep_max_sites:
            return ""
        self._clean_gate_events.append("reference_sweep")
        listing = "\n".join(f"- {self._shorten_text(site, max_chars=200)}" for site in sites)
        return (
            "COMPLETENESS_CHECK (one-time, not a rejection of your approach):\n"
            "- Other non-test references to the functions/classes you changed:\n"
            f"{listing}\n"
            "RETRY_FOCUS:\n- For each site, decide whether it needs the same fix (sibling implementation, caller "
            "passing the affected value, duplicated logic). Patch only the ones that do, rerun your checks, and "
            "resubmit. If none need changes, resubmit the same patch."
        )

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _diff_files(submission: str) -> list[str]:
        files = []
        for line in submission.splitlines():
            if line.startswith("diff --git "):
                parts = line.split(" b/", 1)
                if len(parts) == 2:
                    files.append(parts[1].strip())
        return files

    def _workspace_command(self, command: str) -> str:
        cwd = str(getattr(getattr(self.env, "config", None), "cwd", "") or "/testbed")
        try:
            result = self.env.execute({"command": f"cd {shlex.quote(cwd)} && {command}"})
        except Exception:  # noqa: BLE001
            return ""
        return str(result.get("output") or "") if isinstance(result, dict) else ""

    def _attach_raw_images_to_model(self) -> Any:
        """Ablation: send the screenshots with the first user message of every request (after truncation)."""
        self._visual_images = self._visual_image_paths()
        if not self._visual_images or not hasattr(self.model, "_query_with_host_timeout"):
            return None
        parts = []
        for path in self._visual_images:
            with open(path, "rb") as fh:
                data = base64.b64encode(fh.read()).decode()
            parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}})
        original = self.model._query_with_host_timeout

        def with_images(messages, **kwargs):
            patched = [dict(m) for m in messages]
            for message in patched:
                if message.get("role") == "user" and isinstance(message.get("content"), str):
                    message["content"] = [{"type": "text", "text": message["content"]}, *parts]
                    break
            return original(patched, **kwargs)

        self.model._query_with_host_timeout = with_images
        self._clean_gate_events.append(f"raw_images:{len(parts)}")
        return original

    def run(self, task: str = "", **kwargs: Any) -> dict[str, Any]:
        original_query = self._attach_raw_images_to_model() if self.config.enable_visual_raw_images else None
        task = self._augment_task_with_visual_contract(task)
        try:
            info = super().run(task, **kwargs)
        finally:
            if original_query is not None:
                self.model._query_with_host_timeout = original_query
        info["clean_gate_events"] = list(self._clean_gate_events)
        if self.config.enable_visual_grounding or self.config.enable_visual_raw_images:
            info["visual_images"] = [os.path.basename(p) for p in self._visual_images]
            info["visual_contract"] = self._visual_contract
            info["visual_gate_log"] = list(self._visual_gate_log)
            info["visual_look_log"] = list(self._visual_look_log)
        return info
