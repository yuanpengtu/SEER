from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable


AxisPredicate = tuple[str, tuple[re.Pattern[str], ...]]


_ISSUE_AXIS_PATTERNS: tuple[AxisPredicate, ...] = (
    (
        "negative-input",
        (
            re.compile(r"\bnegative (?:number|input|value|case|argument|parameter)s?\b", re.IGNORECASE),
            re.compile(r"\bless than zero\b|\bbelow zero\b|[?&]n=-|\bn\s*<\s*0\b", re.IGNORECASE),
        ),
    ),
    (
        "missing-input",
        (
            re.compile(r"\bmissing (?:parameter|input|field|argument|file|value)s?\b", re.IGNORECASE),
            re.compile(r"\bnot provided\b|\bomitted\b|\babsent\b|\bwithout (?:a |the )?(?:parameter|input|field)\b", re.IGNORECASE),
        ),
    ),
    (
        "invalid-input",
        (
            re.compile(r"\binvalid (?:input|value|argument|parameter|request|format)\b", re.IGNORECASE),
            re.compile(r"\bnot an? (?:integer|number|valid|supported)\b|\bmalformed\b", re.IGNORECASE),
        ),
    ),
    (
        "error-status",
        (
            re.compile(r"\b(?:400|401|403|404|409|422|500)\b", re.IGNORECASE),
            re.compile(r"\bstatus(?: code)?\b|\bbad request\b|\bnot found\b|\bunauthorized\b", re.IGNORECASE),
        ),
    ),
    (
        "exact-output",
        (
            re.compile(r"\bexact(?:ly)?\b|\bmust equal\b|\bexpected output\b|\bright output\b", re.IGNORECASE),
            re.compile(r"\bcontent(?:s)?\b|\bformat\b|\bschema\b|\bjson\b", re.IGNORECASE),
        ),
    ),
    (
        "service-state",
        (
            re.compile(r"\bservice\b|\bserver\b|\bendpoint\b|\brunning\b|\blisten(?:ing)?\b|\bport\b", re.IGNORECASE),
        ),
    ),
    (
        "archive-encryption",
        (
            re.compile(r"\barchive\b|\btar\b|\bgzip\b|\bzip\b", re.IGNORECASE),
            re.compile(r"\bencrypt(?:ed|ion)?\b|\bdecrypt(?:ed|ion)?\b|\bgpg\b|\bopenssl\b", re.IGNORECASE),
        ),
    ),
    (
        "revert-roundtrip",
        (
            re.compile(r"\brevert\b|\bround[- ]?trip\b|\bidempotent\b|\bcleanup\b|\brestore\b", re.IGNORECASE),
        ),
    ),
    (
        "numeric-quality",
        (
            re.compile(r"\baccuracy\b|\btolerance\b|\bprecision\b|\bscore\b|\bpeak\b|\bquality\b", re.IGNORECASE),
        ),
    ),
)


_AXIS_COVERAGE_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "negative-input": (
        re.compile(r"\bnegative\b|\bless than zero\b|\bbelow zero\b|[?&][A-Za-z0-9_]*=-\d|\b-\d+\b"),
    ),
    "missing-input": (
        re.compile(r"\bmissing\b|\bnot provided\b|\bomitted\b|\babsent\b|\bwithout\b|\b400\b"),
    ),
    "invalid-input": (
        re.compile(r"\binvalid\b|\bnon[- ]?integer\b|\bnot an? (?:integer|number)\b|\bmalformed\b|\b400\b"),
    ),
    "error-status": (
        re.compile(r"\b(?:400|401|403|404|409|422|500)\b|\bstatus\b|\bbad request\b|\bnot found\b"),
    ),
    "exact-output": (
        re.compile(r"\bcmp\b|\bdiff\b|\bgrep\b|\bjq\b|\bassert\b|\bexact\b|\bcontent\b|\bjson\b|\boutput\b"),
    ),
    "service-state": (
        re.compile(r"\bcurl\b|\bwget\b|\bnc\b|\bss\b|\blsof\b|\blocalhost\b|\bhttp\b|\bport\b|\bendpoint\b"),
    ),
    "archive-encryption": (
        re.compile(r"\btar\b|\bgzip\b|\bzip\b|\bgpg\b|\bopenssl\b|\bdecrypt\b|\bencrypt\b"),
    ),
    "revert-roundtrip": (
        re.compile(r"\brevert\b|\bround[- ]?trip\b|\bidempotent\b|\bcleanup\b|\brestore\b|\bdiff\b"),
    ),
    "numeric-quality": (
        re.compile(r"\baccuracy\b|\btolerance\b|\bprecision\b|\bscore\b|\bpeak\b|\bassert\b"),
    ),
}


_NATIVE_VERIFIER_PATTERN = re.compile(
    r"\b(pytest|unittest|go test|npm test|yarn test|pnpm test|jest|vitest|mocha|tox|cargo test|mvn test|gradle test)\b",
    re.IGNORECASE,
)

_STRICT_BLOCKING_AXES = {
    "negative-input",
    "missing-input",
    "invalid-input",
    "archive-encryption",
    "revert-roundtrip",
}

_NATIVE_CONDITIONAL_AXES = {
    "error-status",
    "exact-output",
    "service-state",
    "numeric-quality",
}

_VISIBLE_AXIS_STOPWORDS = {
    "about",
    "after",
    "against",
    "also",
    "and",
    "any",
    "are",
    "before",
    "both",
    "can",
    "case",
    "cases",
    "change",
    "code",
    "current",
    "does",
    "each",
    "expected",
    "from",
    "has",
    "have",
    "implementation",
    "into",
    "issue",
    "make",
    "must",
    "need",
    "needs",
    "new",
    "not",
    "only",
    "path",
    "paths",
    "preserve",
    "public",
    "return",
    "returns",
    "same",
    "should",
    "source",
    "support",
    "supports",
    "test",
    "tests",
    "that",
    "the",
    "then",
    "this",
    "through",
    "use",
    "used",
    "using",
    "value",
    "values",
    "when",
    "where",
    "with",
    "without",
}

_VISIBLE_AXIS_MARKER_RE = re.compile(
    r"\b("
    r"must|should|need|needs|required|support|supports|handle|handles|allow|allows|"
    r"preserve|return|returns|render|renders|include|includes|exclude|excludes|"
    r"when|if|both|all|each|every|fallback|default|error|warning|status|"
    r"config|option|flag|schema|api|method|field|property|route|endpoint"
    r")\b",
    re.IGNORECASE,
)

_VISIBLE_AXIS_TEMPLATE_HEADINGS = {
    "acceptance criteria",
    "actual behavior",
    "actual behaviour",
    "additional context",
    "bug report",
    "bug description",
    "component name",
    "current behavior",
    "current behaviour",
    "current limitations",
    "description",
    "expected behavior",
    "expected behaviour",
    "issue description",
    "issue type",
    "labels",
    "os / environment",
    "problem / opportunity",
    "proposed changes",
    "requirements",
    "reproduction",
    "reproduction steps",
    "steps to reproduce",
    "summary",
    "title",
    "type",
}

_VISIBLE_AXIS_TEMPLATE_CONFIRMATION_RE = re.compile(
    r"^(?:"
    r"i confirm that\b|"
    r"i have searched\b|"
    r"i searched\b|"
    r"i am using\b|"
    r"i have read\b|"
    r"this is not a duplicate\b"
    r")",
    re.IGNORECASE,
)

_VISIBLE_AXIS_SPECIFIC_RE = re.compile(
    r"`[^`]{2,90}`|'[^'\n]{2,90}'|\"[^\"\n]{2,90}\"|"
    r"\b[A-Za-z_$][A-Za-z0-9_$]*(?:\.[A-Za-z_$][A-Za-z0-9_$]*)+\b|"
    r"\b(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\b|"
    r"\b[A-Za-z][A-Za-z0-9]*(?:[A-Z][A-Za-z0-9]+)+\b|"
    r"\b[A-Za-z][A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)+\b|"
    r"\b\d+(?:\.\d+)?\s*(?:ms|milliseconds?|s|sec|seconds?|minutes?|hours?|px|%)?\b",
    re.IGNORECASE,
)


@dataclass
class StateConditionedEvidenceLedger:
    facts: list[str] = field(default_factory=list)
    inferences: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    open_axes: list[str] = field(default_factory=list)
    visible_axes: list[dict[str, Any]] = field(default_factory=list)
    covered_visible_axes: list[str] = field(default_factory=list)
    open_visible_axes: list[str] = field(default_factory=list)
    finalization_block: bool = False
    block_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "facts": list(self.facts),
            "inferences": list(self.inferences),
            "assumptions": list(self.assumptions),
            "open_axes": list(self.open_axes),
            "visible_axes": list(self.visible_axes),
            "covered_visible_axes": list(self.covered_visible_axes),
            "open_visible_axes": list(self.open_visible_axes),
            "finalization_block": bool(self.finalization_block),
            "block_reason": self.block_reason,
        }


def issue_axis_tags(task: str) -> list[str]:
    text = str(task or "")
    tags: list[str] = []
    for tag, patterns in _ISSUE_AXIS_PATTERNS:
        if any(pattern.search(text) for pattern in patterns):
            tags.append(tag)
    return tags


def evidence_axis_tags(command_results: list[dict[str, Any]]) -> list[str]:
    covered: set[str] = set()
    for result in command_results:
        text = f"{result.get('command') or ''}\n{result.get('output') or result.get('raw_output') or ''}"
        for tag, patterns in _AXIS_COVERAGE_PATTERNS.items():
            if any(pattern.search(text) for pattern in patterns):
                covered.add(tag)
    return sorted(covered)


def command_looks_native(command: str) -> bool:
    return bool(_NATIVE_VERIFIER_PATTERN.search(str(command or "")))


def _extract_tag_block(text: str, tag: str) -> list[str]:
    return [
        match.group(1)
        for match in re.finditer(
            rf"<{tag}>\s*(.*?)\s*</{tag}>",
            str(text or ""),
            flags=re.IGNORECASE | re.DOTALL,
        )
    ]


def _visible_axis_source_blocks(task: str) -> list[str]:
    text = str(task or "")
    blocks: list[str] = []
    for tag in (
        "public_requirements",
        "requirements",
        "public_interface",
        "expected_public_interface",
        "interface_note",
    ):
        blocks.extend(_extract_tag_block(text, tag))
    if blocks:
        return blocks
    return [text]


def _strip_axis_markup(line: str) -> str:
    cleaned = re.sub(r"</?[A-Za-z_][A-Za-z0-9_:-]*>", " ", str(line or ""))
    cleaned = re.sub(r"\*\*([^*\n]{1,90})\*\*", r"\1", cleaned)
    cleaned = re.sub(r"^\s*(?:[-*+]\s+|\d+[.)]\s+|\[[ xX]\]\s*)", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t-:;")
    return cleaned


def _normalize_visible_axis_phrase(line: str) -> str:
    cleaned = _strip_axis_markup(line)
    cleaned = re.sub(r"^\s{0,3}#{1,6}\s*", "", cleaned).strip(" \t-:;")
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if lowered in _VISIBLE_AXIS_TEMPLATE_HEADINGS:
        return ""
    if _VISIBLE_AXIS_TEMPLATE_CONFIRMATION_RE.search(cleaned):
        return ""
    heading_match = re.match(r"^([A-Za-z][A-Za-z0-9 /_-]{1,60})\s*:\s*(.+)$", cleaned)
    if heading_match and heading_match.group(1).strip().lower() in _VISIBLE_AXIS_TEMPLATE_HEADINGS:
        if heading_match.group(1).strip().lower() in {"labels", "type", "issue type", "component name", "os / environment"}:
            return ""
        tail = _strip_axis_markup(heading_match.group(2))
        if not tail or _VISIBLE_AXIS_TEMPLATE_CONFIRMATION_RE.search(tail):
            return ""
        return tail
    return cleaned


def _split_visible_axis_phrases(task: str) -> list[str]:
    phrases: list[str] = []
    for block in _visible_axis_source_blocks(task):
        for raw_line in str(block or "").splitlines():
            line = _normalize_visible_axis_phrase(raw_line)
            if not line or len(line) < 10:
                continue
            lowered = line.lower()
            if lowered in {"requirements", "expected public interfaces", "expected public interface"}:
                continue
            if len(line) > 220:
                parts = re.split(r"(?<=[.;])\s+|\s+\b(?:and|also)\b\s+(?=(?:must|should|when|if|support|handle|return|render)\b)", line)
            else:
                parts = [line]
            for part in parts:
                part = _normalize_visible_axis_phrase(part)
                if len(part) < 10:
                    continue
                if _VISIBLE_AXIS_MARKER_RE.search(part) or _VISIBLE_AXIS_SPECIFIC_RE.search(part):
                    phrases.append(part)
    return _dedupe_texts(phrases, max_items=12)


def _dedupe_texts(items: list[str], *, max_items: int) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        normalized = re.sub(r"\s+", " ", str(item or "")).strip()
        key = normalized.lower()
        if not normalized or key in seen:
            continue
        seen.add(key)
        out.append(normalized)
        if len(out) >= max_items:
            break
    return out


def _split_identifier_parts(token: str) -> list[str]:
    pieces: list[str] = []
    for part in re.split(r"[^A-Za-z0-9]+", str(token or "")):
        if not part:
            continue
        part = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", part)
        part = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", part)
        pieces.extend(p.lower() for p in part.split())
    return [p for p in pieces if len(p) >= 3 and p not in _VISIBLE_AXIS_STOPWORDS]


def _visible_axis_tokens(phrase: str) -> list[str]:
    tokens: list[str] = []
    phrase = str(phrase or "")
    for match in re.finditer(r"`([^`]{2,90})`|'([^'\n]{2,90})'|\"([^\"\n]{2,90})\"", phrase):
        literal = next((group for group in match.groups() if group), "").strip()
        if literal:
            tokens.append(literal.lower())
            tokens.extend(_split_identifier_parts(literal))
    for match in re.finditer(
        r"\b[A-Za-z_$][A-Za-z0-9_$]*(?:\.[A-Za-z_$][A-Za-z0-9_$]*)+\b|"
        r"\b(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\b|"
        r"\b[A-Za-z][A-Za-z0-9]*(?:[A-Z][A-Za-z0-9]+)+\b|"
        r"\b[A-Za-z][A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)+\b",
        phrase,
    ):
        token = match.group(0).strip("`'\"()[]{}<>,;:")
        if token:
            tokens.append(token.lower())
            tokens.extend(_split_identifier_parts(token))
    for match in re.finditer(r"\b\d+(?:\.\d+)?\s*(?:ms|milliseconds?|s|sec|seconds?|minutes?|hours?|px|%)?\b", phrase, re.IGNORECASE):
        value = re.sub(r"\s+", " ", match.group(0).lower()).strip()
        if value:
            tokens.append(value)
        number_match = re.match(r"\d+(?:\.\d+)?", value)
        if number_match:
            number = number_match.group(0)
            tokens.append(number)
            if re.search(r"\b(?:s|sec|seconds?)\b", value):
                try:
                    tokens.append(str(int(float(number) * 1000)))
                except ValueError:
                    pass
    for token in re.findall(r"\b[A-Za-z][A-Za-z0-9_]{3,}\b", phrase):
        lowered = token.lower()
        if lowered not in _VISIBLE_AXIS_STOPWORDS:
            tokens.append(lowered)
    return _dedupe_texts(tokens, max_items=10)


def visible_issue_axis_specs(task: str, *, max_axes: int = 8) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for phrase in _split_visible_axis_phrases(task):
        tokens = _visible_axis_tokens(phrase)
        if not tokens:
            continue
        # Single generic prose axes are noisy. Keep only phrases with a concrete
        # token/code/literal witness or multiple distinctive words.
        concrete = bool(_VISIBLE_AXIS_SPECIFIC_RE.search(phrase)) or len(tokens) >= 2
        if not concrete:
            continue
        specs.append({"label": phrase, "tokens": tokens[:8]})
    return specs[:max_axes]


def _token_in_text(token: str, text_l: str, token_set: set[str]) -> bool:
    token_l = str(token or "").lower().strip()
    if not token_l:
        return False
    if token_l in text_l:
        return True
    parts = _split_identifier_parts(token_l)
    return bool(parts) and all(part in token_set for part in parts[:3])


def _visible_axis_is_covered(axis: dict[str, Any], evidence_text_l: str, evidence_tokens: set[str]) -> bool:
    tokens = [str(token).strip().lower() for token in (axis.get("tokens") or []) if str(token).strip()]
    if not tokens:
        return False
    code_like_hits = [
        token
        for token in tokens
        if any(marker in token for marker in (".", "/", "_", "-", " "))
        and _token_in_text(token, evidence_text_l, evidence_tokens)
    ]
    if code_like_hits:
        return True
    word_hits = [token for token in tokens if _token_in_text(token, evidence_text_l, evidence_tokens)]
    required = 1 if len(tokens) <= 2 else 2
    return len(set(word_hits)) >= required


def _command_is_broad_native_success(command: str, native_checker: Callable[[str], bool]) -> bool:
    command_l = str(command or "").lower()
    if not native_checker(command):
        return False
    if "go test" in command_l:
        return "./..." in command_l or " -run " not in f" {command_l} "
    if any(token in command_l for token in ("jest", "mocha", "vitest", "npm test", "yarn test", "pnpm test")):
        if " -- " in command_l and command_l.split(" -- ", 1)[1].strip():
            return False
        return not any(flag in command_l for flag in (" -t ", " --testnamepattern", " --grep ", ".test."))
    if "pytest" in command_l:
        return "::" not in command_l and not re.search(r"(^|\s)-k(\s|=)", command_l)
    return False


def build_state_conditioned_evidence_ledger(
    *,
    task: str,
    submission: str,
    changed_source_files: list[str],
    command_results: list[dict[str, Any]],
    strong_successes: list[dict[str, Any]],
    is_native_verification: Callable[[str], bool] | None = None,
    require_visible_axis_coverage: bool = False,
) -> StateConditionedEvidenceLedger:
    ledger = StateConditionedEvidenceLedger()
    task_axes = issue_axis_tags(task)
    successful_axis_coverage = evidence_axis_tags(strong_successes)
    all_axis_coverage = evidence_axis_tags(command_results)
    native_checker = is_native_verification or command_looks_native
    native_successes = [
        result for result in strong_successes if native_checker(str(result.get("command") or ""))
    ]

    if changed_source_files:
        ledger.facts.append("changed_source_files=" + ",".join(changed_source_files[:8]))
    else:
        ledger.facts.append("changed_source_files=<none>")
    ledger.facts.append(f"strong_success_count={len(strong_successes)}")
    if task_axes:
        ledger.facts.append("issue_axes=" + ",".join(task_axes))
    if successful_axis_coverage:
        ledger.facts.append("verified_axes=" + ",".join(successful_axis_coverage))

    if strong_successes and not native_successes:
        ledger.inferences.append("final proof is ad hoc rather than repository-native")
    if len(changed_source_files) >= 4 and not native_successes:
        ledger.open_axes.append("multi-owner-native-coverage")
        ledger.assumptions.append("ad hoc proof covers a multi-owner source diff")

    uncovered_task_axes = [axis for axis in task_axes if axis not in successful_axis_coverage]
    if uncovered_task_axes:
        ledger.open_axes.extend(uncovered_task_axes)
        if all_axis_coverage:
            ledger.inferences.append(
                "some axes were observed outside the final strong verifier: " + ",".join(all_axis_coverage)
            )
        ledger.assumptions.append(
            "submitted verifier covers issue axis without directly exercising "
            + ",".join(uncovered_task_axes)
        )

    if "diff --git" not in str(submission or ""):
        ledger.open_axes.append("source-diff-identity")
        ledger.assumptions.append("submission is a source patch without diff identity evidence")

    if require_visible_axis_coverage and changed_source_files:
        visible_axes = visible_issue_axis_specs(task)
        ledger.visible_axes = visible_axes
        if len(visible_axes) >= 2:
            success_text = "\n".join(
                f"{result.get('command') or ''}\n{result.get('output') or result.get('raw_output') or ''}"
                for result in strong_successes
            )
            evidence_text_l = f"{submission}\n{success_text}".lower()
            evidence_tokens = set(re.findall(r"[a-z0-9_]{3,}", evidence_text_l))
            broad_native_success = any(
                _command_is_broad_native_success(str(result.get("command") or ""), native_checker)
                for result in strong_successes
            )
            covered_axes = [
                str(axis.get("label") or "")
                for axis in visible_axes
                if _visible_axis_is_covered(axis, evidence_text_l, evidence_tokens)
            ]
            if broad_native_success:
                covered_axes = [str(axis.get("label") or "") for axis in visible_axes]
            covered_axis_keys = {axis.lower() for axis in covered_axes}
            open_visible_axes = [
                str(axis.get("label") or "")
                for axis in visible_axes
                if str(axis.get("label") or "").lower() not in covered_axis_keys
            ]
            required_visible_axes = 2 if len(visible_axes) <= 4 else 3
            if len(covered_axes) < required_visible_axes:
                ledger.open_visible_axes = open_visible_axes[:6]
                ledger.open_axes.append("visible-issue-axis-coverage")
                ledger.assumptions.append(
                    "final patch/verification covers "
                    + str(len(covered_axes))
                    + "/"
                    + str(len(visible_axes))
                    + " visible issue axes"
                )
            ledger.covered_visible_axes = covered_axes[:6]

    blocking_axes = [
        axis
        for axis in ledger.open_axes
        if axis in _STRICT_BLOCKING_AXES
        or axis == "source-diff-identity"
        or axis == "multi-owner-native-coverage"
        or axis == "visible-issue-axis-coverage"
        or (axis in _NATIVE_CONDITIONAL_AXES and not native_successes)
    ]
    if blocking_axes:
        ledger.finalization_block = True
        ledger.block_reason = "unresolved_state_axes:" + ",".join(blocking_axes)
    return ledger


def format_state_conditioned_feedback(ledger: StateConditionedEvidenceLedger) -> str:
    axes = ", ".join(ledger.open_axes) if ledger.open_axes else "<none>"
    facts = "\n".join(f"- {item}" for item in ledger.facts[:8]) or "- <none>"
    inferences = "\n".join(f"- {item}" for item in ledger.inferences[:6]) or "- <none>"
    assumptions = "\n".join(f"- {item}" for item in ledger.assumptions[:6]) or "- <none>"
    visible_axes = "\n".join(f"- {item}" for item in ledger.open_visible_axes[:6]) or "- <none>"
    return (
        "STATE_CONDITIONED_EVIDENCE_GAP:\n"
        f"- Rejected because the trajectory state still has unresolved acceptance axis/axes: {axes}.\n"
        "OPEN_VISIBLE_ISSUE_AXES:\n"
        f"{visible_axes}\n"
        "FACTS:\n"
        f"{facts}\n"
        "INFERENCES:\n"
        f"{inferences}\n"
        "ASSUMPTIONS_NOT_FACTS:\n"
        f"{assumptions}\n"
        "NEXT_ACTION:\n"
        "- Run one focused native or assertion-level check that directly exercises the unresolved axis, "
        "or make the smallest source correction that removes the assumption, then submit the same final source diff."
    )
