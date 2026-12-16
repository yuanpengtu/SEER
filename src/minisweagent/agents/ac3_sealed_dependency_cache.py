"""Fail-closed write detection for dependency caches used as offline evidence.

AC3 may inspect an already-populated package cache to learn the ABI that is
actually available in an isolated evaluation container.  That cache is an
oracle, not part of the repository: changing it can make a local compile pass
without producing a patch that works in a clean checkout.  This module keeps
the policy independent from the agent so producer tests and artifact auditing
can share one deterministic decision.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SEALED_DEPENDENCY_CACHE_VERSION = "sealed_dependency_cache_v3"

_CACHE_SURFACES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "go-module-cache",
        re.compile(
            r"(?:\$\{?GOMODCACHE\}?|\$\(\s*go\s+env\s+GOMODCACHE\s*\)|"
            r"\$\(\s*go\s+env\s+GOPATH\s*\)/pkg/mod|"
            r"/(?:go|home/[^/]+/go|root/go)/pkg/mod)(?:/|\b)",
            re.I,
        ),
    ),
    (
        "cargo-registry-cache",
        re.compile(
            r"(?:\$\{?CARGO_HOME\}?|~|/(?:root|home/[^/]+)/\.cargo)/"
            r"(?:registry|git)(?:/|\b)",
            re.I,
        ),
    ),
    (
        "python-install-cache",
        re.compile(
            r"/(?:usr|usr/local|opt|root/\.local|home/[^/]+/\.local|"
            r"[^\s;|]+/(?:\.venv|venv))/[^\s;|]*/(?:site|dist)-packages(?:/|\b)",
            re.I,
        ),
    ),
    (
        "node-package-cache",
        re.compile(
            r"(?:\$\{?(?:NPM_CONFIG_CACHE|YARN_CACHE_FOLDER|PNPM_HOME)\}?|"
            r"/(?:root|home/[^/]+)/(?:\.npm|\.cache/yarn|\.local/share/pnpm)|"
            r"/(?:root|home/[^/]+)/\.cache/pnpm)(?:/|\b)",
            re.I,
        ),
    ),
)

_DIRECT_MUTATOR_COMMAND_RE = re.compile(
    r"(?:^|[;&|\n]\s*)(?:(?:sudo|command|env)\s+)*(?:"
    r"chmod|chown|chgrp|rm|rmdir|mv|truncate|touch|mkdir|ln|dd|tee)\b[^;&|\n]*",
    re.I,
)
_COPY_MUTATOR_RE = re.compile(
    r"(?:^|[;&|\n]\s*)(?:(?:sudo|command|env)\s+)*(?:cp|install|rsync)\b(?P<args>[^;&|\n]*)",
    re.I,
)
_IN_PLACE_MUTATOR_RE = re.compile(
    r"(?:^|[;&|\n]\s*)(?:(?:sudo|command|env)\s+)*(?:sed|perl)\b"
    r"(?=[^\n;&|]*\s-[^\s;&|]*i[^\s;&|]*(?:\s|$))[^\n;&|]*",
    re.I,
)
_SCRIPT_MUTATOR_RE = re.compile(
    r"\b(?:write_text|write_bytes|open\s*\([^\n]{0,160}[,'\"]\s*[wax+]"
    r"|unlink|rmtree|remove|rename|replace|chmod|chown|mkdir|makedirs)\b",
    re.I,
)
_SCRIPT_INTERPRETER_RE = re.compile(
    r"(?:^|[;&|\n]\s*)(?:\S*/)?(?:python(?:\d+(?:\.\d+)*)?|node|ruby)\b",
    re.I,
)
_REDIRECT_RE = re.compile(r"(?<!<)(?:>>?|[0-9]+>>?)\s*[^\n;&|]*")
_CACHE_REMAP_RE = re.compile(
    r"(?:^|[;&|\n]\s*)go\s+env\s+-w\s+(?:GOMODCACHE|GOPATH)\s*="
    r"|(?:^|[;&|\n]\s*)(?:npm\s+config\s+set\s+cache|"
    r"yarn\s+config\s+set\s+cache-folder)",
    re.I,
)
_HEREDOC_TOKEN_RE = re.compile(r"<<-?\s*['\"]?(?P<tag>[A-Za-z_][A-Za-z0-9_]{0,63})['\"]?")


@dataclass(frozen=True)
class SealedDependencyCacheDecision:
    blocked: bool
    semantics_version: str
    surface: str
    reason: str


def _cache_surface(value: str) -> str:
    for name, pattern in _CACHE_SURFACES:
        if pattern.search(value):
            return name
    return ""


def _copy_destination_cache_surface(command: str) -> str:
    """Return a cache destination for copy-like tools, not a cache source."""

    for match in _COPY_MUTATOR_RE.finditer(command):
        # The final shell word is the destination for the admitted simple
        # forms.  Complex/subshell text remains visible as one joined suffix,
        # which is enough for the explicit cache markers above.
        destination = match.group("args").strip().split()[-1:] or [""]
        surface = _cache_surface(destination[0])
        if surface:
            return surface
    return ""


def _matched_mutator_cache_surface(command: str, pattern: re.Pattern[str]) -> str:
    """Return a cache surface only when it occurs in the mutator command.

    A compound action may legitimately edit repository source and then inspect
    an immutable cache.  Global token co-occurrence would reject that safe
    shape, so direct and in-place mutators are bound to their own shell unit.
    """

    for match in pattern.finditer(command):
        if surface := _cache_surface(match.group(0)):
            return surface
    return ""


def _script_regions(command: str) -> tuple[str, ...]:
    """Project interpreter invocations onto their own line or heredoc body."""

    lines = command.splitlines()
    regions: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if not _SCRIPT_INTERPRETER_RE.search(line):
            index += 1
            continue
        token = _HEREDOC_TOKEN_RE.search(line)
        if token is None:
            regions.append(line)
            index += 1
            continue
        tag = token.group("tag")
        end = index + 1
        while end < len(lines) and lines[end].strip() != tag:
            end += 1
        if end >= len(lines):
            # An unterminated script is opaque. Preserve the conservative
            # legacy behavior by considering the remaining command together.
            regions.append("\n".join(lines[index:]))
            break
        regions.append("\n".join(lines[index : end + 1]))
        index = end + 1
    return tuple(regions)


def _script_mutator_cache_surface(command: str) -> str:
    """Return a cache surface written by an interpreter region, if any."""

    for region in _script_regions(command):
        if _SCRIPT_MUTATOR_RE.search(region):
            if surface := _cache_surface(region):
                return surface
    return ""


def evaluate_sealed_dependency_cache_command(command: str) -> SealedDependencyCacheDecision:
    """Reject commands that can mutate an external dependency-cache surface.

    Repository-local ``vendor`` and ``node_modules`` paths are deliberately
    absent from the surface vocabulary.  Reading, grepping, listing, and
    compiling against a cache remain allowed.
    """

    text = str(command or "")
    surface = _cache_surface(text)
    if not surface and re.search(r"\bgo\s+(?:clean\b[^\n;&|]*-modcache|env\b[^\n;&|]*GOMODCACHE)", text, re.I):
        surface = "go-module-cache"
    if not surface:
        return SealedDependencyCacheDecision(
            blocked=False,
            semantics_version=SEALED_DEPENDENCY_CACHE_VERSION,
            surface="",
            reason="no-external-cache-surface",
        )

    copy_destination_surface = _copy_destination_cache_surface(text)
    in_place_surface = _matched_mutator_cache_surface(text, _IN_PLACE_MUTATOR_RE)
    direct_mutator_surface = _matched_mutator_cache_surface(text, _DIRECT_MUTATOR_COMMAND_RE)
    script_mutator_surface = _script_mutator_cache_surface(text)
    if _CACHE_REMAP_RE.search(text):
        reason = "dependency-cache-remap"
    elif re.search(r"(?:^|[;&|\n]\s*)go\s+clean\b[^\n;&|]*\s-modcache\b", text, re.I):
        reason = "dependency-cache-delete"
    elif in_place_surface:
        surface = in_place_surface
        reason = "in-place-cache-mutation"
    elif direct_mutator_surface:
        surface = direct_mutator_surface
        reason = "external-cache-mutation"
    elif copy_destination_surface:
        surface = copy_destination_surface
        reason = "external-cache-mutation"
    elif script_mutator_surface:
        surface = script_mutator_surface
        reason = "scripted-cache-mutation"
    else:
        # A redirect is blocked only when its destination text contains the
        # cache marker.  Thus ``grep $GOMODCACHE/... > /tmp/report`` remains a
        # valid read-only diagnostic.
        reason = ""
        for redirect in _REDIRECT_RE.finditer(text):
            if _cache_surface(redirect.group(0)):
                reason = "redirect-into-cache"
                break

    return SealedDependencyCacheDecision(
        blocked=bool(reason),
        semantics_version=SEALED_DEPENDENCY_CACHE_VERSION,
        surface=surface if reason else "",
        reason=reason or "read-only-cache-access",
    )


def sealed_dependency_cache_veto_output(decision: SealedDependencyCacheDecision) -> str:
    """Return the stable observation emitted for a blocked command."""

    if not decision.blocked:
        return ""
    return (
        f"MSWEA_AC3_SEALED_DEPENDENCY_CACHE_VETO:{decision.reason}\n"
        f"The {decision.surface} is immutable environment evidence. Edit the repository declaration/source "
        "and verify in a clean dependency resolution; do not patch, chmod, replace, or delete cached packages."
    )


__all__ = [
    "SEALED_DEPENDENCY_CACHE_VERSION",
    "SealedDependencyCacheDecision",
    "evaluate_sealed_dependency_cache_command",
    "sealed_dependency_cache_veto_output",
]
