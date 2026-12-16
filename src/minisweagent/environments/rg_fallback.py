import hashlib
import re
import secrets

_COMMAND_USES_RG_PATTERN = re.compile(r"(?:^|[\s;&|()])rg(?=(?:\s|$))")
_MISSING_RG_PATTERN = re.compile(r"(?:^|\n).*\brg:\s+(?:command not found|not found)\b", re.IGNORECASE)

_RG_FALLBACK_PYTHON = """\
import fnmatch
import os
import re
import sys

_SKIP_DIRS = {".git", ".hg", ".svn", "__pycache__"}


def _normalize_path(path):
    normalized = path.replace(os.sep, "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized or "."


def _iter_files(paths):
    targets = paths or ["."]
    for target in targets:
        if os.path.isfile(target):
            yield target
            continue
        if not os.path.isdir(target):
            continue
        for root, dirs, files in os.walk(target):
            dirs[:] = [name for name in dirs if name not in _SKIP_DIRS]
            for filename in files:
                yield os.path.join(root, filename)


def _matches_globs(path, globs):
    if not globs:
        return True
    normalized = _normalize_path(path)
    basename = os.path.basename(normalized)
    return any(fnmatch.fnmatch(normalized, glob) or fnmatch.fnmatch(basename, glob) for glob in globs)


def _read_text_lines(path):
    try:
        with open(path, "rb") as handle:
            payload = handle.read()
    except OSError:
        return None
    if b"\\0" in payload:
        return None
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError:
        text = payload.decode("utf-8", errors="replace")
    return text.splitlines()


def _parse_args(argv):
    files_only = False
    ignore_case = False
    fixed_strings = False
    smart_case = False
    globs = []
    paths = []
    pattern = None
    unsupported = []
    index = 0
    while index < len(argv):
        arg = argv[index]
        if arg == "--files":
            files_only = True
        elif arg in ("-n", "--line-number", "--no-heading", "--color", "--color=never", "--hidden"):
            pass
        elif arg in ("-S", "--smart-case"):
            smart_case = True
        elif arg in ("-i", "--ignore-case"):
            ignore_case = True
        elif arg in ("-F", "--fixed-strings"):
            fixed_strings = True
        elif arg in ("-g", "--glob"):
            index += 1
            if index >= len(argv):
                print("rg fallback: missing value for -g/--glob", file=sys.stderr)
                return 2, None
            globs.append(argv[index])
        elif arg.startswith("-g") and arg != "-g":
            globs.append(arg[2:])
        elif arg == "-e":
            index += 1
            if index >= len(argv):
                print("rg fallback: missing value for -e", file=sys.stderr)
                return 2, None
            if pattern is None:
                pattern = argv[index]
            else:
                unsupported.append(arg)
        elif arg.startswith("-"):
            unsupported.append(arg)
        elif files_only:
            paths.append(arg)
        elif pattern is None:
            pattern = arg
        else:
            paths.append(arg)
        index += 1
    if unsupported:
        print("rg fallback does not support options: " + " ".join(unsupported), file=sys.stderr)
        return 2, None
    return 0, {
        "files_only": files_only,
        "ignore_case": ignore_case,
        "fixed_strings": fixed_strings,
        "smart_case": smart_case,
        "globs": globs,
        "paths": paths,
        "pattern": pattern,
    }


def main(argv):
    status, parsed = _parse_args(argv)
    if status:
        return status
    assert parsed is not None
    candidate_files = sorted(
        {_normalize_path(path) for path in _iter_files(parsed["paths"]) if _matches_globs(path, parsed["globs"])}
    )
    if parsed["files_only"]:
        for path in candidate_files:
            print(path)
        return 0
    pattern = parsed["pattern"]
    if pattern is None:
        print("rg fallback: missing search pattern", file=sys.stderr)
        return 2
    ignore_case = parsed["ignore_case"]
    if parsed["smart_case"] and not ignore_case and pattern.lower() == pattern:
        ignore_case = True
    if parsed["fixed_strings"]:
        needle = pattern.lower() if ignore_case else pattern

        def matches(line):
            haystack = line.lower() if ignore_case else line
            return needle in haystack

    else:
        flags = re.IGNORECASE if ignore_case else 0
        try:
            regex = re.compile(pattern, flags)
        except re.error as exc:
            print(f"rg fallback regex error: {exc}", file=sys.stderr)
            return 2

        def matches(line):
            return bool(regex.search(line))

    matched_any = False
    for path in candidate_files:
        lines = _read_text_lines(path)
        if lines is None:
            continue
        for line_number, line in enumerate(lines, start=1):
            if matches(line):
                matched_any = True
                print(f"{path}:{line_number}:{line}")
    return 0 if matched_any else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
"""

_RG_RECEIPT_NONCE_PLACEHOLDER = "__MSWEA_RG_RECEIPT_NONCE__"
_RG_RECEIPT_RE = re.compile(
    r"(?:^|\n)MSWEA_RG_RECEIPT_V1:"
    r"(?P<nonce>[0-9a-f]{32}):(?P<backend>native|python3|python|unavailable):(?P<returncode>-?\d+)(?=\n|$)"
)

_RG_FALLBACK_SHELL_TEMPLATE = f"""\
# mswea-rg-fallback
exec 9>&2
mswea_rg_receipt_nonce="{_RG_RECEIPT_NONCE_PLACEHOLDER}"
mswea_rg_native="$(type -P rg 2>/dev/null || true)"
if [ -n "$mswea_rg_native" ]; then
  mswea_rg_backend="native"
elif command -v python3 >/dev/null 2>&1; then
  mswea_rg_backend="python3"
elif command -v python >/dev/null 2>&1; then
  mswea_rg_backend="python"
else
  mswea_rg_backend="unavailable"
fi
rg() {{
  local mswea_rg_rc=0
  if [ "$mswea_rg_backend" = "native" ]; then
    "$mswea_rg_native" "$@"
    mswea_rg_rc=$?
  elif [ "$mswea_rg_backend" = "python3" ] || [ "$mswea_rg_backend" = "python" ]; then
    "$mswea_rg_backend" - "$@" <<'PY'
{_RG_FALLBACK_PYTHON}PY
    mswea_rg_rc=$?
  else
    echo "rg fallback requires python3 or python" >&2
    mswea_rg_rc=127
  fi
  printf 'MSWEA_RG_RECEIPT_V1:%s:%s:%s\n' \
    "$mswea_rg_receipt_nonce" "$mswea_rg_backend" "$mswea_rg_rc" >&9
  return "$mswea_rg_rc"
}}
# Direct pipelines see the function in this shell. Exporting it and its sealed
# backend selection also closes the common nested bash search gap.
export mswea_rg_receipt_nonce mswea_rg_native mswea_rg_backend
export -f rg 2>/dev/null || true
"""

_RG_FALLBACK_SHELL = _RG_FALLBACK_SHELL_TEMPLATE.replace(
    _RG_RECEIPT_NONCE_PLACEHOLDER,
    "0" * 32,
)


def command_uses_rg(command: str) -> bool:
    return bool(_COMMAND_USES_RG_PATTERN.search(str(command or "")))


def missing_rg_in_output(output: dict | str | None) -> bool:
    if isinstance(output, dict):
        text = "\n".join(str(part or "") for part in (output.get("output"), output.get("exception_info")))
        if output.get("returncode") == 127 and not text.strip():
            # Shell redirection commonly suppresses the diagnostic while
            # preserving the POSIX command-not-found status.  The caller has
            # already proved that this command invokes ``rg``.
            return True
    else:
        text = str(output or "")
    return bool(_MISSING_RG_PATTERN.search(text))


def new_rg_receipt_nonce() -> str:
    """Return a host-created nonce which binds receipts to one execution."""

    return secrets.token_hex(16)


def wrap_command_with_rg_fallback(command: str, *, receipt_nonce: str = "") -> str:
    raw = str(command or "")
    if not raw.strip() or raw.lstrip().startswith("# mswea-rg-fallback"):
        return raw
    nonce = str(receipt_nonce or "0" * 32).casefold()
    if not re.fullmatch(r"[0-9a-f]{32}", nonce):
        raise ValueError("receipt_nonce must be exactly 32 lowercase hexadecimal characters")
    shell = _RG_FALLBACK_SHELL_TEMPLATE.replace(_RG_RECEIPT_NONCE_PLACEHOLDER, nonce)
    return f"{shell}\n{raw}"


def guard_command_with_rg_fallback(command: str, *, receipt_nonce: str = "") -> tuple[str, bool]:
    """Proactively make ``rg`` available and return an execution receipt bit.

    Failure-triggered fallback is unsound for shell pipelines: ``rg ... |
    head`` can report the downstream command's zero status while a missing
    ``rg`` diagnostic is redirected or mixed with unrelated stdout.  This
    guard is a semantic no-op whenever the environment already provides the
    real executable.
    """

    raw = str(command or "")
    if not command_uses_rg(raw):
        return raw, False
    return wrap_command_with_rg_fallback(raw, receipt_nonce=receipt_nonce), True


def extract_rg_receipts(output: dict, *, receipt_nonce: str) -> tuple[dict, tuple[dict[str, object], ...]]:
    """Validate, remove, and return guarded-search invocation receipts."""

    nonce = str(receipt_nonce or "").casefold()
    text = str(output.get("output") or "")
    receipts: list[dict[str, object]] = []
    spans: list[tuple[int, int]] = []
    for match in _RG_RECEIPT_RE.finditer(text):
        if match.group("nonce") != nonce:
            continue
        returncode = int(match.group("returncode"))
        backend = match.group("backend")
        marker = match.group(0).lstrip("\n")
        receipts.append(
            {
                "ordinal": len(receipts) + 1,
                "backend": backend,
                "tool_returncode": returncode,
                "outcome": (
                    "matched"
                    if returncode == 0
                    else "no-match"
                    if returncode == 1
                    else "interrupted-after-match"
                    if returncode == 141
                    else "unavailable"
                    if backend == "unavailable"
                    else "error"
                ),
                "receipt_sha256": hashlib.sha256(marker.encode("utf-8")).hexdigest(),
            }
        )
        spans.append(match.span())
    if spans:
        fragments: list[str] = []
        cursor = 0
        for start, end in spans:
            fragments.append(text[cursor:start])
            cursor = end
        fragments.append(text[cursor:])
        cleaned = "".join(fragments)
        if text.startswith("\n") is False and cleaned.startswith("\n"):
            cleaned = cleaned[1:]
        output = {**output, "output": cleaned}
    return output, tuple(receipts)
