"""CCR: Call-graph-grounded Completeness Repair.

Agents often fix the obvious local spot but miss non-local structure: other call sites of the
changed function, sibling/override implementations, where a value originates (data-flow), and
coordinated definitions.

CCR is a GENERATION-side repair step (not post-hoc selection): given a candidate patch,
1. statically extract the SYMBOLS it changed (enclosing def/class via AST of the changed lines),
2. find every related site in the repo — callers/references, sibling defs (same method name in
   other classes = overrides), and definitions of names the changed code uses,
3. present this call-graph/data-flow context to the agent and require it to verify the fix is
   COMPLETE across all those sites (update any that also need changing; do not special-case).

All static analysis runs in-container on the repo (grep + Python AST). Never reads
the hidden FAIL_TO_PASS/PASS_TO_PASS — it uses only the repo structure, which a developer has.
"""
from __future__ import annotations

import json
import re

from minisweagent.agents.bcs import _shq, _conda_prefix  # noqa: F401

# Runs in-container: given changed files + line ranges + the changed-line CONTENT, emit the
# relevant symbols (enclosing def/class, assignment targets, and key identifiers on changed
# lines) + their repo references (callers, sibling defs, attribute uses).
_ANALYZER = r'''
import ast, json, os, re, subprocess, sys
spec = json.loads(sys.argv[1])   # {file: {"lines":[...], "content":[changed +line strings]}}
REPO = os.environ.get("CCR_REPO_ROOT", "/testbed")

def detect_lang(spec):
    for path in spec:
        if path.endswith(".go"): return "go"
        if path.endswith((".js", ".jsx", ".mjs")): return "js"
        if path.endswith((".ts", ".tsx")): return "ts"
    return "python"

LANG = detect_lang(spec)
GREP_INCLUDES = {
    "python": "--include='*.py'",
    "go": "--include='*.go'",
    "js": "--include='*.js' --include='*.jsx' --include='*.mjs'",
    "ts": "--include='*.ts' --include='*.tsx' --include='*.js'",
}
TEST_EXCLUDE = {
    "python": r"/(tests?|testing)/|/test_|_test\.py",
    "go": r"_test\.go",
    "js": r"/(tests?|__tests__|testing)/|\.test\.|\.spec\.",
    "ts": r"/(tests?|__tests__|testing)/|\.test\.|\.spec\.",
}
RESERVED = {
    "python": {"self", "cls", "return", "None", "True", "False"},
    "go": {"func", "return", "nil", "err", "true", "false", "var", "const", "type", "interface", "struct", "package", "import"},
    "js": {"function", "return", "null", "undefined", "true", "false", "var", "let", "const", "class", "this", "export", "import", "default", "require"},
    "ts": {"function", "return", "null", "undefined", "true", "false", "var", "let", "const", "class", "this", "export", "import", "default", "require", "interface", "type"},
}

def file_symbols_python(path, lines, content):
    out = {}
    full = os.path.join(REPO, path)
    try:
        tree = ast.parse(open(full).read())
    except Exception:
        tree = None
    lset = set(lines)
    if tree is not None:
        for node in ast.walk(tree):
            lo = getattr(node, "lineno", None); hi = getattr(node, "end_lineno", lo)
            if lo is None: continue
            if not any(lo <= ln <= hi for ln in lset): continue
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out[node.name] = "function"
            elif isinstance(node, ast.ClassDef):
                out.setdefault(node.name, "class")
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                tgts = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in tgts:
                    if isinstance(t, ast.Name) and lo in lset:
                        out[t.id] = "name"
    for ln in content:
        for m in re.finditer(r'\b(?:def|class)\s+([A-Za-z_]\w+)', ln):
            out[m.group(1)] = "function" if "def" in ln.split(m.group(1))[0] else "class"
        for m in re.finditer(r'^\s*([A-Za-z_]\w+)\s*[:=]', ln):
            out.setdefault(m.group(1), "name")
    return out

def file_symbols_go(path, lines, content):
    out = {}
    for ln in content:
        for m in re.finditer(r'\bfunc\s+(?:\([^)]+\)\s+)?([A-Za-z_]\w+)', ln):
            out[m.group(1)] = "function"
        for m in re.finditer(r'\btype\s+([A-Za-z_]\w+)\s+(?:struct|interface)', ln):
            out[m.group(1)] = "type"
        for m in re.finditer(r'\b(?:var|const)\s+([A-Za-z_]\w+)', ln):
            out.setdefault(m.group(1), "name")
    return out

def file_symbols_js(path, lines, content):
    out = {}
    for ln in content:
        for m in re.finditer(r'\bfunction\s+([A-Za-z_$]\w*)', ln):
            out[m.group(1)] = "function"
        for m in re.finditer(r'\bclass\s+([A-Za-z_$]\w*)', ln):
            out[m.group(1)] = "class"
        for m in re.finditer(r'\b(?:const|let|var)\s+([A-Za-z_$]\w*)\s*=\s*(?:function|\(|async)', ln):
            out[m.group(1)] = "function"
        for m in re.finditer(r'\b(?:const|let|var)\s+([A-Za-z_$]\w*)\s*=', ln):
            out.setdefault(m.group(1), "name")
        for m in re.finditer(r'\b(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+([A-Za-z_$]\w*)', ln):
            out[m.group(1)] = "function"
    return out

FILE_SYMBOL_FNS = {"python": file_symbols_python, "go": file_symbols_go, "js": file_symbols_js, "ts": file_symbols_js}

def grep(pat, extra=""):
    inc = GREP_INCLUDES.get(LANG, "--include='*.py'")
    exc = TEST_EXCLUDE.get(LANG, r"/(tests?|testing)/")
    try:
        r = subprocess.run(f"grep -rn {inc} {extra} -e {pat} {REPO} "
                           f"| grep -vE '{exc}' | head -14",
                           shell=True, capture_output=True, text=True, timeout=60)
        return r.stdout.splitlines()
    except Exception:
        return []

HUNK_PATTERNS = {
    "python": r'\b(def|class)\s+([A-Za-z_]\w+)',
    "go": r'\bfunc\s+(?:\([^)]+\)\s+)?([A-Za-z_]\w+)',
    "js": r'\b(?:function|class)\s+([A-Za-z_$]\w*)',
    "ts": r'\b(?:function|class)\s+([A-Za-z_$]\w*)',
}

symbols = {}
# 1) hunk-header symbols
for path, info in spec.items():
    for sec in info.get("sections", []):
        if LANG == "python":
            for m in re.finditer(HUNK_PATTERNS["python"], sec):
                symbols.setdefault(m.group(2), "function" if m.group(1) == "def" else "class")
        elif LANG == "go":
            for m in re.finditer(HUNK_PATTERNS["go"], sec):
                symbols.setdefault(m.group(1), "function")
        else:
            for m in re.finditer(HUNK_PATTERNS.get(LANG, HUNK_PATTERNS["js"]), sec):
                symbols.setdefault(m.group(1), "function")
# 2) file-level symbols
sym_fn = FILE_SYMBOL_FNS.get(LANG, file_symbols_python)
reserved = RESERVED.get(LANG, set())
for path, info in spec.items():
    for name, kind in sym_fn(path, info.get("lines", []), info.get("content", [])).items():
        if len(name) >= 3 and name not in reserved:
            symbols.setdefault(name, kind)

report = {}
ordered = sorted(symbols.items(), key=lambda kv: 0 if kv[1] in ("function", "class", "type") else 1)
sibling_kw = {"python": "def", "go": "func", "js": "function", "ts": "function"}
for name, kind in ordered[:8]:
    refs = grep("'\\b%s\\b'" % re.escape(name))
    callers = [l for l in refs if (name + "(") in l or ("." + name) in l or ("=" in l and name in l)]
    kw = sibling_kw.get(LANG, "def")
    siblings = grep("'%s %s'" % (kw, re.escape(name))) if kind in ("function", "type") else \
               (grep("'class %s'" % re.escape(name)) if kind == "class" else [])
    report[name] = {"kind": kind, "callers": (callers or refs)[:8], "siblings": siblings[:6]}
print("CCR_REPORT=" + json.dumps(report))
'''


def _changed_spec(patch: str) -> dict:
    """Parse a unified diff -> {file: {"lines": [new-file line nums], "content": [+line text]}}."""
    spec: dict[str, dict] = {}
    cur = None
    new_ln = 0
    for line in (patch or "").splitlines():
        m = re.match(r"^\+\+\+ b/(.+)$", line)
        if m:
            cur = m.group(1).strip()
            if "test" not in cur.lower():
                spec.setdefault(cur, {"lines": [], "content": []})
            else:
                cur = None
            continue
        h = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@(.*)$", line)
        if h:
            new_ln = int(h.group(1))
            sec = h.group(2).strip()
            if cur is not None and sec:
                spec[cur].setdefault("sections", []).append(sec)
            continue
        if cur is None:
            continue
        if line.startswith("+") and not line.startswith("+++"):
            spec[cur]["lines"].append(new_ln); spec[cur]["content"].append(line[1:]); new_ln += 1
        elif line.startswith(" "):
            new_ln += 1
        # deletion lines don't advance new_ln
    return {k: v for k, v in spec.items() if v["lines"]}


def analyze_completeness(env, patch: str, cmd_timeout: int = 120, repo_root: str = "/testbed") -> dict:
    """Apply nothing; just run the in-container analyzer over the changed files of `patch`.
    Returns {symbol: {kind, callers[], siblings[]}}. Assumes patch already applied to repo_root."""
    spec = _changed_spec(patch)
    if not spec:
        return {}
    import base64
    payload = json.dumps(spec)
    b64 = base64.b64encode(_ANALYZER.encode()).decode()
    cmd = (f"cd {repo_root} && echo {base64.b64encode(payload.encode()).decode()} | base64 -d > /tmp/ccr_spec.json && "
           f"echo {b64} | base64 -d > /tmp/ccr_an.py && CCR_REPO_ROOT={repo_root} python /tmp/ccr_an.py \"$(cat /tmp/ccr_spec.json)\"")
    out = env.execute({"command": "bash -lc " + _shq(_conda_prefix() + cmd)}, timeout=cmd_timeout).get("output", "")
    m = re.search(r"CCR_REPORT=(\{.*\})", out)
    try:
        return json.loads(m.group(1)) if m else {}
    except Exception:
        return {}


CCR_TASK = """Your patch for this issue is ALREADY APPLIED to the working tree. It may be
INCOMPLETE: a correct fix often must also update OTHER places that use the same code — the most
common reason a plausible patch is still wrong.

Here is the repo call-graph / data-flow context for the symbols your patch changed (static
analysis of the actual repository). For EACH symbol, these are its other call sites and
sibling/override definitions:

{context}

Do this:
1. For each changed symbol, inspect its callers and sibling implementations above. Determine
   whether they ALSO need to change for the fix to be correct and consistent (e.g. an override
   in a subclass, another caller relying on the old behavior, a parallel code path).
2. Update every place that needs it; verify the fix handles the full code path, not just the
   local spot. Do NOT special-case the issue's example.
3. Submit the corrected, COMPLETE patch."""


def build_ccr_hint(report: dict, max_syms: int = 6) -> str:
    if not report:
        return ""
    blocks = []
    for name, info in list(report.items())[:max_syms]:
        callers = "\n".join(f"      {c}" for c in info.get("callers", [])[:6]) or "      (none found)"
        sibs = "\n".join(f"      {s}" for s in info.get("siblings", [])[:5])
        b = f"  - {info.get('kind','symbol')} `{name}`:\n    callers/references:\n{callers}"
        if sibs:
            b += f"\n    sibling/override definitions:\n{sibs}"
        blocks.append(b)
    return CCR_TASK.format(context="\n".join(blocks))
