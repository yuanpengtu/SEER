#!/usr/bin/env python3

"""Search the public web and print compact result snippets."""

from __future__ import annotations

import argparse
import os
import re
import sys
from html import unescape
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import Request, urlopen


class _ResultParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._in_title = False
        self._in_snippet = False
        self._title_parts: list[str] = []
        self._snippet_parts: list[str] = []
        self._current_url = ""
        self._results: list[dict[str, str]] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        attrs_dict = dict(attrs)
        classes = set((attrs_dict.get("class") or "").split())

        if tag == "a" and "result__a" in classes:
            self._flush_current()
            self._in_title = True
            self._current_url = self._normalize_url(attrs_dict.get("href", ""))
            self._title_parts = []
            self._snippet_parts = []
        elif tag in {"a", "div"} and "result__snippet" in classes:
            self._in_snippet = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title:
            self._in_title = False
            self._flush_current()
        elif tag in {"a", "div"} and self._in_snippet:
            self._in_snippet = False

    def handle_data(self, data: str) -> None:
        if self._in_title and data.strip():
            self._title_parts.append(data.strip())
        elif self._in_snippet and data.strip():
            self._snippet_parts.append(data.strip())

    @property
    def results(self) -> list[dict[str, str]]:
        self._flush_current()
        return self._results

    def _flush_current(self) -> None:
        if not self._current_url or not self._title_parts:
            return
        title = _compact(" ".join(self._title_parts))
        snippet = _compact(" ".join(self._snippet_parts))
        self._results.append({"title": title, "url": self._current_url, "snippet": snippet})
        self._current_url = ""
        self._title_parts = []
        self._snippet_parts = []

    def _normalize_url(self, href: str) -> str:
        href = href.strip()
        if not href:
            return ""
        if href.startswith("//"):
            return f"https:{href}"
        parsed = urlparse(href)
        if parsed.netloc.endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
            target = parse_qs(parsed.query).get("uddg", [""])[0]
            if target:
                return target
        return href


def _compact(text: str) -> str:
    text = unescape(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Search the public web and print compact result snippets.")
    parser.add_argument("query", help="Search query.")
    parser.add_argument(
        "--limit",
        type=int,
        default=int(os.getenv("MSWEA_WEB_SEARCH_MAX_RESULTS", "8")),
        help="Max number of results to print.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=int(os.getenv("MSWEA_WEB_SEARCH_MAX_CHARS", "12000")),
        help="Max characters to print.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=20,
        help="Request timeout in seconds.",
    )
    args = parser.parse_args()

    if not args.query.strip():
        print("Query must not be empty.", file=sys.stderr)
        return 2

    query = args.query.strip()
    search_url = "https://html.duckduckgo.com/html/?" + urlencode({"q": query})
    req = Request(
        search_url,
        headers={
            "User-Agent": "mini-swe-agent-web-search/1.0",
            "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5",
        },
    )
    try:
        with urlopen(req, timeout=args.timeout) as resp:
            raw = resp.read()
            charset = resp.headers.get_content_charset() or "utf-8"
            status = getattr(resp, "status", 200)
    except Exception as exc:
        print(f"Search failed: {exc}", file=sys.stderr)
        return 1

    try:
        html = raw.decode(charset, errors="replace")
    except LookupError:
        html = raw.decode("utf-8", errors="replace")

    parser_obj = _ResultParser()
    parser_obj.feed(html)
    results = parser_obj.results[: max(1, args.limit)]

    output_lines = [
        f"Query: {query}",
        f"Search URL: {search_url}",
        f"HTTP Status: {status}",
        "",
    ]
    if not results:
        output_lines.append("No results parsed from the search response.")
    else:
        for idx, item in enumerate(results, start=1):
            output_lines.append(f"{idx}. {item['title'] or '(untitled)'}")
            output_lines.append(f"   URL: {item['url']}")
            if item["snippet"]:
                output_lines.append(f"   Snippet: {item['snippet']}")
            output_lines.append("")

    text = "\n".join(output_lines).strip()
    print(text[: args.max_chars])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
