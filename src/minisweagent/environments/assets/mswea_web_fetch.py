#!/usr/bin/env python3

"""Fetch a public webpage and print a compact text rendition."""

from __future__ import annotations

import argparse
import os
import re
import sys
from html import unescape
from html.parser import HTMLParser
from urllib.parse import urlparse
from urllib.request import Request, urlopen


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in {"script", "style", "noscript"}:
            self._skip_depth += 1
        elif tag in {"p", "div", "section", "article", "br", "li", "h1", "h2", "h3", "h4"}:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript"} and self._skip_depth:
            self._skip_depth -= 1
        elif tag in {"p", "div", "section", "article", "li"}:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth and data.strip():
            self._parts.append(data)

    def text(self) -> str:
        text = unescape(" ".join(self._parts))
        text = re.sub(r"[ \t\r\f\v]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


def _parse_allowed_domains(value: str) -> list[str]:
    return [item.strip().lower() for item in value.split(",") if item.strip()]


def _is_domain_allowed(hostname: str, allowed_domains: list[str]) -> bool:
    if not allowed_domains:
        return True
    host = hostname.lower()
    return any(host == domain or host.endswith(f".{domain}") for domain in allowed_domains)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch a webpage and print compact readable text.")
    parser.add_argument("url", help="Absolute http(s) URL to fetch.")
    parser.add_argument(
        "--max-chars",
        type=int,
        default=int(os.getenv("MSWEA_WEB_FETCH_MAX_CHARS", "12000")),
        help="Max characters to print.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=20,
        help="Request timeout in seconds.",
    )
    args = parser.parse_args()

    parsed = urlparse(args.url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        print("URL must be an absolute http(s) URL.", file=sys.stderr)
        return 2

    allowed = _parse_allowed_domains(os.getenv("MSWEA_WEB_FETCH_ALLOWED_DOMAINS", ""))
    if not _is_domain_allowed(parsed.hostname or "", allowed):
        print(
            f"Domain '{parsed.hostname}' is not allowed. Allowed domains: {', '.join(allowed)}",
            file=sys.stderr,
        )
        return 2

    req = Request(
        args.url,
        headers={
            "User-Agent": "mini-swe-agent-web-fetch/1.0",
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
        },
    )
    try:
        with urlopen(req, timeout=args.timeout) as resp:
            raw = resp.read()
            content_type = resp.headers.get("Content-Type", "")
            charset = resp.headers.get_content_charset() or "utf-8"
            status = getattr(resp, "status", 200)
    except Exception as exc:
        print(f"Fetch failed: {exc}", file=sys.stderr)
        return 1

    try:
        text = raw.decode(charset, errors="replace")
    except LookupError:
        text = raw.decode("utf-8", errors="replace")

    if "html" in content_type.lower():
        parser = _TextExtractor()
        parser.feed(text)
        body = parser.text()
    else:
        body = text.strip()

    body = body[: args.max_chars]
    print(f"URL: {args.url}")
    print(f"HTTP Status: {status}")
    if content_type:
        print(f"Content-Type: {content_type}")
    print()
    print(body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
