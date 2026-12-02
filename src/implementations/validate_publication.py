#!/usr/bin/env python3
"""Deterministic publication checks for the PSGD blog.

Run after ``quarto render``.  The script intentionally checks local artifacts
only; availability and semantics of external sources are audited separately.
"""

from __future__ import annotations

import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "_site"
LEAN = ROOT / "lean-proofs"
PRIVATE_REPO = "github.com/opooladz/psgd-blog"


def strip_lean_comments(text: str) -> str:
    """Remove nested Lean comments while preserving newlines."""

    out: list[str] = []
    i = 0
    block_depth = 0
    in_string = False
    while i < len(text):
        pair = text[i : i + 2]
        char = text[i]

        if block_depth:
            if pair == "/-":
                block_depth += 1
                out.extend("  ")
                i += 2
            elif pair == "-/":
                block_depth -= 1
                out.extend("  ")
                i += 2
            else:
                out.append("\n" if char == "\n" else " ")
                i += 1
            continue

        if not in_string and pair == "/-":
            block_depth = 1
            out.extend("  ")
            i += 2
            continue
        if not in_string and pair == "--":
            end = text.find("\n", i)
            if end < 0:
                out.extend(" " * (len(text) - i))
                break
            out.extend(" " * (end - i))
            out.append("\n")
            i = end + 1
            continue

        out.append(char)
        if char == '"' and (i == 0 or text[i - 1] != "\\"):
            in_string = not in_string
        i += 1
    return "".join(out)


class PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[tuple[str, str]] = []
        self.images: list[tuple[str, str | None, str]] = []
        self.meta: dict[str, str] = {}
        self.anchors: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if values.get("id"):
            self.anchors.add(values["id"] or "")
        if tag == "a" and values.get("name"):
            self.anchors.add(values["name"] or "")
        if tag in {"a", "link"} and values.get("href"):
            self.links.append(("href", values["href"] or ""))
        if tag in {"img", "script", "source"} and values.get("src"):
            self.links.append(("src", values["src"] or ""))
        if tag == "img":
            self.images.append((values.get("src", ""), values.get("alt"), values.get("class", "") or ""))
        if tag == "meta" and values.get("name"):
            self.meta[values["name"] or ""] = values.get("content", "") or ""


def local_target(page: Path, raw_url: str) -> Path | None:
    parsed = urlsplit(raw_url)
    if parsed.scheme or parsed.netloc or raw_url.startswith(("mailto:", "data:", "javascript:")):
        return None
    path_text = unquote(parsed.path)
    if not path_text:
        return None
    target = SITE / path_text.lstrip("/") if path_text.startswith("/") else page.parent / path_text
    target = target.resolve()
    if target.is_dir():
        target = target / "index.html"
    return target


def main() -> int:
    failures: list[str] = []
    lean_only = "--lean-only" in sys.argv[1:]

    lean_sources = sorted((LEAN / "PsgdProofs").glob("*.lean")) + [LEAN / "PsgdProofs.lean"]
    stripped = {path: strip_lean_comments(path.read_text(encoding="utf-8")) for path in lean_sources}
    theorem_count = sum(
        len(re.findall(r"(?m)^\s*(?:private\s+)?theorem\s+", text)) for text in stripped.values()
    )
    lemma_count = sum(
        len(re.findall(r"(?m)^\s*(?:private\s+)?lemma\s+", text)) for text in stripped.values()
    )
    placeholders = [
        f"{path.relative_to(ROOT)}: {token}"
        for path, text in stripped.items()
        for token in ("sorry", "admit")
        if re.search(rf"\b{token}\b", text)
    ]
    if placeholders:
        failures.extend(f"Lean placeholder: {item}" for item in placeholders)

    if lean_only:
        print(f"Lean theorem declarations: {theorem_count}")
        print(f"Lean lemma declarations: {lemma_count}")
        print(f"Lean named theorem/lemma declarations: {theorem_count + lemma_count}")
        print(f"Lean placeholders: {len(placeholders)}")
        for failure in failures:
            print(f"FAIL: {failure}")
        return 1 if failures else 0

    source_files = list(ROOT.glob("*.qmd")) + list((ROOT / "posts").glob("*.qmd")) + [ROOT / "readme.md"]
    private_links = [
        str(path.relative_to(ROOT))
        for path in source_files
        if PRIVATE_REPO in path.read_text(encoding="utf-8")
    ]
    if private_links:
        failures.append("Unavailable private-repository links remain in: " + ", ".join(private_links))

    if not SITE.exists():
        failures.append("_site is missing; run `quarto render` first")
        html_files: list[Path] = []
    else:
        html_files = sorted(SITE.rglob("*.html"))

    parsers: dict[Path, PageParser] = {}
    for page in html_files:
        parser = PageParser()
        parser.feed(page.read_text(encoding="utf-8"))
        parsers[page.resolve()] = parser

    broken: list[str] = []
    broken_fragments: list[str] = []
    missing_alt: list[str] = []
    missing_offsets: list[str] = []
    for page in html_files:
        parser = parsers[page.resolve()]
        for kind, url in parser.links:
            target = local_target(page, url)
            if target is not None and not target.exists():
                broken.append(f"{page.relative_to(SITE)}: {kind}={url}")
                continue
            parsed = urlsplit(url)
            fragment = unquote(parsed.fragment)
            if kind == "href" and fragment and not parsed.scheme and not parsed.netloc:
                fragment_page = page.resolve() if not parsed.path else target
                if fragment_page is not None and fragment_page.suffix == ".html":
                    target_parser = parsers.get(fragment_page.resolve())
                    if target_parser is not None and fragment not in target_parser.anchors:
                        broken_fragments.append(
                            f"{page.relative_to(SITE)}: href={url} (missing #{fragment})"
                        )
        for src, alt, classes in parser.images:
            decorative = "navbar-logo" in classes.split()
            if not decorative and (alt is None or not alt.strip()):
                missing_alt.append(f"{page.relative_to(SITE)}: {src}")
        if page.parent == SITE / "posts" and parser.meta.get("quarto:offset") != "../":
            missing_offsets.append(str(page.relative_to(SITE)))

    failures.extend(f"Broken local artifact: {item}" for item in broken)
    failures.extend(f"Broken local fragment: {item}" for item in broken_fragments)
    failures.extend(f"Missing image alternative text: {item}" for item in missing_alt)
    failures.extend(f"Missing quarto:offset metadata: {item}" for item in missing_offsets)

    forbidden_outputs = [
        SITE / "optimizers-comparison.html",
        SITE / "optimizers-comparison.qmd",
        SITE / "posts" / "soap-qeq-comparison.html",
        SITE / "posts" / "soap-qeq-comparison.qmd",
        SITE / "posts" / "two-criteria-one-preconditioner.html",
        SITE / "posts" / "two-criteria-one-preconditioner.qmd",
    ]
    failures.extend(
        f"Draft leaked into public build: {path.relative_to(SITE)}" for path in forbidden_outputs if path.exists()
    )

    print(f"Lean theorem declarations: {theorem_count}")
    print(f"Lean lemma declarations: {lemma_count}")
    print(f"Lean named theorem/lemma declarations: {theorem_count + lemma_count}")
    print(f"Lean placeholders: {len(placeholders)}")
    print(f"Rendered HTML pages checked: {len(html_files)}")
    print(f"Broken local artifacts: {len(broken)}")
    print(f"Broken local fragments: {len(broken_fragments)}")
    print(f"Images missing alt text: {len(missing_alt)}")
    print(f"Post pages missing offset metadata: {len(missing_offsets)}")
    print(f"Publication failures: {len(failures)}")
    for failure in failures:
        print(f"FAIL: {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
