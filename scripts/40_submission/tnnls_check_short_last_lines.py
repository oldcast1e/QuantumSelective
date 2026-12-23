# -*- coding: utf-8 -*-
"""List the lines of a two-column PDF that end a paragraph, a caption or a table note with few words.

House rule of the manuscript (2026-11-21): the last line of a paragraph should not consist of one to
three words. A visual line is rebuilt from the spans that share a baseline inside one column. A line
is reported when it starts at the left edge of the surrounding text, stops well short of the right
edge, and either has at most ``--max-words`` words or is narrower than ``--min-width`` of the column.
Section headings, table cells and figure labels are filtered by size and pattern; what remains is a
short list to read by eye (a caption that spans both columns can produce a false report for its
right half). The reference list is skipped.

Usage:
    python tnnls_check_short_last_lines.py <pdf> [--max-words 3] [--min-width 0.22] [--strict]
"""
from __future__ import annotations

import argparse
import re
import sys

import pymupdf

HEADING = re.compile(r"^(?:[A-E]\.\s|[IVX]+\.\s|TABLE\s|Fig\.\s)")


def visual_lines(page):
    mid = page.rect.width / 2
    spans = [sp for b in page.get_text("dict")["blocks"] if b.get("type") == 0 for ln in b["lines"] for sp in ln["spans"]
             if sp["text"].strip()]
    for c in (0, 1):
        sps = [sp for sp in spans if ((sp["bbox"][0] + sp["bbox"][2]) / 2 < mid) == (c == 0)]
        sps.sort(key=lambda s: (round(s["origin"][1]), s["bbox"][0]))
        lines: list[dict] = []
        for sp in sps:
            y = sp["origin"][1]
            if lines and abs(lines[-1]["y"] - y) < 3.2:
                L = lines[-1]
                L["x0"] = min(L["x0"], sp["bbox"][0])
                L["x1"] = max(L["x1"], sp["bbox"][2])
                L["parts"].append((sp["bbox"][0], sp["text"]))
                L["size"] = max(L["size"], sp["size"])
            else:
                lines.append(dict(y=y, x0=sp["bbox"][0], x1=sp["bbox"][2], parts=[(sp["bbox"][0], sp["text"])], size=sp["size"]))
        for L in lines:
            L["text"] = " ".join(t for _, t in sorted(L["parts"])).strip()
        yield c + 1, lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--max-words", type=int, default=3)
    ap.add_argument("--min-width", type=float, default=0.22, help="share of the column width below which a last line is reported")
    ap.add_argument("--min-size", type=float, default=7.9, help="smallest font size examined (table notes are 8 pt)")
    ap.add_argument("--strict", action="store_true", help="exit with 1 when a line is reported")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    doc = pymupdf.open(a.pdf)
    found = 0
    stop = False
    carry = None  # last body line of the previous column, for a paragraph that ends at the top of a column
    for pno, page in enumerate(doc, start=1):
        if stop:
            break
        for col, lines in visual_lines(page):
            body = [M for M in lines if M["y"] >= 45]
            first = body[0] if body else None
            for i, L in enumerate(lines):
                if L["text"].upper().replace(" ", "").startswith("REFERENCES"):
                    stop = True
                    break
                if not (a.min_size <= L["size"] <= 10.3) or L["y"] < 45 or HEADING.match(L["text"]):
                    continue
                near = [M for M in lines[max(0, i - 4):i + 5] if abs(M["y"] - L["y"]) < 60 and abs(M["size"] - L["size"]) < 0.6]
                right = max(M["x1"] for M in near)
                left = min(M["x0"] for M in near)
                width = right - left
                if width < 150 or L["x0"] - left > 14:
                    continue
                top = L is first and carry is not None and abs(carry["size"] - L["size"]) < 0.6 and carry["x1"] - carry["x0"] > 0.9 * width
                prev = carry if top else (lines[i - 1] if i else None)
                if prev is None or abs(prev["size"] - L["size"]) > 0.6:
                    continue
                if not top and (L["y"] - prev["y"] > 14 or right - prev["x1"] > 12):
                    continue  # the line above is not a full text line of the same paragraph
                words = L["text"].split()
                w = L["x1"] - L["x0"]
                if right - L["x1"] > 0.45 * width and (len(words) <= a.max_words or w < a.min_width * width):
                    found += 1
                    print(f"p{pno} col{col} y={L['y']:.0f} size={L['size']:.1f} words={len(words)} width={w / width:.0%} | {L['text']!r}")
                    print(f"      after: {prev['text'][-72:]!r}")
            tail = [M for M in body if 9.7 <= M["size"] <= 10.3]
            if tail:
                carry = tail[-1]
    print("reported lines:", found)
    return 1 if (found and a.strict) else 0


if __name__ == "__main__":
    raise SystemExit(main())
