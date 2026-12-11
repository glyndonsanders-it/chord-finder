"""Lay out a chord chart as a PDF: 4 bars per line, beat slashes, measure numbers.

The browser builds the chart (so transpose, capo, Nashville numbers etc. match what's on
screen) and posts it here as:

{
  "title": "Way Maker", "subtitle": "YouTube search",
  "info": ["Key: E", "72 BPM", "4/4", "Capo 2 (play D shapes)"],
  "paper": "a4" | "letter",
  "beats_per_bar": 4,
  "rows": [ {"heading": "Verse 1"},
            {"num": 1 | null, "bars": [ ["E","/","/","/"], ["A","/","B","/"] ],
             "lyrics": ["words sung in bar 1", "words in bar 2"]},   # lyrics optional
            ... ]
}
A row whose "num" is null is the pickup (the beats before bar 1).
"""
from __future__ import annotations

import io

from reportlab.lib.pagesizes import A4, LETTER
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas

MARGIN = 48
GUTTER = 28          # room for the measure number
ROW_H = 38
GROUP_GAP = 12       # extra space after every 4 lines (16 bars), when there are no section headings
HEADING_H = 24
LYRIC_H = 20         # extra height for a line of lyrics under the bars
BOLD, REG = "Helvetica-Bold", "Helvetica"
INK, MUTED, LINE = (0.1, 0.1, 0.12), (0.5, 0.5, 0.55), (0.25, 0.25, 0.28)
ACCENT, LYRIC = (0.18, 0.36, 0.83), (0.28, 0.28, 0.32)
FOOTER = "Chord Finder · chords detected automatically, check them by ear"


def _clean(text: str) -> str:
    """The built-in PDF fonts only cover Western characters; drop anything else."""
    out = "".join(ch for ch in str(text) if ch.encode("cp1252", "ignore"))
    return out.replace("♭", "b").replace("♯", "#").strip()


def _fit(text: str, font: str, size: float, width: float, min_size: float = 9) -> tuple[str, float]:
    while size > min_size and stringWidth(text, font, size) > width:
        size -= 0.5
    while text and stringWidth(text, font, size) > width:
        text = text[:-2] + "…"
    return text, size


def _place(tokens: list[str], x: float, w: float, slots: int):
    """Put each beat in its own slot. If a long chord name pushes past the next slot, spread the
    beats after it evenly over the room that's left; if it still won't fit, shrink the bar's text."""
    pad, gap = 7, 5
    n = len(tokens)
    right = x + w - pad
    slot_w = (w - 2 * pad) / max(slots, 1)
    for size in (13, 12, 11, 10, 9, 8, 7):
        fonts = [REG if t == "/" else BOLD for t in tokens]
        widths = [stringWidth(t, f, size) for t, f in zip(tokens, fonts)]
        ideal = [x + pad + i * slot_w for i in range(n)]
        placed, end = [], None
        for i in range(n):
            px = ideal[i] if end is None else max(ideal[i], end + gap)
            end = px + widths[i]
            placed.append((px, tokens[i], fonts[i], size))
            if px > ideal[i] + 0.5 and i + 1 < n:  # pushed: re-spread the rest
                step = (right - end - gap) / (n - i - 1)
                for j in range(i + 1, n):
                    ideal[j] = max(ideal[j], end + gap + (j - i - 1) * step)
        if end <= right + 3:
            return placed
    return placed


def _lyric(c, text: str, x: float, y: float, width: float):
    """Lyrics under a bar: shrink a little to fit, then wrap onto a second line."""
    size = 8.5
    while size > 6.5 and stringWidth(text, "Helvetica-Oblique", size) > width:
        size -= 0.5
    lines = [text]
    if stringWidth(text, "Helvetica-Oblique", size) > width:
        words, first = text.split(), ""
        while words and stringWidth((first + " " + words[0]).strip(), "Helvetica-Oblique", size) <= width:
            first = (first + " " + words.pop(0)).strip()
        lines = [first, _fit(" ".join(words), "Helvetica-Oblique", size, width, size)[0]]
    c.setFillColorRGB(*LYRIC)
    c.setFont("Helvetica-Oblique", size)
    for k, ln in enumerate(lines[:2]):
        c.drawString(x, y - k * (size + 1.5), ln)


def render(chart: dict) -> bytes:
    page_size = LETTER if str(chart.get("paper", "")).lower() == "letter" else A4
    W, H = page_size
    title = _clean(chart.get("title") or "Chord chart") or "Chord chart"
    subtitle = _clean(chart.get("subtitle") or "")
    info = [_clean(s) for s in chart.get("info", []) if s]
    slots = int(chart.get("beats_per_bar") or 4)
    rows = chart.get("rows", [])[:2000]

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=page_size)
    c.setTitle(title)
    c.setAuthor("Chord Finder")
    bar_w = (W - 2 * MARGIN - GUTTER) / 4
    page = 1

    def header(first: bool) -> float:
        y = H - MARGIN
        if first:
            t, size = _fit(title, BOLD, 22, W - 2 * MARGIN, 14)
            c.setFillColorRGB(*INK)
            c.setFont(BOLD, size)
            c.drawString(MARGIN, y - size, t)
            y -= size + 8
            if subtitle:
                s, ss = _fit(subtitle, REG, 10, W - 2 * MARGIN)
                c.setFillColorRGB(*MUTED)
                c.setFont(REG, ss)
                c.drawString(MARGIN, y - ss, s)
                y -= ss + 8
            if info:
                line, ls = _fit("   ·   ".join(info), BOLD, 11, W - 2 * MARGIN)
                c.setFillColorRGB(*INK)
                c.setFont(BOLD, ls)
                c.drawString(MARGIN, y - ls, line)
                y -= ls + 10
        else:
            t, _ = _fit(f"{title} (continued)", REG, 10, W - 2 * MARGIN)
            c.setFillColorRGB(*MUTED)
            c.setFont(REG, 10)
            c.drawString(MARGIN, y - 10, t)
            y -= 18
        c.setStrokeColorRGB(0.85, 0.85, 0.87)
        c.setLineWidth(0.8)
        c.line(MARGIN, y, W - MARGIN, y)
        return y - 14

    def footer():
        c.setFillColorRGB(*MUTED)
        c.setFont(REG, 8)
        c.drawString(MARGIN, MARGIN - 20, FOOTER)
        c.drawRightString(W - MARGIN, MARGIN - 20, f"Page {page}")

    y = header(first=True)
    has_headings = any(r.get("heading") for r in rows)
    bar_rows = [k for k, r in enumerate(rows) if not r.get("heading")]
    last_bar_row = bar_rows[-1] if bar_rows else -1
    numbered = 0

    def new_page():
        nonlocal page, y
        footer()
        c.showPage()
        page += 1
        y = header(first=False)

    for r, row in enumerate(rows):
        heading = row.get("heading")
        if heading:
            if y - HEADING_H - ROW_H < MARGIN:  # keep a heading with its first line
                new_page()
            y -= 6
            c.setFillColorRGB(*ACCENT)
            c.setFont(BOLD, 11)
            c.drawString(MARGIN + GUTTER, y - 12, _fit(_clean(heading).upper(), BOLD, 11, W - 2 * MARGIN)[0])
            y -= HEADING_H - 6
            continue

        lyr = [(_clean(t) if t else "") for t in (row.get("lyrics") or [])]
        row_h = ROW_H + (LYRIC_H if any(lyr) else 0)
        if y - row_h < MARGIN:
            new_page()
        top, bottom = y - 4, y - ROW_H + 6
        baseline = bottom + (top - bottom) / 2 - 4
        x0 = MARGIN + GUTTER

        num = row.get("num")
        c.setFillColorRGB(*MUTED)
        c.setFont(REG, 8)
        c.drawRightString(x0 - 8, baseline + 1, str(num) if num else "pickup")

        bars = row.get("bars", [])[:4]
        last_row = r == last_bar_row
        c.setStrokeColorRGB(*LINE)
        c.setLineWidth(1.2)
        c.line(x0, bottom, x0, top)
        for b, tokens in enumerate(bars):
            bx = x0 + b * bar_w
            for px, t, font, size in _place([_clean(t) or "/" for t in tokens][:12], bx, bar_w, slots):
                c.setFillColorRGB(*(MUTED if t == "/" else INK))
                c.setFont(font, size)
                c.drawString(px, baseline, t)
            if b < len(lyr) and lyr[b]:
                _lyric(c, lyr[b], bx + 7, bottom - 11, bar_w - 10)
            ex = bx + bar_w
            c.setStrokeColorRGB(*LINE)
            if last_row and b == len(bars) - 1:  # final bar line: thin + thick
                c.setLineWidth(0.9)
                c.line(ex - 5, bottom, ex - 5, top)
                c.setLineWidth(3)
                c.line(ex - 1.5, bottom, ex - 1.5, top)
            else:
                c.setLineWidth(1.2)
                c.line(ex, bottom, ex, top)
        y -= row_h
        if num and not has_headings:
            numbered += 1
            if numbered % 4 == 0:
                y -= GROUP_GAP
        elif not num:
            y -= 4

    footer()
    c.save()
    return buf.getvalue()
