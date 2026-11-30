"""
PDF report for a finished check-in. Built in memory from the assessment and returned as bytes:
nothing is written to disk or logged. Charts are reportlab vector drawings, so they stay sharp
at any zoom or print size.
"""

from __future__ import annotations

import io
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

INK, MUTED, SAGE, CLAY, LINE = (colors.HexColor(c) for c in ("#1f2a26", "#74807a", "#3f6b5c", "#a8452f", "#e2d8c8"))
BANDS = [colors.HexColor(c) for c in ("#dfeae3", "#eef0d2", "#f6e2c4", "#f2c9b4", "#e7a58f")]
FREQ = ("Not at all", "Several days", "More than half", "Nearly every day")
W = A4[0] - 36 * mm

_base = ParagraphStyle("b", fontName="Helvetica", fontSize=10.5, leading=15, textColor=INK)
S = {
    "h1": ParagraphStyle("h1", _base, fontName="Helvetica-Bold", fontSize=20, leading=25, spaceAfter=6),
    "h2": ParagraphStyle("h2", _base, fontName="Helvetica-Bold", fontSize=13.5, leading=18, spaceBefore=12, spaceAfter=6, textColor=SAGE),
    "h3": ParagraphStyle("h3", _base, fontName="Helvetica-Bold", fontSize=11, leading=15, spaceAfter=2),
    "p": ParagraphStyle("p", _base, spaceAfter=3), "muted": ParagraphStyle("m", _base, fontSize=9, leading=12.5, textColor=MUTED),
    "urgent": ParagraphStyle("u", _base, textColor=colors.white, fontName="Helvetica-Bold"),
}


def _p(text: str, style: str = "p") -> Paragraph:
    return Paragraph(escape(text), S[style])


def gauge(g: dict) -> Drawing:
    d = Drawing(W, 46)
    x0, bw, y = 0, W, 14
    scale = bw / (g["max"] + 1)
    for i, (lo, hi, name) in enumerate(g["cuts"]):
        d.add(Rect(x0 + lo * scale, y, (hi - lo + 1) * scale, 12, fillColor=BANDS[min(i, 4)], strokeColor=None))
        d.add(String(x0 + lo * scale + 2, y - 10, name, fontName="Helvetica", fontSize=7, fillColor=MUTED))
    d.add(String(0, 32, g["name"], fontName="Helvetica-Bold", fontSize=10, fillColor=INK))
    if g["complete"]:
        mx = x0 + (g["score"] + 0.5) * scale
        d.add(Polygon([mx - 5, y + 20, mx + 5, y + 20, mx, y + 12], fillColor=INK, strokeColor=None))
        d.add(String(W, 32, f"{g['score']} of {g['max']} - {g['band']}", fontName="Helvetica", fontSize=9.5,
                     fillColor=INK, textAnchor="end"))
    else:
        d.add(String(W, 32, f"Short screen: {g['band']}", fontName="Helvetica", fontSize=9.5, fillColor=MUTED, textAnchor="end"))
    return d


def bars(title: str, items: list[dict]) -> Drawing:
    row, label_w = 15, 62 * mm
    h = row * len(items) + 34
    d = Drawing(W, h)
    d.add(String(0, h - 12, title, fontName="Helvetica-Bold", fontSize=10, fillColor=INK))
    track = W - label_w
    for j, word in enumerate(FREQ):
        x = label_w + track * j / 3
        d.add(Line(x, 10, x, h - 22, strokeColor=LINE, strokeWidth=0.5))
        anchor = "start" if j == 0 else "end" if j == 3 else "middle"
        d.add(String(x, 0, word, fontName="Helvetica", fontSize=6.5, fillColor=MUTED, textAnchor=anchor))
    for i, it in enumerate(items):
        y = h - 36 - i * row
        d.add(String(0, y + 3, it["label"], fontName="Helvetica", fontSize=8.5, fillColor=INK))
        if it["value"] is None:
            d.add(String(label_w + 2, y + 3, "not asked", fontName="Helvetica-Oblique", fontSize=7.5, fillColor=MUTED))
            continue
        v = it["value"]
        d.add(Rect(label_w, y, max(track * v / 3, 2), 9, fillColor=CLAY if v >= 2 else SAGE, strokeColor=None))
    return d


def connections(c: dict) -> Drawing:
    left, right = c["pressures"][:7] or ["Nothing chosen"], c["supports"][:7] or ["Still finding them"]
    n = max(len(left), len(right))
    h = max(n * 20 + 30, 80)
    d = Drawing(W, h)
    cx, cy = W / 2, h / 2 - 6
    d.add(String(0, h - 10, "What weighs on you", fontName="Helvetica-Bold", fontSize=9, fillColor=CLAY))
    d.add(String(W, h - 10, "What helps you", fontName="Helvetica-Bold", fontSize=9, fillColor=SAGE, textAnchor="end"))
    for side, names, col in ((-1, left, CLAY), (1, right, SAGE)):
        for i, name in enumerate(names):
            y = h - 30 - i * ((h - 40) / max(len(names) - 1, 1)) if len(names) > 1 else cy
            x = 46 * mm if side < 0 else W - 46 * mm
            d.add(Line(x, y, cx + side * 22, cy, strokeColor=col, strokeWidth=0.8))
            d.add(Circle(x, y, 3, fillColor=col, strokeColor=None))
            d.add(String(x - 6 if side < 0 else x + 6, y - 3, name, fontName="Helvetica", fontSize=8.5, fillColor=INK,
                         textAnchor="end" if side < 0 else "start"))
    d.add(Circle(cx, cy, 22, fillColor=colors.HexColor("#f6f1e9"), strokeColor=INK, strokeWidth=1))
    d.add(String(cx, cy - 4, "You", fontName="Helvetica-Bold", fontSize=11, fillColor=INK, textAnchor="middle"))
    return d


def build_pdf(result: dict) -> bytes:
    ins = result["insights"]
    story: list = [_p("Your check-in", "muted"), _p("Here's what I heard.", "h1")]
    if result["safety"]["urgency"] == "now":
        box = Table([[_p("Please reach out to someone now: Tele-MANAS 14416 (India, 24/7) | Emergency 112 | "
                         "findahelpline.com", "urgent")]], colWidths=[W])
        box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), CLAY), ("BOX", (0, 0), (-1, -1), 0, CLAY),
                                 ("LEFTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 8),
                                 ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
        story += [box, Spacer(1, 8)]
    story += [_p(t) for t in result["reflection"]]
    story += [_p("At a glance", "h2")] + [_p("- " + h) for h in ins["highlights"]]
    story += [Spacer(1, 6)] + [KeepTogether([gauge(g), Spacer(1, 6)]) for g in ins["gauges"]]
    story += [_p("How often each feeling came up (last two weeks)", "h2"),
              KeepTogether(bars("Mood", ins["mood"])), Spacer(1, 8), KeepTogether(bars("Worry", ins["worry"]))]
    story += [_p("Your life right now", "h2"), connections(ins["connections"])]
    story += [_p("What could help, starting today", "h2")]
    for c in result["plan"]:
        block = [_p(c["title"], "h3"), _p(c["why"], "muted")] + [_p(f"{i}. {s}") for i, s in enumerate(c["steps"], 1)]
        story.append(KeepTogether(block + [Spacer(1, 6)]))
    story += [_p("People you can talk to", "h2")] + [_p(f"{r['name']}: {r['contact']}") for r in result["resources"]]
    story += [Spacer(1, 10), _p("PHQ-9 and GAD-7 are standard screening questionnaires. A score is a starting point "
                                "for a conversation with a professional, not a diagnosis.", "muted"),
              _p(result["notice"], "muted")]
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                      title="My check-in report", author="Guided check-in").build(story)
    return buf.getvalue()
