"""
Vector visuals for the PDF report, styled after the ChatGPT mockup (research/report_mockup_gpt.jpg).
Everything is reportlab vector drawing, so it prints sharp at any size; no images, no external fonts.
"""

from __future__ import annotations

import math

from reportlab.graphics.shapes import Circle, Drawing, Group, Line, Path, Polygon, Rect, String, Wedge
from reportlab.lib import colors
from reportlab.lib.utils import simpleSplit

HEX = {"ink": "#24313A", "paper": "#F7F4EE", "card": "#FFFDF9", "blue": "#376A91", "blue2": "#5C8DB5",
       "bluepale": "#E6EEF4", "teal": "#397E75", "tealpale": "#E3EFEC", "amber": "#B77925", "amberpale": "#F6E9D6",
       "amberline": "#E9C99B", "grey": "#87939A", "line": "#E2DDD3", "peach": "#F4D3B5", "sage": "#C9DCCB",
       "mist": "#EEF2EC", "red": "#B64E4E"}
C = {k: colors.HexColor(v) for k, v in HEX.items()}
SERIF, SERIF_B, SANS, SANS_B = "Times-Roman", "Times-Bold", "Helvetica", "Helvetica-Bold"


def _mix(a, b, t: float):
    return colors.Color(a.red + (b.red - a.red) * t, a.green + (b.green - a.green) * t, a.blue + (b.blue - a.blue) * t)


def _rrect(x, y, w, h, r, fill, stroke=None, sw=0.8, dash=None):
    rr = Rect(x, y, w, h, rx=r, ry=r, fillColor=fill, strokeColor=stroke, strokeWidth=sw)
    if dash:
        rr.strokeDashArray = dash
    return rr


def _text(x, y, s, size=9, font=SANS, color=None, anchor="start"):
    return String(x, y, s, fontName=font, fontSize=size, fillColor=color or C["ink"], textAnchor=anchor)


def _fit(text: str, width: float, size: float, font: str = SANS) -> str:
    from reportlab.pdfbase.pdfmetrics import stringWidth
    if stringWidth(text, font, size) <= width:
        return text
    while text and stringWidth(text + "…", font, size) > width:
        text = text[:-1]
    return text.rstrip() + "…"


def _wrap(d: Drawing, x, y, text, width, size=9, font=SANS, color=None, leading=None) -> float:
    """Draw wrapped text top-down from y; returns the y below the last line."""
    leading = leading or size * 1.35
    for line in simpleSplit(text, font, size, width):
        d.add(_text(x, y, line, size, font, color))
        y -= leading
    return y


# --------------------------------------------------------------------------- icons (drawn in a size x size box)
def icon(name: str, x: float, y: float, s: float, col) -> Group:
    g = Group()
    k = s / 20.0

    def P(pts):
        return Polygon([v * k + (x if i % 2 == 0 else y) for i, v in enumerate(pts)], fillColor=col, strokeColor=None)

    n = name.lower()
    if "sleep" in n:  # crescent moon
        g.add(Circle(x + 10 * k, y + 10 * k, 7 * k, fillColor=col, strokeColor=None))
        g.add(Circle(x + 13 * k, y + 12 * k, 6 * k, fillColor=colors.white, strokeColor=None))
    elif "work" in n:  # briefcase
        g.add(Rect(x + 3 * k, y + 4 * k, 14 * k, 10 * k, rx=1.5 * k, fillColor=col, strokeColor=None))
        g.add(Rect(x + 7.5 * k, y + 14 * k, 5 * k, 3 * k, fillColor=None, strokeColor=col, strokeWidth=1.4 * k))
    elif "lonel" in n or "someone" in n or "you" in n:  # person
        g.add(Circle(x + 10 * k, y + 14 * k, 3.6 * k, fillColor=col, strokeColor=None))
        g.add(Wedge(x + 10 * k, y + 3 * k, 7 * k, 0, 180, fillColor=col, strokeColor=None))
    elif "money" in n or "need" in n:  # coin
        g.add(Circle(x + 10 * k, y + 10 * k, 7.5 * k, fillColor=col, strokeColor=None))
        g.add(_text(x + 10 * k, y + 6.5 * k, "Rs", 6.5 * k, SANS_B, colors.white, "middle"))
    elif "relation" in n or "family" in n:  # two people
        for dx in (6.5, 13.5):
            g.add(Circle(x + dx * k, y + 14 * k, 2.8 * k, fillColor=col, strokeColor=None))
            g.add(Wedge(x + dx * k, y + 4 * k, 5 * k, 0, 180, fillColor=col, strokeColor=None))
    elif "energy" in n:  # bolt
        g.add(P([11, 19, 4, 9, 9, 9, 7, 1, 16, 12, 11, 12]))
    elif "health" in n or "heart" in n:
        g.add(Circle(x + 7 * k, y + 12 * k, 4 * k, fillColor=col, strokeColor=None))
        g.add(Circle(x + 13 * k, y + 12 * k, 4 * k, fillColor=col, strokeColor=None))
        g.add(P([3.3, 10.5, 16.7, 10.5, 10, 3]))
    elif "music" in n or "art" in n:  # note
        g.add(Circle(x + 6 * k, y + 5 * k, 3 * k, fillColor=col, strokeColor=None))
        g.add(Rect(x + 8.2 * k, y + 5 * k, 1.6 * k, 12 * k, fillColor=col, strokeColor=None))
        g.add(P([9.8, 17, 15, 15, 15, 12, 9.8, 14]))
    elif "exercise" in n or "outdoor" in n:  # dumbbell
        g.add(Rect(x + 2 * k, y + 6 * k, 3 * k, 8 * k, fillColor=col, strokeColor=None))
        g.add(Rect(x + 15 * k, y + 6 * k, 3 * k, 8 * k, fillColor=col, strokeColor=None))
        g.add(Rect(x + 5 * k, y + 9 * k, 10 * k, 2 * k, fillColor=col, strokeColor=None))
    elif "phone" in n or "crisis" in n:  # handset
        g.add(Rect(x + 6 * k, y + 2 * k, 8 * k, 16 * k, rx=2 * k, fillColor=col, strokeColor=None))
        g.add(Rect(x + 8 * k, y + 5 * k, 4 * k, 9 * k, fillColor=colors.white, strokeColor=None))
    elif "leaf" in n or "loss" in n or "grief" in n or "pet" in n or "faith" in n:
        lf = Path(fillColor=col, strokeColor=None)
        lf.moveTo(x + 3 * k, y + 3 * k)
        lf.curveTo(x + 3 * k, y + 15 * k, x + 12 * k, y + 19 * k, x + 18 * k, y + 18 * k)
        lf.curveTo(x + 18 * k, y + 8 * k, x + 11 * k, y + 2 * k, x + 3 * k, y + 3 * k)
        lf.closePath()
        g.add(lf)
        g.add(Line(x + 3 * k, y + 3 * k, x + 14 * k, y + 14 * k, strokeColor=colors.white, strokeWidth=0.9 * k))
    elif "anger" in n:  # flame
        g.add(P([10, 19, 15, 10, 13, 3, 7, 3, 5, 10, 8, 13]))
    elif "alcohol" in n or "drug" in n:  # cup
        g.add(P([4, 17, 16, 17, 13, 3, 7, 3]))
    elif "self" in n or "worth" in n or "goal" in n:  # star
        pts = []
        for i in range(10):
            r = 8 if i % 2 == 0 else 3.5
            a = math.pi / 2 + i * math.pi / 5
            pts += [10 + r * math.cos(a), 10 + r * math.sin(a)]
        g.add(P(pts))
    elif "calendar" in n:
        g.add(Rect(x + 2 * k, y + 2 * k, 16 * k, 14 * k, rx=2 * k, fillColor=None, strokeColor=col, strokeWidth=1.6 * k))
        g.add(Rect(x + 2 * k, y + 12 * k, 16 * k, 4 * k, fillColor=col, strokeColor=None))
        for cx_ in (6, 10, 14):
            g.add(Circle(x + cx_ * k, y + 7 * k, 1 * k, fillColor=col, strokeColor=None))
    elif "web" in n or "laptop" in n:
        g.add(Rect(x + 3 * k, y + 6 * k, 14 * k, 10 * k, rx=1 * k, fillColor=None, strokeColor=col, strokeWidth=1.5 * k))
        g.add(Rect(x + 1 * k, y + 3 * k, 18 * k, 2 * k, fillColor=col, strokeColor=None))
    elif "check" in n:
        g.add(Circle(x + 10 * k, y + 10 * k, 8 * k, fillColor=col, strokeColor=None))
        g.add(Line(x + 6 * k, y + 10 * k, x + 9 * k, y + 7 * k, strokeColor=colors.white, strokeWidth=1.6 * k))
        g.add(Line(x + 9 * k, y + 7 * k, x + 14 * k, y + 13 * k, strokeColor=colors.white, strokeWidth=1.6 * k))
    elif "therapy" in n or "professional" in n:  # cross
        g.add(Rect(x + 8 * k, y + 3 * k, 4 * k, 14 * k, fillColor=col, strokeColor=None))
        g.add(Rect(x + 3 * k, y + 8 * k, 14 * k, 4 * k, fillColor=col, strokeColor=None))
    else:
        g.add(Circle(x + 10 * k, y + 10 * k, 4 * k, fillColor=col, strokeColor=None))
    return g


# --------------------------------------------------------------------------- page 1
def landscape(d: Drawing, x0: float, y0: float, w: float, h: float, sun: bool = True) -> None:
    """Morning-light landscape: gradient sky, sun with glow, three layers of soft hills."""
    steps = 36
    for i in range(steps):
        t = i / (steps - 1)
        d.add(Rect(x0, y0 + h * i / steps, w, h / steps + 0.6, fillColor=_mix(C["mist"], C["peach"], t ** 1.3), strokeColor=None))
    if sun:
        sx, sy = x0 + w * 0.74, y0 + h * 0.66
        for r, op in ((h * .30, .10), (h * .22, .16), (h * .15, .28)):
            d.add(Circle(sx, sy, r, fillColor=colors.Color(1, .95, .86, alpha=op), strokeColor=None))
        d.add(Circle(sx, sy, h * .085, fillColor=colors.HexColor("#FBE6CB"), strokeColor=None))
    for base, hexc, ph in ((0.44, "#BCD1C2", 0.0), (0.32, "#9DBBA9", 1.3), (0.18, "#7FA391", 2.6)):
        pts = [x0, y0]
        for j in range(0, 41):
            xx = x0 + w * j / 40
            yy = y0 + h * base + h * 0.07 * math.sin(j / 40 * 2 * math.pi * 1.6 + ph) + h * 0.035 * math.sin(j / 40 * 2 * math.pi * 3.7 + ph * 2)
            pts += [xx, yy]
        pts += [x0 + w, y0]
        d.add(Polygon(pts, fillColor=colors.HexColor(hexc), strokeColor=None))


def hero(w: float, h: float, kicker: str, title: str, sub: str) -> Drawing:
    d = Drawing(w, h)
    landscape(d, 0, 0, w, h)
    d.add(_text(18, h - 26, kicker, 8.5, "Helvetica-Oblique", C["ink"]))
    y = h - 54
    for line in simpleSplit(title, SERIF, 28, w * 0.60):
        d.add(_text(18, y, line, 28, SERIF, C["ink"]))
        y -= 31
    _wrap(d, 18, y - 2, sub, w * 0.52, 9.5, SANS, C["ink"])
    return d


def band(w: float, h: float = 54) -> Drawing:
    d = Drawing(w, h)
    landscape(d, 0, 0, w, h)
    return d


def ranked_pills(items: list[str], w: float) -> Drawing:
    row = 30
    d = Drawing(w, max(row * len(items), row))
    for i, name in enumerate(items[:6]):
        y = d.height - (i + 1) * row + 4
        d.add(_rrect(0, y, w, row - 7, 11.5, C["amberpale"]))
        d.add(Circle(14, y + (row - 7) / 2, 8, fillColor=C["amber"], strokeColor=None))
        d.add(_text(14, y + (row - 7) / 2 - 3.2, str(i + 1), 9, SANS_B, colors.white, "middle"))
        d.add(icon(name, 28, y + 4.5, 14, C["amber"]))
        d.add(_text(48, y + 7, name, 10.5, SANS, C["ink"]))
    return d


def _ribbon(x1, y1, x2, y2, h1, h2, col, alpha=.35) -> Path:
    p = Path(fillColor=colors.Color(col.red, col.green, col.blue, alpha=alpha), strokeColor=None)
    mx = (x1 + x2) / 2
    p.moveTo(x1, y1 + h1 / 2)
    p.curveTo(mx, y1 + h1 / 2, mx, y2 + h2 / 2, x2, y2 + h2 / 2)
    p.lineTo(x2, y2 - h2 / 2)
    p.curveTo(mx, y2 - h2 / 2, mx, y1 - h1 / 2, x1, y1 - h1 / 2)
    p.closePath()
    return p


def flow(pressures: list[str], supports: list[str], w: float) -> Drawing:
    """Pressures (amber) flow into 'You', supports (teal) flow out: a calm Sankey-style balance."""
    left, right = (pressures or ["Nothing chosen"])[:5], (supports or ["Still finding them"])[:4]
    n = max(len(left), len(right))
    row = 30
    h = n * row + 26
    d = Drawing(w, h)
    cw = w * 0.34
    cx, cy = w / 2, (h - 18) / 2
    d.add(_rrect(0, h - 15, 74, 14, 7, C["amberpale"]))
    d.add(_text(37, h - 11, "PRESSURES", 7, SANS_B, C["amber"], "middle"))
    d.add(_rrect(w - 84, h - 15, 84, 14, 7, C["tealpale"]))
    d.add(_text(w - 42, h - 11, "WHAT HELPS", 7, SANS_B, C["teal"], "middle"))

    def ys(k):
        top = h - 30
        return [top - i * ((top - 12) / max(k - 1, 1)) if k > 1 else cy for i in range(k)]

    for name, y in zip(left, ys(len(left))):
        d.add(_ribbon(cw, y, cx - 16, cy, 14, 6, C["amber"]))
        d.add(_rrect(0, y - 11, cw, 22, 7, C["amberpale"], C["amberline"], 0.6))
        d.add(icon(name, 6, y - 7, 14, C["amber"]))
        d.add(_text(25, y - 3, _fit(name, cw - 30, 8), 8, SANS, C["ink"]))
    for name, y in zip(right, ys(len(right))):
        d.add(_ribbon(cx + 16, cy, w - cw, y, 6, 14, C["teal"]))
        d.add(_rrect(w - cw, y - 11, cw, 22, 7, C["tealpale"], colors.HexColor("#B9D6D0"), 0.6))
        d.add(icon(name, w - cw + 6, y - 7, 14, C["teal"]))
        d.add(_text(w - cw + 25, y - 3, _fit(name, cw - 30, 8), 8, SANS, C["ink"]))
    d.add(Circle(cx, cy, 18, fillColor=C["card"], strokeColor=C["ink"], strokeWidth=0.8))
    d.add(icon("you", cx - 6, cy - 1, 12, C["ink"]))
    d.add(_text(cx, cy - 11, "You", 7.5, SERIF_B, C["ink"], "middle"))
    return d


def quote_card(text: str, w: float) -> Drawing:
    h = 70
    d = Drawing(w, h)
    for i in range(20):
        t = i / 19
        d.add(Rect(0, h * i / 20, w, h / 20 + 0.6, fillColor=_mix(C["tealpale"], C["paper"], t), strokeColor=None))
    for j in range(60):  # soft grass strokes along the bottom
        xx = w * 0.55 + j * (w * 0.45 / 60)
        d.add(Line(xx, 0, xx + 3 * math.sin(j), 14 + 10 * abs(math.sin(j * 1.7)), strokeColor=colors.Color(.45, .6, .5, alpha=.35), strokeWidth=0.6))
    d.add(_text(16, h - 40, "“", 44, SERIF_B, C["teal"]))
    _wrap(d, 46, h - 26, text, w * 0.55, 13, "Times-Italic", C["ink"], 16)
    return d


# --------------------------------------------------------------------------- page 2
def gauge(name: str, score: int, mx: int, band: str, complete: bool, w: float) -> Drawing:
    h = 112
    d = Drawing(w, h)
    cx, cy, r1, r2 = w / 2, 26, 60, 47
    segs, gap = 12, 2.2
    filled = round(segs * score / mx) if complete else 0
    cy += 18
    for i in range(segs):
        a0 = 180 - i * (180 / segs)
        a1 = a0 - 180 / segs + gap
        col = _mix(C["bluepale"], C["blue"], 0.35 + 0.65 * i / segs) if i < filled else colors.HexColor("#DCE2E6")
        d.add(Wedge(cx, cy, r1, a1, a0, radius1=r2, fillColor=col, strokeColor=None))
    if complete:
        d.add(_text(cx, cy + 10, str(score), 30, SERIF, C["ink"], "middle"))
        d.add(_text(cx, cy, f"of {mx}", 8, SANS, C["grey"], "middle"))
    else:
        d.add(_text(cx, cy + 2, "short", 13, SERIF, C["grey"], "middle"))
        d.add(_text(cx, cy - 10, "screen", 8.5, SANS, C["grey"], "middle"))
    pw = max(70, len(band) * 5.4 + 20)
    d.add(_rrect(cx - pw / 2, 0, pw, 15, 7.5, C["bluepale"]))
    d.add(_text(cx, 4.5, band.upper(), 7, SANS_B, C["blue"], "middle"))
    d.add(_rrect(cx - 52, h - 16, 104, 16, 8, C["bluepale"]))
    d.add(_text(cx, h - 11, name.upper(), 7.5, SANS_B, C["blue"], "middle"))
    return d


def dot_matrix(title: str, items: list[dict], w: float) -> Drawing:
    row, head = 15.5, 30
    h = head + row * len(items) + 8
    d = Drawing(w, h)
    d.add(_rrect(0, 0, w, h, 9, C["card"], C["line"], 0.6))
    d.add(_text(10, h - 15, title, 9, SANS_B, C["ink"]))
    cols = [("Not", "at all"), ("Several", "days"), ("Over", "half"), ("Nearly", "every day")]
    cx0 = w - 4 * 24 - 4
    for j, (c1, c2) in enumerate(cols):
        d.add(_text(cx0 + j * 24 + 12, h - 20, c1, 5.6, SANS, C["grey"], "middle"))
        d.add(_text(cx0 + j * 24 + 12, h - 26.5, c2, 5.6, SANS, C["grey"], "middle"))
    for i, it in enumerate(items):
        y = h - head - i * row - 6
        if i % 2 == 0:
            d.add(Rect(4, y - 5, w - 8, row, fillColor=colors.HexColor("#F8F6F1"), strokeColor=None))
        label = f"{i + 1}. {it['label']}"
        d.add(_text(10, y - 1, _fit(label, cx0 - 14, 7.2), 7.2, SANS, C["ink"]))
        for j in range(4):
            x = cx0 + j * 24 + 12
            if it["value"] is not None and it["value"] == j:
                d.add(Circle(x, y + 1.5, 3.8, fillColor=C["blue"], strokeColor=None))
            else:
                d.add(Circle(x, y + 1.5, 3.2, fillColor=None, strokeColor=colors.HexColor("#C5CDD2"), strokeWidth=0.6))
        if it["value"] is None:
            d.add(_text(cx0 + 2, y - 1, "not asked", 6.5, "Helvetica-Oblique", C["grey"]))
    return d


def pattern_card(name: str, mean: float, blurb: str, w: float, icon_name: str) -> Drawing:
    h = 78
    d = Drawing(w, h)
    d.add(_rrect(0, 0, w, h, 9, C["card"], C["line"], 0.6))
    d.add(icon(icon_name, 9, h - 24, 14, C["blue"]))
    _wrap(d, 28, h - 16, name, w - 34, 8, SANS_B, C["ink"], 10)
    level = round(mean)
    d.add(_text(10, h - 56, f"{level} of 3", 24, SERIF, C["ink"]))
    sw = (w - 26) / 3
    for i in range(3):
        d.add(_rrect(10 + i * (sw + 3), h - 70, sw, 6, 3, C["blue"] if i < level else colors.HexColor("#DCE2E6")))
    _wrap(d, 10, h - 84, blurb, w - 20, 7, SANS, C["grey"], 9)
    return d


# --------------------------------------------------------------------------- pages 3-5
WHO_STYLE = {"On your own": ("amberpale", "amber"), "With someone": ("tealpale", "teal"),
             "With a professional": ("bluepale", "blue")}


def pill(d: Drawing, x: float, y: float, text: str, bg, fg, size: float = 6.5) -> float:
    from reportlab.pdfbase.pdfmetrics import stringWidth
    pw = stringWidth(text.upper(), SANS_B, size) + 12
    d.add(_rrect(x, y, pw, size + 6, (size + 6) / 2, bg))
    d.add(_text(x + pw / 2, y + 3.2, text.upper(), size, SANS_B, fg, "middle"))
    return pw


def support_row(name: str, desc: str, available: bool, w: float, icon_name: str) -> Drawing:
    h = 48
    d = Drawing(w, h)
    bg, line, col = (C["tealpale"], None, C["teal"]) if available else (C["card"], C["amberline"], C["amber"])
    d.add(_rrect(0, 2, w, h - 4, 10, bg, line, 0.8, None if available else [3, 2]))
    d.add(Circle(24, h / 2, 14, fillColor=colors.white, strokeColor=None))
    d.add(icon(icon_name, 15, h / 2 - 9, 18, col))
    d.add(_text(48, h - 18, name, 11, SERIF_B, C["ink"]))
    _wrap(d, 48, h - 30, desc, w - 160, 7.5, SANS, C["grey"], 9)
    label = "Available" if available else "Not yet found"
    pw = 86
    d.add(_rrect(w - pw - 10, h / 2 - 9, pw, 18, 9, colors.white if available else C["amberpale"],
                 None if available else C["amberline"], 0.6, None if available else [2, 2]))
    d.add(icon("check" if available else "dot", w - pw - 4, h / 2 - 6, 12, col))
    d.add(_text(w - pw / 2 - 2, h / 2 - 3, label, 8, SANS_B, col, "middle"))
    return d


def timeline_head(w: float) -> Drawing:
    d = Drawing(w, 30)
    cw = w / 3
    d.add(Line(cw / 2, 9, w - cw / 2, 9, strokeColor=C["blue2"], strokeWidth=0.8))
    for i, t in enumerate(("TODAY", "THIS WEEK", "THIS MONTH")):
        cx = cw * i + cw / 2
        d.add(_rrect(cx - 40, 16, 80, 14, 7, C["bluepale"]))
        d.add(_text(cx, 20.5, t, 7.5, SANS_B, C["blue"], "middle"))
        d.add(Circle(cx, 9, 3.6, fillColor=colors.white, strokeColor=C["blue"], strokeWidth=1.2))
    return d


def step_card(text: str, who: str, w: float, icon_name: str) -> Drawing:
    lines = simpleSplit(text, SANS, 8, w - 36)
    h = max(52, 26 + len(lines) * 10)
    d = Drawing(w, h)
    d.add(_rrect(0, 0, w, h, 8, C["card"], C["line"], 0.6))
    bg, fg = WHO_STYLE.get(who, ("bluepale", "blue"))
    d.add(icon(icon_name, 7, h - 22, 14, C[fg]))
    y = h - 12
    for line in lines:
        d.add(_text(28, y, line, 8, SANS, C["ink"]))
        y -= 10
    pill(d, 28, 5, who, C[bg], C[fg], 5.8)
    return d


def tracker(steps: list[tuple[str, str]], start, w: float) -> Drawing:
    import datetime as _dt
    rows = steps[:5]
    row, head = 21, 26
    h = head + row * len(rows) + 6
    d = Drawing(w, h)
    d.add(_rrect(0, 0, w, h, 9, C["card"], C["line"], 0.6))
    lw = w * 0.46
    d.add(_text(10, h - 16, "SMALL STEP", 7, SANS_B, C["ink"]))
    cwid = (w - lw - 10) / 7
    for j in range(7):
        day = start + _dt.timedelta(days=j)
        cx = lw + cwid * j + cwid / 2
        d.add(_text(cx, h - 13, day.strftime("%a").upper(), 6.5, SANS_B, C["ink"], "middle"))
        d.add(_text(cx, h - 21, day.strftime("%d %b"), 5.5, SANS, C["grey"], "middle"))
    for i, (st, ic) in enumerate(rows):
        y = h - head - (i + 1) * row + 8
        if i % 2 == 0:
            d.add(Rect(4, y - 6, w - 8, row, fillColor=colors.HexColor("#F8F6F1"), strokeColor=None))
        d.add(icon(ic, 9, y - 2, 11, C["blue"]))
        _wrap(d, 25, y + 4, _fit(st, (lw - 30) * 2, 7), lw - 30, 7, SANS, C["ink"], 8)
        for j in range(7):
            cx = lw + cwid * j + cwid / 2
            d.add(Circle(cx, y + 1.5, 4.6, fillColor=None, strokeColor=colors.HexColor("#AFC3D2"), strokeWidth=0.8))
    return d


def speech_bubble(title: str, text: str, w: float) -> Drawing:
    lines = simpleSplit(text, "Times-Italic", 11.5, w - 70)
    h = 44 + len(lines) * 15
    d = Drawing(w, h + 10)
    d.add(_rrect(0, 10, w, h, 14, C["bluepale"]))
    d.add(Polygon([30, 12, 46, 12, 28, 0], fillColor=C["bluepale"], strokeColor=None))
    d.add(Circle(28, h - 12, 13, fillColor=colors.white, strokeColor=None))
    for dx in (-5, 0, 5):
        d.add(Circle(28 + dx, h - 12, 1.6, fillColor=C["blue"], strokeColor=None))
    d.add(_text(50, h - 16, title, 13, SERIF, C["ink"]))
    y = h - 34
    for line in lines:
        d.add(_text(50, y, line, 11.5, "Times-Italic", C["ink"]))
        y -= 15
    return d


def calendar_tile(date_text: str, note: str, w: float) -> Drawing:
    h = 78
    d = Drawing(w, h)
    d.add(_rrect(0, 0, w, h, 12, C["card"], C["line"], 0.6))
    d.add(_rrect(14, h / 2 - 20, 40, 40, 8, C["bluepale"]))
    d.add(icon("calendar", 22, h / 2 - 12, 24, C["blue"]))
    d.add(_text(66, h - 22, "YOUR NEXT CHECK-IN", 7.5, SANS_B, C["blue"]))
    d.add(_text(66, h - 46, date_text, 22, SERIF, C["ink"]))
    _wrap(d, 66, h - 60, note, w - 80, 7.5, SANS, C["grey"], 9)
    return d


def helpline_row(name: str, desc: str, number: str, w: float, icon_name: str = "phone") -> Drawing:
    h = 40
    d = Drawing(w, h)
    d.add(Line(0, 0.5, w, 0.5, strokeColor=C["line"], strokeWidth=0.5))
    d.add(Circle(18, h / 2, 13, fillColor=C["tealpale"], strokeColor=None))
    d.add(icon(icon_name, 10, h / 2 - 8, 16, C["teal"]))
    d.add(_text(40, h - 16, name, 10, SANS_B, C["ink"]))
    d.add(_text(40, h - 28, _fit(desc, w - 180, 7.5), 7.5, SANS, C["grey"]))
    pw = 110
    d.add(_rrect(w - pw, h / 2 - 10, pw, 20, 10, C["tealpale"]))
    d.add(_text(w - pw / 2, h / 2 - 3.5, number, 10, SANS_B, C["teal"], "middle"))
    return d


def wallet_card(w: float) -> Drawing:
    h = 104
    d = Drawing(w, h + 16)
    d.add(Line(0, h + 9, w, h + 9, strokeColor=C["grey"], strokeWidth=0.6, strokeDashArray=[3, 3]))
    d.add(_rrect(w / 2 - 92, h + 3, 184, 12, 6, C["paper"]))
    d.add(_text(w / 2, h + 6.5, "  CUT OUT AND KEEP IN YOUR WALLET  ", 6.5, SANS_B, C["grey"], "middle"))
    d.add(_rrect(0, 0, w, h, 12, C["card"], C["grey"], 0.8, [4, 3]))
    d.add(_text(12, h - 30, "My support card", 15, "Times-Italic", C["ink"]))
    _wrap(d, 12, h - 46, "If things get hard: move somewhere safer, call someone I trust, or call one of these numbers.",
          w * 0.42, 7.5, SANS, C["grey"], 9.5)
    from reportlab.graphics.barcode.qr import QrCodeWidget
    qr = QrCodeWidget("tel:14416", barBorder=0, barWidth=40, barHeight=40)
    qg = Group(qr)
    qg.translate(w - 52, 10)
    d.add(qg)
    d.add(_text(w - 32, 4, "scan to call", 5.5, SANS, C["grey"], "middle"))
    x = w * 0.46
    for i, (nm, num, ic) in enumerate((("Tele-MANAS", "14416  ·  free, 24/7", "phone"),
                                       ("Emergency", "112", "phone"), ("findahelpline.com", "other countries", "web"))):
        y = h - 26 - i * 28
        d.add(icon(ic, x, y - 4, 14, C["teal"]))
        d.add(_text(x + 20, y + 2, nm, 9, SANS_B, C["ink"]))
        d.add(_text(x + 20, y - 8, num, 7.5, SANS, C["grey"]))
    return d
