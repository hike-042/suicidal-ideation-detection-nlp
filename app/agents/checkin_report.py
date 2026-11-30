"""
PDF report for a finished check-in, built in memory from the canonical report model
(app/agents/report_model.py). Nothing is written to disk or logged. Charts are reportlab vector
drawings, so they stay sharp at any zoom or print size.

Layout follows research/REPORT_DESIGN_SPEC.md:
  personal     : P1 my experience, P2 health snapshot, P3 life and support, P4 action plan,
                 P5 next chapter (doctor script, next check-in, resources, cut-out support card)
  professional : one-page summary for a doctor or counsellor (only when the person asks for it)
"""

from __future__ import annotations

import io
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

C = {k: colors.HexColor(v) for k, v in {
    "ink": "#24313A", "paper": "#F7F7F3", "blue": "#376A91", "teal": "#397E75", "amber": "#B77925",
    "red": "#B64E4E", "grey": "#87939A", "pale": "#E8F0F5", "line": "#DDE3E6", "tealpale": "#E4F0EE",
    "amberpale": "#F7EDDC", "redpale": "#F6E3E3", "bluemid": "#9DB9CE"}.items()}
BANDS = [colors.HexColor(c) for c in ("#EEF3F6", "#DCE7EF", "#C3D6E4", "#A7C2D7", "#89ABC7")]
FREQ = ("Not at all", "Several days", "More than half", "Nearly every day")
W = A4[0] - 30 * mm

_b = ParagraphStyle("b", fontName="Helvetica", fontSize=10.5, leading=15.5, textColor=C["ink"])
S = {
    "kicker": ParagraphStyle("k", _b, fontName="Helvetica-Bold", fontSize=8, leading=11, textColor=C["blue"], spaceAfter=3),
    "title": ParagraphStyle("t", _b, fontName="Helvetica-Bold", fontSize=24, leading=29, spaceAfter=4),
    "sub": ParagraphStyle("s", _b, fontSize=11, leading=15, textColor=C["grey"], spaceAfter=12),
    "h2": ParagraphStyle("h2", _b, fontName="Helvetica-Bold", fontSize=15, leading=19, spaceBefore=12, spaceAfter=6),
    "h3": ParagraphStyle("h3", _b, fontName="Helvetica-Bold", fontSize=11, leading=14.5, spaceAfter=3),
    "p": ParagraphStyle("p", _b, spaceAfter=4),
    "small": ParagraphStyle("sm", _b, fontSize=9, leading=12.5, textColor=C["grey"]),
    "quote": ParagraphStyle("q", _b, fontName="Helvetica-Oblique", fontSize=11, leading=16, textColor=C["ink"]),
    "chip": ParagraphStyle("c", _b, fontName="Helvetica-Bold", fontSize=7.5, leading=10, textColor=C["blue"]),
    "white": ParagraphStyle("w", _b, textColor=colors.white),
    "cell": ParagraphStyle("cell", _b, fontSize=9.5, leading=13),
    "chipamber": ParagraphStyle("ca", _b, fontName="Helvetica-Bold", fontSize=7.5, leading=10, textColor=C["amber"]),
    "whiteh": ParagraphStyle("wh", _b, fontName="Helvetica-Bold", fontSize=13, leading=17, textColor=colors.white),
}


def P(text: str, style: str = "p") -> Paragraph:
    return Paragraph(escape(text), S[style])


def panel(content: list, bg, border=None, pad: float = 10, width: float = W) -> Table:
    t = Table([[content]], colWidths=[width])
    style = [("BACKGROUND", (0, 0), (-1, -1), bg), ("LEFTPADDING", (0, 0), (-1, -1), pad + 2),
             ("RIGHTPADDING", (0, 0), (-1, -1), pad), ("TOPPADDING", (0, 0), (-1, -1), pad),
             ("BOTTOMPADDING", (0, 0), (-1, -1), pad), ("VALIGN", (0, 0), (-1, -1), "TOP")]
    if border is not None:
        style.append(("LINEBEFORE", (0, 0), (0, -1), 3.5, border))
    t.setStyle(TableStyle(style))
    return t


def header(kicker: str, title: str, sub: str | None = None) -> list:
    out = [P(kicker.upper(), "kicker"), P(title, "title")]
    return out + ([P(sub, "sub")] if sub else [Spacer(1, 8)])


# --------------------------------------------------------------------------- charts
def scale(name: str, g: dict, cuts: list) -> Drawing:
    d = Drawing(W, 48)
    mx = cuts[-1][1] + 1
    sc = W / mx
    for i, (lo, hi, label) in enumerate(cuts):
        d.add(Rect(lo * sc, 16, (hi - lo + 1) * sc - 1.5, 9, fillColor=BANDS[min(i, 4)], strokeColor=None))
        d.add(String(lo * sc + 1, 5, label, fontName="Helvetica", fontSize=7, fillColor=C["grey"]))
    d.add(String(0, 36, name, fontName="Helvetica-Bold", fontSize=10.5, fillColor=C["ink"]))
    if g["complete"]:
        x = (g["score"] + 0.5) * sc
        d.add(Polygon([x - 5, 31, x + 5, 31, x, 24], fillColor=C["ink"], strokeColor=None))
        d.add(Rect(x - 1, 14, 2, 13, fillColor=C["ink"], strokeColor=None))
        d.add(String(W, 36, f"{g['score']} of {g['max']}  ·  {g['band']}",
                     fontName="Helvetica", fontSize=10, fillColor=C["ink"], textAnchor="end"))
    else:
        d.add(String(W, 36, f"Short screen: {g['band']} (full questionnaire not needed)", fontName="Helvetica",
                     fontSize=9, fillColor=C["grey"], textAnchor="end"))
    return d


def freq_bars(items: list[dict]) -> Drawing:
    row, lw = 12.5, 60 * mm
    h = row * len(items) + 18
    d = Drawing(W, h)
    track = W - lw
    for j, word in enumerate(FREQ):
        x = lw + track * j / 3
        d.add(Line(x, 12, x, h, strokeColor=C["line"], strokeWidth=0.5))
        d.add(String(x, 2, word, fontName="Helvetica", fontSize=6.5, fillColor=C["grey"],
                     textAnchor="start" if j == 0 else "end" if j == 3 else "middle"))
    for i, it in enumerate(items):
        y = h - 12 - i * row
        d.add(String(0, y + 1, it["label"], fontName="Helvetica", fontSize=8.5, fillColor=C["ink"]))
        if it["value"] is None:
            d.add(String(lw + 3, y + 1, "not asked", fontName="Helvetica-Oblique", fontSize=7.5, fillColor=C["grey"]))
            continue
        d.add(Rect(lw, y - 1, track, 8, fillColor=C["pale"], strokeColor=None))
        d.add(Rect(lw, y - 1, max(track * it["value"] / 3, 2.5), 8,
                   fillColor=C["blue"] if it["value"] >= 2 else C["bluemid"], strokeColor=None))
    return d


def clusters_chart(clusters: list[dict]) -> Drawing:
    row, lw = 17, 62 * mm
    d = Drawing(W, row * len(clusters) + 4)
    track = W - lw - 22
    for i, c in enumerate(clusters):
        y = d.height - 13 - i * row
        d.add(String(0, y + 1, c["name"], fontName="Helvetica", fontSize=9, fillColor=C["ink"]))
        d.add(Rect(lw, y - 1, track, 9, fillColor=C["pale"], strokeColor=None))
        d.add(Rect(lw, y - 1, max(track * c["mean"] / 3, 2.5), 9, fillColor=C["blue"], strokeColor=None))
        d.add(String(W, y + 1, f"{c['mean']:.1f}/3", fontName="Helvetica", fontSize=8, fillColor=C["grey"], textAnchor="end"))
    return d


def dot_list(items: list[str], color, empty: str) -> list:
    if not items:
        return [P(empty, "small")]
    hexc = "#" + color.hexval()[2:]
    return [Paragraph(f'<font color="{hexc}">&#9679;</font>&nbsp;&nbsp;{escape(x)}', S["p"]) for x in items]


def tick_box() -> Drawing:
    d = Drawing(12, 12)
    d.add(Rect(1, 1, 10, 10, fillColor=None, strokeColor=C["grey"], strokeWidth=0.8))
    return d


def who_chip(who: str) -> Paragraph:
    return P(who.upper(), "chip")


# --------------------------------------------------------------------------- pages
def page_experience(r: dict) -> list:
    out = header("Mental health check-in  ·  personal report  ·  " + r["date"],
                 "Understanding what you've been going through",
                 "Thank you for taking the time to do this. Talking about hard things isn't easy. You don't need to read "
                 "everything at once. Start with your next step.")
    pr = r["plan"]["priority"]
    if r["show_safety_first"]:
        out += [panel([P("Your safety comes first", "whiteh"), P(r["urgency_text"], "white"),
                       P("Tele-MANAS 14416 (India, 24/7)  ·  Emergency 112  ·  findahelpline.com", "white")], C["red"]), Spacer(1, 10)]
    nxt = [P("YOUR NEXT STEP", "kicker"), P(pr["title"], "h3"), P(pr["step"]), who_chip(pr["who"])]
    if r["urgency"] in ("soon", "today"):
        nxt.insert(1, P(r["urgency_text"]))
    out += [panel(nxt, C["pale"], C["blue"]), Spacer(1, 6)]
    out += [P("What you shared", "h2")] + [P(t) for t in r["reflection"][:4]]
    if r["heaviest"]:
        out += [P("What feels heaviest right now", "h2"),
                P("Based on the areas you chose, not a measure of how severe each one is.", "small"), Spacer(1, 4)]
        rows = [[P(f"{i}", "h3"), P(x)] for i, x in enumerate(r["heaviest"], 1)]
        t = Table(rows, colWidths=[10 * mm, W - 10 * mm])
        t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -2), 0.4, C["line"]), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                               ("TEXTCOLOR", (0, 0), (0, -1), C["amber"])]))
        out.append(t)
    out += [Spacer(1, 10), panel([P("SOMETHING WORTH REMEMBERING", "kicker"), P(r["support"]["remember"])],
                                 C["tealpale"], C["teal"])]
    return out


def page_snapshot(r: dict, ins: dict) -> list:
    s = r["snapshot"]
    out = header("Your emotional health snapshot", "How the past two weeks have felt",
                 "Screening results, not a diagnosis.")
    cuts = {g["key"]: g["cuts"] for g in ins["gauges"]}
    for g in ins["gauges"]:
        block = [scale(g["name"], g, cuts[g["key"]])]
        txt = s["severity_text"].get(g["key"])
        if txt:
            block.append(P(txt, "small"))
        out += [KeepTogether(block + [Spacer(1, 8)])]
    out += [P(s["explainer"], "small")]
    if s["mood_asked"]:
        out += [P("How often each experience came up", "h2"),
                P(f"You reported {s['frequent_count']} of {s['mood_asked']} mood experiences on more than half the days.", "p"),
                P("Mood", "h3"), freq_bars(s["mood"]), Spacer(1, 2), P("Worry", "h3"), freq_bars(s["worry"])]
    if s["clusters"]:
        out += [KeepTogether([P("Patterns within your mood answers", "h2"),
                              P("Average of related answers (0 = not at all, 3 = nearly every day). An exploratory view, "
                                "not a validated sub-score.", "small"), Spacer(1, 4), clusters_chart(s["clusters"])])]
    return out


def page_life(r: dict) -> list:
    sup = r["support"]
    out = header("Your life and support", "What weighs on you, and what helps",
                 "Counts describe what you chose. They don't measure how strong each one is.")
    left = [P(f"PRESSURES  ·  {len(r['heaviest'])}", "kicker")] + dot_list(r["heaviest"], C["amber"], "None chosen")
    right = [P(f"WHAT HELPS  ·  {len(sup['strengths'])}", "kicker")] + dot_list(sup["strengths"], C["teal"], "Still finding them, and that's okay")
    t = Table([[left, right]], colWidths=[W / 2 - 3 * mm, W / 2 - 3 * mm], spaceBefore=4)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 0), C["amberpale"]), ("BACKGROUND", (1, 0), (1, 0), C["tealpale"]),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 12),
                           ("TOPPADDING", (0, 0), (-1, -1), 10), ("BOTTOMPADDING", (0, 0), (-1, -1), 10)]))
    out += [t, P("Who could support you", "h2")]
    rows = [[P(x), P("AVAILABLE", "chip")] for x in sup["available"]] + [[P(x), P("NOT YET FOUND", "chipamber")] for x in sup["gaps"]]
    st = Table(rows, colWidths=[W - 40 * mm, 40 * mm])
    st.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -2), 0.4, C["line"]), ("TOPPADDING", (0, 0), (-1, -1), 5),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    out.append(st)
    if sup["wanted"]:
        out += [Spacer(1, 4), P("You said you'd like: " + ", ".join(sup["wanted"]) + ".", "small")]
    out += [P("Your safety and support", "h2"), P(r["safety_note"])]
    out += [Spacer(1, 8), panel([P("WHAT I WANT SOMEONE TO UNDERSTAND", "kicker"),
                                 P("A page you can show a person you trust, if you choose to. It leaves out private details.", "small"),
                                 Spacer(1, 4)] + [P(x, "quote") for x in r["understand"]], C["paper"], C["teal"])]
    return out


def page_plan(r: dict) -> list:
    pl = r["plan"]
    pr = pl["priority"]
    out = header("Your action plan", "One step at a time",
                 "You don't need to do everything here. Start with your first priority.")
    out += [panel([P("YOUR FIRST PRIORITY", "kicker"), P(pr["title"], "h3"), P(pr["step"]), who_chip(pr["who"])],
                  C["pale"], C["blue"]), Spacer(1, 10)]

    def col(title: str, steps: list[dict]) -> list:
        body = [P(title.upper(), "kicker")]
        for s in steps:
            body += [P(s["text"]), who_chip(s["who"]), Spacer(1, 6)]
        return body or [P("-", "small")]

    cw = (W - 8 * mm) / 3
    t = Table([[col("Today", pl["today"] or [{"text": pr["step"], "who": pr["who"]}]), col("This week", pl["this_week"]),
                col("This month", pl["this_month"])]], colWidths=[cw] * 3)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBEFORE", (1, 0), (-1, -1), 0.5, C["line"]),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8)]))
    out += [t, Spacer(1, 6), panel([P("WHAT THIS CHECK-IN CAN DO FOR YOU", "kicker"), P("  ·  ".join(pl["service_offers"]) + ".", "small")],
                                   C["paper"], None, pad=8)]
    steps = [pr["step"]] + [s["text"] for s in pl["today"] + pl["this_week"]][:2]
    rows = [["Day", "One small step", "Done"]] + [[str(d), P(steps[(d - 1) % len(steps)], "cell"), tick_box()] for d in range(1, 8)]
    tr = Table(rows, colWidths=[14 * mm, W - 34 * mm, 20 * mm], repeatRows=1)
    tr.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 9),
                            ("TEXTCOLOR", (0, 0), (-1, 0), C["blue"]), ("LINEBELOW", (0, 0), (-1, -1), 0.4, C["line"]),
                            ("ALIGN", (2, 0), (2, -1), "CENTER"),
                            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
    out += [KeepTogether([P("My seven-day small steps", "h2"),
                          P("Tick a day only if you want to. Missing a day is not failure.", "small"), Spacer(1, 4), tr])]
    return out


def page_next(r: dict, resources: list[dict]) -> list:
    fu = r["follow_up"]
    out = header("Your next chapter", "Keeping this useful after today")
    out += [panel([P("WHAT TO SAY TO A DOCTOR OR COUNSELLOR", "kicker"), P("“" + r["doctor_script"] + "”", "quote"),
                   Spacer(1, 3), P("You can read this out, show it, or change the words.", "small")], C["paper"], C["blue"])]
    out += [P("Your next check-in", "h2"), P((f"Suggested date: {fu['date']}. " if fu["date"] else "") + fu["text"]),
            P("Changes worth noticing: sleep, energy, interest in things, how often worry takes over, and whether you have "
              "someone to talk to. On the mood questionnaire, a change of about 5 to 6 points is usually more than "
              "day-to-day ups and downs. A smaller change can still matter to you.", "small")]
    out += [P("People you can talk to", "h2")]
    rt = Table([[P(x["name"]), P(x["contact"], "h3")] for x in resources], colWidths=[W - 55 * mm, 55 * mm])
    rt.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -2), 0.4, C["line"]), ("TOPPADDING", (0, 0), (-1, -1), 4),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    out.append(rt)
    card = Table([[[P("MY SUPPORT CARD", "kicker"),
                    P("If things get hard: move somewhere safer, contact someone I trust, use my safety plan, "
                      "or call for help.", "small"),
                    P("Tele-MANAS  14416   ·   Emergency  112", "h3")]]], colWidths=[88 * mm])
    card.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, C["grey"], None, (3, 3)), ("LEFTPADDING", (0, 0), (-1, -1), 10),
                              ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    out += [Spacer(1, 12), KeepTogether([P("✂  Cut out and keep in your wallet", "small"), Spacer(1, 3), card])]
    return out


def page_professional(r: dict) -> list:
    c = r["clinical"]
    out = header("Summary for a doctor or counsellor  ·  " + r["date"], "Self-reported screening summary",
                 "Shared by the person who completed the check-in. Screening information, not a diagnosis.")

    def scale_line(name: str, s: dict, mx: int) -> str:
        return f"{name}: {s['score']}/{mx} ({s['band']})" if s["complete"] else f"{name}: short screen, {s['band']}"

    items = lambda xs: "  ".join(f"{x['item']}:{'-' if x['response'] is None else x['response']}" for x in xs)
    yn = lambda d: ", ".join(f"{k.upper()} {v}" for k, v in d.items() if v is not None) or "not asked"
    rows = [
        ["Main concerns", ", ".join(c["concerns"]) or "none selected"],
        ["PHQ-9", scale_line("Total", c["phq9"], 27) + "   ·   items " + items(c["phq9"]["items"])],
        ["PHQ-9 item 9", "not asked" if c["phq9"]["item9"] is None else FREQ[c["phq9"]["item9"]]],
        ["GAD-7", scale_line("Total", c["gad7"], 21) + "   ·   items " + items(c["gad7"]["items"])],
        ["ASQ", yn(c["asq"])],
        ["C-SSRS screener", yn(c["cssrs"])],
        ["Safe right now", c["safe_now"] or "not asked"],
        ["Harm to others", yn(c["harm"])],
        ["Disposition", f"urgency: {c['disposition']['urgency']}" + (
            "; " + "; ".join(c["disposition"]["reasons"]) if c["disposition"]["reasons"] else "")],
        ["Support", c["support"] or "not asked"],
        ["Strengths", ", ".join(c["strengths"]) or "none selected"],
    ]
    t = Table([[P(k, "h3"), P(v)] for k, v in rows], colWidths=[40 * mm, W - 40 * mm])
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, C["line"]), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    out += [t, Spacer(1, 10), panel([P("LIMITATIONS", "kicker"), P(c["limitations"], "small")], C["amberpale"], C["amber"])]
    return out


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(C["grey"])
    canvas.drawString(15 * mm, 9 * mm, "Screening support tool, not a diagnosis.  In crisis: Tele-MANAS 14416  ·  Emergency 112")
    canvas.drawRightString(A4[0] - 15 * mm, 9 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(result: dict, mode: str = "personal") -> bytes:
    r = result["report"]
    if mode == "professional":
        story = page_professional(r)
    else:
        story = (page_experience(r) + [PageBreak()] + page_snapshot(r, result["insights"]) + [PageBreak()]
                 + page_life(r) + [PageBreak()] + page_plan(r) + [PageBreak()] + page_next(r, result["resources"]))
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=15 * mm, bottomMargin=16 * mm,
                      title="My check-in report" if mode != "professional" else "Check-in summary for a professional",
                      author="Guided check-in").build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()
