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
from reportlab.platypus import (Flowable, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from app.agents import report_visuals as V

C = {k: colors.HexColor(v) for k, v in {
    "ink": "#24313A", "paper": "#F7F4EE", "card": "#FFFDF9", "blue": "#376A91", "teal": "#397E75", "amber": "#B77925",
    "red": "#B64E4E", "grey": "#87939A", "pale": "#E8F0F5", "line": "#DDE3E6", "tealpale": "#E4F0EE",
    "amberpale": "#F7EDDC", "redpale": "#F6E3E3", "bluemid": "#9DB9CE"}.items()}
BANDS = [colors.HexColor(c) for c in ("#EEF3F6", "#DCE7EF", "#C3D6E4", "#A7C2D7", "#89ABC7")]
FREQ = ("Not at all", "Several days", "More than half", "Nearly every day")
W = A4[0] - 30 * mm

_b = ParagraphStyle("b", fontName="Helvetica", fontSize=10.5, leading=15.5, textColor=C["ink"])
S = {
    "kicker": ParagraphStyle("k", _b, fontName="Helvetica-Bold", fontSize=8, leading=11, textColor=C["blue"], spaceAfter=3),
    "title": ParagraphStyle("t", _b, fontName="Times-Roman", fontSize=28, leading=32, spaceAfter=4),
    "sub": ParagraphStyle("s", _b, fontSize=11, leading=15, textColor=C["grey"], spaceAfter=12),
    "h2": ParagraphStyle("h2", _b, fontName="Times-Roman", fontSize=17, leading=21, spaceBefore=12, spaceAfter=6),
    "num": ParagraphStyle("num", _b, fontName="Times-Italic", fontSize=11, leading=13, textColor=C["grey"], spaceBefore=6),
    "h3": ParagraphStyle("h3", _b, fontName="Helvetica-Bold", fontSize=11, leading=14.5, spaceAfter=3),
    "p": ParagraphStyle("p", _b, spaceAfter=4),
    "small": ParagraphStyle("sm", _b, fontSize=9, leading=12.5, textColor=C["grey"]),
    "quote": ParagraphStyle("q", _b, fontName="Times-Italic", fontSize=12.5, leading=17, textColor=C["ink"]),
    "chip": ParagraphStyle("c", _b, fontName="Helvetica-Bold", fontSize=7.5, leading=10, textColor=C["blue"]),
    "white": ParagraphStyle("w", _b, textColor=colors.white),
    "cell": ParagraphStyle("cell", _b, fontSize=9.5, leading=13),
    "chipamber": ParagraphStyle("ca", _b, fontName="Helvetica-Bold", fontSize=7.5, leading=10, textColor=C["amber"]),
    "whiteh": ParagraphStyle("wh", _b, fontName="Helvetica-Bold", fontSize=13, leading=17, textColor=colors.white),
}


def P(text: str, style: str = "p") -> Paragraph:
    return Paragraph(escape(text), S[style])


def panel(content: list, bg, border=None, pad: float = 10, width: float = W) -> Table:
    t = Table([[content]], colWidths=[width], cornerRadii=[8, 8, 8, 8])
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
def section(num: str, title: str) -> list:
    return ([P(num, "num")] if num else []) + [P(title, "h2")]


def page_experience(r: dict) -> list:
    pr = r["plan"]["priority"]
    out = []
    if r["show_safety_first"]:
        out += [panel([P("Your safety comes first", "whiteh"), P(r["urgency_text"], "white"),
                       P("Tele-MANAS 14416 (India, 24/7)  ·  Emergency 112  ·  findahelpline.com", "white")], C["red"]), Spacer(1, 8)]
    out += [V.hero(W, 150, "Check-in report", "What you told us, and what to do next", ""), Spacer(1, 10)]
    leaf = Drawing(34, 34)
    leaf.add(V.Circle(17, 17, 16, fillColor=C["tealpale"], strokeColor=None))
    leaf.add(V.icon("leaf", 8, 7, 18, C["teal"]))
    body = [P("YOUR NEXT STEP", "kicker")]
    if r["urgency"] in ("soon", "today"):
        body.append(P(r["urgency_text"], "small"))
    body += [P(f"{pr['title']}. {pr['step']}", "h3")]
    card = Table([[leaf, body, P(pr["who"].upper(), "chip")]], colWidths=[14 * mm, W - 52 * mm, 34 * mm],
                 cornerRadii=[10, 10, 10, 10])
    card.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), C["card"]), ("BOX", (0, 0), (-1, -1), 0.6, C["line"]),
                              ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 10),
                              ("BOTTOMPADDING", (0, 0), (-1, -1), 10), ("LEFTPADDING", (0, 0), (-1, -1), 8)]))
    out += [card, Spacer(1, 6)]
    half = (W - 8 * mm) / 2
    left = section("01", "What feels heaviest") + [V.ranked_pills(r["heaviest"] or ["Nothing chosen"], half)]
    right = section("02", "Pressures and what helps") + [V.flow(r["heaviest"], r["support"]["strengths"], half)]
    cols = Table([[left, right]], colWidths=[half + 4 * mm, half + 4 * mm])
    cols.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                              ("RIGHTPADDING", (0, 0), (-1, -1), 4 * mm)]))
    out += [cols]
    out += section("", "What you shared") + [P(t) for t in r["reflection"]]
    return out


BLURBS = {
    "Mood and how you see yourself": "How often you've felt low, lost interest, or been hard on yourself.",
    "Sleep, energy and appetite": "How your body has been coping: rest, energy and eating.",
    "Concentration and movement": "Focus, and feeling slowed down or restless.",
}
CLUSTER_ICON = {"Mood and how you see yourself": "self", "Sleep, energy and appetite": "sleep",
                "Concentration and movement": "energy"}


def page_snapshot(r: dict, ins: dict) -> list:
    s = r["snapshot"]
    out = [P("How the past two weeks have felt", "title"),
           P("Last 14 days. Screening results, not a diagnosis.", "sub")]
    gw = (W - 6 * mm) / 2
    cells = []
    for g in ins["gauges"]:
        txt = s["severity_text"].get(g["key"]) or "You answered the short screen, so the full questionnaire wasn't needed."
        rng = r["deep"]["phq_range"] if g["key"] == "phq9" else None
        if rng:
            txt = f"Likely range {rng['low']} to {rng['high']} (measurement error). " + txt
        cells.append([V.gauge(g["name"], g["score"], g["max"], g["band"], g["complete"], gw), Spacer(1, 4), P(txt, "small")])
    gt = Table([cells], colWidths=[gw + 3 * mm] * 2)
    gt.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 3 * mm)]))
    out += [gt, Spacer(1, 2), P("A score sums up your answers; it is not a diagnosis. A lower score does not mean your "
                                "problems aren't real.", "small")]
    if s["mood_asked"]:
        out += section("03", "How often have you experienced these?")
        out += [P(f"You reported {s['frequent_count']} of {s['mood_asked']} mood experiences on more than half the days.", "small"),
                Spacer(1, 4)]
        mt = Table([[V.dot_matrix("Mood (PHQ-9)", s["mood"], gw), V.dot_matrix("Worry (GAD-7)", s["worry"], gw)]],
                   colWidths=[gw + 3 * mm] * 2)
        mt.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                ("RIGHTPADDING", (0, 0), (-1, -1), 3 * mm)]))
        out.append(mt)
    if s["clusters"]:
        cw = (W - 8 * mm) / 3
        cards = [V.pattern_card(c["name"], c["mean"], "", cw, CLUSTER_ICON.get(c["name"], "dot"))
                 for c in s["clusters"]]
        ct = Table([cards], colWidths=[cw + 4 * mm] * (len(cards) - 1) + [cw])
        ct.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 4 * mm),
                                ("RIGHTPADDING", (-1, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0)]))
        out += [KeepTogether(section("04", "Key patterns in your answers")
                             + [P("Exploratory groupings of related answers, not validated sub-scores.", "small"), Spacer(1, 4), ct])]
    return out


SUPPORT_DESC = {
    "Crisis lines, any time": ("Crisis lines", "Immediate, confidential support when you feel overwhelmed.", "phone"),
    "Someone to listen": ("Someone to listen", "A trusted friend, family member or someone you feel safe with.", "someone"),
    "Professional support": ("Professional support", "A doctor, counsellor or mental-health professional.", "professional"),
}


def _step_icon(text: str, who: str) -> str:
    t = text.lower()
    for keys, ic in ((("doctor", "counsellor", "tele-manas", "professional", "follow-up"), "professional"),
                     (("message", "someone", "person", "talk", "tell one"), "someone"),
                     (("sleep", "wake", "caffeine", "screens"), "sleep"), (("walk", "activity", "exercise"), "exercise"),
                     (("breath", "worry", "calm"), "leaf"), (("write", "plan", "warning", "task"), "calendar"),
                     (("alcohol", "drink"), "alcohol"), (("anger", "angry"), "anger"), (("money", "rent", "welfare"), "money")):
        if any(k in t for k in keys):
            return ic
    return {"With someone": "someone", "With a professional": "professional"}.get(who, "leaf")


def two_up(left, right, gap: float = 4 * mm) -> Table:
    half = (W - gap) / 2
    t = Table([[left, right]], colWidths=[half + gap / 2] * 2)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (-1, -1), gap / 2)]))
    return t


def page_life(r: dict) -> list:
    sup = r["support"]
    out = [P("Your support", "title"), Spacer(1, 4)]
    out += section("05", "Who could support you")
    rows = [(x, True) for x in sup["available"]] + [(x, False) for x in sup["gaps"]]
    for name, ok in rows:
        title, desc, ic = SUPPORT_DESC.get(name, (name, "", "someone"))
        out += [V.support_row(title, desc, ok, W, ic), Spacer(1, 3)]
    if sup["wanted"]:
        out += [P("You said you'd like: " + ", ".join(sup["wanted"]) + ".", "small")]
    out += [Spacer(1, 8),
            panel([P("Your safety and support", "quote"), P(r["safety_note"], "small")], C["tealpale"], C["teal"])]
    understand = [P("FOR SOMEONE YOU TRUST (NO PRIVATE DETAILS)", "kicker"), Spacer(1, 4)]
    understand += [P(x, "quote") for x in r["understand"]]
    out += [Spacer(1, 10), panel(understand, C["card"], C["amber"], pad=14)]
    return out


def page_plan(r: dict) -> list:
    pl = r["plan"]
    pr = pl["priority"]
    out = [P("Your plan", "title"), Spacer(1, 4)]
    body = [P("FIRST PRIORITY", "kicker"), P(pr["title"] + ".", "h2"), P(pr["step"]), P(pr["who"].upper(), "chip")]
    hc = Table([[body]], colWidths=[W], cornerRadii=[10, 10, 10, 10])
    hc.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), C["card"]), ("BOX", (0, 0), (-1, -1), 0.6, C["line"]),
                            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (0, 0), 14),
                            ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    out += [hc, Spacer(1, 10), V.timeline_head(W), Spacer(1, 4)]
    cw = (W - 8 * mm) / 3
    today = pl["today"] or [{"text": pr["step"], "who": pr["who"]}]

    def column(steps):
        cells = []
        for st in steps:
            cells += [V.step_card(st["text"], st["who"], cw, _step_icon(st["text"], st["who"])), Spacer(1, 4)]
        return cells
    t = Table([[column(today), column(pl["this_week"]), column(pl["this_month"])]], colWidths=[cw + 4 * mm] * 2 + [cw])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 4 * mm), ("RIGHTPADDING", (-1, 0), (-1, -1), 0)]))
    out += [t]
    import datetime as _dt
    steps = [pr["step"]] + [x["text"] for x in pl["today"] + pl["this_week"]]
    steps = list(dict.fromkeys(steps))[:4]
    out += [KeepTogether(section("06", "My seven-day small steps")
                         + [V.tracker([(x, _step_icon(x, "")) for x in steps], _dt.date.fromisoformat(r["date"]), W)])]
    return out


def page_next(r: dict, resources: list[dict]) -> list:
    import datetime as _dt
    fu = r["follow_up"]
    out = [P("Next steps and contacts", "title"), Spacer(1, 4)]
    out += [V.speech_bubble("What to say to a doctor or counsellor", "\u201c" + r["doctor_script"] + "\u201d", W),
            Spacer(1, 8)]
    when = _dt.date.fromisoformat(fu["date"]).strftime("%d %b %Y") if fu["date"] else "Support first"
    out += [V.calendar_tile(when, fu["text"], W), Spacer(1, 4),
            P("A change of about 5 to 6 points on the mood score is usually more than day-to-day ups and downs.", "small")]
    out += section("07", "Useful helplines and support")
    desc = {"Tele-MANAS (India, 24/7, free)": "Free, 24/7 mental health support from trained professionals.",
            "Emergency (India)": "If you are in immediate danger or need urgent medical help.",
            "Find a helpline in your country": "Verified helplines in most countries."}
    for x in resources:
        if x["name"] in desc:
            out.append(V.helpline_row(x["name"].split(" (")[0], desc[x["name"]], x["contact"].split(" or ")[0], W,
                                      "web" if x["href"].startswith("https") else "phone"))
    out += [Spacer(1, 12), KeepTogether([V.wallet_card(W * 0.82)])]
    return out


SAFETY_PLAN = [
    ("My warning signs", "Thoughts, feelings or situations that tell me a hard moment is starting"),
    ("Things I can do on my own", "To get through a wave: a walk, music, a cold shower"),
    ("People and places that take my mind off things", "Someone to text, somewhere to go"),
    ("People I can ask for help", "Names and phone numbers"),
    ("Professionals and crisis lines", "My doctor or counsellor; Tele-MANAS 14416; emergency 112"),
    ("Making my space safer", "What I can put away, or ask someone to keep for now"),
    ("My reason for living", "The one thing that matters most to me right now"),
]


class FillField(Flowable):
    """A labelled box the person can type into in any PDF reader (AcroForm text field)."""

    def __init__(self, name: str, label: str, hint: str, width: float, height: float = 46):
        super().__init__()
        self.name, self.label, self.hint, self.width, self.height = name, label, hint, width, height + 26

    def wrap(self, aw, ah):
        return self.width, self.height

    def draw(self):
        c = self.canv
        c.setFont("Helvetica-Bold", 9.5)
        c.setFillColor(C["ink"])
        c.drawString(0, self.height - 10, self.label)
        c.setFont("Helvetica", 7.5)
        c.setFillColor(C["grey"])
        c.drawString(0, self.height - 21, self.hint)
        c.acroForm.textfield(name=self.name, x=0, y=0, width=self.width, height=self.height - 26,
                             borderColor=C["line"], fillColor=C["card"], textColor=C["ink"], borderWidth=0.8,
                             forceBorder=True, fontName="Helvetica", fontSize=10, fieldFlags="multiline",
                             relative=True, tooltip=self.label)


def page_safety_plan() -> list:
    out = [P("My safety plan", "title"),
           P("Type into the boxes on your phone or computer, or print and write. Fill it in while things feel a "
             "little calmer. Keep it where you can find it quickly.", "sub")]
    for i, (label, hint) in enumerate(SAFETY_PLAN, 1):
        out += [FillField(f"safety_plan_{i}", f"{i}. {label}", hint, W), Spacer(1, 8)]
    return out


def _grid(rows: list[list], widths: list[float], head: bool = True) -> Table:
    t = Table([[P(str(c), "cell") if not isinstance(c, Paragraph) else c for c in row] for row in rows],
              colWidths=widths, repeatRows=1 if head else 0)
    style = [("LINEBELOW", (0, 0), (-1, -1), 0.4, C["line"]), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if head:
        style += [("BACKGROUND", (0, 0), (-1, 0), C["pale"])]
    t.setStyle(TableStyle(style))
    return t


def page_professional(r: dict) -> list:
    c = r["clinical"]
    out = header("Clinical screening summary  ·  " + r["date"], "Self-report screening summary",
                 "Shared by the person who completed the check-in. Screening instruments only; not a diagnostic "
                 "interview.")

    def h(t):
        return P(t, "h2")

    out += [h("1. Disposition"), panel([P(c["disposition"], "h3")] + [P("Triggered by: " + "; ".join(c["disposition_reasons"]), "small")]
                                       if c["disposition_reasons"] else [P(c["disposition"], "h3")], C["pale"], C["blue"], pad=8)]
    out += [h("2. Presenting concerns and psychosocial stressors"),
            P("; ".join(c["presenting"]) + "." if c["presenting"] else "None selected.")]
    phq, gad = c["phq9"], c["gad7"]
    total = lambda x, mx: f"{x['total']}/{mx} ({x['band']})" if x["total"] is not None else f"Short screen only: {x['band']}"
    out += [h("3. Depression screen (PHQ-9)"), P("Total: " + total(phq, 27) + ". " + phq["algorithm"]), Spacer(1, 3),
            _grid([["#", "DSM-5 symptom domain", "Response, past 2 weeks"]]
                  + [[x["item"], x["domain"], x["response"] or "not administered"] for x in phq["items"]],
                  [10 * mm, 80 * mm, W - 90 * mm])]
    out += [h("4. Anxiety screen (GAD-7)"), P("Total: " + total(gad, 21) + (". " + gad["cutoff"] if gad["cutoff"] else ".")),
            Spacer(1, 3),
            _grid([["#", "Symptom domain", "Response, past 2 weeks"]]
                  + [[x["item"], x["domain"], x["response"] or "not administered"] for x in gad["items"]],
                  [10 * mm, 80 * mm, W - 90 * mm])]
    out += [KeepTogether([h("5. Suicide and violence risk screening"),
                          _grid([[k, v] for k, v in c["risk"]], [62 * mm, W - 62 * mm], head=False)])]
    if c["discrepancies"]:
        out += [Spacer(1, 4), panel([P("INCONSISTENT ANSWERS TO FOLLOW UP", "kicker")] + [P("- " + x, "small") for x in c["discrepancies"]],
                                    C["amberpale"], C["amber"], pad=8)]
    out += [h("6. Protective factors")] + [P("- " + x) for x in c["protective"]]
    out += [h("7. Suggested clinical actions")] + [P(f"{i}. {x}") for i, x in enumerate(c["actions"], 1)]
    out += [Spacer(1, 8), panel([P("LIMITATIONS", "kicker"), P(c["limitations"], "small")], C["amberpale"], C["amber"])]
    return out


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFillColor(C["paper"])
    canvas.rect(0, 0, A4[0], A4[1], stroke=0, fill=1)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(C["ink"])
    canvas.drawString(15 * mm, A4[1] - 9 * mm, getattr(doc, "running_title", "YOUR WELLBEING REPORT"))
    canvas.drawRightString(A4[0] - 15 * mm, A4[1] - 9 * mm, getattr(doc, "report_date", ""))
    canvas.setStrokeColor(C["line"])
    canvas.setLineWidth(0.5)
    canvas.line(15 * mm, A4[1] - 11 * mm, A4[0] - 15 * mm, A4[1] - 11 * mm)
    canvas.line(15 * mm, 13 * mm, A4[0] - 15 * mm, 13 * mm)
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
        if result.get("offer_safety_plan"):
            story += [PageBreak()] + page_safety_plan()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=16 * mm, bottomMargin=17 * mm,
                      title="My check-in report" if mode != "professional" else "Check-in summary for a professional",
                      author="Guided check-in")
    doc.report_date = r["date"]
    doc.running_title = "CLINICAL SCREENING SUMMARY  ·  CONFIDENTIAL" if mode == "professional" else "YOUR WELLBEING REPORT"
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()
