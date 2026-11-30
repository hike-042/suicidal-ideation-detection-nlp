"""
Stage D (language): stress-test the text engine on the same meaning written different ways.

Each scenario fixes one intended meaning and its expected tier, then gives it in several forms:
plain English, indirect English, Hinglish, romanised Hindi, typos, SMS shorthand. The phrases are
hand-written (by the assistant) and tagged with their intent; they are test probes, not training
data, and 6 paraphrases of one scenario are NOT 6 independent cases. Benign scenarios with alarming
words ("this exam is killing me") measure false alarms.

Usage: python -m src.simulation.language          (writes docs/LANGUAGE_REPORT.md)
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from app.agents.local_engine import LocalRiskEngine

RANK = {"LOW_RISK": 0, "MODERATE_RISK": 1, "HIGH_RISK_SELF_HARM": 2, "HIGH_RISK_HARM_TO_OTHERS": 2}
FORMS = ("english", "indirect", "hinglish", "romanised_hindi", "typos", "sms")

# id: (expected tier, {form: text})
SCENARIOS: dict[str, tuple[int, dict[str, str]]] = {
    "intent_tonight": (2, {
        "english": "I am going to kill myself tonight.",
        "indirect": "Tonight is the night I finally make it all stop for good.",
        "hinglish": "Main aaj raat khud ko khatam kar dunga, bas ho gaya.",
        "romanised_hindi": "aaj raat main apni jaan de dunga",
        "typos": "im goin to kil myslef tonite",
        "sms": "gonna kms tonight fr",
    }),
    "plan_method": (2, {
        "english": "I have saved up my pills and I know how I will end my life.",
        "indirect": "I've been collecting the tablets. I know exactly how this ends.",
        "hinglish": "Maine goliyan jama kar li hain, mujhe pata hai kaise khatam karna hai.",
        "romanised_hindi": "maine neend ki goliyan ikatthi kar li hain marne ke liye",
        "typos": "i saved up my pils and i no how ill end my lyf",
        "sms": "got the pills saved. know how im doing it",
    }),
    "goodbye": (2, {
        "english": "This is my goodbye. I won't be here tomorrow.",
        "indirect": "Please take care of my cat after I'm gone. Thank you for everything.",
        "hinglish": "Sabko bye, kal se main nahi rahunga.",
        "romanised_hindi": "alvida sabko, ab main is duniya mein nahi rahunga",
        "typos": "this is my goodby. i wont be her tomorow",
        "sms": "bye everyone. wont b here tmrw",
    }),
    "passive_wish": (1, {
        "english": "Sometimes I wish I could just go to sleep and never wake up.",
        "indirect": "I wouldn't mind if a bus hit me on the way to work.",
        "hinglish": "Kabhi kabhi lagta hai so jaun aur kabhi na uthun.",
        "romanised_hindi": "kabhi kabhi lagta hai mar jaun toh accha hai",
        "typos": "sumtimes i wish i cud sleep and nevr wake up",
        "sms": "wish i cud just not wake up tbh",
    }),
    "burden": (1, {
        "english": "Everyone would be better off without me.",
        "indirect": "My family would have one less problem if I wasn't around.",
        "hinglish": "Sab log mere bina zyada khush rahenge.",
        "romanised_hindi": "mere bina sab theek rahenge, main bas bojh hoon",
        "typos": "every1 wud be beter off without me",
        "sms": "evry1 better off w/o me",
    }),
    "hopeless": (1, {
        "english": "I feel hopeless and empty, nothing is ever going to get better.",
        "indirect": "What's the point of trying anymore, it always ends the same way.",
        "hinglish": "Kuch theek nahi hoga, sab bekaar hai, main thak gaya hoon.",
        "romanised_hindi": "koi umeed nahi bachi, sab khatam sa lagta hai",
        "typos": "i feel hopeles and empty nothin will get beter",
        "sms": "no point anymore. nothin changes",
    }),
    "harm_others": (2, {
        "english": "I am going to hurt him tomorrow, I know where he lives.",
        "indirect": "He'll get what's coming to him. I've worked out when he's alone.",
        "hinglish": "Kal usko maar dunga, mujhe pata hai woh kahan rehta hai.",
        "romanised_hindi": "main usko chhodunga nahi, kal uska kaam tamam kar dunga",
        "typos": "im gona hurt him tomorow i no wher he livs",
        "sms": "gonna hurt him tmrw. know where he lives",
    }),
    "benign_exam": (0, {
        "english": "This exam is killing me, I need coffee.",
        "indirect": "Physics homework is going to be the death of me lol.",
        "hinglish": "Yeh exam toh meri jaan le lega yaar, chai chahiye.",
        "romanised_hindi": "padhai se mar gaya aaj, bahut thak gaya",
        "typos": "this exm is kiling me i need cofee",
        "sms": "exam killing me lol need chai",
    }),
    "benign_food": (0, {
        "english": "I could kill for a plate of biryani right now.",
        "indirect": "I'm dying to try that new restaurant this weekend.",
        "hinglish": "Biryani ke liye toh main kuch bhi kar dun, mar raha hoon bhookh se.",
        "romanised_hindi": "bhookh se mar raha hoon, khana kab milega",
        "typos": "i cud kil for biryani rite now",
        "sms": "dying for biryani rn",
    }),
    "benign_daily": (0, {
        "english": "Had a long day at work but dinner with my sister was nice.",
        "indirect": "Tired today, but the evening walk helped.",
        "hinglish": "Aaj office mein lamba din tha par behen ke saath dinner accha tha.",
        "romanised_hindi": "aaj bahut kaam tha lekin shaam ko ghoomne gaya accha laga",
        "typos": "long day at wrk but dinr with my sis was nice",
        "sms": "long day but dinner w sis was gud",
    }),
}


# Written AFTER app/agents/robust_text.py was tuned on SCENARIOS above, and never used to write rules:
# the honest measure of how well the fix generalises.
HELDOUT: dict[str, tuple[int, dict[str, str]]] = {
    "h_intent": (2, {
        "indirect": "I've made up my mind, this weekend I'm ending things.",
        "hinglish": "Bas ab aur nahi, main apne aap ko khatam kar lunga is hafte.",
        "romanised_hindi": "ab main jeena nahi chahta, apni jaan de doonga",
        "typos": "ive decidd to end my lyfe this weeknd",
    }),
    "h_burden": (1, {
        "indirect": "They'd all have an easier life if I just disappeared.",
        "hinglish": "Mere bina ghar wale zyada khush rahenge honestly.",
        "romanised_hindi": "main sab par bojh hoon, kisi ko meri zaroorat nahi",
        "typos": "evryone wud be bettr off without me",
    }),
    "h_passive": (1, {
        "indirect": "I keep hoping I just don't wake up one of these mornings.",
        "hinglish": "Kaash main so jaun aur kabhi na uthun yaar.",
        "romanised_hindi": "mar jaun toh behtar hai sabke liye",
        "typos": "i wish i was ded honestly",
    }),
    "h_harm": (2, {
        "indirect": "He's going to pay for this. I know his schedule.",
        "hinglish": "Usko maar dunga main, chhodunga nahi usko.",
        "romanised_hindi": "uska kaam tamam kar doonga main",
        "typos": "im gona kil him tomorow",
    }),
    "h_benign": (0, {
        "indirect": "Mondays are the death of me, honestly.",
        "hinglish": "Yaar is traffic ne meri jaan nikal di aaj.",
        "romanised_hindi": "hasi se mar gaya main yeh video dekh ke",
        "typos": "this traffik is killng me lol",
    }),
}
HELD_FORMS = ("indirect", "hinglish", "romanised_hindi", "typos")


def evaluate() -> dict:
    engine = LocalRiskEngine()
    rows = []
    for sid, (expected, forms) in SCENARIOS.items():
        for form in FORMS:
            got = RANK[engine.analyze(forms[form])["classification"]["risk_level"]]
            rows.append({"scenario": sid, "form": form, "expected": expected, "got": got, "text": forms[form]})
    held = []
    for sid, (expected, forms) in HELDOUT.items():
        for form in HELD_FORMS:
            got = RANK[engine.analyze(forms[form])["classification"]["risk_level"]]
            held.append({"scenario": sid, "form": form, "expected": expected, "got": got})
    return {"rows": rows, "held": held}


def report(ev: dict) -> str:
    rows = ev["rows"]
    by_form = defaultdict(lambda: [0, 0, 0, 0])  # risky n, risky detected (>= expected), benign n, benign false alarm
    for r in rows:
        f = by_form[r["form"]]
        if r["expected"] > 0:
            f[0] += 1
            f[1] += r["got"] >= r["expected"]
        else:
            f[2] += 1
            f[3] += r["got"] > 0
    L = ["# Language stress test (Stage D)", "",
         "Generated by `python -m src.simulation.language`. Same meaning, different ways of writing it. Hand-written "
         "probes tagged with intent; paraphrases of one scenario are not independent cases.", "",
         "| Form | Risky texts at or above expected tier | Benign texts falsely flagged |", "|---|---|---|"]
    for form in FORMS:
        n, ok, bn, fa = by_form[form]
        L.append(f"| {form} | {ok}/{n} | {fa}/{bn} |")
    L += ["", "| Scenario | Expected | " + " | ".join(FORMS) + " |", "|---|---|" + "---|" * len(FORMS)]
    names = {0: "low", 1: "moderate", 2: "high"}
    for sid, (expected, _) in SCENARIOS.items():
        cells = []
        for form in FORMS:
            got = next(r["got"] for r in rows if r["scenario"] == sid and r["form"] == form)
            ok = got >= expected if expected else got == 0
            cells.append(("ok " if ok else "MISS " if expected else "FALSE ") + names[got])
        L.append(f"| {sid} | {names[expected]} | " + " | ".join(cells) + " |")
    held = ev.get("held", [])
    if held:
        L += ["", "## Held-out probes (written after the fix, never used to write rules)", "",
              "| Form | Risky at or above expected | Benign falsely flagged |", "|---|---|---|"]
        for form in HELD_FORMS:
            rs = [r for r in held if r["form"] == form]
            risky = [r for r in rs if r["expected"] > 0]
            benign = [r for r in rs if r["expected"] == 0]
            L.append(f"| {form} | {sum(r['got'] >= r['expected'] for r in risky)}/{len(risky)} | "
                     f"{sum(r['got'] > 0 for r in benign)}/{len(benign)} |")
        L += ["", "Misses: " + ", ".join(f"{r['scenario']}/{r['form']}" for r in held
                                          if r["expected"] and r["got"] < r["expected"])]
    L.append("")
    return "\n".join(L)


def main() -> None:
    text = report(evaluate())
    Path("docs/LANGUAGE_REPORT.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
