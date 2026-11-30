"""
Stage E: synthetic-to-real bridge.

1. Simulator calibration report. Given check-ins collected for research (ethics approval, consent),
   one JSON object of answers per line (optionally with "reference_urgent": true/false from an
   independent clinical assessment), compare them with the simulator:
     - per item: response distribution (Population Stability Index) and how often it was asked
     - path length (questions per session) and urgent prevalence when a reference exists
   Matching these distributions does NOT show the simulator reproduces real mechanisms; it only
   shows where its assumptions are visibly wrong.
2. Model provenance guard. Every exported model carries "trained_on"; a model trained only on
   synthetic data can never be promoted to production use.

Usage: python -m src.simulation.bridge --real path/to/real.jsonl      (writes docs/BRIDGE_REPORT.md)
       python -m src.simulation.bridge --demo                         (stand-in: a second simulator run)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from app.agents.checkin import STEPS, validate
from src.evaluation.safety_stats import psi
from src.simulation.cohort import simulate

PSI_FLAG = 0.2
PROMOTABLE = {"real_reference_standard"}


def load_real(path: Path) -> list[dict]:
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        answers = validate(obj.get("answers", obj))  # trust boundary: same validation as the live API
        rows.append({"answers": answers, "reference_urgent": obj.get("reference_urgent")})
    return rows


def _numeric(v) -> float | None:
    return float(v) if isinstance(v, int) and not isinstance(v, bool) else None


def compare(sim: list[dict], real: list[dict]) -> dict:
    items = []
    for sid, step in STEPS.items():
        if step.kind not in ("scale", "yesno"):
            continue
        s_vals = [x for r in sim if (x := _numeric(r["answers"].get(sid))) is not None]
        r_vals = [x for r in real if (x := _numeric(r["answers"].get(sid))) is not None]
        asked_s, asked_r = len(s_vals) / max(len(sim), 1), len(r_vals) / max(len(real), 1)
        p = psi(s_vals, r_vals, bins=len(step.options)) if len(s_vals) > 20 and len(r_vals) > 20 else None
        items.append({"id": sid, "asked_sim": asked_s, "asked_real": asked_r, "psi": p})
    len_s = [len(r["answers"]) for r in sim]
    len_r = [len(r["answers"]) for r in real]
    ref = [r["reference_urgent"] for r in real if r.get("reference_urgent") is not None]
    return {"n_sim": len(sim), "n_real": len(real), "items": items,
            "len_sim": (float(np.mean(len_s)), float(np.std(len_s))), "len_real": (float(np.mean(len_r)), float(np.std(len_r))),
            "prev_sim": float(np.mean([r["label"]["urgent"] for r in sim if "label" in r])) if sim else None,
            "prev_real": float(np.mean(ref)) if ref else None, "n_ref": len(ref)}


def report(c: dict, demo: bool) -> str:
    flagged = [i for i in c["items"] if (i["psi"] or 0) > PSI_FLAG or abs(i["asked_sim"] - i["asked_real"]) > 0.15]
    L = ["# Synthetic-to-real bridge report (Stage E)", "",
         ("**Demo mode:** the 'real' side is a second simulator run with a different seed, standing in until "
          "consented research data exists. Every number below is synthetic." if demo else
          "Real side: research check-ins supplied with --real. Matching distributions does not validate the simulator's mechanisms."), "",
         f"- Sessions: simulator {c['n_sim']}, real {c['n_real']}",
         f"- Questions per session: simulator {c['len_sim'][0]:.1f} (sd {c['len_sim'][1]:.1f}), real {c['len_real'][0]:.1f} (sd {c['len_real'][1]:.1f})",
         f"- Urgent prevalence: simulator {c['prev_sim']:.1%}; real "
         + (f"{c['prev_real']:.1%} from {c['n_ref']} independent reference assessments" if c["prev_real"] is not None
            else "unknown (no reference standard supplied)"), "",
         f"## Items that disagree (PSI > {PSI_FLAG} or asked-rate gap > 15 points)", ""]
    if flagged:
        L += ["| Item | Asked (sim) | Asked (real) | PSI |", "|---|---|---|---|"]
        for i in flagged:
            p = "-" if i["psi"] is None else f"{i['psi']:.2f}"
            L.append(f"| {i['id']} | {i['asked_sim']:.0%} | {i['asked_real']:.0%} | {p} |")
    else:
        L.append("None. (In demo mode this is expected: both sides come from the same simulator.)")
    L += ["", "## What to do with a mismatch", "",
          "- Asked-rate gap: real people take different paths; re-check routing assumptions and abandonment.",
          "- High PSI on an item: the response model for that item is off; refit its parameters on real data.",
          "- Prevalence gap: label shift; recalibrate thresholds on real reference positives, never on synthetic ones.",
          "- Models trained on synthetic data stay in the lab (see `assert_promotable`).", ""]
    return "\n".join(L)


def assert_promotable(model_meta: dict) -> None:
    """Refuse any model whose training data is not a real, independently assessed reference standard."""
    src = model_meta.get("trained_on")
    if src not in PROMOTABLE:
        raise PermissionError(f"model trained on {src!r} cannot be promoted; needs one of {sorted(PROMOTABLE)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--real", type=Path)
    g.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    sim = simulate(60, seed=7)
    real = load_real(args.real) if args.real else [{"answers": r["answers"], "reference_urgent": r["label"]["urgent"]}
                                                   for r in simulate(60, seed=99)]
    text = report(compare(sim, real), demo=args.demo)
    Path("docs/BRIDGE_REPORT.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
