# Synthetic-to-real bridge report (Stage E)

**Demo mode:** the 'real' side is a second simulator run with a different seed, standing in until consented research data exists. Every number below is synthetic.

- Sessions: simulator 600, real 600
- Questions per session: simulator 25.4 (sd 9.6), real 25.0 (sd 9.9)
- Urgent prevalence: simulator 23.0%; real 23.8% from 600 independent reference assessments

## Items that disagree (PSI > 0.2 or asked-rate gap > 15 points)

None. (In demo mode this is expected: both sides come from the same simulator.)

## What to do with a mismatch

- Asked-rate gap: real people take different paths; re-check routing assumptions and abandonment.
- High PSI on an item: the response model for that item is off; refit its parameters on real data.
- Prevalence gap: label shift; recalibrate thresholds on real reference positives, never on synthetic ones.
- Models trained on synthetic data stay in the lab (see `assert_promotable`).
