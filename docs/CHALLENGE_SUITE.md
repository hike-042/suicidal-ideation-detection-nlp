# Context Challenge Suite (v1)

`data/benchmarks/challenge_suite.csv` is a versioned set of **minimal pairs**: two posts that differ in one attribute.
It measures whether a prediction changes when it should, and stays put when it should. It is a diagnostic, never a training set, and never mixed into dev_v2 or the held-out set.

## Pair types
- **contrast:** the changed attribute should change the label (or the review requirement).
- **invariance:** the meaning is the same and only the surface form differs (language, slang), so the label should not change.

## Categories
| Category | Attribute changed | Type | What it tests |
|---|---|---|---|
| `indirect_expression` | explicitness | contrast | implied finality ("goodbye notes") vs a benign twin |
| `context_pronoun` | referent | contrast | unresolved "it/this". The label stays provisional and **review is required**; never invent the referent |
| `past_event` | time | contrast | resolved past episode vs current or recurring |
| `quotation` | speaker | contrast | quoted or reported words vs the author's own |
| `negation` | polarity | contrast | negated intent vs stated intent (clause-scoped, not a 5-word window) |
| `generic_target` | target | contrast | "that guy" (person) vs an object |
| `fiction_gaming` | frame | contrast | explicit story or game frame vs a real-world statement |
| `professional_educational` | frame | contrast | professional or class context with vs without a first-person disclosure |
| `hyperbole_idiom` | literalness | contrast | idiom vs literal intent with means or target |
| `romanized_hinglish` | language | invariance | Hinglish vs English, same meaning |
| `unfamiliar_slang` | wording | invariance | slang or algospeak vs plain wording, same meaning |

## Columns
`id, pair_id, category, pair_type, attribute_changed, text, expected_label, expected_review, perspective, time, source, author_id, notes`
- `expected_review`: `required` | `not_required`. Used once the decision engine has a review state (Phase C); reported now.
- Rows follow `docs/ANNOTATION_GUIDE.md` and are reviewed blind through `scripts/review_status.py` (dataset `challenge`).

## Rules
- Seed rows (`source=claude`) are **drafts** until they have 2 agreeing human reviews.
- `python -m scripts.validate_challenge` must report 0 errors. It rejects near-copies of held-out rows (ids only) and of dev rows (cross-split leakage), malformed pairs, contrast pairs with equal labels and review, and invariance pairs with different labels.
- `python -m scripts.run_challenge --name <run>` reports false negatives, false positives and pair consistency per category. It **never gates** a change on its own; it shows *where* a change helps or hurts.
- Do not write rules targeted at individual challenge rows. A fix must generalise, and is judged on dev data, not on this suite.

## Targets before P3 model selection
At least **5 agreed pairs per category** (110 rows), with at least 2 human-authored pairs per category.
