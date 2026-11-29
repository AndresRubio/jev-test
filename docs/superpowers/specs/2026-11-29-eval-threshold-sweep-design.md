# A threshold sweep in the evaluation (2026-11-29)

## Intent

`decide_batch` takes an `uncertain` band so the calling agent re-judges the items the model was least sure about and trusts the rest. The band needs a cutoff, and the 2026-11-27 design left it to the caller because nothing in the repo said where to put it. This change makes the evaluation say so with data: for each cutoff, how many of the 60 items would be escalated, how right the trusted ones are, and how right the hybrid could be at best.

Source of the idea: Hightouch's post on Jev as an identity-resolution judge (2026-11-04), which swept the confidence cutoff and found that escalating the 30 to 90% band matched the strong model at a quarter of the cost, and that the cutoff has to be tuned per model. The 2026-11-24 calibration design deferred the sweep because 30 yes/no items would overfit. It is built now on all 60 items, every one of which carries an `answer_confidence`, and it says plainly how rough the numbers are.

## Goals

- `eval/results.md` gets a "Threshold sweep" section per `noul_mode`, after "Calibration" and before "Misses", with one row per cutoff and a recommendation line that names a cutoff.
- The maths lives in `src/local_jev/calibration.py` as pure functions with hand-worked unit tests, no server and no weights.
- The README's "What to expect" and the report's "Known limits" cite the recommended cutoff per mode once, with numbers the script prints, and say the sweep is rough.

## Non-goals and anti-goals

- No change to any probability the server returns, and no change to `decide_batch` or its default: the band stays the caller's choice.
- No new items. The sweep shows the shape on 60 items, and a caller re-tunes the cutoff on their own labelled data.
- No change to the existing calibration functions or to the "Calibration" section.

## Definitions

The records are the same `Record(confidence, correct)` the calibration section uses: `answer_confidence` and whether the answer was right, one per item, with the choice and score items mixed in with the yes/no ones in `native` and only the 30 yes/no items in `ab_labels`.

The band semantics match `decide_batch`: `max_confidence` is inclusive, so an item whose confidence equals the cutoff is escalated. With `min_confidence` at its default of 0, a cutoff is the whole band.

For one cutoff:

- escalated: the items with confidence at or below the cutoff, as a count and as a share of all items.
- trusted accuracy: the accuracy of the items above the cutoff, the ones a caller would keep. Undefined when nothing is above the cutoff.
- escalated accuracy: the accuracy of the escalated items, which says how much the small model would have got right on its own. Undefined when nothing is escalated.
- ceiling: the accuracy a caller gets if every escalated item is answered right and the trusted ones are left as they are, which is (right among trusted + escalated) / all items. It is the best a hybrid can do with that cutoff, the hybrid's accuracy when the agent is treated as the reference, as the post treats its strong model.

The sweep runs the cutoffs 0.5, 0.55, ... 0.95. A yes/no confidence is never under 0.5, and a choice or score item under 0.5 is escalated at every cutoff, so lower cutoffs add nothing.

## The recommendation rule

The section names, per mode, the lowest cutoff whose ceiling reaches a target of 90%, with its share escalated and its trusted accuracy, so the sentence reads "escalate the items at or below 0.6, 5 of 30, and the rest are right 88% of the time; if the agent gets the escalated ones right the batch is at 90%". When no cutoff reaches the target the line says so and gives the highest ceiling instead. The target is a parameter of the function with 0.9 as its default, so a caller with another bar can rerun the rule.

The rule picks the cheapest escalation that can reach the target, which is what a caller paying per escalated item wants to know. The alternative, the lowest cutoff whose trusted accuracy reaches the target, never fires on the current native numbers (the 26 answers at 0.9 or more are right 85% of the time), so it would recommend nothing for one of the two modes.

Two conditions came with the approval:

- Wherever the section, the README or the report names the recommended cutoff, the same sentence says what the ceiling assumes (every escalated item answered right) and gives the share escalated and the trusted accuracy next to it. A cutoff of 0.85 for native escalates about half the items, and a reader must not take it for a free gain.
- The 90% target is a named constant in `eval/run_eval.py` with a one-line comment that it is a starting point, and the full table stays in the section so a reader can pick another cutoff.

## Approaches considered

1. Put the sweep in `eval/run_eval.py` next to the rendering. Shortest, but the calibration maths was moved out of the script on 2026-11-24 for the same reason this would be wrong: the tests would need the path hack and a future `calibrate` command could not reuse it.
2. New pure functions in `src/local_jev/calibration.py`, the existing ones untouched, rendered by the script. Chosen: same shape as the calibration work, same test files.
3. A sweep over both bounds of the band (`min_confidence` too). Twice the rows for no gain on 60 items: a yes/no confidence is never under 0.5, so a lower bound only matters for choice and score items, of which there are 30 in one mode and none in the other.

## The change

- `src/local_jev/calibration.py`: `Cutoff(cutoff, escalated, share_escalated, trusted_accuracy, escalated_accuracy, ceiling)`, a frozen dataclass with the two accuracies as `float | None`; `at_cutoff(records, cutoff) -> Cutoff`; `sweep(records, cutoffs=CUTOFFS) -> list[Cutoff]`; `recommend(rows, target=0.9) -> Cutoff | None`, the first row whose ceiling reaches the target. The same `ValueError` rules as the existing functions: no records, a confidence outside [0, 1], a cutoff outside [0, 1].
- `eval/run_eval.py`: a `sweep_section(records)` rendered between the calibration section and the misses, with the definitions, the table (cutoff, escalated as "n (share%)", trusted accuracy, escalated accuracy, ceiling), the recommendation line and the caveat.
- `tests/test_calibration.py`: hand-worked cases, including a confidence equal to the cutoff (escalated), a cutoff that escalates everything or nothing, and a target no cutoff reaches.
- `tests/test_eval_render.py`: the section order and the rows from synthetic records.
- `eval/results.md`: regenerated from a real run.
- README "What to expect" and `docs/report.md` "Known limits": one sentence each with the recommended cutoff per mode and the caveat.

## Left to the builder

- The exact wording of the section, the recommendation line and the caveat.
- Rounding: accuracies as whole percentages like the accuracy tables, the share in the same form.
