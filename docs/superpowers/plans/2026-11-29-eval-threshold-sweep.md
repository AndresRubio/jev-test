# Threshold sweep in the evaluation: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `eval/results.md` shows, per `noul_mode`, what each cutoff of the `uncertain` band would escalate and what it would buy, and names a recommended cutoff with its cost next to it.

**Architecture:** Three pure functions join `src/local_jev/calibration.py` next to the calibration ones, over the same `Record` list: one cutoff, a sweep over a grid of cutoffs, and the recommendation rule. `eval/run_eval.py` renders a "Threshold sweep" section from them between "Calibration" and "Misses". Nothing the server returns changes and `decide_batch` is untouched.

**Tech Stack:** Python 3.12, dataclasses, pytest. No new dependency.

**Spec:** `docs/superpowers/specs/2026-11-29-eval-threshold-sweep-design.md`

## Global Constraints

- Repo prose is English and follows the humanizer rules (no dashes in prose, no bold labels, plain sentences).
- Unit tests run with `uv run pytest` and need no network and no weights.
- `uv run ruff check src tests scripts eval examples` and `uv run ruff format --check` on the same paths pass at a line length of 100.
- The band semantics match `decide_batch`: an item whose confidence equals the cutoff is escalated (`in_band` in `src/local_jev/batch.py` compares with `<=`, no tolerance).
- The existing calibration functions and the "Calibration" section do not change.
- Accuracies and shares print as whole percentages, like the accuracy tables.
- Every sentence that names the recommended cutoff says that the ceiling assumes every escalated item is answered right, and gives the share escalated and the trusted accuracy in the same sentence.
- The 90% target is a named constant in `eval/run_eval.py` with a one-line comment that it is a starting point, and the full table stays in the section.

## Review Focus

- A confidence equal to the cutoff is escalated, never trusted (Task 1 test).
- A cutoff that escalates every item leaves no trusted items, so the trusted accuracy is `None` and the section prints it as "n/a" without dividing by zero (Task 1 and Task 2 tests).
- A cutoff that escalates no item gives `None` for the escalated accuracy and a ceiling equal to the plain accuracy (Task 1 test).
- When no cutoff reaches the target, `recommend` returns `None` and the section says so and names the highest ceiling instead (Task 1 and Task 2 tests).
- A ceiling that is exactly the target counts as reaching it: 27 of 30 is 0.9 in floating point, the same double as the literal, so a plain `>=` is right and a tolerance is not needed (Task 1 test).

---

### Task 1: The sweep functions

**Files:**
- Modify: `src/local_jev/calibration.py` (append after `brier`)
- Test: `tests/test_calibration.py`

**Interfaces:**
- Consumes: `Record`, `_validate(records)` and `accuracy(records)` from the module as they are.
- Produces:
  - `CUTOFFS = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)`, literal floats.
  - `Cutoff(cutoff: float, escalated: int, share_escalated: float, trusted_accuracy: float | None, escalated_accuracy: float | None, ceiling: float)`, a frozen dataclass with exact, unrounded values.
  - `at_cutoff(records: Sequence[Record], cutoff: float) -> Cutoff`: escalated are the records with `confidence <= cutoff`; `trusted_accuracy` is the accuracy of the rest or `None` when there is no rest; `escalated_accuracy` is the accuracy of the escalated or `None` when there are none; `ceiling` is `(right among trusted + escalated) / len(records)`. Raises `ValueError("no records")`, `ValueError(f"confidence {c} is outside [0, 1]")` through `_validate`, and `ValueError(f"cutoff {cutoff} is outside [0, 1]")`.
  - `sweep(records: Sequence[Record], cutoffs: Sequence[float] = CUTOFFS) -> list[Cutoff]`: one `Cutoff` per entry of `cutoffs`, in that order.
  - `recommend(rows: Sequence[Cutoff], target: float = 0.9) -> Cutoff | None`: the first row whose `ceiling >= target`, else `None`.
  - `best(rows: Sequence[Cutoff]) -> Cutoff`: the first row with the highest ceiling, for the line the section prints when `recommend` gives `None`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_calibration.py`, with `CUTOFFS, Cutoff, at_cutoff, best, recommend, sweep` added to the import:

```python
SWEEP = [Record(0.5, True), Record(0.6, False), Record(0.7, False), Record(0.9, True), Record(0.95, True)]


def test_at_cutoff_escalates_the_items_at_or_below_it_and_trusts_the_rest():
    assert at_cutoff(SWEEP, 0.6) == Cutoff(
        cutoff=0.6,
        escalated=2,
        share_escalated=0.4,
        trusted_accuracy=2 / 3,
        escalated_accuracy=0.5,
        ceiling=0.8,
    )


def test_a_confidence_equal_to_the_cutoff_is_escalated():
    assert at_cutoff([Record(0.7, True), Record(0.8, True)], 0.7).escalated == 1


def test_a_cutoff_that_escalates_everything_has_no_trusted_accuracy():
    row = at_cutoff(SWEEP, 0.95)
    assert row.escalated == 5
    assert row.trusted_accuracy is None
    assert row.escalated_accuracy == pytest.approx(0.6)
    assert row.ceiling == 1.0


def test_a_cutoff_that_escalates_nothing_has_the_plain_accuracy_as_its_ceiling():
    row = at_cutoff(SWEEP, 0.4)
    assert row.escalated == 0
    assert row.escalated_accuracy is None
    assert row.trusted_accuracy == pytest.approx(0.6)
    assert row.ceiling == pytest.approx(0.6)


def test_sweep_gives_one_row_per_cutoff_in_order():
    rows = sweep(SWEEP)
    assert [row.cutoff for row in rows] == list(CUTOFFS)
    assert [row.escalated for row in rows] == [1, 1, 2, 2, 3, 3, 3, 3, 4, 5]


def test_recommend_picks_the_first_cutoff_whose_ceiling_reaches_the_target():
    assert recommend(sweep(SWEEP)).cutoff == 0.7
    assert recommend(sweep(SWEEP), target=0.8).cutoff == 0.6


def test_a_ceiling_exactly_at_the_target_counts():
    records = [Record(0.95, True)] * 27 + [Record(0.95, False)] * 3
    assert recommend(sweep(records)).cutoff == 0.5
    assert recommend(sweep(records)).ceiling == 0.9


def test_recommend_returns_none_when_no_cutoff_reaches_the_target():
    assert recommend(sweep(SWEEP), target=1.01) is None


def test_best_is_the_first_row_with_the_highest_ceiling():
    rows = sweep([Record(0.5, False), Record(0.9, True)])
    assert best(rows).cutoff == 0.5
    assert best(rows).ceiling == 1.0


@pytest.mark.parametrize("cutoff", [-0.1, 1.1])
def test_a_cutoff_outside_zero_to_one_raises(cutoff):
    with pytest.raises(ValueError, match=f"cutoff {cutoff}"):
        at_cutoff(SWEEP, cutoff)
```

Also add `at_cutoff` with a cutoff of 0.5 to the `function` lists of `test_an_empty_record_list_raises` and `test_a_confidence_outside_zero_to_one_raises` (a `functools.partial(at_cutoff, cutoff=0.5)` entry).

Worked values for `SWEEP` at 0.6: escalated 0.5 and 0.6 (2 of 5, share 0.4), trusted 0.7 wrong, 0.9 right, 0.95 right (2 of 3), escalated 1 of 2 right, ceiling (2 + 2) / 5. At 0.95 the ceiling-at-target test has 27 of 30 right at 0.95 with nothing escalated at 0.5, so the ceiling is 27 / 30.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_calibration.py -q`
Expected: ImportError on `CUTOFFS`.

- [ ] **Step 3: Implement `Cutoff`, `CUTOFFS`, `at_cutoff`, `sweep`, `recommend` and `best` in `src/local_jev/calibration.py`**

Extend the module docstring's first line to mention the threshold sweep. Define the escalated and trusted lists with one comprehension each and reuse `accuracy` for the two accuracies, guarding the empty side with `None`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_calibration.py -q`
Expected: all pass.

- [ ] **Step 5: Lint, format and commit**

```bash
uv run ruff check src tests && uv run ruff format src tests
git add src/local_jev/calibration.py tests/test_calibration.py
git commit -m "feat: sweep the escalation cutoff over the calibration records"
```

---

### Task 2: The "Threshold sweep" section

**Files:**
- Modify: `eval/run_eval.py` (`render`, a new `sweep_section`, a new `SWEEP_DEFINITIONS` and `CEILING_TARGET`)
- Test: `tests/test_eval_render.py`

**Interfaces:**
- Consumes: `Cutoff`, `best`, `recommend`, `sweep` from Task 1.
- Produces:
  - `CEILING_TARGET = 0.9` with a one-line comment that it is a starting point.
  - `sweep_section(records: dict[str, list[Record]]) -> list[str]`: the lines of the section, same shape as `calibration_section`.
  - `render` writes it after `calibration_section` and before "## Misses".

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_eval_render.py`:

```python
def test_render_writes_a_threshold_sweep_section_between_calibration_and_misses(run_eval):
    table = {"native": {"noul": [1, 2]}, "ab_labels": {"noul": [1, 1]}}
    records = {
        "native": [
            Record(0.5, True),
            Record(0.6, False),
            Record(0.7, False),
            Record(0.9, True),
            Record(0.95, True),
        ],
        "ab_labels": [Record(0.7, True), Record(0.8, False)],
    }
    text, _winner = run_eval.render(table, [], records)
    assert text.index("## Calibration") < text.index("## Threshold sweep") < text.index("## Misses")
    section = text.split("## Threshold sweep")[1].split("## Misses")[0]
    native, ab_labels = section.split("### noul_mode = ab_labels")
    assert "### noul_mode = native (5 items)" in native
    assert "| 0.5 | 1 (20%) | 50% | 100% | 60% |" in native
    assert "| 0.6 | 2 (40%) | 67% | 50% | 80% |" in native
    assert "| 0.95 | 5 (100%) | n/a | 60% | 100% |" in native
    assert (
        "Recommended cutoff 0.7: escalating the items with a confidence of 0.7 or less, "
        "3 of 5 (60%), leaves trusted items that are right 100% of the time, and if every "
        "escalated item is answered right the batch is at 100%, the lowest cutoff whose "
        "ceiling reaches the 90% target." in native
    )
    assert "| 0.5 | 0 (0%) | 50% | n/a | 50% |" in ab_labels
    assert (
        "Recommended cutoff 0.8: escalating the items with a confidence of 0.8 or less, "
        "2 of 2 (100%), leaves no trusted items, and if every escalated item is answered "
        "right the batch is at 100%, the lowest cutoff whose ceiling reaches the 90% target."
        in ab_labels
    )


def test_the_sweep_section_says_when_no_cutoff_reaches_the_target(run_eval):
    records = {
        "native": [Record(0.5, False), Record(0.96, False), Record(0.97, True), Record(0.98, True)]
    }
    text = "\n".join(run_eval.sweep_section(records))
    assert (
        "No cutoff reaches a ceiling of 90%; the highest is 75% at 0.5, which escalates "
        "1 of 4 (25%) and leaves trusted items that are right 67% of the time." in text
    )
    assert "re-tuned on your own labelled data" in text
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_eval_render.py -q`
Expected: the two new tests fail, the first on the index of "## Threshold sweep", the second with `AttributeError: sweep_section`.

- [ ] **Step 3: Implement `SWEEP_DEFINITIONS`, `CEILING_TARGET` and `sweep_section` in `eval/run_eval.py`, and call it from `render`**

`SWEEP_DEFINITIONS` says, in one paragraph: a cutoff is a `max_confidence` for the `uncertain` band of `decide_batch` with `min_confidence` at 0; an item with a confidence at or below the cutoff is escalated to the caller and the rest are trusted; trusted accuracy and escalated accuracy are the accuracy of each side; the ceiling is the accuracy if every escalated item is answered right and the trusted ones are left as they are; and the caveat: 60 items, 30 in `ab_labels`, most rows differ by a handful of items, so the sweep shows the shape and the cutoff should be re-tuned on your own labelled data (that exact phrase).

Per mode: the `### noul_mode = {mode} ({count} items)` heading as in the calibration section, a table with the columns `Cutoff | Escalated | Trusted accuracy | Escalated accuracy | Ceiling`, one row per `Cutoff` of `sweep(mode_records)` with `edge(row.cutoff)` for the cutoff, `f"{row.escalated} ({row.share_escalated:.0%})"`, each accuracy as `:.0%` or `n/a` when `None`, then a blank line and the recommendation line from `recommend(rows, CEILING_TARGET)` in the exact wording of the tests, then a blank line. A helper `percent(value: float | None) -> str` keeps the `n/a` case in one place.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_eval_render.py tests/test_calibration.py -q`
Expected: all pass.

- [ ] **Step 5: Lint, format and commit**

```bash
uv run ruff check src tests scripts eval examples && uv run ruff format src tests scripts eval examples
git add eval/run_eval.py tests/test_eval_render.py
git commit -m "feat: the evaluation reports a threshold sweep per noul_mode"
```

---

### Task 3: Regenerate the evaluation with the real model

**Files:**
- Modify: `eval/results.md` (generated)

- [ ] **Step 1: Check the weights are present, pull them if not**

Run: `uv run local-jev pull`
Expected: it finds the cached checkpoints and exits 0 without downloading, or downloads about 1.5 GB.

- [ ] **Step 2: Run the evaluation in the background**

Run: `uv run python eval/run_eval.py > <scratchpad>/run_eval.log 2>&1`
Expected: the log ends with `winner: ab_labels` and `eval/results.md` has a "## Threshold sweep" section with two tables and two recommendation lines.

- [ ] **Step 3: Check the file**

The accuracy and calibration numbers should match the 2026-11-24 run (the model and the items have not changed); a difference there is a finding to report, not something to edit by hand. Note the recommended cutoff, the share escalated and the trusted accuracy per mode for Task 4.

- [ ] **Step 4: Commit**

```bash
git add eval/results.md
git commit -m "docs: regenerate the evaluation with the threshold sweep"
```

---

### Task 4: Cite the cutoff in the README and the report

**Files:**
- Modify: `README.md`, the calibration bullet of "What to expect" (line 93 today)
- Modify: `docs/report.md`, the calibration bullet of "Known limits of the model" (line 65 today)

- [ ] **Step 1: Add one sentence to each bullet**

After the ECE sentence of each bullet, one sentence per mode with the numbers Task 3 produced, in this shape: "The threshold sweep in the same file suggests a `max_confidence` of X for the `uncertain` band in `native`, which escalates N of 60 (S%) and leaves trusted answers that are right T% of the time, and Y in `ab_labels` (N of 30, S%, trusted T%); the 90% target behind it assumes the caller answers every escalated item right, and with a handful of items per step the cutoff should be re-tuned on your own labelled data." The README bullet keeps its closing sentence on ranking and permission.

- [ ] **Step 2: Run the hook and the checks**

Run: `uv run pytest -q && uv run ruff check src tests scripts eval examples && uv run ruff format --check src tests scripts eval examples`
Expected: all pass. The humanizer hook checks the staged markdown at commit time.

- [ ] **Step 3: Commit**

```bash
git add README.md docs/report.md
git commit -m "docs: cite the recommended cutoff for the uncertain band"
```
