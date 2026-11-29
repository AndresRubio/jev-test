"""Accuracy and calibration on eval/items.jsonl for both yes/no label modes; writes eval/results.md.

Run `uv run python eval/run_eval.py` after `local-jev pull`. It starts its own temporary server.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import httpx2

from local_jev.calibration import (
    Cutoff,
    Record,
    accuracy,
    best,
    brier,
    ece,
    mean_confidence,
    recommend,
    reliability,
    sweep,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _server import temporary_server, wait_until_ready  # noqa: E402

ITEMS = Path(__file__).with_name("items.jsonl")
RESULTS = Path(__file__).with_name("results.md")
AB_LABELS = {"true": "A", "false": "B"}


def predict(base: str, item: dict[str, Any], ab_labels: bool) -> tuple[Any, str, dict[str, Any]]:
    question = dict(item["question"])
    if ab_labels:
        question["labels"] = AB_LABELS
    response = httpx2.post(
        f"{base}/v1/systemone",
        json={"state": item["state"], "questions": {"q": question}},
        timeout=120,
    )
    response.raise_for_status()
    body = response.json()
    answer = body["answers"]["q"]
    if question["type"] == "noul":
        guess: Any = answer["noul"] >= 0.5
    elif question["type"] == "choice":
        guess = answer["choice"]
    else:
        guess = int(max(answer["probabilities"], key=answer["probabilities"].get))
    return guess, body["local"]["checkpoint"], answer


def evaluate(
    base: str, items: list[dict[str, Any]]
) -> tuple[dict[str, dict[str, list[int]]], list[dict[str, Any]], dict[str, list[Record]]]:
    table: dict[str, dict[str, list[int]]] = {}
    misses: list[dict[str, Any]] = []
    records: dict[str, list[Record]] = {}
    for mode in ("native", "ab_labels"):
        stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        records[mode] = []
        for item in items:
            kind = item["question"]["type"]
            if mode == "ab_labels" and kind != "noul":
                continue
            guess, checkpoint, answer = predict(base, item, ab_labels=mode == "ab_labels")
            correct = int(guess == item["expected"])
            records[mode].append(Record(answer["answer_confidence"], bool(correct)))
            if not correct:
                misses.append({"mode": mode, "item": item, "guess": guess, "answer": answer})
            keys = [kind, f"{kind} · {checkpoint}"] + (
                ["noul · negations"] if item.get("negation") else []
            )
            for key in keys:
                stats[key][0] += correct
                stats[key][1] += 1
        table[mode] = dict(stats)
    return table, misses, records


def shown(item: dict[str, Any], value: Any) -> str:
    """An expected value or an answer in words: yes or no, a label, or a level and its name."""
    question = item["question"]
    if question["type"] == "noul":
        return "yes" if value else "no"
    if question["type"] == "choice":
        return str(value)
    return f"{value} ({str(question['criteria'][value]).split(':')[0]})"


def probability(miss: dict[str, Any]) -> str:
    """P(yes) for a yes/no item, else the probability of the answer the model gave."""
    answer = miss["answer"]
    if miss["item"]["question"]["type"] == "noul":
        return f"{answer['noul']:.4f}"
    return f"{answer['probabilities'][str(miss['guess'])]:.4f}"


def cell(value: Any) -> str:
    return str(value).replace("|", "\\|")


CALIBRATION_DEFINITIONS = (
    "Confidence is the probability of the answer the model gave: max(P(yes), 1 - P(yes)) for a "
    "yes/no item, and the probability of the chosen label or level otherwise. Each row of a table "
    "is a bucket of confidence; the gap is the accuracy in the bucket minus its mean confidence. "
    "A bucket includes its lower edge, and the last one also includes 1.0. "
    "ECE, the expected calibration error, is the sum over buckets of the bucket's share of the "
    "items times the absolute gap. Brier is the mean squared error of the confidence against the "
    "outcome, 1 for a right answer and 0 for a wrong one. A bucket can hold only a handful of "
    "items, so read the gaps as rough."
)


def edge(value: float) -> str:
    """A bucket edge or a cutoff with the decimals it needs and at least one: 0.9, 1.0, 0.75."""
    text = f"{value:.4f}".rstrip("0")
    return text + "0" if text.endswith(".") else text


def mode_heading(mode: str, count: int) -> str:
    return f"### noul_mode = {mode} ({count} {'item' if count == 1 else 'items'})"


def calibration_section(records: dict[str, list[Record]]) -> list[str]:
    """The Calibration section: the definitions, then per mode a reliability table and a line
    with the mean confidence, the accuracy, the ECE and the Brier score."""
    lines = ["", "## Calibration", "", CALIBRATION_DEFINITIONS, ""]
    for mode, mode_records in records.items():
        count = len(mode_records)
        lines += [
            mode_heading(mode, count),
            "",
            "| Confidence | Items | Mean confidence | Accuracy | Gap |",
            "|---|---|---|---|---|",
        ]
        for bucket in reliability(mode_records):
            lines.append(
                f"| {edge(bucket.low)} to {edge(bucket.high)} | {bucket.items} "
                f"| {bucket.mean_confidence:.4f} | {bucket.accuracy:.0%} | {bucket.gap:+.4f} |"
            )
        summary = (
            f"Mean confidence {mean_confidence(mode_records):.4f}, "
            f"accuracy {accuracy(mode_records):.0%}, "
            f"ECE {ece(mode_records):.4f}, Brier {brier(mode_records):.4f}."
        )
        lines += ["", summary, ""]
    return lines


SWEEP_DEFINITIONS = (
    "A cutoff is a `max_confidence` for the `uncertain` band of `decide_batch`, with "
    "`min_confidence` at 0: an item whose confidence is at or below the cutoff is escalated to the "
    "caller, and the rest are trusted. Trusted accuracy and escalated accuracy are the accuracy of "
    "each side. The ceiling is the accuracy the caller ends up with if every escalated item is "
    "answered right and the trusted ones are left as they are, the best a hybrid can do with that "
    "cutoff."
)
# The ceiling a recommended cutoff must reach. A starting point: change it and rerun for another bar.
CEILING_TARGET = 0.9


def sweep_caveat(records: dict[str, list[Record]]) -> str:
    """How many items each mode has and why the sweep is rough."""
    counts = " and ".join(f"{len(rows)} items in {mode}" for mode, rows in records.items())
    return (
        f"The sweep covers {counts}, and most rows differ by a handful of items, so it shows the "
        "shape; the cutoff should be re-tuned on your own labelled data."
    )


def percent(value: float | None) -> str:
    """An accuracy as a whole percentage, or n/a when its side of the cutoff is empty."""
    return "n/a" if value is None else f"{value:.0%}"


def escalated_phrase(row: Cutoff, count: int) -> str:
    """How many items a cutoff escalates: "3 of 5 (60%)"."""
    return f"{row.escalated} of {count} ({row.share_escalated:.0%})"


def trusted_phrase(row: Cutoff) -> str:
    """What a cutoff leaves: "leaves trusted items that are right 100% of the time", or "leaves no
    trusted items" when it escalates everything."""
    if row.trusted_accuracy is None:
        return "leaves no trusted items"
    return f"leaves trusted items that are right {percent(row.trusted_accuracy)} of the time"


def recommendation(rows: list[Cutoff], count: int) -> str:
    """The line that names a cutoff, or says that none reaches the target."""
    row = recommend(rows, CEILING_TARGET)
    if row is None:
        top = best(rows)
        return (
            f"No cutoff reaches a ceiling of {CEILING_TARGET:.0%}; the closest is "
            f"{edge(top.cutoff)}, which escalates {escalated_phrase(top, count)}, "
            f"{trusted_phrase(top)}, and if every escalated item is answered right the batch is "
            f"at {percent(top.ceiling)}."
        )
    return (
        f"Recommended cutoff {edge(row.cutoff)}, the lowest whose ceiling reaches the "
        f"{CEILING_TARGET:.0%} target: escalating the items with a confidence of "
        f"{edge(row.cutoff)} or less, {escalated_phrase(row, count)}, {trusted_phrase(row)}, "
        f"and if every escalated item is answered right the batch is at {percent(row.ceiling)}."
    )


def sweep_section(records: dict[str, list[Record]]) -> list[str]:
    """The Threshold sweep section: the definitions, then per mode a table with one row per
    cutoff and the recommendation line."""
    lines = ["## Threshold sweep", "", f"{SWEEP_DEFINITIONS} {sweep_caveat(records)}", ""]
    for mode, mode_records in records.items():
        count = len(mode_records)
        rows = sweep(mode_records)
        lines += [
            mode_heading(mode, count),
            "",
            "| Cutoff | Escalated | Trusted accuracy | Escalated accuracy | Ceiling |",
            "|---|---|---|---|---|",
        ]
        for row in rows:
            lines.append(
                f"| {edge(row.cutoff)} | {row.escalated} ({row.share_escalated:.0%}) "
                f"| {percent(row.trusted_accuracy)} | {percent(row.escalated_accuracy)} "
                f"| {percent(row.ceiling)} |"
            )
        lines += ["", recommendation(rows, count), ""]
    return lines


def render(
    table: dict[str, dict[str, list[int]]],
    misses: list[dict[str, Any]],
    records: dict[str, list[Record]],
) -> tuple[str, str]:
    native, ab = table["native"]["noul"], table["ab_labels"]["noul"]
    winner = "ab_labels" if ab[0] > native[0] else "native"
    lines = [
        f"# Evaluation ({date.today().isoformat()})",
        "",
        "60 hand-labelled items (`eval/items.jsonl`), 12 of them in Spanish, one question per request.",
        "",
    ]
    for mode, stats in table.items():
        lines += [f"## noul_mode = {mode}", "", "| Slice | Correct | Accuracy |", "|---|---|---|"]
        for key in sorted(stats):
            ok, total = stats[key]
            lines.append(f"| {key} | {ok}/{total} | {ok / total:.0%} |")
        lines.append("")
    lines.append(
        f"The default `noul_mode` is `{winner}`, the mode with more correct yes/no answers: "
        f"native {native[0]}/{native[1]}, ab_labels {ab[0]}/{ab[1]}. A tie goes to `native`."
    )
    lines += calibration_section(records)
    lines += sweep_section(records)
    lines += [
        "## Misses",
        "",
        "Probability is P(yes) for a yes/no item, and the probability of the given answer for a "
        "choice or a score.",
        "",
        "| Mode | Item | Text | Question | Expected | Answer | Probability |",
        "|---|---|---|---|---|---|---|",
    ]
    for miss in misses:
        item = miss["item"]
        name = item["id"] + (" (negation)" if item.get("negation") else "")
        row = [
            miss["mode"],
            name,
            item["state"],
            item["question"]["instructions"],
            shown(item, item["expected"]),
            shown(item, miss["guess"]),
            probability(miss),
        ]
        lines.append("| " + " | ".join(cell(value) for value in row) + " |")
    return "\n".join(lines) + "\n", winner


def main() -> int:
    items = [
        json.loads(line) for line in ITEMS.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    with temporary_server() as (base, _process):
        wait_until_ready(base)
        table, misses, records = evaluate(base, items)
    text, winner = render(table, misses, records)
    RESULTS.write_text(text, encoding="utf-8")
    print(text)
    print(f"winner: {winner}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
