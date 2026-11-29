"""Calibration measures for the evaluation: mean confidence, accuracy, a reliability table, ECE,
the Brier score and a threshold sweep for the `uncertain` band of decide_batch.

Each record pairs the confidence of one answer with whether that answer was right. The
confidence is the probability of the answer the model gave: max(P(yes), 1 - P(yes)) for a
yes/no item, and the probability of the chosen label or level otherwise. A calibrated server is
right about 90% of the time when it reports 0.9.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

EDGE_TOLERANCE = 1e-9
CUTOFFS = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)


@dataclass(frozen=True)
class Record:
    """One answered question: how sure the server was and whether it was right."""

    confidence: float
    correct: bool


@dataclass(frozen=True)
class Bucket:
    """The records whose confidence falls in [low, high), or [low, 1.0] for the last bucket."""

    low: float
    high: float
    items: int
    mean_confidence: float
    accuracy: float

    @property
    def gap(self) -> float:
        """Accuracy minus mean confidence: positive when the server is under-confident."""
        return self.accuracy - self.mean_confidence


def _validate(records: Sequence[Record], width: float | None = None) -> None:
    """Raise ValueError for no records, a confidence outside [0, 1] or a width that does not
    split [0, 1] into whole buckets."""
    if width is not None:
        if not 0 < width <= 1 or abs(1 / width - round(1 / width)) > EDGE_TOLERANCE:
            raise ValueError(f"width {width} must be in (0, 1] and divide 1 into whole buckets")
    if not records:
        raise ValueError("no records")
    for record in records:
        if not 0 <= record.confidence <= 1:
            raise ValueError(f"confidence {record.confidence} is outside [0, 1]")


def _buckets(records: Sequence[Record], width: float) -> list[Bucket]:
    """The non-empty buckets with exact, unrounded values."""
    _validate(records, width)
    buckets = round(1 / width)
    grouped: dict[int, list[Record]] = {}
    for record in records:
        index = min(int((record.confidence + EDGE_TOLERANCE) / width), buckets - 1)
        grouped.setdefault(index, []).append(record)
    return [
        Bucket(
            low=index * width,
            high=index * width + width,
            items=len(members),
            mean_confidence=mean_confidence(members),
            accuracy=accuracy(members),
        )
        for index, members in sorted(grouped.items())
    ]


def mean_confidence(records: Sequence[Record]) -> float:
    """The mean confidence of the records, unrounded."""
    _validate(records)
    return sum(r.confidence for r in records) / len(records)


def accuracy(records: Sequence[Record]) -> float:
    """The share of the records whose answer was right, unrounded."""
    _validate(records)
    return sum(r.correct for r in records) / len(records)


def reliability(records: Sequence[Record], width: float = 0.1) -> list[Bucket]:
    """The non-empty buckets of `width` between 0 and 1, in ascending order, rounded to print."""
    return [
        replace(
            bucket,
            low=round(bucket.low, 6),
            high=round(bucket.high, 6),
            mean_confidence=round(bucket.mean_confidence, 4),
            accuracy=round(bucket.accuracy, 4),
        )
        for bucket in _buckets(records, width)
    ]


def ece(records: Sequence[Record], width: float = 0.1) -> float:
    """Expected calibration error: each bucket's absolute gap weighted by its share of records."""
    return sum(b.items / len(records) * abs(b.gap) for b in _buckets(records, width))


def brier(records: Sequence[Record]) -> float:
    """The mean squared error of the confidence against the outcome, 1 if right and 0 if wrong."""
    _validate(records)
    return sum((r.confidence - (1.0 if r.correct else 0.0)) ** 2 for r in records) / len(records)


@dataclass(frozen=True)
class Cutoff:
    """What one cutoff of the `uncertain` band would do, with exact, unrounded values.

    The escalated items are those with a confidence at or below the cutoff, the inclusive
    `max_confidence` of decide_batch; the rest are trusted. An accuracy is None when its side is
    empty. The ceiling is the accuracy if every escalated item is answered right and the trusted
    ones are left as they are.
    """

    cutoff: float
    escalated: int
    share_escalated: float
    trusted_accuracy: float | None
    escalated_accuracy: float | None
    ceiling: float


def at_cutoff(records: Sequence[Record], cutoff: float) -> Cutoff:
    """The escalated share, the accuracy of each side and the ceiling at one cutoff."""
    _validate(records)
    if not 0 <= cutoff <= 1:
        raise ValueError(f"cutoff {cutoff} is outside [0, 1]")
    escalated = [r for r in records if r.confidence <= cutoff]
    trusted = [r for r in records if r.confidence > cutoff]
    return Cutoff(
        cutoff=cutoff,
        escalated=len(escalated),
        share_escalated=len(escalated) / len(records),
        trusted_accuracy=accuracy(trusted) if trusted else None,
        escalated_accuracy=accuracy(escalated) if escalated else None,
        ceiling=(sum(r.correct for r in trusted) + len(escalated)) / len(records),
    )


def sweep(records: Sequence[Record], cutoffs: Sequence[float] = CUTOFFS) -> list[Cutoff]:
    """One row per cutoff, in the order given."""
    return [at_cutoff(records, cutoff) for cutoff in cutoffs]


def recommend(rows: Sequence[Cutoff], target: float = 0.9) -> Cutoff | None:
    """The first row whose ceiling reaches the target, the cheapest escalation that can get a
    hybrid there, or None when no row does."""
    return next((row for row in rows if row.ceiling >= target), None)


def best(rows: Sequence[Cutoff]) -> Cutoff:
    """The first row with the highest ceiling, for when no row reaches the target."""
    return max(rows, key=lambda row: row.ceiling)
