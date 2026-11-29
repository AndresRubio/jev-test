from functools import partial

import pytest

from local_jev.calibration import (
    CUTOFFS,
    Bucket,
    Cutoff,
    Record,
    accuracy,
    at_cutoff,
    best,
    brier,
    ece,
    mean_confidence,
    recommend,
    reliability,
    sweep,
)

AT_HALF = partial(at_cutoff, cutoff=0.5)


def test_reliability_groups_records_by_bucket_and_skips_empty_ones():
    records = [Record(0.95, True), Record(0.91, False), Record(0.55, True)]
    assert reliability(records) == [
        Bucket(low=0.5, high=0.6, items=1, mean_confidence=0.55, accuracy=1.0),
        Bucket(low=0.9, high=1.0, items=2, mean_confidence=0.93, accuracy=0.5),
    ]


def test_a_confidence_of_one_lands_in_the_last_bucket():
    assert reliability([Record(1.0, True)]) == [Bucket(0.9, 1.0, 1, 1.0, 1.0)]


def test_a_confidence_on_a_bucket_edge_starts_that_bucket():
    assert reliability([Record(0.7, True)])[0].low == 0.7


def test_the_table_starts_at_the_lowest_confidence_seen():
    assert reliability([Record(0.35, False)])[0] == Bucket(0.3, 0.4, 1, 0.35, 0.0)


def test_gap_is_accuracy_minus_mean_confidence():
    assert Bucket(0.9, 1.0, 2, 0.93, 0.5).gap == pytest.approx(-0.43)


def test_ece_weights_each_bucket_gap_by_its_share_of_the_records():
    records = [Record(0.95, True), Record(0.91, False), Record(0.55, True)]
    # bucket 0.5: 1/3 * |1.0 - 0.55|; bucket 0.9: 2/3 * |0.5 - 0.93|
    assert ece(records) == pytest.approx(1 / 3 * 0.45 + 2 / 3 * 0.43)


def test_ece_uses_exact_bucket_values_not_the_rounded_table():
    records = [Record(0.9, True), Record(0.9, True), Record(0.9, False)]
    assert ece(records) == pytest.approx(abs(2 / 3 - 0.9))


def test_brier_is_the_mean_squared_error_against_a_right_answer():
    assert brier([Record(0.8, True), Record(0.6, False)]) == pytest.approx((0.04 + 0.36) / 2)


@pytest.mark.parametrize("function", [reliability, ece, brier, mean_confidence, accuracy, AT_HALF])
def test_an_empty_record_list_raises(function):
    with pytest.raises(ValueError, match="no records"):
        function([])


@pytest.mark.parametrize("width", [0, 0.3, -0.1, 1.5])
@pytest.mark.parametrize("function", [reliability, ece])
def test_a_width_that_does_not_split_one_into_whole_buckets_raises(function, width):
    with pytest.raises(ValueError, match=f"width {width}"):
        function([Record(0.5, True)], width=width)


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
@pytest.mark.parametrize("function", [reliability, ece, brier, mean_confidence, accuracy, AT_HALF])
def test_a_confidence_outside_zero_to_one_raises(function, confidence):
    with pytest.raises(ValueError, match=f"confidence {confidence}"):
        function([Record(0.5, True), Record(confidence, False)])


def test_a_quarter_width_puts_three_quarters_and_one_in_the_last_bucket():
    records = [Record(0.75, True), Record(1.0, False)]
    assert reliability(records, width=0.25) == [Bucket(0.75, 1.0, 2, 0.875, 0.5)]


def test_six_tenths_starts_the_six_tenths_bucket_despite_float_error():
    assert reliability([Record(0.6, True)]) == [Bucket(0.6, 0.7, 1, 0.6, 1.0)]


def test_mean_confidence_and_accuracy_are_exact():
    records = [Record(0.9, True), Record(0.6, False), Record(0.75, True)]
    assert mean_confidence(records) == pytest.approx(0.75)
    assert accuracy(records) == pytest.approx(2 / 3)


SWEEP = [
    Record(0.5, True),
    Record(0.6, False),
    Record(0.7, False),
    Record(0.9, True),
    Record(0.95, True),
]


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
    assert recommend(sweep(SWEEP), target=0.9).cutoff == 0.7
    assert recommend(sweep(SWEEP), target=0.8).cutoff == 0.6


def test_a_ceiling_exactly_at_the_target_counts():
    records = [Record(0.95, True)] * 27 + [Record(0.95, False)] * 3
    assert recommend(sweep(records), target=0.9).cutoff == 0.5
    assert recommend(sweep(records), target=0.9).ceiling == 0.9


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
