"""The calibration section of eval/results.md, rendered from synthetic data."""

import importlib.util
import sys
from pathlib import Path

import pytest

from local_jev.calibration import Record

EVAL = Path(__file__).resolve().parents[1] / "eval"


@pytest.fixture(scope="module")
def run_eval():
    spec = importlib.util.spec_from_file_location("run_eval", EVAL / "run_eval.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


def test_render_writes_a_calibration_section_per_mode(run_eval):
    table = {"native": {"noul": [1, 2]}, "ab_labels": {"noul": [1, 1]}}
    records = {
        "native": [Record(0.95, True), Record(0.55, False)],
        "ab_labels": [Record(0.7, True)],
    }
    text, _winner = run_eval.render(table, [], records)
    assert text.index("The default `noul_mode`") < text.index("## Calibration")
    assert text.index("## Calibration") < text.index("## Misses")
    calibration = text.split("## Calibration")[1].split("## Threshold sweep")[0]
    native, ab_labels = calibration.split("### noul_mode = ab_labels")
    assert "### noul_mode = native (2 items)" in native
    assert "| 0.9 to 1.0 | 1 | 0.9500 | 100% | +0.0500 |" in native
    assert "| 0.5 to 0.6 | 1 | 0.5500 | 0% | -0.5500 |" in native
    assert "Mean confidence 0.7500, accuracy 50%, ECE 0.3000, Brier 0.1525." in native
    assert ab_labels.startswith(" (1 item)")
    assert "| 0.7 to 0.8 | 1 | 0.7000 | 100% | +0.3000 |" in ab_labels
    assert "Mean confidence 0.7000, accuracy 100%, ECE 0.3000, Brier 0.0900." in ab_labels


@pytest.mark.parametrize(
    ("value", "shown"), [(0.9, "0.9"), (1.0, "1.0"), (0.75, "0.75"), (0.0, "0.0")]
)
def test_a_bucket_edge_keeps_the_decimals_it_needs(run_eval, value, shown):
    assert run_eval.edge(value) == shown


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
    assert "The sweep covers 5 items in native and 2 items in ab_labels, and most rows" in native
    assert "### noul_mode = native (5 items)" in native
    assert "| 0.5 | 1 (20%) | 50% | 100% | 60% |" in native
    assert "| 0.6 | 2 (40%) | 67% | 50% | 80% |" in native
    assert "| 0.95 | 5 (100%) | n/a | 60% | 100% |" in native
    assert (
        "Recommended cutoff 0.7, the lowest whose ceiling reaches the 90% target: escalating "
        "the items with a confidence of 0.7 or less, 3 of 5 (60%), leaves trusted items that "
        "are right 100% of the time, and if every escalated item is answered right the batch "
        "is at 100%." in native
    )
    assert "| 0.5 | 0 (0%) | 50% | n/a | 50% |" in ab_labels
    assert (
        "Recommended cutoff 0.8, the lowest whose ceiling reaches the 90% target: escalating "
        "the items with a confidence of 0.8 or less, 2 of 2 (100%), leaves no trusted items, "
        "and if every escalated item is answered right the batch is at 100%." in ab_labels
    )


def test_the_sweep_section_says_when_no_cutoff_reaches_the_target(run_eval):
    records = {
        "native": [Record(0.5, False), Record(0.96, False), Record(0.97, True), Record(0.98, True)]
    }
    text = "\n".join(run_eval.sweep_section(records))
    assert (
        "No cutoff reaches a ceiling of 90%; the closest is 0.5, which escalates 1 of 4 (25%), "
        "leaves trusted items that are right 67% of the time, and if every escalated item is "
        "answered right the batch is at 75%." in text
    )
    assert "re-tuned on your own labelled data" in text
