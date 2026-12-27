"""README.md copies figures from eval/results.md; a figure that no longer agrees fails here.

Each phrase below is rebuilt from the results file and must appear in the README as written."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
RESULTS = (ROOT / "eval" / "results.md").read_text(encoding="utf-8")


def mode_table(section, mode):
    """The text under "### noul_mode = <mode>" inside the "## <section>" section."""
    body = RESULTS.split(f"\n## {section}\n")[1].split("\n## ")[0]
    return body.split(f"### noul_mode = {mode} (")[1].split("\n###")[0]


def correct(mode, name):
    """The "22/30" of a slice row in a mode's accuracy table, as two numbers."""
    table = RESULTS.split(f"\n## noul_mode = {mode}\n")[1].split("\n## ")[0]
    right, total = re.search(rf"^\| {name} \| (\d+)/(\d+) \|", table, re.M).groups()
    return int(right), int(total)


def summary(mode):
    """Mean confidence, accuracy (percent) and ECE of a mode."""
    found = re.search(
        r"Mean confidence ([\d.]+), accuracy (\d+)%, ECE ([\d.]+),", mode_table("Calibration", mode)
    )
    return float(found[1]), int(found[2]), found[3]


def top_bucket(mode):
    """Items, mean confidence and accuracy (percent) of the 0.9 to 1.0 bucket."""
    found = re.search(
        r"^\| 0\.9 to 1\.0 \| (\d+) \| ([\d.]+) \| (\d+)% \|", mode_table("Calibration", mode), re.M
    )
    return int(found[1]), float(found[2]), int(found[3])


def recommended(mode):
    """The recommended cutoff of a mode and the figures of its recommendation line."""
    return re.search(
        r"Recommended cutoff (?P<cutoff>[\d.]+), .* target: .* (?P<escalated>\d+) of "
        r"(?P<items>\d+) \((?P<share>\d+)%\), leaves trusted items that are right "
        r"(?P<trusted>\d+)% .* at (?P<ceiling>\d+)%\.",
        mode_table("Threshold sweep", mode),
    ).groupdict()


def accuracy_phrases():
    noul, noul_total = correct("native", "noul")
    ab, ab_total = correct("ab_labels", "noul")
    choice, choice_total = correct("native", "choice")
    score, score_total = correct("native", "score")
    negated, negated_total = correct("native", "noul · negations")
    negated_ab, negated_ab_total = correct("ab_labels", "noul · negations")
    default = re.search(r"The default `noul_mode` is `(\w+)`", RESULTS)[1]
    return [
        f"answered {noul} of the {noul_total} yes/no questions correctly with its own "
        f"true/false labels and {ab} with neutral A/B labels, so `{default}` is the default.",
        f"It got {choice} of the {choice_total} choice questions right, and {score} of the "
        f"{score_total} score questions",
        f"the model got only {negated} of those {negated_total} right with true/false labels and "
        f"{negated_ab} of {negated_ab_total} with A/B labels",
    ]


def calibration_phrases():
    mean, accuracy, ece = summary("native")
    ab_mean, ab_accuracy, ab_ece = summary("ab_labels")
    items, top_mean, top_accuracy = top_bucket("native")
    answers = sum(correct("native", name)[1] for name in ("choice", "noul", "score"))
    return [
        f"the {answers} native answers a mean confidence of {mean:.2f} against an accuracy of "
        f"{accuracy}%",
        f"the {items} answers with a confidence of 0.9 or more were right {top_accuracy}% of the "
        f"time against a mean confidence of {top_mean * 100:.0f}%.",
        f"covers only the {correct('ab_labels', 'noul')[1]} yes/no items, the mean confidence of "
        f"{ab_mean:.2f} sits slightly under the accuracy of {ab_accuracy}%.",
        f"(ECE) is {ece} for native and {ab_ece} for ab_labels.",
    ]


def sweep_phrases():
    native, ab = recommended("native"), recommended("ab_labels")
    target = re.search(r"reaches the (\d+)% target", RESULTS)[1]
    return [
        f"suggests a `max_confidence` of {native['cutoff']} for the `uncertain` band of "
        f"`decide_batch` in native, which escalates {native['escalated']} of the "
        f"{native['items']} items ({native['share']}%), leaves trusted answers that are right "
        f"{native['trusted']}% of the time, and reaches a ceiling of {native['ceiling']}% if every "
        f"escalated item is answered right, and {ab['cutoff']} in ab_labels, which escalates "
        f"{ab['escalated']} of the {ab['items']} ({ab['share']}%), leaves trusted answers that "
        f"are right {ab['trusted']}% of the time, and reaches a ceiling of {ab['ceiling']}% on "
        "the same assumption",
        f"reaches the {target}% target set in `eval/run_eval.py`",
    ]


@pytest.mark.parametrize("phrases", [accuracy_phrases, calibration_phrases, sweep_phrases])
def test_the_readme_figures_match_the_evaluation_results(phrases):
    for phrase in phrases():
        assert phrase in README, f"README.md disagrees with eval/results.md; expected: {phrase}"
