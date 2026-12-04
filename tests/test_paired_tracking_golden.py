"""Paired command tracking on a local copy of `lerobot/aloha_static_coffee`.

Set `KALANOS_ALOHA_COFFEE` to the dataset's root, downloaded at revision `b144896`.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import os
from collections import defaultdict

# External
import pytest

# Internal
import kalanos
from kalanos.analysis.models.report import Report


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀


DATASET = os.environ.get("KALANOS_ALOHA_COFFEE")

# Mean |action - state| per joint over all 55,000 rows,
# computed from the dataset's parquet outside Kalanos.
EXPECTED = {
    "left_waist": 0.0045,
    "left_shoulder": 0.0193,
    "left_elbow": 0.0206,
    "left_forearm_roll": 0.0061,
    "left_wrist_angle": 0.0125,
    "left_wrist_rotate": 0.0060,
    "left_gripper": 0.0730,
    "right_waist": 0.0144,
    "right_shoulder": 0.0226,
    "right_elbow": 0.0250,
    "right_forearm_roll": 0.0052,
    "right_wrist_angle": 0.0151,
    "right_wrist_rotate": 0.0049,
    "right_gripper": 0.0231,
}

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not DATASET, reason="KALANOS_ALOHA_COFFEE is not set"),
]


# ░█░█░█▀█░▀█▀░▀█▀
# ░█░█░█░█░░█░░░█░
# ░▀▀▀░▀░▀░▀▀▀░░▀░


@pytest.fixture(scope="module")
def graded() -> Report:
    """The dataset's default grade.

    Returns
    -------
    Report
        The report.
    """

    assert DATASET is not None
    return kalanos.grade(DATASET)


def test_dataset_means_match_the_table(graded: Report):
    """Every joint is paired, and its pooled mean matches the table."""

    assert graded.diagnostics is not None
    dataset = {
        r.subject["name"]: r.measurements
        for r in graded.diagnostics.results
        if r.kind == "tracking" and r.episode_id is None
    }

    assert set(dataset) == set(EXPECTED)
    for name, expected in EXPECTED.items():
        assert dataset[name]["mean_abs_error"] == pytest.approx(expected, abs=0.001)
    assert dataset["left_gripper"]["over_threshold"] is True
    assert dataset["right_gripper"]["over_threshold"] is False
    assert dataset["left_gripper"]["worst_episode"]["episode_id"].endswith(
        "episode_000030"
    )
    assert dataset["left_gripper"]["worst_episode"]["mean_abs_error"] == pytest.approx(
        0.1157, abs=0.001
    )


def test_left_gripper_tracks_worse_in_most_episodes(graded: Report):
    """The left gripper's error is over twice the right's in 44 of 50 episodes."""

    assert graded.diagnostics is not None
    means: dict[str, dict[str, float]] = defaultdict(dict)
    for r in graded.diagnostics.results:
        if r.kind == "tracking" and r.episode_id is not None:
            if r.subject["name"] in ("left_gripper", "right_gripper"):
                means[r.episode_id][r.subject["name"]] = r.measurements[
                    "mean_abs_error"
                ]

    assert len(means) == 50
    assert sum(m["left_gripper"] > 2 * m["right_gripper"] for m in means.values()) == 44
