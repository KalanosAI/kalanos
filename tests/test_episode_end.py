"""Verifies the episode end check: how LeRobot adapters read each episode's last
`next.done` flag, and the dataset step that sends an episode ending with
`next.done=false` to review.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import json
import shutil
from collections.abc import Sequence
from pathlib import Path

# External
import polars as pl
import pytest
from typer.testing import CliRunner
from upath import UPath

# Internal
from kalanos.analysis.adapters.lerobot.v2 import LeRobotV2Adapter
from kalanos.analysis.adapters.lerobot.v3 import LeRobotV3Adapter
from kalanos.analysis.models.eligibility import Consequence, EligibilityStatus
from kalanos.analysis.models.metrics import MetricStatus
from kalanos.analysis.models.report import GradedEpisode, Report
from kalanos.cli import app


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

_FIXTURES = Path(__file__).parent / "fixtures"

_METRIC_ID = "annotation.episode_end_not_done"
_REASON_ID = f"episode.{_METRIC_ID}"
_METRIC_KEY = "episode_end_not_done"

_ADAPTERS = {
    "lerobot_v3_tiny": LeRobotV3Adapter,
    "lerobot_v2_1_tiny": LeRobotV2Adapter,
}


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀▀░█░█░█▀▄░█▀█░▀█▀░▀█▀░█▀█░█▀█
# ░█░░░█░█░█░█░█▀▀░░█░░█░█░█░█░█▀▄░█▀█░░█░░░█░░█░█░█░█
# ░▀▀▀░▀▀▀░▀░▀░▀░░░▀▀▀░▀▀▀░▀▀▀░▀░▀░▀░▀░░▀░░▀▀▀░▀▀▀░▀░▀

runner = CliRunner()


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _with_done(tmp_path: Path, fixture: str, ends: Sequence[bool | None]) -> Path:
    """Copy a LeRobot fixture and give its rows a Boolean `next.done` column.

    Parameters
    ----------
    tmp_path : Path
        Where to copy the fixture.
    fixture : str
        The fixture's folder under `tests/fixtures`.
    ends : Sequence[bool or None]
        The flag each episode's last row takes, in `episode_index` order.
        Every other row is `False`.

    Returns
    -------
    Path
        The copied dataset's root.
    """

    root = tmp_path / fixture
    shutil.copytree(_FIXTURES / fixture, root)
    for data in sorted((root / "data").rglob("*.parquet")):
        frame = pl.read_parquet(data).with_row_index("_row")
        last_rows = frame.group_by("episode_index").agg(pl.col("_row").max())
        flags: list[bool | None] = [False] * frame.height
        for episode_index, row in last_rows.iter_rows():
            flags[row] = ends[episode_index]
        frame.drop("_row").with_columns(
            pl.Series("next.done", flags, dtype=pl.Boolean)
        ).write_parquet(data)

    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["features"]["next.done"] = {"dtype": "bool", "shape": [1], "names": None}
    info_path.write_text(json.dumps(info, indent=4))
    return root


def _grade(path: Path) -> Report:
    """Invoke `kalanos grade <path> --json` and parse the resulting report.

    Parameters
    ----------
    path : Path
        The dataset to grade.

    Returns
    -------
    Report
        The parsed model behind the run's stdout.
    """

    result = runner.invoke(app, ["grade", str(path), "--json"])
    assert result.exit_code in (0, 1), result.output or repr(result.exception)
    return Report.model_validate_json(result.stdout)


def _end_reasons(episode: GradedEpisode) -> list:
    """The episode's eligibility reasons from the episode end check."""

    assert episode.eligibility is not None
    return [r for r in episode.eligibility.reasons if r.id == _REASON_ID]


def _end_findings(report: Report) -> list:
    """The report's findings from the episode end check."""

    return [f for f in report.findings if f.metric_id == _METRIC_ID]


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


@pytest.mark.parametrize("fixture", sorted(_ADAPTERS))
def test_the_adapter_records_each_episodes_last_done_flag(tmp_path, fixture):
    """Each episode's check holds its last row's flag and that row's frame_index."""

    root = _with_done(tmp_path, fixture, (True, False))
    last_frames = (
        pl.concat(
            [pl.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet"))]
        )
        .group_by("episode_index")
        .agg(pl.col("frame_index").max())
        .sort("episode_index")["frame_index"]
        .to_list()
    )

    episodes = list(_ADAPTERS[fixture]().episodes(UPath(root)))

    checks = [episode.done_flag_check for episode in episodes]
    assert all(check is not None for check in checks)
    assert [check.last_done for check in checks] == [True, False]
    assert [check.last_frame for check in checks] == last_frames
    assert {check.field for check in checks} == {"next.done"}


def test_the_adapter_records_nothing_without_the_column():
    """A dataset with no `next.done` column leaves every check unset."""

    episodes = list(LeRobotV3Adapter().episodes(UPath(_FIXTURES / "lerobot_v3_tiny")))

    assert [episode.done_flag_check for episode in episodes] == [None, None]


def test_an_episode_ending_not_done_goes_to_review(tmp_path):
    """The episode whose last row has next.done=false is sent to review."""

    report = _grade(_with_done(tmp_path, "lerobot_v3_tiny", (True, False)))

    first, second = report.episodes
    assert _end_reasons(first) == []
    [reason] = _end_reasons(second)
    assert reason.status is EligibilityStatus.REVIEW
    [finding] = _end_findings(report)
    assert finding.episode_id == second.id
    assert finding.consequence is Consequence.REVIEW
    assert "next.done" in finding.evidence["reason"]
    assert "frame_index 5" in finding.evidence["reason"]


def test_a_short_episode_ending_done_is_not_flagged(tmp_path):
    """The shorter episode, ending with next.done=true, gets no finding."""

    report = _grade(_with_done(tmp_path, "lerobot_v3_tiny", (True, True)))

    assert [_end_reasons(e) for e in report.episodes] == [[], []]
    assert _end_findings(report) == []


def test_the_check_does_not_apply_when_no_episode_ends_done(tmp_path):
    """A dataset where no episode ends done never set the flag: nothing is flagged."""

    report = _grade(_with_done(tmp_path, "lerobot_v3_tiny", (False, False)))

    assert [_end_reasons(e) for e in report.episodes] == [[], []]
    assert _end_findings(report) == []
    for episode in report.episodes:
        result = episode.metrics[_METRIC_KEY]
        assert result.status is MetricStatus.REPORT_ONLY
        assert result.value == 1.0


def test_a_dataset_without_the_column_grades_as_before():
    """Without a `next.done` column the metric does not apply and nothing is flagged."""

    report = _grade(_FIXTURES / "lerobot_v3_tiny")

    assert [_end_reasons(e) for e in report.episodes] == [[], []]
    assert _end_findings(report) == []
    assert [e.metrics[_METRIC_KEY].status for e in report.episodes] == [
        MetricStatus.NOT_APPLICABLE,
        MetricStatus.NOT_APPLICABLE,
    ]


@pytest.mark.parametrize("first_end", [True, False])
def test_a_null_last_flag_is_not_judged(tmp_path, first_end):
    """An episode whose last next.done is null is neither flagged nor counted.

    With the other episode ending false, counting the null as done would flag it.
    """

    report = _grade(_with_done(tmp_path, "lerobot_v3_tiny", (first_end, None)))

    first, second = report.episodes
    assert _end_reasons(first) == []
    assert _end_reasons(second) == []
    assert _end_findings(report) == []
    assert second.metrics[_METRIC_KEY].status is MetricStatus.NOT_APPLICABLE
