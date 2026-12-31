"""Verifies that an incomplete audit is reported as one and fails the default gate."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

# External
import polars as pl
import pytest
from typer.testing import CliRunner
from upath import UPath

# Internal
from kalanos.analysis import pipeline
from kalanos.analysis.adapters.lerobot.v3 import LeRobotV3Adapter
from kalanos.analysis.adapters.select import Selection, select_adapter
from kalanos.analysis.models.adapters import AdapterRefusal, DatasetInfo
from kalanos.analysis.models.discovery import SkipReason
from kalanos.analysis.models.domain import Episode
from kalanos.analysis.models.provenance import Inventory
from kalanos.api import grade
from kalanos.assets.policy import load_policy
from kalanos.cli import app

# Local
from helpers import MCAP_FIXTURE


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

TINY_V3 = Path(__file__).parent / "fixtures" / "lerobot_v3_tiny"
NO_TIME_CSV = "a,b\n1,2\n3,4\n"
TIMED_CSV = "timestamp,x\n" + "".join(f"{i / 10},{i}\n" for i in range(20))
EPISODE_JSON = json.dumps({"episode_id": 3, "task": "pick up the cup"}, indent=2)
TRUNCATED_JSON = EPISODE_JSON[:-5]
TIMED_JSON = json.dumps([{"timestamp": i / 10, "x": i} for i in range(20)], indent=2)
COLUMN_JSON = json.dumps({"timestamps": [0.0, 0.1, 0.2], "qpos": [1, 2, 3]}, indent=2)


# ░█▀▀░█░░░█▀█░█▀▀░█▀▀░█▀▀░█▀▀
# ░█░░░█░░░█▀█░▀▀█░▀▀█░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░▀▀▀░▀▀▀░▀▀▀


class _Refusing:
    """An adapter that declares `declared` episodes, yields `yield_n`, then refuses."""

    name = "refusing"

    def __init__(self, declared: int | None, yield_n: int):
        self.declared = declared
        self.yield_n = yield_n

    def describe(self, path: UPath) -> DatasetInfo:
        return DatasetInfo(adapter=self.name, path=path, episode_count=self.declared)

    def episodes(self, path: UPath, sample: int | None = None) -> Iterator[Episode]:
        real = LeRobotV3Adapter().episodes(path)
        for _ in range(self.yield_n):
            yield next(real)
        raise AdapterRefusal(path, "simulated refusal after some episodes")


class _PartialAdapter:
    """Yields the first `yield_n` real episodes of the tiny fixture, then refuses."""

    name = "partial"

    def __init__(self, declared: int | None, yield_n: int):
        self.declared, self.yield_n = declared, yield_n

    def describe(self, path: UPath) -> DatasetInfo:
        return DatasetInfo(adapter=self.name, path=path, episode_count=self.declared)

    def episodes(self, path: UPath, sample: int | None = None) -> Iterator[Episode]:
        real = LeRobotV3Adapter().episodes(path)
        for _ in range(self.yield_n):
            yield next(real)
        if self.yield_n < 2:
            raise AdapterRefusal(path, "simulated refusal")


class _Repeating:
    """Declares 2 episodes and yields the tiny fixture's first episode twice."""

    name = "repeating"

    def detect(self, path: UPath) -> float:
        return 1.0

    def describe(self, path: UPath) -> DatasetInfo:
        return DatasetInfo(
            adapter=self.name, path=path, episode_count=2, nominal_rate_hz=30.0
        )

    def episodes(self, path: UPath, sample: int | None = None) -> Iterator[Episode]:
        for _ in range(2):
            yield next(LeRobotV3Adapter().episodes(path))


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _keep_episodes(root: Path, n: int) -> None:
    """Remove every tiny-fixture episode past the first `n`, declared count kept.

    The episodes go from the episode index and the data alike: rows left in the
    data with no index row are an episode the adapter still finds.

    Parameters
    ----------
    root : Path
        A copy of the tiny LeRobot v3 fixture.
    n : int
        How many episodes to keep.
    """

    index = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    frame = pl.read_parquet(index)
    assert frame.height == 2
    frame.head(n).write_parquet(index)
    data = root / "data" / "chunk-000" / "file-000.parquet"
    pl.read_parquet(data).filter(pl.col("episode_index") < n).write_parquet(data)


def _truncated_tiny(tmp_path: Path) -> Path:
    """The tiny LeRobot fixture with one episode removed, count kept."""

    copy = tmp_path / "lerobot_v3_tiny"
    shutil.copytree(TINY_V3, copy)
    _keep_episodes(copy, 1)
    return copy


def _folder(tmp_path: Path, files: dict[str, str | bytes]) -> Path:
    """A folder holding `files`, each name mapped to its content."""

    folder = tmp_path / "recordings"
    folder.mkdir()
    for name, content in files.items():
        data = content.encode() if isinstance(content, str) else content
        (folder / name).write_bytes(data)
    return folder


def _bag() -> bytes:
    """The tiny MCAP fixture's bytes."""

    return MCAP_FIXTURE.read_bytes()


def _truncated_bag() -> bytes:
    """An MCAP file cut off inside its first records, which the reader refuses."""

    return _bag()[:64]


def _refused_names(report) -> list[str]:
    """The file names the inventory counts as refused, in name order."""

    assert report.inventory is not None
    return sorted(Path(source).name for source in report.inventory.refused_sources)


def _run_with(adapter, path: Path):
    """Run the pipeline with `adapter` as the only bidder on `path`."""

    def select(candidate, adapters):
        return Selection(
            path=candidate, name=adapter.name, adapter=adapter, confidence=1.0
        )

    with patch.object(pipeline, "select_adapter", side_effect=select):
        return pipeline.run(UPath(path), policy=load_policy(None))


def _run(adapter, path: Path):
    def select(candidate, adapters):
        return Selection(
            path=candidate, name=adapter.name, adapter=adapter, confidence=1.0
        )

    with patch.object(pipeline, "select_adapter", side_effect=select):
        return pipeline.run(UPath(path), policy=load_policy(None))


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


# A declared episode that never loads is an inventory gap


def test_a_missing_index_row_is_an_unresolved_episode_not_a_smaller_denominator(
    tmp_path,
):
    report = grade(_truncated_tiny(tmp_path))
    inv = report.inventory
    assert inv is not None
    assert (inv.expected, inv.loaded, inv.unresolved, inv.complete) == (2, 1, 1, False)
    assert inv.notes and "declared 2" in inv.notes[0]
    counts = report.eligibility_counts
    assert counts is not None
    assert (counts.total, counts.pass_count, counts.unknown) == (2, 1, 1)
    assert counts.inventory_complete is False
    assert counts.confirmed_eligible_share is None
    assert report.readiness is not None and report.readiness.score is None
    assert any("incomplete" in r for r in report.readiness.reasons)
    assert report.score.train_ready is None
    assert report.run is not None and report.run.completion.value == "partial"


def test_an_inventory_cannot_claim_a_gap_and_completeness():
    with pytest.raises(ValueError, match="is not complete"):
        Inventory(loaded=1, unresolved=1, complete=True)


# The default gate fails an incomplete audit


def test_the_default_gate_refuses_an_incomplete_audit(tmp_path):
    result = CliRunner().invoke(app, ["grade", str(_truncated_tiny(tmp_path))])
    assert result.exit_code == 1


def test_a_refused_source_alone_fails_the_default_gate(tmp_path):
    folder = tmp_path / "only_refused"
    folder.mkdir()
    (folder / "no_time.csv").write_text(NO_TIME_CSV)
    report = grade(folder)
    assert report.eligibility_counts is not None
    assert report.eligibility_counts.total == 0, "no episode count is invented"
    assert report.inventory is not None and report.inventory.refused_sources
    assert report.inventory.complete is False
    assert report.run is not None and report.run.completion.value == "partial"

    result = CliRunner().invoke(app, ["grade", str(folder)])
    assert result.exit_code == 1


def test_passing_episodes_beside_a_refused_source_fail_the_default_gate(tmp_path):
    folder = tmp_path / "mixed"
    shutil.copytree(TINY_V3, folder / "lerobot_v3_tiny")
    (folder / "no_time.csv").write_text(NO_TIME_CSV)
    report = grade(folder)
    c = report.eligibility_counts
    assert c is not None
    assert (c.pass_count, c.blocked, c.review, c.unknown) == (2, 0, 0, 0)
    assert c.inventory_complete is False

    runner = CliRunner()
    assert runner.invoke(app, ["grade", str(folder)]).exit_code == 1
    assert (
        runner.invoke(
            app, ["grade", str(folder), "--fail-on", "blocked,unknown"]
        ).exit_code
        == 1
    )


def test_exploratory_blocked_only_permits_a_partial_audit_but_says_so(tmp_path):
    folder = tmp_path / "mixed"
    shutil.copytree(TINY_V3, folder / "lerobot_v3_tiny")
    (folder / "no_time.csv").write_text(NO_TIME_CSV)
    result = CliRunner().invoke(app, ["grade", str(folder), "--fail-on", "blocked"])
    assert result.exit_code == 0
    assert "audit incomplete and not gated" in (result.stderr or result.output)
    assert "1 source(s) refused" in (result.stderr or result.output)


def test_exploratory_gate_names_episode_counts_that_disagree(tmp_path):
    """Verify the exploratory gate's warning names disagreeing episode counts."""

    folder = tmp_path / "lerobot_v3_tiny"
    shutil.copytree(TINY_V3, folder)
    index_path = folder / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    index = pl.read_parquet(index_path)
    index.filter(pl.col("episode_index") != 1).write_parquet(index_path)
    result = CliRunner().invoke(app, ["grade", str(folder), "--fail-on", "blocked"])
    output = result.stderr or result.output
    assert "audit incomplete and not gated: episode counts disagree (" in output


def test_exploratory_gate_names_a_short_declared_count_once(tmp_path):
    """Verify a declared count above what loaded is named once, as not loaded."""

    folder = tmp_path / "lerobot_v3_tiny"
    shutil.copytree(TINY_V3, folder)
    info_path = folder / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["total_episodes"] = 3
    info_path.write_text(json.dumps(info))
    result = CliRunner().invoke(app, ["grade", str(folder), "--fail-on", "blocked"])
    output = result.stderr or result.output
    assert (
        "audit incomplete and not gated: 1 declared episode(s) not loaded (" in output
    )


def test_a_complete_clean_audit_still_exits_zero():
    assert CliRunner().invoke(app, ["grade", str(TINY_V3)]).exit_code == 0


def test_a_configuration_error_stays_exit_two(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("schema_version: 99\n")
    assert (
        CliRunner()
        .invoke(app, ["grade", str(TINY_V3), "--profile", str(bad)])
        .exit_code
        == 2
    )


# A source refused part-way keeps what it yielded and what it declared


@pytest.mark.parametrize(
    ("declared", "yield_n", "expect_loaded", "expect_unresolved"),
    [
        (3, 1, 1, 2),  # declared three, yielded one, refused
        (3, 0, 0, 3),  # refused before the first yield
        (None, 1, 1, 0),  # undeclared count: gap unknowable, still incomplete
    ],
)
def test_a_refusal_mid_read_keeps_the_yield_and_the_declaration(
    declared, yield_n, expect_loaded, expect_unresolved
):
    report = _run_with(_Refusing(declared, yield_n), TINY_V3)
    inv = report.inventory
    assert inv is not None
    assert inv.expected == declared
    assert inv.loaded == expect_loaded == len(report.episodes)
    assert inv.unresolved == expect_unresolved
    assert inv.failed == [], "a refused source is not one failed episode"
    assert len(inv.refused_sources) == 1
    assert inv.complete is False
    assert report.run is None or report.run.completion.value != "complete"
    counts = report.eligibility_counts
    assert counts is not None
    assert counts.total == expect_loaded + expect_unresolved
    assert counts.inventory_complete is False
    assert report.readiness is not None and report.readiness.score is None
    assert report.score.train_ready is None
    # What was yielded is graded, not discarded.
    if expect_loaded:
        assert report.episodes[0].eligibility is not None
    # The refusal itself is still reported as an unresolved source.
    assert len(report.unresolved) == 1


def test_a_refused_directory_is_not_offered_again_file_by_file(tmp_path):
    """The refused source's contents are accounted for once, as that source."""

    import shutil

    folder = tmp_path / "root"
    shutil.copytree(TINY_V3, folder / "lerobot_v3_tiny")
    report = _run_with(_Refusing(2, 1), folder / "lerobot_v3_tiny")
    # Only the refused source and its one yielded episode; no child parquet or
    # mp4 graded on its own under a second adapter.
    assert len(report.episodes) == 1
    assert len(report.datasets) == 1


@pytest.mark.parametrize("declared", [2, None])
def test_a_retained_episode_keeps_its_id_when_a_later_sibling_fails(declared):
    complete = _run(_PartialAdapter(declared, 2), TINY_V3)
    partial = _run(_PartialAdapter(declared, 1), TINY_V3)
    assert len(complete.episodes) == 2 and len(partial.episodes) == 1
    assert partial.episodes[0].id == complete.episodes[0].id
    assert partial.episodes[0].id.endswith("::episode_000000")
    assert partial.inventory is not None and partial.inventory.complete is False


def test_single_recording_files_keep_their_short_id(tmp_path):
    """A file whose adapter names the episode after the file stays unqualified."""

    csv = Path(__file__).parent / "fixtures" / "arm_multi_device.csv"
    shutil.copy(csv, tmp_path / csv.name)
    report = grade(tmp_path)
    assert [e.id for e in report.episodes] == ["arm_multi_device.csv"]


def test_a_container_that_yields_one_episode_is_still_qualified(tmp_path):
    """A one-episode LeRobot export keeps its episode key in the id."""

    copy = tmp_path / "one_episode"
    shutil.copytree(TINY_V3, copy)
    _keep_episodes(copy, 1)
    report = grade(copy)
    assert [e.id for e in report.episodes] == ["one_episode::episode_000000"]


# A directory that yields nothing is still owned by its adapter


def test_a_directory_with_an_empty_index_is_one_source_not_two(tmp_path):
    root = tmp_path / "root"
    copy = root / "lerobot_v3_tiny"
    shutil.copytree(TINY_V3, copy)
    _keep_episodes(copy, 0)

    offered: list[str] = []
    real = select_adapter

    def spy(candidate, adapters):
        offered.append(str(candidate))
        return real(candidate, adapters)

    with patch.object(pipeline, "select_adapter", side_effect=spy):
        report = pipeline.run(UPath(root), policy=load_policy(None))

    assert [d.adapter for d in report.datasets] == ["lerobot_v3"]
    assert report.inventory is not None
    assert (
        report.inventory.expected,
        report.inventory.loaded,
        report.inventory.unresolved,
    ) == (2, 0, 2)
    assert not report.inventory.refused_sources, (
        "an empty index is a gap, not a refusal"
    )
    assert report.unresolved == [], "its manifest is not refused as a second dataset"
    assert not any("/meta/" in p or p.endswith(".parquet") for p in offered), (
        f"files inside the owned directory were offered: {offered}"
    )
    assert (
        report.eligibility_counts is not None and report.eligibility_counts.unknown == 2
    )


# An episode whose id repeats an earlier one is dropped and recorded


def test_a_repeated_episode_id_is_graded_once_and_recorded():
    report = _run_with(_Repeating(), TINY_V3)
    assert len(report.episodes) == 1
    inv = report.inventory
    assert inv is not None
    [failed] = inv.failed
    assert failed.id == report.episodes[0].id
    assert "its id repeats an earlier episode" in failed.reason
    assert str(TINY_V3) in failed.reason
    assert (inv.loaded, inv.unresolved) == (1, 0)


def test_a_repeated_episode_id_makes_the_inventory_incomplete():
    report = _run_with(_Repeating(), TINY_V3)
    assert report.inventory is not None and report.inventory.complete is False
    assert report.run is None or report.run.completion.value == "partial"
    counts = report.eligibility_counts
    assert counts is not None
    assert (counts.total, counts.unknown) == (2, 1)
    assert not any(w.code == "episode_count_mismatch" for w in report.dataset_warnings)


def test_the_first_episode_with_a_repeated_id_grades_as_usual():
    [kept] = _run_with(_Repeating(), TINY_V3).episodes
    [usual] = [e for e in grade(TINY_V3).episodes if e.id == kept.id]
    assert kept.eligibility is not None and usual.eligibility is not None
    assert kept.eligibility.status == usual.eligibility.status
    assert kept.score == usual.score


def test_a_repeated_episode_id_fails_the_default_gate_and_warns_when_not_gated():
    adapter = _Repeating()

    def select(candidate, adapters):
        return Selection(
            path=candidate, name=adapter.name, adapter=adapter, confidence=1.0
        )

    runner = CliRunner()
    with patch.object(pipeline, "select_adapter", side_effect=select):
        gated = runner.invoke(app, ["grade", str(TINY_V3)])
        result = runner.invoke(app, ["grade", str(TINY_V3), "--fail-on", "blocked"])
    # CliRunner also exits 1 on a crash, so the gate is only proven without one.
    assert gated.exception is None or isinstance(gated.exception, SystemExit)
    assert gated.exit_code == 1
    assert result.exit_code == 0
    assert "1 episode(s) not graded" in (result.stderr or result.output)


def test_distinct_ids_record_no_failed_episode():
    inv = grade(TINY_V3).inventory
    assert inv is not None
    assert inv.failed == [] and inv.complete is True


# A JSON file with no time axis beside a graded bag is skipped, not refused


@pytest.mark.parametrize(
    ("name", "content"),
    [
        pytest.param("a_episode.json", EPISODE_JSON, id="read before the bag"),
        pytest.param("z_episode.json", EPISODE_JSON, id="read after the bag"),
        # A recording Kalanos can't time is skipped too: the rule's accepted cost.
        pytest.param("qpos.json", COLUMN_JSON, id="column-style recording"),
    ],
)
def test_an_untimed_json_beside_a_graded_bag_leaves_the_inventory_complete(
    tmp_path, name, content
):
    folder = _folder(tmp_path, {"bag.mcap": _bag(), name: content})
    report = grade(folder)
    assert [episode.adapter for episode in report.episodes] == ["mcap"]
    assert _refused_names(report) == []
    assert report.inventory is not None and report.inventory.complete is True
    assert report.run is not None and report.run.completion.value == "complete"
    assert report.unresolved == []
    assert [(s.path.name, s.reason) for s in report.skipped] == [
        (name, SkipReason.NO_TIME_AXIS)
    ]
    assert CliRunner().invoke(app, ["grade", str(folder)]).exit_code == 0


@pytest.mark.parametrize(
    ("files", "refused"),
    [
        pytest.param(
            {
                "bag.mcap": _bag(),
                "cut.mcap": _truncated_bag(),
                "episode.json": EPISODE_JSON,
            },
            ["cut.mcap"],
            id="a refused bag beside a graded one",
        ),
        pytest.param(
            {"cut.mcap": _truncated_bag(), "episode.json": EPISODE_JSON},
            ["cut.mcap", "episode.json"],
            id="no bag graded",
        ),
        pytest.param(
            {"bag.mcap": _bag(), "broken.json": TRUNCATED_JSON},
            ["broken.json"],
            id="a JSON file that does not parse",
        ),
        pytest.param(
            {
                "bag.mcap": _bag(),
                "episode.json": EPISODE_JSON,
                "rows.json": TIMED_JSON,
            },
            ["episode.json"],
            id="a JSON recording graded too",
        ),
        pytest.param(
            {"a.json": EPISODE_JSON, "b.json": COLUMN_JSON},
            ["a.json", "b.json"],
            id="only untimed JSON",
        ),
        pytest.param(
            {"run.csv": TIMED_CSV, "episode.json": EPISODE_JSON},
            ["episode.json"],
            id="a CSV recording and no bag",
        ),
        pytest.param(
            {"bag.mcap": _bag(), "no_time.csv": NO_TIME_CSV},
            ["no_time.csv"],
            id="an untimed CSV",
        ),
        pytest.param(
            {"bag.mcap": _bag(), "episode.jsonl": json.dumps({"episode_id": 3})},
            ["episode.jsonl"],
            id="an untimed one-record JSONL",
        ),
    ],
)
def test_other_refusals_still_leave_the_inventory_incomplete(tmp_path, files, refused):
    folder = _folder(tmp_path, files)
    report = grade(folder)
    assert _refused_names(report) == refused
    assert sorted(item.path.name for item in report.unresolved) == refused
    assert report.inventory is not None and report.inventory.complete is False
    result = CliRunner().invoke(app, ["grade", str(folder)])
    assert isinstance(result.exception, SystemExit)
    assert result.exit_code == 1
