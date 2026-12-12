"""Runs `kalanos grade` against the tracked fixture corpus and checks the report."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import csv
import json
import math
import os
import shutil
from collections.abc import Iterator
from pathlib import Path

# External
import polars as pl
import pytest
from typer.testing import CliRunner
from upath import UPath

# Since schema 7, `grade` exits 1 when the decision gate (default
# `--fail-on blocked,unknown`) trips; the fixture corpus has blocked episodes,
# so a rendering test accepts either completed-audit exit. Exit 2 stays an error.
# Internal
from kalanos.analysis.adapters.lerobot.common import CONFIDENCE
from kalanos.analysis.models.discovery import SkipReason
from kalanos.analysis.models.metrics import MetricResult, MetricStatus
from kalanos.analysis.models.report import Report
from kalanos.analysis.models.schema import RefusalCode
from kalanos.analysis.models.scoring import Finding
from kalanos.analysis.scoring.cameras import _TOO_FEW_FOOTAGE
from kalanos.cli import app
from kalanos.core.settings import get_settings

# Local
from helpers import (
    CAPTURE_INDEX_FIXTURE,
    CSV_FIXTURE,
    FIXTURES_DIR,
    LEROBOT_FIXTURE,
    LEROBOT_V2_0_FIXTURE,
    LEROBOT_V2_1_FIXTURE,
    NO_TIMESERIES_FIXTURE,
    write_arm,
)


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀▀░█░█░█▀▄░█▀█░▀█▀░▀█▀░█▀█░█▀█
# ░█░░░█░█░█░█░█▀▀░░█░░█░█░█░█░█▀▄░█▀█░░█░░░█░░█░█░█░█
# ░▀▀▀░▀▀▀░▀░▀░▀░░░▀▀▀░▀▀▀░▀▀▀░▀░▀░▀░▀░░▀░░▀▀▀░▀▀▀░▀░▀


runner = CliRunner()


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _grade(path: Path | UPath, *options: str) -> Report:
    """Invoke `kalanos grade <path> --json` and parse the resulting report.

    Parameters
    ----------
    path : Path or UPath
        A recording or a folder of them, passed straight to `grade`.
    *options : str
        Further command-line options for `grade`.

    Returns
    -------
    Report
        The parsed model behind the run's stdout.
    """

    result = runner.invoke(app, ["grade", str(path), "--json", *options])
    assert result.exit_code in (0, 1), result.output or repr(result.exception)
    return Report.model_validate_json(result.stdout)


def _iter_metric_results(report: Report) -> Iterator[tuple[str, MetricResult]]:
    """Walk every stream and channel in a graded report and yield their metrics.

    Parameters
    ----------
    report : Report
        A parsed grading result to walk.

    Yields
    ------
    tuple of (str, MetricResult)
        Every `(metric name, result)` pair found on any stream or channel,
        across every episode in the report.
    """

    for episode in report.episodes:
        for stream in episode.streams:
            yield from stream.metrics.items()
            for channel in stream.channels:
                yield from channel.metrics.items()


def _csv_ids() -> set[str]:
    """Read the distinct `id` column values straight out of the CSV fixture.

    Returns
    -------
    set of str
        Every distinct instance the fixture carries, independent of
        whatever the adapter did with them.
    """

    with CSV_FIXTURE.open() as handle:
        return {row["id"] for row in csv.DictReader(handle)}


def _repeated_arm(tmp_path: Path) -> Path:
    """Write four jittered arm episodes, the second with three repeated timestamps.

    Parameters
    ----------
    tmp_path : Path
        The folder to write the recording into.

    Returns
    -------
    Path
        The HDF5 recording.
    """

    pytest.importorskip("h5py")
    path = tmp_path / "arm.hdf5"
    write_arm(path, 4, glitched=set(), jittered={0, 1, 2, 3}, repeated={1})
    return path


def _order_findings(report: Report, episode_id: str) -> list[Finding]:
    """Return the `timing.monotonic_violations` findings of one episode.

    Parameters
    ----------
    report : Report
        The graded report.
    episode_id : str
        The episode whose findings to keep.

    Returns
    -------
    list of Finding
        The episode's timestamp-order findings, in report order.
    """

    return [
        finding
        for finding in report.findings
        if finding.metric_id == "timing.monotonic_violations"
        and finding.episode_id == episode_id
    ]


# ░█▀▀░▀█▀░█░█░▀█▀░█░█░█▀▄░█▀▀░█▀▀
# ░█▀▀░░█░░▄▀▄░░█░░█░█░█▀▄░█▀▀░▀▀█
# ░▀░░░▀▀▀░▀░▀░░▀░░▀▀▀░▀░▀░▀▀▀░▀▀▀


@pytest.fixture(scope="module", autouse=True)
def _clean_kalanos_env_for_module() -> Iterator[None]:
    """Strip KALANOS_ env vars around the module-scoped report fixtures below.

    `conftest.py`'s own env-clearing fixture is function-scoped, since it
    needs `monkeypatch`, so it runs after `corpus_report` and
    `single_file_report` are already built. Without this, an ambient
    `KALANOS_POLICY_PATH` from outside the test run would grade the whole
    corpus under the wrong policy.
    """

    with pytest.MonkeyPatch.context() as mp:
        for key in list(os.environ):
            if key.startswith("KALANOS_"):
                mp.delenv(key, raising=False)
        get_settings.cache_clear()
        yield
    get_settings.cache_clear()


@pytest.fixture(scope="module")
def corpus_report() -> Report:
    """Grade the whole fixture corpus once, shared by every test that reads it.

    Returns
    -------
    Report
        The report produced from `tests/fixtures/` as a folder.
    """

    return _grade(FIXTURES_DIR)


@pytest.fixture(scope="module")
def single_file_report() -> Report:
    """Grade the CSV fixture alone once, shared by every test that reads it.

    Returns
    -------
    Report
        The report produced from `arm_multi_device.csv` as a single file.
    """

    return _grade(CSV_FIXTURE)


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


def test_every_top_level_input_is_accounted_for(corpus_report):
    """Verify every top-level entry under the corpus is accounted for.

    A plain file must show up in the report at least once. A directory a
    whole-subtree adapter claims (`lerobot_v3_tiny/`) counts as accounted
    for once any file under it becomes a stream's source. `meta/info.json`
    and the episode index never become one, and are not reported as
    skipped either: that is the accepted cost of claiming a subtree
    wholesale instead of one file at a time. A path can legitimately show
    up more than once, since several episodes can share a parquet chunk,
    so this checks coverage rather than counting.
    """

    analysed = [
        path for episode in corpus_report.episodes for path in episode.source_paths
    ]
    skipped = [item.path for item in corpus_report.skipped]
    unresolved = [item.path for item in corpus_report.unresolved]
    all_reported = analysed + skipped + unresolved

    for entry in FIXTURES_DIR.iterdir():
        if entry.is_dir():
            assert any(entry in path.parents for path in all_reported), (
                f"{entry} was never claimed by anything the report accounts for"
            )
        else:
            assert entry in all_reported, f"{entry} is missing from the report"

    assert all(path.exists() for path in all_reported), "a reported path is not on disk"


def test_the_no_timeseries_fixture_is_refused_for_having_no_time_index(corpus_report):
    """Verify the flat metadata blob is read and refused, not merely unclaimed.

    `JsonAdapter` bids on this file and reads it, so it lands in `unresolved`
    with its own reason rather than in `skipped` with the generic
    `no_adapter`. Asserting on the code, rather than merely on the file's
    absence from the analysed episodes, catches a refusal landing on the
    wrong reason.
    """

    unresolved = next(
        item for item in corpus_report.unresolved if item.path == NO_TIMESERIES_FIXTURE
    )
    assert unresolved.code is RefusalCode.NO_TIME_INDEX


def test_rate_metrics_are_not_applicable_on_the_irregular_json_fixture(corpus_report):
    """Verify the irregular-sampling gate reaches end to end, not just at the adapter.

    `capture_index.json`'s streams are irregular, so `effective_hz` must come
    back `not_applicable` there while the CSV fixture's regular streams keep
    reporting a value.
    """

    capture_episode = next(
        episode
        for episode in corpus_report.episodes
        if CAPTURE_INDEX_FIXTURE in episode.source_paths
    )
    csv_episode = next(
        episode
        for episode in corpus_report.episodes
        if CSV_FIXTURE in episode.source_paths
    )

    capture_statuses = [
        result.status
        for stream in capture_episode.streams
        for name, result in stream.metrics.items()
        if name == "effective_hz"
    ]
    csv_statuses = [
        result.status
        for stream in csv_episode.streams
        for name, result in stream.metrics.items()
        if name == "effective_hz"
    ]

    assert capture_statuses
    assert all(status == MetricStatus.NOT_APPLICABLE for status in capture_statuses)
    assert csv_statuses
    # Neither jitter nor a gap supplies evidence of capture origin.
    assert all(status == MetricStatus.NOT_APPLICABLE for status in csv_statuses)


def test_a_folder_with_one_gradeable_file_and_one_unclaimed_file(tmp_path):
    """Verify an unclaimed file next to a gradeable one doesn't stop the run.

    One `.csv` an adapter reads, and one `.bin` nothing claims: the run
    must still produce a graded episode for the first and a `no_adapter`
    skip for the second, rather than aborting or losing either.
    """

    (tmp_path / "arm_multi_device.csv").write_bytes(CSV_FIXTURE.read_bytes())
    (tmp_path / "unclaimed.bin").write_bytes(b"\x00\x01\x02")

    report = _grade(tmp_path)

    assert len(report.episodes) == 1
    assert len(report.skipped) == 1
    assert report.skipped[0].reason == SkipReason.NO_ADAPTER
    assert report.skipped[0].path.name == "unclaimed.bin"


def test_a_copied_recording_is_flagged_as_an_exact_duplicate(tmp_path):
    """Three copies of one recording pair with the first copy,
    and all three are held for review."""

    for name in ("run_a.csv", "run_b.csv", "run_c.csv"):
        (tmp_path / name).write_bytes(CSV_FIXTURE.read_bytes())

    report = _grade(tmp_path)

    assert [
        [report.episodes[k].id for k in group] for group in report.duplicates.exact
    ] == [["run_a.csv", "run_b.csv", "run_c.csv"]]
    flagged = [
        f.episode_id
        for f in report.findings
        if f.metric_id == "integrity.duplicate_episode"
    ]
    assert sorted(flagged) == ["run_a.csv", "run_b.csv", "run_c.csv"]
    assert [
        f.evidence
        for f in report.findings
        if f.metric_id == "integrity.duplicate_episode"
    ] == [
        {
            "compared": "numeric payloads, task instructions and labels",
            "footage": "not compared",
        }
    ] * 3
    assert {e.eligibility.status.value for e in report.episodes if e.eligibility} == {
        "review"
    }
    assert report.motion_variation is not None
    assert report.motion_variation.value == 0.0
    assert report.motion_variation.episodes == 3
    loaded = Report.model_validate_json(report.model_dump_json())
    assert loaded.duplicates == report.duplicates
    assert loaded.near_duplicates == report.near_duplicates
    assert loaded.motion_variation == report.motion_variation
    # A 7.2.0 report has no near-duplicate summary, lists one object per pair,
    # and still loads into the current encoding.
    older = report.model_dump(mode="json", exclude={"near_duplicates"})
    older["schema_version"] = "7.2.0"
    older["duplicates"] = [
        {
            "episodes": ["run_a.csv", copy],
            "tier": "exact",
            "nrmse": 0.0,
            "footage_identical": False,
            "cameras": [],
        }
        for copy in ("run_b.csv", "run_c.csv")
    ]
    reloaded = Report.model_validate_json(json.dumps(older))
    assert reloaded.near_duplicates is None
    assert reloaded.duplicates == report.duplicates


def test_re_runs_of_one_motion_get_one_dataset_warning(tmp_path):
    """Five recordings of one motion, each slightly shifted, saturate the near tier:
    the report carries one dataset warning and no near finding."""

    pytest.importorskip("numpy")

    rows = 200
    for k in range(5):
        lines = ["t_ms,joint_0,joint_1,joint_2"]
        for i in range(rows):
            values = (
                math.sin(2 * math.pi * (j + 1) * i / (rows - 1) + 1e-4 * k)
                for j in range(3)
            )
            lines.append(f"{i * 10}," + ",".join(f"{v:.6f}" for v in values))
        (tmp_path / f"run_{k}.csv").write_text("\n".join(lines) + "\n")

    report = _grade(tmp_path)

    assert report.near_duplicates is not None and report.near_duplicates.saturated
    assert [w.code for w in report.dataset_warnings] == ["near_duplicates_saturated"]
    assert "5 of 5 episodes" in report.dataset_warnings[0].message
    assert not [
        f for f in report.findings if f.metric_id == "integrity.near_duplicate_episode"
    ]


def test_the_graded_episode_names_the_adapter_that_read_it(single_file_report):
    """Verify GradedEpisode.adapter names `csv`, end to end through the CLI."""

    (episode,) = single_file_report.episodes
    assert episode.adapter == "csv"


def test_the_csv_fixture_yields_one_instance_per_id(single_file_report):
    """Verify the instance split produced exactly the ids the fixture carries."""

    (episode,) = single_file_report.episodes
    reported = [stream.instance for stream in episode.streams]
    assert sorted(reported) == sorted(_csv_ids())


def test_csv_gaps_are_reported_without_claiming_acquisition_drop_rate(
    single_file_report,
):
    acquisition = [
        r for name, r in _iter_metric_results(single_file_report) if name == "drop_rate"
    ]
    recorded = [
        r
        for name, r in _iter_metric_results(single_file_report)
        if name == "recorded_drop_estimate"
    ]
    assert acquisition and all(
        r.status == MetricStatus.NOT_APPLICABLE for r in acquisition
    )
    assert any(r.value is not None and r.value > 0.05 for r in recorded)
    assert all(
        r.status in (MetricStatus.REPORT_ONLY, MetricStatus.NOT_APPLICABLE)
        for r in recorded
    )


def test_csv_jitter_requires_capture_evidence(single_file_report):
    results = [
        r
        for name, r in _iter_metric_results(single_file_report)
        if name == "dt_jitter_ms"
    ]
    assert results
    for result in results:
        assert result.status == MetricStatus.NOT_APPLICABLE
        assert "producer" in result.evidence["reason"]


def test_grading_a_single_file_reports_that_file_alone(single_file_report):
    """Verify a single-file run reports only that file, with nothing skipped."""

    assert single_file_report.root == CSV_FIXTURE
    assert [
        path for episode in single_file_report.episodes for path in episode.source_paths
    ] == [CSV_FIXTURE]
    assert single_file_report.skipped == []
    assert single_file_report.unresolved == []


def test_a_file_and_its_folder_grade_it_identically(corpus_report, single_file_report):
    """Verify the CSV fixture grades the same whether passed alone or inside its folder.

    The headline command passes a single file; the corpus case
    passes a folder. Both go through `discovery.walk_folder` the same way,
    so the two `GradedEpisode` trees are compared whole, node for node,
    rather than by their top-level scores alone.
    """

    (single,) = single_file_report.episodes
    (from_corpus,) = [
        episode
        for episode in corpus_report.episodes
        if CSV_FIXTURE in episode.source_paths
    ]

    assert from_corpus == single


def test_the_lerobot_fixture_grades_end_to_end():
    """Verify the LeRobot fixture grades end to end through the CLI.

    Two episodes, each naming several source paths, `effective_hz` graded
    rather than refused for a missing limit, and nothing skipped.
    """

    report = _grade(LEROBOT_FIXTURE)

    assert len(report.episodes) == 2
    assert report.skipped == []
    for episode in report.episodes:
        assert len(episode.source_paths) >= 2
        for stream in episode.streams:
            reason = stream.metrics["effective_hz"].evidence.get("ungraded_reason", "")
            assert "declared under limits" not in reason


def test_the_lerobot_fixtures_episodes_carry_the_winning_adapters_bid():
    """Verify the adapter's confidence on its winning bid reaches each episode.

    `LeRobotV3Adapter` bids `CONFIDENCE` on this fixture; that same number
    should land on `GradedEpisode.adapter_confidence` for both episodes,
    rather than being discarded once selection has already decided the winner.
    """

    report = _grade(LEROBOT_FIXTURE)

    assert len(report.episodes) == 2
    for episode in report.episodes:
        assert episode.adapter_confidence == pytest.approx(CONFIDENCE)


def test_each_lerobot_camera_reports_its_visual_variation():
    """Verify each camera states how much its footage changes, through a JSON report.

    The fixture's episodes hold 8 and 6 frames, so the default 10 samples
    read every frame of each and the two sample different counts;
    at 6 samples both read 6 and compare.
    """

    report = _grade(LEROBOT_FIXTURE, "--vision-samples", "6")

    assert report.cameras
    for camera in report.cameras:
        variation = camera.visual_variation
        assert variation is not None and variation.value is not None
        assert variation.episodes == len(report.episodes) == 2

    for camera in _grade(LEROBOT_FIXTURE).cameras:
        assert camera.visual_variation is not None
        assert camera.visual_variation.reason == _TOO_FEW_FOOTAGE


def test_the_lerobot_v2_0_fixture_grades_end_to_end():
    """Verify the LeRobot v2.0 fixture grades end to end through the CLI.

    Two episodes, each naming both its own parquet and its own mp4,
    `effective_hz` graded rather than refused for a missing limit, and
    nothing skipped.
    """

    report = _grade(LEROBOT_V2_0_FIXTURE)

    assert len(report.episodes) == 2
    assert report.skipped == []
    for episode in report.episodes:
        assert len(episode.source_paths) >= 2
        for stream in episode.streams:
            reason = stream.metrics["effective_hz"].evidence.get("ungraded_reason", "")
            assert "declared under limits" not in reason


def test_the_lerobot_v2_1_fixture_grades_end_to_end():
    """Verify the LeRobot v2.1 fixture grades end to end through the CLI.

    Two episodes, each naming exactly one source path since this fixture
    declares no camera, `effective_hz` graded rather than refused for a
    missing limit, and nothing skipped.
    """

    report = _grade(LEROBOT_V2_1_FIXTURE)

    assert len(report.episodes) == 2
    assert report.skipped == []
    for episode in report.episodes:
        assert len(set(episode.source_paths)) == 1
        for stream in episode.streams:
            reason = stream.metrics["effective_hz"].evidence.get("ungraded_reason", "")
            assert "declared under limits" not in reason


def test_a_lerobot_dataset_with_tasks_warns_that_labels_were_not_assessed():
    """Verify task labels raise the not-assessed warning, and none without them."""

    labelled = _grade(LEROBOT_V2_1_FIXTURE)
    unlabelled = _grade(CSV_FIXTURE)

    codes = [w.code for w in labelled.dataset_warnings]
    assert codes.count("task_label_not_assessed") == 1
    assert not any(
        w.code == "task_label_not_assessed" for w in unlabelled.dataset_warnings
    )


def test_repeated_timestamps_request_review_with_their_rows(tmp_path):
    """Verify repeated timestamps raise one review finding that matches the measurement.

    The finding carries the same count and rows the stream metric measured,
    and a second run gives the same finding.
    """

    path = _repeated_arm(tmp_path)
    report = _grade(path)

    episode = next(e for e in report.episodes if e.id.endswith("_1"))
    assert episode.eligibility is not None
    assert episode.eligibility.status == "review"
    [finding] = _order_findings(report, episode.id)
    assert finding.value == 3
    assert finding.evidence["n_repeated"] == 3
    assert finding.evidence["sample_indices"] == [50, 51, 120]
    assert finding.consequence == "review"
    [measured] = [
        stream.metrics["monotonic_violations"]
        for stream in episode.streams
        if stream.taxonomy_type == finding.stream
    ]
    assert finding.value == measured.value == len(finding.evidence["sample_indices"])
    assert _order_findings(_grade(path), episode.id) == [finding]


def test_ordered_timestamps_raise_no_order_finding(tmp_path):
    """Verify episodes whose timestamps always move forward raise no order finding."""

    report = _grade(_repeated_arm(tmp_path))

    for episode in report.episodes:
        if episode.id.endswith("_1"):
            continue
        for stream in episode.streams:
            assert stream.metrics["monotonic_violations"].value == 0
        assert _order_findings(report, episode.id) == []
        assert episode.eligibility is not None
        assert not any(
            reason.id.endswith("timing.monotonic_violations")
            for reason in episode.eligibility.reasons
        )


def test_a_scope_missing_evidence_keeps_the_order_finding(tmp_path):
    """Verify an episode left unknown by its scope still carries its order finding.

    `vision-imitation-v1` requires video quality, which a camera-less recording
    cannot supply, so every episode is unknown.
    The measured violation still reaches the report and the episode's reasons.
    """

    report = _grade(_repeated_arm(tmp_path), "--profile", "vision-imitation-v1")

    assert all(e.eligibility is not None for e in report.episodes)
    statuses = {e.eligibility.status for e in report.episodes if e.eligibility}
    assert statuses == {"unknown"}
    episode = next(e for e in report.episodes if e.id.endswith("_1"))
    assert episode.eligibility is not None
    assert any(
        reason.kind == "finding" and reason.id.endswith("timing.monotonic_violations")
        for reason in episode.eligibility.reasons
    )
    assert len(_order_findings(report, episode.id)) == 1


def test_streams_on_one_timestamp_column_raise_one_order_finding(tmp_path):
    """Verify streams on one timestamp column raise one order finding per episode.

    Episode 0's third row repeats the second row's timestamp.
    Every stream of the episode reads that column, so each measures the same violation.
    The report keeps one finding and lists the other streams under `shared_by`.
    """

    root = tmp_path / "lerobot"
    shutil.copytree(str(LEROBOT_FIXTURE), root)
    data = root / "data" / "chunk-000" / "file-000.parquet"
    frame = pl.read_parquet(data)
    first_episode = (frame["episode_index"] == 0).arg_true()
    stamps = frame["timestamp"].to_list()
    stamps[first_episode[2]] = stamps[first_episode[1]]
    frame.with_columns(
        pl.Series("timestamp", stamps, dtype=frame["timestamp"].dtype)
    ).write_parquet(data)

    report = _grade(root)

    episode = next(e for e in report.episodes if e.id.endswith("episode_000000"))
    repeated = [
        stream
        for stream in episode.streams
        if (result := stream.metrics.get("monotonic_violations")) is not None
        and result.value == 1
    ]
    assert len(repeated) >= 2
    [finding] = _order_findings(report, episode.id)
    assert {entry["stream"] for entry in finding.evidence["shared_by"]} == {
        stream.taxonomy_type for stream in repeated
    } - {finding.stream}


def test_grade_detects_jsonl_when_sniff_ends_mid_character(tmp_path: Path):
    """Grade a UTF-8 JSONL recording when a later record spans the sniff limit."""
    path = tmp_path / "telemetry.jsonl"
    records = (
        b'{"t_us":1700000000000000,"gyro":[1,2,3]}\n'
        b'{"t_us":1700000000020000,"gyro":[2,3,4]}\n'
        b'{"t_us":1700000000040000,"gyro":[3,4,5],"note":"'
    )
    # Put the first byte of a two-byte UTF-8 character at offset 8191.
    records += b"a" * (8191 - len(records))
    path.write_bytes(records + '\u00e9"}\n'.encode())

    report = _grade(path)

    assert len(report.episodes) == 1
    assert not report.skipped
    assert any(
        stream.taxonomy_type == "extero.imu" for stream in report.episodes[0].streams
    )


def test_grade_keeps_other_recordings_when_json_contains_unicode_line_separator(
    tmp_path: Path,
):
    """Keep the folder report when a JSON string contains a Unicode line separator."""
    records = [
        {"t_us": 1700000000000000 + 20000 * i, "gyro": [i, i, i]} for i in range(3)
    ]
    normal = "\n".join(json.dumps(record) for record in records)
    (tmp_path / "normal.ndjson").write_text(normal, encoding="utf-8")
    records[0]["note"] = "\u2028"
    unicode_note = "\n".join(
        json.dumps(record, ensure_ascii=False) for record in records
    )
    (tmp_path / "unicode-note.ndjson").write_text(unicode_note, encoding="utf-8")

    report = _grade(tmp_path)

    assert len(report.episodes) == 1
    assert any(
        stream.taxonomy_type == "extero.imu" for stream in report.episodes[0].streams
    )
