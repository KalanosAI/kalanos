"""Pins the public library surface and `kalanos.grade`'s behaviour on its edges.

An embedder imports from `kalanos` and nowhere else,
so the names exported there are the contract.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import os
import shutil
from importlib import resources
from pathlib import Path

# External
import pytest
import yaml
from upath import UPath

# Internal
import kalanos
from kalanos import api
from kalanos.analysis import pipeline
from kalanos.analysis.adapters import prefetch, video
from kalanos.analysis.adapters.video import RemoteReads
from kalanos.analysis.models.adapters import SourceSelection
from kalanos.analysis.models.discovery import SourceLimits
from kalanos.analysis.models.errors import (
    FilterSplitsDataset,
    NoFilesMatched,
    SourceTooLarge,
)
from kalanos.analysis.models.file_filter import FileFilter
from kalanos.analysis.models.provenance import (
    ExecutionTier,
    FileSelection,
    HashScope,
    content_digest,
)
from kalanos.analysis.models.report import CURRENT_SCHEMA_VERSION
from kalanos.analysis.models.selection import EpisodeSelection
from kalanos.analysis.reporting.assemble import ReportBuilder
from kalanos.assets.policy import load_default_policy, load_policy
from kalanos.core.settings import get_settings

# Local
from helpers import (
    CSV_FIXTURE,
    FIXTURES_DIR,
    LEROBOT_FIXTURE,
    LEROBOT_V2_0_FIXTURE,
    LEROBOT_V2_1_FIXTURE,
    copy_to_memory,
)


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀


PUBLIC_SURFACE = {
    "grade",
    "compare",
    "load_report",
    "load_policy",
    "load_dictionary",
    "Policy",
    "Dictionary",
    "Category",
    "CategoryGroup",
    "Report",
    "GradedEpisode",
    "GradedStream",
    "GradedChannel",
    "ScoreResult",
    "Grade",
    "Level",
    "MetricResult",
    "Finding",
    "Severity",
    "SkippedSource",
    "SkipReason",
    "UnresolvedSource",
    "KalanosError",
    "NothingToGrade",
    "SourceUnavailable",
    "AdapterTie",
    "SourceInfo",
    "SourceLimits",
    "SourceTooLarge",
    "DatasetInfo",
    "MappingOverride",
    "MappingOverrideError",
    "MappingSource",
    "OverrideOrigin",
    "Bundle",
    "ExecutionTier",
}


# ░█▀▀░▀█▀░█░█░▀█▀░█░█░█▀▄░█▀▀░█▀▀
# ░█▀▀░░█░░▄▀▄░░█░░█░█░█▀▄░█▀▀░▀▀█
# ░▀░░░▀▀▀░▀░▀░░▀░░▀▀▀░▀░▀░▀▀▀░▀▀▀


@pytest.fixture
def heavier_integrity_policy(tmp_path) -> Path:
    """A full policy file, the default with integrity's family weight raised to 7."""

    payload = _default_policy_payload()
    payload["family_weights"]["integrity"] = 7
    return _write_policy(tmp_path / "policy.yaml", payload)


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _default_policy_payload() -> dict:
    """The packaged default policy as a dict, to edit into a full policy."""

    text = (
        resources.files("kalanos.assets")
        .joinpath("policies", "default.yaml")
        .read_text(encoding="utf-8")
    )
    return yaml.safe_load(text)


def _write_policy(path: Path, payload: dict) -> Path:
    """Write `payload` as a policy file at `path` and return the path."""

    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def _graded_selection(root, text: str, **kwargs) -> kalanos.Report:
    """Grade `root` limited to the episodes `text` selects, holding every episode."""

    report = api._grade(
        root, episodes=EpisodeSelection.parse(text), keep_episodes=True, **kwargs
    )
    assert isinstance(report, kalanos.Report)
    return report


def _graded_files(root, include=(), exclude=(), **kwargs) -> kalanos.Report:
    """Grade `root` limited to the files the patterns keep, holding every episode."""

    report = api._grade(
        root,
        files=FileFilter.parse(include, exclude),
        keep_episodes=True,
        **kwargs,
    )
    assert isinstance(report, kalanos.Report)
    return report


def _recordings(root: Path) -> Path:
    """Lay out `run_a.csv`, `run_b.csv`, `day1/x_a.csv` and `calib/c.csv`."""

    for name in ("run_a.csv", "run_b.csv", "day1/x_a.csv", "calib/c.csv"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(CSV_FIXTURE.read_bytes())
    return root


def _record_opens(root: UPath, monkeypatch) -> list[str]:
    """Record every path the filesystem under `root` opens, below every reader."""

    opened: list[str] = []
    original = type(root.fs)._open

    def spy(fs, path, *args, **kwargs):
        opened.append(path)
        return original(fs, path, *args, **kwargs)

    monkeypatch.setattr(type(root.fs), "_open", spy)
    return opened


def _graded_paths(report: kalanos.Report, root) -> set[str]:
    """The `/`-joined path under `root` of every dataset the report graded."""

    return {UPath(d.path).relative_to(UPath(root)).as_posix() for d in report.datasets}


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


def test_the_public_surface_is_exactly_what_is_pinned():
    """Removing or renaming a public name must fail here, not in an embedder's code."""

    assert set(kalanos.__all__) == PUBLIC_SURFACE
    for name in kalanos.__all__:
        assert getattr(kalanos, name) is not None


def test_grade_returns_a_report_for_a_fixture_dataset():
    """Verify grading a fixture dataset through the library returns a Report."""

    report = kalanos.grade(FIXTURES_DIR / "lerobot_v3_tiny")

    assert isinstance(report, kalanos.Report)
    assert report.episodes


def test_grade_passes_the_remote_read_settings(monkeypatch):
    """Verify the remote block size and readahead reach the files a grade opens."""

    monkeypatch.setenv("KALANOS_REMOTE_BLOCK_BYTES", "131072")
    monkeypatch.setenv("KALANOS_REMOTE_READAHEAD_BLOCKS", "2")
    get_settings.cache_clear()
    seen = []
    original = video._open_file

    def recording(av, path):
        seen.append(video._REMOTE_READS.get())
        return original(av, path)

    monkeypatch.setattr(video, "_open_file", recording)

    kalanos.grade(FIXTURES_DIR / "lerobot_v3_tiny")

    assert seen
    assert set(seen) == {RemoteReads(block_bytes=131072, readahead_blocks=2)}


def test_remote_v2_grade_matches_with_and_without_prefetch(monkeypatch):
    """Verify prefetching a remote dataset's video changes nothing but the run."""

    root = copy_to_memory(LEROBOT_V2_0_FIXTURE, "api/prefetch-v2")
    try:
        monkeypatch.setenv("KALANOS_REMOTE_PREFETCH_BYTES", "0")
        get_settings.cache_clear()
        streamed = kalanos.grade(root)
        monkeypatch.delenv("KALANOS_REMOTE_PREFETCH_BYTES")
        get_settings.cache_clear()
        taken = []
        original = prefetch.VideoPrefetcher.take

        def counting(self, path):
            data = original(self, path)
            taken.append(data is not None)
            return data

        monkeypatch.setattr(prefetch.VideoPrefetcher, "take", counting)
        prefetched = kalanos.grade(root)
    finally:
        root.fs.rm(root.path, recursive=True)

    assert streamed.episodes
    assert taken and all(taken)
    same_run = {"run": streamed.run, "duration_s": streamed.duration_s}
    assert prefetched.model_copy(update=same_run) == streamed


def test_a_failed_remote_grade_leaves_no_prefetcher_behind(monkeypatch):
    """Verify a grade that fails mid-dataset stops its prefetcher at once.

    The exception is kept, as a notebook keeps its last traceback,
    so nothing relies on the adapter's generator being garbage collected.
    """

    root = copy_to_memory(LEROBOT_V2_0_FIXTURE, "api/failed-prefetch")

    def fail(self, item):
        raise RuntimeError("grading failed")

    monkeypatch.setattr(ReportBuilder, "add", fail)
    try:
        with pytest.raises(RuntimeError, match="grading failed") as kept:
            kalanos.grade(root)
    finally:
        root.fs.rm(root.path, recursive=True)

    assert kept.value is not None
    assert prefetch._ACTIVE is None


def test_grade_accepts_a_plain_string():
    """Verify a string path is parsed as a UPath rather than rejected."""

    report = kalanos.grade(str(FIXTURES_DIR / "lerobot_v3_tiny"))

    assert report.episodes


def test_grade_refuses_a_missing_path(tmp_path):
    """Verify a missing path raises SourceUnavailable before any configuration loads."""

    with pytest.raises(kalanos.SourceUnavailable, match="does not exist"):
        kalanos.grade(tmp_path / "missing")


def test_grade_refuses_a_sample_count_below_one(tmp_path):
    """Verify vision_samples=0 is refused before the path is even looked at."""

    with pytest.raises(ValueError, match="vision_samples"):
        kalanos.grade(tmp_path / "missing", vision_samples=0)


@pytest.mark.parametrize("ratio", [0, 1.5])
def test_grade_refuses_a_summary_ratio_outside_zero_to_one(tmp_path, ratio):
    """Verify a summary ratio of 0, or above 1, is refused before the path is read."""

    with pytest.raises(ValueError, match="vision_summary_ratio"):
        kalanos.grade(tmp_path / "missing", vision_summary_ratio=ratio)


def test_grade_refuses_an_empty_folder(tmp_path):
    """Verify a folder holding nothing at all raises NothingToGrade."""

    with pytest.raises(kalanos.NothingToGrade, match="nothing to grade"):
        kalanos.grade(tmp_path)


def test_every_public_error_is_a_kalanos_error():
    """Verify one `except KalanosError` catches every error raised on purpose."""

    for error in (
        kalanos.NothingToGrade,
        kalanos.SourceUnavailable,
        kalanos.AdapterTie,
    ):
        assert issubclass(error, kalanos.KalanosError)


def test_a_graded_report_records_its_source():
    """Verify the Report says what it graded: a local root and its file count."""

    report = kalanos.grade(FIXTURES_DIR / "lerobot_v3_tiny")

    assert report.source is not None
    assert report.source.protocol == "file"
    assert report.source.file_count > 0
    assert report.schema_version == CURRENT_SCHEMA_VERSION


def test_the_full_tier_reads_every_camera_frame():
    """Verify `--tier full` implies a full frame scan whatever the sample count."""

    report = kalanos.grade(
        str(FIXTURES_DIR / "lerobot_v3_tiny"),
        tier=ExecutionTier.FULL,
        vision_samples=2,
    )

    for episode in report.episodes:
        camera = next(s for s in episode.streams if s.kind == "video")
        evidence = camera.metrics["exposure_shift_pct"].evidence
        assert evidence["n_sampled"] == evidence["n_frames"]


def test_a_default_grade_records_the_default_family_weights():
    """Verify the report carries the family weights the run graded with."""

    report = kalanos.grade(FIXTURES_DIR / "lerobot_v3_tiny")

    assert report.family_weights == {
        "integrity": 3,
        "timing": 2,
        "motion": 2,
        "vision": 2,
        "annotation": 1,
    }


def test_a_7_0_0_report_without_family_weights_still_loads():
    """Verify the field is additive: an older report validates with no weights."""

    payload = kalanos.grade(FIXTURES_DIR / "lerobot_v3_tiny").model_dump(mode="json")
    del payload["family_weights"]
    payload["schema_version"] = "7.0.0"

    assert kalanos.Report.model_validate(payload).family_weights == {}


def test_a_duplicate_index_outside_the_episodes_is_refused():
    """Verify `duplicates` can only name episodes the report holds."""

    payload = kalanos.grade(FIXTURES_DIR / "lerobot_v3_tiny").model_dump(mode="json")
    payload["duplicates"] = {"exact": [[0, len(payload["episodes"])]]}

    with pytest.raises(ValueError, match="outside episodes"):
        kalanos.Report.model_validate(payload)


def test_a_shared_footage_index_outside_the_episodes_is_refused():
    """Verify `shared_footage` can only name episodes the report holds."""

    payload = kalanos.grade(FIXTURES_DIR / "lerobot_v3_tiny").model_dump(mode="json")
    n = len(payload["episodes"])
    payload["shared_footage"] = [
        [{"episode": 0, "camera": "a"}, {"episode": n, "camera": "b"}]
    ]

    with pytest.raises(ValueError, match="outside episodes"):
        kalanos.Report.model_validate(payload)


def test_a_graded_report_rolls_up_each_metric_and_round_trips_them():
    """Verify the dataset and episode scores carry per-metric rollups that reload."""

    report = kalanos.grade(FIXTURES_DIR / "lerobot_v3_tiny")

    assert report.score.metrics
    assert all(e.score.metrics for e in report.episodes)
    reloaded = kalanos.Report.model_validate(report.model_dump(mode="json"))
    assert reloaded.score.metrics == report.score.metrics
    assert [e.score.metrics for e in reloaded.episodes] == [
        e.score.metrics for e in report.episodes
    ]


def test_a_7_0_0_report_without_family_tails_still_loads():
    """Verify `family_tails` is additive: a 7.0.0 report validates without it."""

    payload = kalanos.grade(FIXTURES_DIR / "lerobot_v3_tiny").model_dump(mode="json")
    del payload["score"]["family_tails"]
    for episode in payload["episodes"]:
        del episode["score"]["family_tails"]
    payload["schema_version"] = "7.0.0"

    assert kalanos.Report.model_validate(payload).score.family_tails == {}


def test_a_7_0_0_report_without_metric_rollups_still_loads():
    """Verify the per-metric fields are additive: a 7.0.0 report loads without them."""

    payload = kalanos.grade(FIXTURES_DIR / "lerobot_v3_tiny").model_dump(mode="json")
    del payload["score"]["metrics"]
    for episode in payload["episodes"]:
        del episode["score"]["metrics"]
        for result in episode["metrics"].values():
            del result["points"]
        for stream in episode["streams"]:
            for result in stream["metrics"].values():
                del result["points"]
            for channel in stream["channels"]:
                for result in channel["metrics"].values():
                    del result["points"]
    payload["schema_version"] = "7.0.0"

    report = kalanos.Report.model_validate(payload)

    assert report.score.metrics == {}
    assert all(e.score.metrics == {} for e in report.episodes)
    assert all(
        result.points is None
        for e in report.episodes
        for s in e.streams
        for result in s.metrics.values()
    )


def test_a_policy_passed_to_grade_overrides_the_default_weights(
    heavier_integrity_policy,
):
    """Verify `policy=` grades with, and records, the policy's own family weights."""

    policy = load_policy(heavier_integrity_policy)
    report = kalanos.grade(FIXTURES_DIR / "lerobot_v3_tiny", policy=policy)

    assert policy.family_weights["integrity"] == 7
    assert report.family_weights["integrity"] == 7


def test_a_policy_from_the_environment_overrides_the_default_weights(
    heavier_integrity_policy, monkeypatch
):
    """Verify `KALANOS_POLICY_PATH` grades with, and records, its own family weights."""

    monkeypatch.setenv("KALANOS_POLICY_PATH", str(heavier_integrity_policy))

    report = kalanos.grade(FIXTURES_DIR / "lerobot_v3_tiny")

    assert report.family_weights["integrity"] == 7


def test_a_packaged_policy_from_the_environment_is_named_in_the_report(monkeypatch):
    """Verify the report names a packaged policy from `KALANOS_POLICY_PATH`."""

    monkeypatch.setenv("KALANOS_POLICY_PATH", "language_conditioned")

    report = kalanos.grade(FIXTURES_DIR / "lerobot_v3_tiny")

    assert report.run is not None and report.run.policy is not None
    assert report.run.policy.id == "language_conditioned"
    assert report.run.policy.origin == "builtin"
    assert report.scope is not None
    assert report.scope.policy_id == "language_conditioned"
    for episode in report.episodes:
        assert episode.eligibility is not None
        assert episode.eligibility.policy_id == "language_conditioned"


def test_a_policy_file_from_the_environment_is_named_by_its_path(tmp_path, monkeypatch):
    """Verify a policy file from the environment is named by its stem and path."""

    path = tmp_path / "strict.yaml"
    path.write_text("extends: default\n")
    monkeypatch.setenv("KALANOS_POLICY_PATH", str(path))

    report = kalanos.grade(FIXTURES_DIR / "lerobot_v3_tiny")

    assert report.run is not None and report.run.policy is not None
    assert report.run.policy.origin == str(path)
    assert report.run.policy.id == "strict"
    assert report.scope is not None
    assert report.scope.policy_id == "strict"


def test_without_a_policy_in_the_environment_the_report_names_the_default():
    """Verify a run with no policy override names the built-in default."""

    report = kalanos.grade(FIXTURES_DIR / "lerobot_v3_tiny")

    assert report.run is not None and report.run.policy is not None
    assert report.run.policy.id == "default-decisions-v1"
    assert report.run.policy.origin == "builtin"
    assert report.run.policy.digest == content_digest(
        load_default_policy().model_dump(mode="json")
    )
    assert report.scope is not None
    assert report.scope.policy_id == "default-decisions-v1"


def test_an_explicit_policy_wins_over_the_environment(monkeypatch):
    """Verify `policy=` keeps its own identity when `KALANOS_POLICY_PATH` is set."""

    monkeypatch.setenv("KALANOS_POLICY_PATH", "language_conditioned")

    report = kalanos.grade(
        FIXTURES_DIR / "lerobot_v3_tiny", policy=load_default_policy()
    )

    assert report.run is not None and report.run.policy is not None
    assert report.run.policy.id == "explicit-policy"
    assert report.run.policy.origin == "argument"


def test_grading_fails_naming_a_metric_left_without_a_weight(tmp_path):
    """Verify a graded metric without a weight beside weighted ones fails by name."""

    flatline = _default_policy_payload()["metrics"]["integrity.flatline_pct"]
    policy = _write_policy(
        tmp_path / "policy.yaml",
        {
            "extends": "default",
            "metrics": {"integrity.flatline_pct": {**flatline, "weight": None}},
        },
    )

    with pytest.raises(ValueError, match="flatline_pct"):
        kalanos.grade(FIXTURES_DIR / "lerobot_v3_tiny", policy=load_policy(policy))


@pytest.mark.parametrize("fixture", [LEROBOT_V2_1_FIXTURE, LEROBOT_FIXTURE])
def test_a_selection_grades_only_its_episodes_and_raises_nothing_about_it(fixture):
    """Verify `--episodes 1` grades episode 1 alone, with no count finding or gap."""

    report = _graded_selection(fixture, "1")

    assert [e.id.endswith("::episode_000001") for e in report.episodes] == [True]
    assert report.inventory is not None
    assert report.inventory.selection == "1"
    assert report.inventory.unresolved == 0
    assert report.inventory.complete is True
    assert [d.selection for d in report.datasets] == [SourceSelection(graded=1)]
    assert "episode_count_mismatch" not in {w.code for w in report.dataset_warnings}
    assert report.eligibility_counts is not None
    assert report.eligibility_counts.total == 1


@pytest.mark.parametrize(
    ("text", "missing", "unresolved"), [("1:3", ["2:3"], 2), ("5:", ["5:"], 0)]
)
def test_selected_ids_not_found_are_named_and_leave_the_run_incomplete(
    tmp_path, text, missing, unresolved
):
    """Verify ids the dataset lacks are named, counted, and survive a reload."""

    report = _graded_selection(LEROBOT_V2_1_FIXTURE, text)

    assert report.datasets[0].selection is not None
    assert report.datasets[0].selection.missing == missing
    assert report.inventory is not None
    assert report.inventory.unresolved == unresolved
    assert report.inventory.complete is False
    out = tmp_path / "selected.json"
    out.write_text(report.model_dump_json())
    reloaded = kalanos.load_report(out)
    assert isinstance(reloaded, kalanos.Report)
    assert reloaded.inventory is not None
    assert reloaded.inventory.selection == text


def test_a_full_grade_records_no_selection():
    """Verify a run without `--episodes` records no selection anywhere."""

    for fixture in (LEROBOT_V2_1_FIXTURE, LEROBOT_FIXTURE):
        report = kalanos.grade(fixture)
        assert report.inventory is not None
        assert report.inventory.selection is None
        assert all(d.selection is None for d in report.datasets)


@pytest.mark.parametrize("fixture", [LEROBOT_V2_0_FIXTURE, LEROBOT_FIXTURE])
def test_the_size_limits_are_not_applied_to_a_remote_selection(caplog, fixture):
    """Verify a remote selection grades under a limit below its size, and says so."""

    root = copy_to_memory(fixture, f"api/selection-limits-{fixture.name}")
    try:
        with caplog.at_level("INFO", logger="kalanos"):
            report = _graded_selection(
                root, "1", limits=SourceLimits(max_bytes=1, max_files=1)
            )
    finally:
        root.fs.rm(root.path, recursive=True)

    assert len(report.episodes) == 1
    assert "the remote size limits are not applied to a selection" in caplog.text


@pytest.mark.parametrize(
    ("text", "kept"),
    [(None, True), ("0:9", True), ("5:", True), ("1,5", False), ("3", False)],
)
def test_readahead_is_off_for_a_scattered_selection(text, kept):
    """Verify read-ahead keeps its default for one range and is off otherwise."""

    settings = get_settings()
    episodes = EpisodeSelection.parse(text) if text is not None else None

    expected = settings.remote_readahead_blocks if kept else 0
    assert api._readahead_blocks(settings, episodes) == expected


def test_a_set_readahead_wins_over_a_scattered_selection(monkeypatch):
    """Verify `KALANOS_REMOTE_READAHEAD_BLOCKS` keeps its value under any selection."""

    monkeypatch.setenv("KALANOS_REMOTE_READAHEAD_BLOCKS", "7")
    get_settings.cache_clear()

    assert api._readahead_blocks(get_settings(), EpisodeSelection.parse("1,5")) == 7


@pytest.mark.parametrize(
    ("include", "exclude", "graded"),
    [
        (["*_a.csv"], [], {"run_a.csv", "day1/x_a.csv"}),
        ([], ["**/calib/*"], {"run_a.csv", "run_b.csv", "day1/x_a.csv"}),
        (["*.csv"], ["**/calib/*"], {"run_a.csv", "run_b.csv", "day1/x_a.csv"}),
    ],
)
def test_only_the_files_the_patterns_keep_are_graded(
    tmp_path, include, exclude, graded
):
    """Verify includes keep, excludes drop, and an exclude wins over an include."""

    root = _recordings(tmp_path)

    report = _graded_files(root, include, exclude)

    assert _graded_paths(report, root) == graded
    assert report.skipped == []


def test_the_report_records_the_patterns_and_both_counts(tmp_path):
    """Verify `inventory.files` holds the patterns and both file counts."""

    root = _recordings(tmp_path)

    report = _graded_files(root, ["*_a.csv"], ["**/calib/*"])

    assert report.inventory is not None
    assert report.inventory.files == FileSelection(
        include=["*_a.csv"], exclude=["**/calib/*"], matched=2, left_out=2
    )
    assert report.source is not None
    assert report.source.file_count == 2


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 file")
def test_a_left_out_local_file_is_never_opened(tmp_path):
    """Verify an unreadable left-out file fails neither the grade nor the hash."""

    root = _recordings(tmp_path)
    locked = root / "calib" / "c.csv"
    locked.chmod(0)
    try:
        report = _graded_files(root, exclude=["**/calib/*"], hash_source=True)
    finally:
        locked.chmod(0o644)

    assert _graded_paths(report, root) == {"run_a.csv", "run_b.csv", "day1/x_a.csv"}
    assert report.skipped == []
    assert report.unresolved == []
    assert report.run is not None
    assert report.run.source.covered_inputs == 3


def test_a_filtered_source_hash_has_its_own_scope(tmp_path):
    """Verify a filtered digest is `matched`, and never compares as the whole input."""

    root = _recordings(tmp_path)

    whole = kalanos.grade(root, hash_source=True)
    filtered = _graded_files(root, exclude=["**/calib/*"], hash_source=True)
    again = _graded_files(root, exclude=["**/calib/*"], hash_source=True)

    assert whole.run is not None and filtered.run is not None
    assert whole.run.source.scope is HashScope.COMPLETE
    assert filtered.run.source.scope is HashScope.MATCHED
    assert "source" in kalanos.compare(whole, filtered).identity_changes
    same = kalanos.compare(filtered, again)
    assert "source" not in same.identity_changes
    assert not any(reason.startswith("source") for reason in same.reasons)


def test_a_left_out_remote_file_is_never_opened(tmp_path, monkeypatch):
    """Verify a remote copy grades the kept files and opens no left-out one."""

    root = copy_to_memory(UPath(_recordings(tmp_path)), "api/files-remote")
    opened = _record_opens(root, monkeypatch)
    try:
        report = _graded_files(root, ["*_a.csv"])
    finally:
        root.fs.rm(root.path, recursive=True)

    assert _graded_paths(report, root) == {"run_a.csv", "day1/x_a.csv"}
    assert opened
    assert not [p for p in opened if p.endswith(("run_b.csv", "c.csv"))]


def test_patterns_matching_no_file_stop_before_the_walk(tmp_path, monkeypatch):
    """Verify no match raises NoFilesMatched before discovery walks anything."""

    root = _recordings(tmp_path)

    def walk(*args, **kwargs):
        raise AssertionError("walked")

    monkeypatch.setattr(pipeline, "walk_folder", walk)

    with pytest.raises(NoFilesMatched, match="no file matches --include \\*.mcap"):
        _graded_files(root, ["*.mcap"])


def test_a_run_without_patterns_is_unchanged(tmp_path):
    """Verify a run without patterns records no filter and sizes every file."""

    root = _recordings(tmp_path)

    report = api._grade(root, keep_episodes=True)

    assert isinstance(report, kalanos.Report)
    assert report.inventory is not None
    assert report.inventory.files is None
    assert report.source is not None
    assert report.source.file_count == 4
    assert report.source.size_bytes == 4 * CSV_FIXTURE.stat().st_size


def test_the_remote_limits_measure_only_the_matched_files(tmp_path):
    """Verify the remote limits count only the matched files.

    A limit between the matched and the full size grades;
    one below the matched size refuses.
    """

    root = copy_to_memory(UPath(_recordings(tmp_path)), "api/files-limits")
    size = CSV_FIXTURE.stat().st_size
    try:
        report = _graded_files(
            root, ["*_a.csv"], limits=SourceLimits(max_bytes=2 * size, max_files=2)
        )
        assert len(report.datasets) == 2
        with pytest.raises(SourceTooLarge):
            _graded_files(root, ["*_a.csv"], limits=SourceLimits(max_bytes=size))
    finally:
        root.fs.rm(root.path, recursive=True)


def _dataset_beside_a_csv(root: Path) -> Path:
    """Copy the LeRobot v3 fixture to `root/ds` and a CSV recording beside it."""

    shutil.copytree(str(LEROBOT_FIXTURE), root / "ds")
    (root / "run.csv").write_bytes(CSV_FIXTURE.read_bytes())
    return root


def test_a_dataset_folder_no_pattern_matches_is_never_offered(tmp_path, monkeypatch):
    """Verify `--include *.csv` grades the CSV alone and opens nothing under `ds`."""

    root = copy_to_memory(UPath(_dataset_beside_a_csv(tmp_path)), "api/files-none")
    opened = _record_opens(root, monkeypatch)
    try:
        report = _graded_files(root, ["*.csv"])
    finally:
        root.fs.rm(root.path, recursive=True)

    assert _graded_paths(report, root) == {"run.csv"}
    assert not [p for p in opened if "/ds/" in p]


def test_a_hidden_file_does_not_split_an_excluded_dataset_folder(tmp_path):
    """Verify `--exclude ds/**` leaves out a LeRobot folder holding a dot-file.

    `**` doesn't match `ds/.gitattributes`, so the patterns keep it.
    """

    root = _dataset_beside_a_csv(tmp_path)
    (root / "ds" / ".gitattributes").write_text("*.parquet filter=lfs\n")

    report = _graded_files(root, exclude=["ds/**"])

    assert _graded_paths(report, root) == {"run.csv"}


def test_a_dataset_folder_every_pattern_keeps_is_graded_whole(tmp_path):
    """Verify `--include ds/**` grades the LeRobot dataset."""

    root = _dataset_beside_a_csv(tmp_path)

    report = _graded_files(root, ["ds/**"])

    assert _graded_paths(report, root) == {"ds"}
    assert report.episodes


def test_a_dataset_folder_the_patterns_split_is_refused_before_its_data_is_read(
    tmp_path, monkeypatch
):
    """Verify leaving out part of a LeRobot folder raises, naming it.

    No data, video or left-out episode file is opened first.
    """

    root = copy_to_memory(UPath(_dataset_beside_a_csv(tmp_path)), "api/files-split")
    opened = _record_opens(root, monkeypatch)
    try:
        with pytest.raises(FilterSplitsDataset, match="ds: the lerobot_v3 adapter"):
            _graded_files(root, exclude=["ds/meta/episodes/**"])
    finally:
        root.fs.rm(root.path, recursive=True)

    assert not [
        p
        for p in opened
        if any(d in p for d in ("/data/", "/videos/", "/meta/episodes/"))
    ]


def test_patterns_and_episodes_combine(tmp_path):
    """Verify `--include ds/** --episodes 1` grades episode 1 of the chosen dataset."""

    root = _dataset_beside_a_csv(tmp_path)

    report = _graded_files(root, ["ds/**"], episodes=EpisodeSelection.parse("1"))

    assert len(report.episodes) == 1
    assert report.inventory is not None
    assert report.inventory.selection == "1"
    assert report.inventory.files is not None
