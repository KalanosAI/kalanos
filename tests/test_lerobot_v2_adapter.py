"""Verifies the LeRobot v2.0/v2.1 adapter: one parquet and one mp4 per episode,
chunk rollover at a small `chunks_size`, and a camera-less tree.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import io
import json
import shutil
from pathlib import Path

# External
import polars as pl
import pytest
from fsspec.implementations.memory import MemoryFileSystem
from upath import UPath

# Internal
from kalanos.analysis.adapters import prefetch, video
from kalanos.analysis.adapters.lerobot import v2
from kalanos.analysis.adapters.lerobot.common import split_of
from kalanos.analysis.adapters.lerobot.v2 import LeRobotV2Adapter
from kalanos.analysis.adapters.video import RemoteReads, use_remote_reads
from kalanos.analysis.execution import use_tier
from kalanos.analysis.models.adapters import AdapterRefusal
from kalanos.analysis.models.domain import (
    CameraIndexCheck,
    Clock,
    Kind,
    TimestampDtype,
)
from kalanos.analysis.models.eligibility import Consequence, EligibilityStatus
from kalanos.analysis.models.provenance import ExecutionTier
from kalanos.analysis.models.report import PayloadStatus, Report
from kalanos.analysis.models.selection import EpisodeSelection
from kalanos.api import _grade, grade
from kalanos.testing import check_adapter

# Local
from helpers import (
    CSV_FIXTURE,
    LEROBOT_V2_0_FIXTURE,
    LEROBOT_V2_1_FIXTURE,
    copy_to_memory,
    lerobot_stats,
    with_narrowed_velocity,
    with_repeated_gripper,
    with_variable_length_velocity,
)


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀


_TIERS = [ExecutionTier.STANDARD, ExecutionTier.METADATA]
_ORPHAN_FINDING = "schema.episode_not_in_metadata"
_POINTER_FINDING = "schema.episode_file_mismatch"
_CAMERA_FINDING = "schema.camera_not_indexed_count"


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _episodes(fixture):
    """Drain every episode `LeRobotV2Adapter` reads from `fixture`.

    Parameters
    ----------
    fixture : UPath
        The dataset root to read.

    Returns
    -------
    list[Episode]
        Every episode, in episode-index order.
    """

    return list(LeRobotV2Adapter().episodes(fixture))


def _copy(fixture, root):
    """Copy a v2 fixture to `root`, for a test to edit.

    Parameters
    ----------
    fixture : UPath
        The fixture to copy.
    root : Path
        Where to copy it.

    Returns
    -------
    Path
        The copy's root.
    """

    shutil.copytree(fixture, root)
    return root


def _edit_info(root, **changes):
    """Rewrite `meta/info.json` under `root`, a value of `None` deleting its key.

    Parameters
    ----------
    root : Path
        The dataset root.
    **changes
        The keys to set, or to delete when the value is `None`.
    """

    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    for key, value in changes.items():
        if value is None:
            del info[key]
        else:
            info[key] = value
    info_path.write_text(json.dumps(info))


def _keep_index_lines(root, kept):
    """Keep only the `meta/episodes.jsonl` lines of the episodes in `kept`.

    Parameters
    ----------
    root : Path
        The dataset root.
    kept : set[int]
        The episode indices whose lines stay.
    """

    episodes_path = root / "meta" / "episodes.jsonl"
    lines = [
        line
        for line in episodes_path.read_text().splitlines()
        if json.loads(line)["episode_index"] in kept
    ]
    episodes_path.write_text("".join(f"{line}\n" for line in lines))


def _count_warnings(report):
    """List the messages of a report's `episode_count_mismatch` warnings.

    Parameters
    ----------
    report : Report
        The graded report.

    Returns
    -------
    list[str]
        The warnings' messages.
    """

    return [
        w.message for w in report.dataset_warnings if w.code == "episode_count_mismatch"
    ]


def _camera_warnings(report):
    """List the messages of a report's `camera_name_mismatch` warnings.

    Parameters
    ----------
    report : Report
        The graded report.

    Returns
    -------
    list[str]
        The warnings' messages.
    """

    return [
        w.message for w in report.dataset_warnings if w.code == "camera_name_mismatch"
    ]


def _episode_number(episode_id):
    """Read the episode index back from an episode id.

    Parameters
    ----------
    episode_id : str
        An id ending in `episode_<index>`.

    Returns
    -------
    int
        The episode index.
    """

    return int(episode_id.rsplit("episode_", 1)[1])


def _blocked_by(report, metric_id):
    """List the episodes a metric's blocking findings name.

    Parameters
    ----------
    report : Report
        The graded report.
    metric_id : str
        The finding's metric id.

    Returns
    -------
    list[int]
        The episode indices, sorted, each once.
    """

    return sorted(
        {
            _episode_number(f.episode_id)
            for f in report.findings
            if f.metric_id == metric_id and f.consequence == Consequence.BLOCK
        }
    )


def _blocked(report):
    """List the episodes a report blocks.

    Parameters
    ----------
    report : Report
        The graded report.

    Returns
    -------
    list[int]
        The blocked episodes' indices, sorted.
    """

    return sorted(
        _episode_number(e.id)
        for e in report.episodes
        if e.eligibility is not None
        and e.eligibility.status == EligibilityStatus.BLOCKED
    )


def _break_parquet(parquet_path):
    """Cut a parquet down to its first 100 bytes, so its footer can't be read.

    Parameters
    ----------
    parquet_path : Path
        The file to break.
    """

    parquet_path.write_bytes(parquet_path.read_bytes()[:100])


# ░█▀▀░▀█▀░█░█░▀█▀░█░█░█▀▄░█▀▀░█▀▀
# ░█▀▀░░█░░▄▀▄░░█░░█░█░█▀▄░█▀▀░▀▀█
# ░▀░░░▀▀▀░▀░▀░░▀░░▀▀▀░▀░▀░▀▀▀░▀▀▀


@pytest.fixture
def remote_v2_0(request):
    """Copy the v2.0 fixture, which has videos, into memory; remove it afterwards."""

    root = copy_to_memory(LEROBOT_V2_0_FIXTURE, f"v2/{request.node.name}")
    yield root
    root.fs.rm(root.path, recursive=True)


@pytest.fixture
def no_prefetcher(monkeypatch):
    """Fail the test if a prefetcher is ever created."""

    def refuse(self, episodes, cap_bytes):
        pytest.fail("a prefetcher was created")

    monkeypatch.setattr(prefetch.VideoPrefetcher, "__init__", refuse)


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


def test_remote_episodes_release_each_episode_after_it_is_graded(remote_v2_0):
    """Verify an episode's video is read from prefetched bytes and dropped after it.

    Asking for the next episode means the previous one has been graded,
    so its pooled container and its prefetched bytes are both let go.
    """

    with use_remote_reads(RemoteReads(prefetch_bytes=10**9)):
        reader = LeRobotV2Adapter().episodes(remote_v2_0)
        first = next(reader)
        (stream,) = [s for s in first.streams if s.kind == Kind.VIDEO]
        payload = stream.payload
        assert isinstance(payload, video.VideoPayload)
        payload.header()
        key = str(payload.path)
        assert isinstance(video._OPEN_FILES[key].handle, io.BytesIO)
        active = prefetch._ACTIVE
        assert active is not None and key in active._entries

        next(reader)

        assert key not in video._OPEN_FILES
        assert key not in active._entries
        reader.close()

    assert prefetch._ACTIVE is None


def test_metadata_tier_prefetches_nothing(remote_v2_0, no_prefetcher):
    """Verify a metadata-tier read of a remote dataset starts no prefetch."""

    with use_tier(ExecutionTier.METADATA):
        assert len(_episodes(remote_v2_0)) == 2


def test_a_run_without_the_decoder_prefetches_nothing(
    monkeypatch, remote_v2_0, no_prefetcher
):
    """Verify a remote read without PyAV, which opens no video, starts no prefetch."""

    monkeypatch.setattr(video, "av", None)

    assert len(_episodes(remote_v2_0)) == 2


@pytest.mark.parametrize("protocol", ["", "local"])
def test_local_dataset_prefetches_nothing(no_prefetcher, protocol):
    """Verify a local dataset starts no prefetch, under any local protocol."""

    root = UPath(LEROBOT_V2_0_FIXTURE, protocol=protocol)

    assert len(_episodes(root)) == 2


def test_contract_v2_0(tmp_path):
    """Verify the adapter holds every property `check_adapter` requires, on v2.0."""

    not_lerobot = tmp_path / "not_lerobot"
    not_lerobot.mkdir()
    check_adapter(LeRobotV2Adapter(), LEROBOT_V2_0_FIXTURE, [CSV_FIXTURE, not_lerobot])


def test_contract_v2_1(tmp_path):
    """Verify the adapter holds every property `check_adapter` requires, on v2.1."""

    not_lerobot = tmp_path / "not_lerobot"
    not_lerobot.mkdir()
    check_adapter(LeRobotV2Adapter(), LEROBOT_V2_1_FIXTURE, [CSV_FIXTURE, not_lerobot])


def test_each_episode_is_its_own_parquet():
    """Verify the two episodes' series streams come from different parquet files.

    In this layout one parquet holds exactly one episode, so two episodes
    never share a source path.
    """

    first, second = _episodes(LEROBOT_V2_0_FIXTURE)
    first_state = next(
        s for s in first.streams if s.source_field == "observation.state"
    )
    second_state = next(
        s for s in second.streams if s.source_field == "observation.state"
    )

    assert first_state.source_path != second_state.source_path
    assert str(first_state.source_path).endswith("episode_000000.parquet")
    assert str(second_state.source_path).endswith("episode_000001.parquet")
    assert len(first_state.timestamps) == 8
    assert len(second_state.timestamps) == 6


def test_a_camera_mp4_holds_exactly_its_own_episode(monkeypatch):
    """Verify each episode's video payload spans only its own frames."""

    monkeypatch.setattr(video, "av", None)

    first, second = _episodes(LEROBOT_V2_0_FIXTURE)
    [first_video] = [s for s in first.streams if s.kind == Kind.VIDEO]
    [second_video] = [s for s in second.streams if s.kind == Kind.VIDEO]

    assert first_video.source_path != second_video.source_path
    for stream in (first_video, second_video):
        assert stream.payload is not None
        assert stream.payload.start_s == 0.0
        assert stream.payload.end_s == len(stream.timestamps) / 30
        assert len(stream.payload) == len(stream.timestamps)
        assert stream.payload.whole_file is True
        assert stream.payload.declared == video.DeclaredFormat(fps=30.0)


def test_an_episode_past_the_chunk_size_is_read_from_the_next_chunk():
    """Verify chunk rollover: at `chunks_size: 1`, each episode gets its own chunk."""

    first, second = _episodes(LEROBOT_V2_1_FIXTURE)
    first_state = next(
        s for s in first.streams if s.source_field == "observation.state"
    )
    second_state = next(
        s for s in second.streams if s.source_field == "observation.state"
    )

    assert "chunk-000" in str(first_state.source_path)
    assert "chunk-001" in str(second_state.source_path)


def test_a_tree_with_no_camera_yields_only_series_streams():
    """Verify a camera-less tree names no video stream and one source path each."""

    for episode in _episodes(LEROBOT_V2_1_FIXTURE):
        assert all(stream.kind != Kind.VIDEO for stream in episode.streams)
        assert len(set(episode.source_paths)) == 1


def test_features_resolve_the_same_way_they_do_in_v3():
    """Verify the shared `common.py` feature resolution is actually shared."""

    [first, _] = _episodes(LEROBOT_V2_0_FIXTURE)
    velocity = next(
        s for s in first.streams if s.source_field == "observation.velocity"
    )
    state = next(s for s in first.streams if s.source_field == "observation.state")

    assert velocity.taxonomy_type == "proprio.joint_velocity"
    assert state.taxonomy_type == "unmapped.observation.state"
    assert len(state.channels) == 6


def test_a_v3_dataset_is_declined(tmp_path):
    """Verify a v3.0 codebase_version bids zero rather than being misread."""

    root = tmp_path / "v3_dataset"
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v3.0"}))

    assert LeRobotV2Adapter().detect(UPath(root)) == 0.0


@pytest.mark.parametrize("fixture", [LEROBOT_V2_0_FIXTURE, LEROBOT_V2_1_FIXTURE])
def test_frame_number_stamps_are_labelled_a_reconstructed_float32_clock(fixture):
    """LeRobot stamps frames as float32 `frame_index / fps`; so do the fixtures."""

    for episode in _episodes(fixture):
        for stream in episode.streams:
            assert stream.timestamp_dtype is TimestampDtype.FLOAT32
            assert stream.clock is Clock.RECONSTRUCTED


def test_episodes_carry_their_split():
    """Verify each episode carries the split `info.json` assigns its index."""

    assert [e.split for e in _episodes(LEROBOT_V2_0_FIXTURE)] == ["train", "train"]


def test_split_of_reads_ranges_and_refuses_ambiguity():
    """Verify a split is named only when exactly one well-formed range holds it."""

    two = {"splits": {"train": "0:2", "val": "2:3"}}
    assert split_of(two, 0) == "train"
    assert split_of(two, 2) == "val"
    assert split_of(two, 5) is None
    assert split_of({"splits": {"a": "0:2", "b": "1:3"}}, 1) is None
    assert split_of({"splits": {"a": "x:2"}}, 0) is None
    assert split_of({"splits": {"a": [0, 2]}}, 0) is None
    assert split_of({}, 0) is None


def test_channels_carry_the_declared_dtype():
    """Verify each series channel carries the dtype its feature declares."""

    [first, _] = _episodes(LEROBOT_V2_0_FIXTURE)
    state = next(s for s in first.streams if s.source_field == "observation.state")

    assert state.channels
    assert {c.source_dtype for c in state.channels} == {"float32"}


def test_a_data_path_with_a_placeholder_v2_does_not_fill_is_refused(tmp_path):
    """Verify a `data_path` naming a field v2 never fills is refused by name."""

    root = tmp_path / "lerobot_v2_1_tiny"
    shutil.copytree(str(LEROBOT_V2_1_FIXTURE), root)
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["data_path"] = (
        "data/chunk-{chunk_index:03d}/episode_{episode_index:06d}.parquet"
    )
    info_path.write_text(json.dumps(info))

    with pytest.raises(AdapterRefusal, match=r"data_path .* uses \{chunk_index\}"):
        list(LeRobotV2Adapter().episodes(UPath(root)))


def test_list_typed_index_columns_are_refused(tmp_path):
    """Verify a `frame_index` holding one list per frame is refused with its type."""

    root = tmp_path / "lerobot_v2_1_tiny"
    shutil.copytree(str(LEROBOT_V2_1_FIXTURE), root)
    data_path = root / "data" / "chunk-000" / "episode_000000.parquet"
    frame = pl.read_parquet(data_path)
    frame.with_columns(pl.concat_list("frame_index")).write_parquet(data_path)

    with pytest.raises(
        AdapterRefusal, match=r"'frame_index' is stored as List\(Int64\)"
    ):
        list(LeRobotV2Adapter().episodes(UPath(root)))


def test_language_features_are_skipped_and_the_rest_reads(tmp_path):
    """Verify language features are dropped and every numeric feature still reads."""

    root = tmp_path / "lerobot_v2_1_tiny"
    shutil.copytree(str(LEROBOT_V2_1_FIXTURE), root)
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    for feature in ("language_persistent", "language_events"):
        info["features"][feature] = {"dtype": "language", "shape": [1], "names": None}
    info_path.write_text(json.dumps(info))
    for data_path in (root / "data").rglob("*.parquet"):
        frame = pl.read_parquet(data_path)
        frame.with_columns(
            pl.Series(
                "language_persistent",
                [[{"role": "user", "content": "hang the keys"}]] * frame.height,
                dtype=pl.List(pl.Struct({"role": pl.String, "content": pl.String})),
            ),
            pl.Series("language_events", [[]] * frame.height, dtype=pl.List(pl.Null)),
        ).write_parquet(data_path)

    plain = _episodes(LEROBOT_V2_1_FIXTURE)
    episodes = _episodes(UPath(root))

    assert len(episodes) == len(plain)
    for episode, expected in zip(episodes, plain, strict=True):
        assert {s.source_field for s in episode.streams} == {
            s.source_field for s in expected.streams
        }


def test_a_constant_text_feature_is_read_as_a_label(tmp_path):
    """Verify a string feature holding one value per episode becomes its label."""

    root = tmp_path / "lerobot_v2_1_tiny"
    shutil.copytree(str(LEROBOT_V2_1_FIXTURE), root)
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["features"]["note"] = {"dtype": "string", "shape": [1], "names": None}
    info_path.write_text(json.dumps(info))
    for data_path in (root / "data").rglob("*.parquet"):
        frame = pl.read_parquet(data_path)
        frame.with_columns(
            pl.Series("note", ["calm"] * frame.height, dtype=pl.String)
        ).write_parquet(data_path)

    episodes = _episodes(UPath(root))

    assert episodes
    assert all(episode.labels == {"note": "calm"} for episode in episodes)


@pytest.mark.parametrize("fixture", [LEROBOT_V2_0_FIXTURE, LEROBOT_V2_1_FIXTURE])
@pytest.mark.parametrize("tier", [ExecutionTier.STANDARD, ExecutionTier.METADATA])
def test_every_fixture_episode_agrees_with_its_declared_features(fixture, tier):
    """Verify each episode carries a schema check of its own data file, all clean."""

    with use_tier(tier):
        episodes = _episodes(fixture)

    files = sorted(str(p) for p in (fixture / "data").rglob("*.parquet"))
    assert len(episodes) == len(files)
    for episode, data_file in zip(episodes, files, strict=True):
        assert episode.schema_check is not None
        assert episode.schema_check.mismatches == []
        assert str(episode.schema_check.source_path) == data_file


@pytest.mark.parametrize("tier", [ExecutionTier.STANDARD, ExecutionTier.METADATA])
def test_a_declared_feature_with_no_column_blocks_every_episode(tmp_path, tier):
    """Verify a missing declared column blocks each episode, naming column and file."""

    root = tmp_path / "lerobot_v2_1_tiny"
    shutil.copytree(str(LEROBOT_V2_1_FIXTURE), root)
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["features"]["observation.effort"] = {
        "dtype": "float32",
        "shape": [6],
        "names": None,
    }
    info_path.write_text(json.dumps(info))

    report = grade(UPath(root), tier=tier)

    assert len(report.episodes) == 2
    assert all(
        e.metrics["feature_mismatch_count"].value == 1.0 for e in report.episodes
    )
    findings = [
        f for f in report.findings if f.metric_id == "schema.feature_mismatch_count"
    ]
    assert sorted(Path(f.evidence["path"]).name for f in findings) == [
        "episode_000000.parquet",
        "episode_000001.parquet",
    ]
    for finding in findings:
        assert finding.consequence == Consequence.BLOCK
        assert finding.evidence["mismatches"][0]["column"] == "observation.effort"
    assert (
        report.eligibility_counts is not None
        and report.eligibility_counts.pass_count == 0
    )


def _with_episode_stats(root):
    """Copy the v2.1 fixture to `root` with stats computed from its own data.

    Parameters
    ----------
    root : Path
        Where to write the copy.

    Returns
    -------
    list[dict]
        Each `meta/episodes_stats.jsonl` record written, in episode order.
    """

    shutil.copytree(str(LEROBOT_V2_1_FIXTURE), root)
    records = []
    for index, data_path in enumerate(sorted((root / "data").rglob("*.parquet"))):
        frame = pl.read_parquet(data_path)
        records.append(
            {"episode_index": index, "stats": lerobot_stats(frame, frame.columns)}
        )
    (root / "meta" / "episodes_stats.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )
    return records


def test_v2_1_stats_written_from_the_data_match_it(tmp_path):
    """Verify every v2.1 episode's stats are compared, with no mismatch."""

    root = tmp_path / "lerobot_v2_1_tiny"
    _with_episode_stats(root)

    episodes = _episodes(UPath(root))

    assert len(episodes) == 2
    for episode in episodes:
        assert episode.stats_check is not None
        assert episode.stats_check.mismatches == []
        assert "observation.state" in episode.stats_check.checked
        assert Path(episode.stats_check.source_path).name == "episodes_stats.jsonl"


def test_an_edited_v2_1_stored_mean_is_reported_on_its_episode_only(tmp_path):
    """Verify a stale mean in one episode's stats flags that episode alone."""

    root = tmp_path / "lerobot_v2_1_tiny"
    records = _with_episode_stats(root)
    records[1]["stats"]["observation.state"]["mean"][0] += 10.0
    (root / "meta" / "episodes_stats.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )

    first, second = _episodes(UPath(root))

    assert first.stats_check is not None and first.stats_check.mismatches == []
    assert second.stats_check is not None
    assert [(m.feature, m.stat) for m in second.stats_check.mismatches] == [
        ("observation.state", "mean")
    ]


def test_a_short_v2_1_row_is_reported_on_its_episode_only(tmp_path):
    """Verify a row holding fewer values than declared is a mismatch on its episode."""

    root = tmp_path / "lerobot_v2_1_tiny"
    shutil.copytree(str(LEROBOT_V2_1_FIXTURE), root)
    data_path = root / "data" / "chunk-001" / "episode_000001.parquet"
    frame = pl.read_parquet(data_path)
    rows = [list(row) for row in frame["observation.state"].to_list()]
    expected = len(rows[0])
    rows[1] = rows[1][:-1]
    frame.with_columns(
        pl.Series("observation.state", rows, dtype=pl.List(pl.Float32))
    ).write_parquet(data_path)

    first, second = _episodes(UPath(root))

    assert first.element_count_check is not None
    assert first.element_count_check.mismatches == []
    assert second.element_count_check is not None
    [mismatch] = second.element_count_check.mismatches
    assert (mismatch.field, mismatch.expected, mismatch.found, mismatch.frame) == (
        "observation.state",
        expected,
        expected - 1,
        frame["frame_index"][1],
    )


def test_v2_1_stats_are_not_read_at_the_metadata_tier(tmp_path):
    """Verify a metadata-tier read leaves `stats_check` unset."""

    root = tmp_path / "lerobot_v2_1_tiny"
    _with_episode_stats(root)

    with use_tier(ExecutionTier.METADATA):
        episodes = _episodes(UPath(root))

    assert [e.stats_check for e in episodes] == [None, None]


def test_v2_0_has_no_per_episode_stats():
    """Verify a v2.0 dataset, whose stats are dataset-wide, has no stats check."""

    assert [e.stats_check for e in _episodes(LEROBOT_V2_0_FIXTURE)] == [None, None]


def test_a_malformed_v2_1_stats_line_is_refused(tmp_path):
    """Verify a stats record without a stats object refuses the dataset."""

    root = tmp_path / "lerobot_v2_1_tiny"
    _with_episode_stats(root)
    (root / "meta" / "episodes_stats.jsonl").write_text('{"episode_index": 0}\n')

    with pytest.raises(AdapterRefusal, match="episodes_stats.jsonl line 1"):
        _episodes(UPath(root))


def test_a_repeated_channel_name_grades_each_member(tmp_path):
    """Verify two members named `gripper` both load, each graded on its own."""

    root = with_repeated_gripper(LEROBOT_V2_1_FIXTURE, tmp_path / "repeated")

    report = grade(UPath(root))

    assert len(report.episodes) == 2
    assert not report.unresolved
    for episode in report.episodes:
        repeated = [
            c
            for s in episode.streams
            if s.source_field == "observation.state"
            for c in s.channels
            if c.channel.declared_name == "gripper"
        ]
        assert [c.channel.name for c in repeated] == [
            "observation.state[4]",
            "observation.state[5]",
        ]
        assert all(c.metrics for c in repeated)
    [warning] = [
        w for w in report.dataset_warnings if w.code == "duplicate_channel_label"
    ]
    assert 'observation.state uses "gripper" at indices 4 and 5' in warning.message


def test_a_variable_length_feature_with_names_grades_one_channel_per_name(tmp_path):
    """Verify a `[-1]` feature stored as a List gets one channel per declared name."""

    root = with_variable_length_velocity(LEROBOT_V2_1_FIXTURE, tmp_path / "ds")
    info = json.loads((root / "meta" / "info.json").read_text())
    names = info["features"]["observation.velocity"]["names"]

    report = grade(UPath(root))

    assert len(report.episodes) == 2
    assert not report.unresolved
    for episode in report.episodes:
        [velocity] = [
            s for s in episode.streams if s.source_field == "observation.velocity"
        ]
        assert [c.channel.name for c in velocity.channels] == names
    assert not [
        f
        for f in report.findings
        if f.metric_id
        in {"schema.element_count_mismatch_count", "schema.feature_mismatch_count"}
    ]


def test_an_unnamed_variable_length_feature_is_skipped_with_a_warning(tmp_path):
    """Verify an unnamed `[-1]` feature is left out and named in a warning."""

    root = with_variable_length_velocity(
        LEROBOT_V2_1_FIXTURE, tmp_path / "ds", named=False
    )

    report = grade(UPath(root))

    assert len(report.episodes) == 2
    assert not report.unresolved
    for episode in report.episodes:
        fields = {s.source_field for s in episode.streams}
        assert "observation.velocity" not in fields
        assert "observation.state" in fields
    [warning] = [
        w for w in report.dataset_warnings if w.code == "channel_count_undeclared"
    ]
    assert warning.message.endswith(
        "observation.velocity declares no fixed width and no channel names; "
        "it was not graded."
    )
    assert not [
        f
        for f in report.findings
        if f.metric_id.startswith("schema.") and f.consequence == Consequence.BLOCK
    ]


def test_a_feature_stored_wider_than_declared_is_unassessed(tmp_path):
    """Verify a feature storing more values than its shape is unassessed."""

    root = with_narrowed_velocity(LEROBOT_V2_1_FIXTURE, tmp_path / "ds")

    report = grade(UPath(root))

    assert len(report.episodes) == 2
    for episode in report.episodes:
        [velocity] = [
            s for s in episode.streams if s.source_field == "observation.velocity"
        ]
        assert velocity.evaluation.payload == PayloadStatus.SHAPE_MISMATCH
        assert (
            velocity.evaluation.reason
            == "observation.velocity declares 4 values per frame, stores 6"
        )
        assert velocity.channels == []
        assert len(velocity.declared_channels) == 4
        # A stream's own coverage keeps only the rows that ran; the episode ledger
        # keeps the unavailable ones.
        assert episode.coverage is not None
        [missing] = [
            r for r in episode.coverage.metrics if r.key == "integrity.missing_pct"
        ]
        assert missing.unavailable == 4
        assert missing.reasons == {velocity.evaluation.reason: 4}
        state = [s for s in episode.streams if s.source_field == "observation.state"]
        assert sum(len(s.channels) for s in state) == 6
        assert episode.eligibility is not None
        payload_reasons = [
            r for r in episode.eligibility.reasons if r.id.startswith("payload:")
        ]
        assert any("shape_mismatch" in r.detail for r in payload_reasons)
    assert not [f for f in report.findings if f.source_field == "observation.velocity"]
    [warning] = [
        w for w in report.dataset_warnings if w.code == "channel_width_mismatch"
    ]
    assert warning.message.endswith(
        "observation.velocity declares 4 values per frame and stores 6 "
        "in 2 episodes; its channels were not graded."
    )


@pytest.mark.parametrize("tier", _TIERS)
def test_a_declared_total_of_zero_grades_every_file(tmp_path, tier):
    """Verify a declared total of 0 grades both episodes and only warns."""

    root = _copy(LEROBOT_V2_1_FIXTURE, tmp_path / "ds")
    _edit_info(root, total_episodes=0)

    report = grade(UPath(root), tier=tier)

    assert len(report.episodes) == 2
    assert _count_warnings(report) == [
        f"{root}: Inventory mismatch: 0 declared, 2 indexed, 2 found in frame data."
    ]
    assert report.inventory is not None and report.inventory.complete is True


def test_a_declared_total_below_the_files_grades_both(tmp_path):
    """Verify a declared total of 1 still grades both listed episodes."""

    root = _copy(LEROBOT_V2_1_FIXTURE, tmp_path / "ds")
    _edit_info(root, total_episodes=1)

    report = grade(UPath(root))

    assert sorted(_episode_number(e.id) for e in report.episodes) == [0, 1]
    assert _count_warnings(report) == [
        f"{root}: Inventory mismatch: 1 declared, 2 indexed, 2 found in frame data."
    ]
    assert report.inventory is not None and report.inventory.complete is True


@pytest.mark.parametrize("remote", [False, True])
def test_an_indexed_episode_past_the_declared_total_is_graded(tmp_path, remote):
    """Verify a listed episode past `total_episodes` is read from its own file.

    On `memory://`, the path built from `data_path` must equal the one found
    by listing the data folder, or the pointer would read as a miss.
    """

    root = UPath(_copy(LEROBOT_V2_1_FIXTURE, tmp_path / "ds"))
    _edit_info(root, total_episodes=1)
    if remote:
        root = copy_to_memory(root, f"v2/past-total-{tmp_path.name}")

    try:
        _, second = _episodes(root)
    finally:
        if remote:
            root.fs.rm(root.path, recursive=True)

    expected = root / "data" / "chunk-001" / "episode_000001.parquet"
    state = next(s for s in second.streams if s.source_field == "observation.state")
    assert state.kind == Kind.SERIES
    assert state.source_path == expected
    assert second.layout_check is not None
    assert second.layout_check.pointed_path == expected
    assert second.layout_check.pointer_matches


@pytest.mark.parametrize("tier", _TIERS)
def test_a_file_with_no_index_line_is_blocked(tmp_path, tier):
    """Verify an episode file with no `episodes.jsonl` line is graded and blocked."""

    root = _copy(LEROBOT_V2_1_FIXTURE, tmp_path / "ds")
    _keep_index_lines(root, {0})

    with use_tier(tier):
        _, orphan = _episodes(UPath(root))
    report = grade(UPath(root), tier=tier)

    assert orphan.tasks is None
    assert orphan.streams
    assert orphan.layout_check is not None
    assert orphan.layout_check.pointed_path is None
    assert orphan.layout_check.found_rows == 4
    assert orphan.camera_index_check is None
    assert _blocked_by(report, _ORPHAN_FINDING) == [1]
    assert 1 in _blocked(report)
    assert _count_warnings(report) == [
        f"{root}: Inventory mismatch: 2 declared, 1 indexed, 2 found in frame data."
        " Episode 1 has 4 rows but no index entry."
    ]
    assert report.inventory is not None and report.inventory.complete is False


def test_a_missing_episode_list_indexes_nothing(tmp_path):
    """Verify a dataset without `meta/episodes.jsonl` grades and blocks every episode.

    LeRobot itself cannot load such a dataset, since it reads the file
    unconditionally.
    """

    root = _copy(LEROBOT_V2_1_FIXTURE, tmp_path / "ds")
    (root / "meta" / "episodes.jsonl").unlink()

    report = grade(UPath(root))

    assert len(report.episodes) == 2
    assert _blocked_by(report, _ORPHAN_FINDING) == [0, 1]
    assert _count_warnings(report) == [
        f"{root}: Inventory mismatch: 2 declared, 0 indexed, 2 found in frame data."
        " Episodes 0 (5 rows) and 1 (4 rows) have no index entry."
    ]
    assert report.inventory is not None and report.inventory.complete is False


def test_an_indexed_episode_without_its_file_is_blocked_not_refused(tmp_path):
    """Verify a listed episode whose data file is missing is blocked, not refused."""

    root = _copy(LEROBOT_V2_1_FIXTURE, tmp_path / "ds")
    (root / "data" / "chunk-001" / "episode_000001.parquet").unlink()

    _, missing = _episodes(UPath(root))
    report = grade(UPath(root))

    assert missing.streams == []
    assert missing.tasks == ["pick up the cube"]
    assert missing.layout_check is not None
    assert missing.layout_check.pointed_exists is False
    assert missing.layout_check.holding_paths == []
    assert not report.unresolved
    assert _blocked_by(report, _POINTER_FINDING) == [1]
    assert _count_warnings(report) == [
        f"{root}: Inventory mismatch: 2 declared, 2 indexed, 1 found in frame data."
    ]
    assert report.inventory is not None and report.inventory.complete is False


def test_renamed_camera_folders_raise_one_camera_name_warning(tmp_path):
    """Verify a camera folder named apart from `info.json` is skipped and named."""

    root = _copy(LEROBOT_V2_0_FIXTURE, tmp_path / "ds")
    videos = root / "videos" / "chunk-000"
    (videos / "observation.images.up").rename(videos / "observation.images.cam1")

    episodes = _episodes(UPath(root))
    report = grade(UPath(root))

    assert len(episodes) == 2
    for episode in episodes:
        assert episode.camera_index_check == CameraIndexCheck(
            unindexed=["observation.images.up"],
            undeclared=["observation.images.cam1"],
            source="video_folders",
        )
        assert all(s.kind != Kind.VIDEO for s in episode.streams)
    assert _camera_warnings(report) == [
        f"{root}: info.json declares cameras videos/ has no folder for: "
        "observation.images.up; videos/ has folders for cameras info.json does not "
        "declare: observation.images.cam1. Neither set was graded as video, "
        "and no camera was matched to another."
    ]
    assert _blocked_by(report, _CAMERA_FINDING) == [0, 1]


def test_a_video_path_naming_no_camera_reads_its_one_camera(tmp_path):
    """Verify a `video_path` with the camera folder written out grades its video."""

    root = _copy(LEROBOT_V2_0_FIXTURE, tmp_path / "ds")
    _edit_info(
        root,
        video_path="videos/chunk-{episode_chunk:03d}/observation.images.up/"
        "episode_{episode_index:06d}.mp4",
    )

    episodes = _episodes(UPath(root))
    report = grade(UPath(root))

    assert not report.unresolved
    assert len(episodes) == 2
    for episode in episodes:
        assert episode.camera_index_check is None
        assert [s.source_field for s in episode.streams if s.kind == Kind.VIDEO] == [
            "observation.images.up"
        ]
    assert _camera_warnings(report) == []


def test_a_dataset_without_a_declared_total_grades(tmp_path):
    """Verify an `info.json` without `total_episodes` grades with no count warning."""

    root = _copy(LEROBOT_V2_1_FIXTURE, tmp_path / "ds")
    _edit_info(root, total_episodes=None)

    report = grade(UPath(root))

    assert not report.unresolved
    assert len(report.episodes) == 2
    assert _count_warnings(report) == []
    assert report.inventory is not None and report.inventory.complete is True


def test_remote_episodes_with_an_index_gap_release_their_own_files(
    tmp_path, monkeypatch
):
    """Verify prefetched files are released by read position, not episode index.

    With episodes 0 and 2, releasing by index would ask for a third episode's
    files and fail, or release another episode's.
    """

    root = _copy(LEROBOT_V2_0_FIXTURE, tmp_path / "ds")
    data = root / "data" / "chunk-000"
    frame = pl.read_parquet(data / "episode_000001.parquet")
    frame.with_columns(
        pl.lit(2, dtype=frame["episode_index"].dtype).alias("episode_index")
    ).write_parquet(data / "episode_000002.parquet")
    (data / "episode_000001.parquet").unlink()
    videos = root / "videos" / "chunk-000" / "observation.images.up"
    (videos / "episode_000001.mp4").rename(videos / "episode_000002.mp4")
    episodes_path = root / "meta" / "episodes.jsonl"
    episodes_path.write_text(
        episodes_path.read_text().replace('"episode_index": 1', '"episode_index": 2')
    )
    remote = copy_to_memory(UPath(root), f"v2/index-gap-{tmp_path.name}")
    released = []
    release = prefetch.VideoPrefetcher.release

    def record(self, paths):
        paths = list(paths)
        released.append([p.name for p in paths])
        release(self, paths)

    monkeypatch.setattr(prefetch.VideoPrefetcher, "release", record)

    try:
        with use_remote_reads(RemoteReads(prefetch_bytes=10**9)):
            ids = [e.id for e in _episodes(remote)]
    finally:
        remote.fs.rm(remote.path, recursive=True)

    assert ids == ["episode_000000", "episode_000002"]
    assert released == [["episode_000000.mp4"], ["episode_000002.mp4"]]
    assert prefetch._ACTIVE is None


@pytest.mark.parametrize(
    ("fixture", "expected"),
    [
        (
            LEROBOT_V2_0_FIXTURE,
            CameraIndexCheck(unindexed=[], undeclared=[], source="video_folders"),
        ),
        (LEROBOT_V2_1_FIXTURE, None),
    ],
)
def test_matching_camera_folders_carry_an_empty_check(fixture, expected):
    """Verify the unmodified fixtures raise neither the camera nor the count warning."""

    episodes = _episodes(fixture)
    report = grade(fixture)

    assert [e.camera_index_check for e in episodes] == [expected, expected]
    assert _camera_warnings(report) == []
    assert _count_warnings(report) == []


def test_an_unreadable_episode_parquet_is_named_and_the_rest_graded(tmp_path):
    """Verify a broken episode parquet is refused by name and the other is graded."""

    root = _copy(LEROBOT_V2_1_FIXTURE, tmp_path / "ds")
    broken = root / "data" / "chunk-000" / "episode_000000.parquet"
    _break_parquet(broken)

    report = grade(UPath(root))

    assert [_episode_number(e.id) for e in report.episodes] == [1]
    [entry] = report.unresolved
    assert str(entry.path) == str(broken)
    assert entry.reason == "invalid Parquet footer"
    assert report.inventory is not None
    assert report.inventory.complete is False
    assert report.inventory.refused_sources == [str(root)]


def test_an_unreadable_episode_parquet_past_total_episodes_is_named(tmp_path):
    """Verify a broken parquet past `total_episodes` is refused by name."""

    root = _copy(LEROBOT_V2_1_FIXTURE, tmp_path / "ds")
    _edit_info(root, total_episodes=1)
    broken = root / "data" / "chunk-001" / "episode_000001.parquet"
    _break_parquet(broken)

    report = grade(UPath(root))

    assert [_episode_number(e.id) for e in report.episodes] == [0]
    [entry] = report.unresolved
    assert str(entry.path) == str(broken)
    assert entry.reason == "invalid Parquet footer"
    assert report.inventory is not None and report.inventory.complete is False


def test_a_later_refusal_still_names_the_unreadable_files(tmp_path, monkeypatch):
    """Verify a failure after a skipped file keeps that file in the refusal."""

    root = _copy(LEROBOT_V2_1_FIXTURE, tmp_path / "ds")
    broken = root / "data" / "chunk-000" / "episode_000000.parquet"
    _break_parquet(broken)

    def fail(*_args, **_kwargs):
        raise RuntimeError("bad pages")

    monkeypatch.setattr(v2, "check_scalar_index", fail)

    with pytest.raises(AdapterRefusal) as caught:
        list(LeRobotV2Adapter().episodes(UPath(root)))

    entries = caught.value.as_unresolved_all()
    assert [e.reason for e in entries] == [
        "episode 1: bad pages",
        "invalid Parquet footer",
    ]
    assert str(entries[1].path) == str(broken)


def test_a_selection_yields_only_its_episodes():
    """Verify `select` reads the selected episode and no other."""

    episodes = list(
        LeRobotV2Adapter().episodes(
            LEROBOT_V2_1_FIXTURE, select=EpisodeSelection.parse("1")
        )
    )

    assert [e.id for e in episodes] == ["episode_000001"]


def test_a_remote_selection_opens_no_file_of_another_episode(monkeypatch, remote_v2_0):
    """Verify grading episode 1 remotely never opens episode 0's parquet or mp4."""

    opened: list[str] = []
    original = MemoryFileSystem._open

    def recording(self, path, *args, **kwargs):
        opened.append(path)
        return original(self, path, *args, **kwargs)

    monkeypatch.setattr(MemoryFileSystem, "_open", recording)

    report = _grade(
        remote_v2_0, episodes=EpisodeSelection.parse("1"), keep_episodes=True
    )

    assert isinstance(report, Report)
    assert len(report.episodes) == 1
    assert any("episode_000001" in path for path in opened)
    assert not any("episode_000000" in path for path in opened)
