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
from upath import UPath

# Internal
from kalanos.analysis.adapters import prefetch, video
from kalanos.analysis.adapters.lerobot.common import split_of
from kalanos.analysis.adapters.lerobot.v2 import LeRobotV2Adapter
from kalanos.analysis.adapters.video import RemoteReads, use_remote_reads
from kalanos.analysis.execution import use_tier
from kalanos.analysis.models.adapters import AdapterRefusal
from kalanos.analysis.models.domain import Clock, Kind, TimestampDtype
from kalanos.analysis.models.eligibility import Consequence
from kalanos.analysis.models.provenance import ExecutionTier
from kalanos.api import grade
from kalanos.testing import check_adapter

# Local
from helpers import (
    CSV_FIXTURE,
    LEROBOT_V2_0_FIXTURE,
    LEROBOT_V2_1_FIXTURE,
    copy_to_memory,
    lerobot_stats,
    with_repeated_gripper,
)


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
