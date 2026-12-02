"""Verifies pipeline.run around the adapter: how ids are minted, what a refusal does.

An episode's id comes back qualified by the file's place under the walked root,
so two same-named recordings stay apart.

A deliberate `AdapterRefusal` about the input becomes an `UnresolvedSource` and
the run continues; anything else — a `ValidationError` from our own models
included — is a bug in Kalanos and must propagate rather than being dressed
as a bad input file.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import shutil
from collections.abc import Iterator

# External
import polars as pl
import pytest
from pydantic import ValidationError
from upath import UPath

# Internal
import kalanos
from kalanos.analysis import pipeline
from kalanos.analysis.adapters.discover import (
    AdapterDiscovery,
    LoadedAdapter,
    PluginSource,
)
from kalanos.analysis.models.adapters import DatasetInfo
from kalanos.analysis.models.diagnostics import VisionSpec
from kalanos.analysis.models.domain import (
    CameraIndexCheck,
    Channel,
    Clock,
    Episode,
    FramePayload,
    Kind,
    Stream,
    TimestampDtype,
)
from kalanos.analysis.models.policy import MetricPolicy, Policy, ScoreMode
from kalanos.analysis.models.schema import RefusalCode
from kalanos.analysis.pipeline import with_declared_limits
from kalanos.assets.policy import load_default_policy

# Local
from helpers import (
    CSV_FIXTURE,
    LEROBOT_FIXTURE,
    LEROBOT_V2_1_FIXTURE,
    UNREADABLE_V3_PARQUETS,
    with_repeated_gripper,
    with_unreadable_v3_parquets,
)


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀


_DATA_ONLY = [
    ("ds/episode_000004", 810),
    ("ds/episode_000001", 823),
    ("ds/episode_000007", 1),
    ("ds/episode_000003", 790),
    ("ds/episode_000010", 5),
]


# ░█▀▀░█░░░█▀█░█▀▀░█▀▀░█▀▀░█▀▀
# ░█░░░█░░░█▀█░▀▀█░▀▀█░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░▀▀▀░▀▀▀░▀▀▀


class _StubDirectoryAdapter:
    """A directory-level adapter that bids on a folder and never on a file.

    Parameters
    ----------
    nominal_rate_hz : float or None
        The rate `describe` declares.
    describe_raises : bool
        Whether `describe` raises instead of answering.
    """

    name = "stub_directory"

    def __init__(
        self, *, nominal_rate_hz: float | None = None, describe_raises: bool = False
    ) -> None:
        self._nominal_rate_hz = nominal_rate_hz
        self._describe_raises = describe_raises

    def detect(self, path: UPath) -> float:
        return 0.5 if path.is_dir() else 0.0

    def describe(self, path: UPath) -> DatasetInfo:
        if self._describe_raises:
            raise RuntimeError("describe() is broken")
        return DatasetInfo(
            adapter=self.name, path=path, nominal_rate_hz=self._nominal_rate_hz
        )

    def episodes(self, path: UPath, sample: int | None = None) -> Iterator[Episode]:
        if sample is not None and sample <= 0:
            return
        yield Episode(
            id="stub_episode",
            streams=[
                Stream(
                    taxonomy_type="unmapped.stub",
                    kind=Kind.SERIES,
                    timestamps=pl.Series("time_s", [0.0, 1.0, 2.0, 3.0]),
                    payload=FramePayload(
                        frame=pl.DataFrame({"v": [1.0, 2.0, 3.0, 4.0]})
                    ),
                    source_path=path,
                    timestamp_dtype=TimestampDtype.FLOAT64,
                    clock=Clock.UNKNOWN,
                    is_regular=True,
                    channels=[Channel(name="v")],
                )
            ],
        )


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _discovery_of(adapter) -> AdapterDiscovery:
    """Build a single-adapter AdapterDiscovery for monkeypatching discover_adapters."""

    return AdapterDiscovery(
        adapters=[
            LoadedAdapter(
                name=adapter.name,
                adapter=adapter,
                source=PluginSource.ENTRY_POINT,
                origin="test",
            )
        ],
        failures=[],
    )


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


def test_a_deliberate_refusal_becomes_an_unresolved_source_and_the_run_completes(
    tmp_path,
):
    """Verify a .csv with no resolvable time axis lands in Report.unresolved."""

    no_time = tmp_path / "no_time.csv"
    no_time.write_text("a,b\n1.0,2.0\n1.1,2.2\n1.2,2.3\n")

    report = pipeline.run(tmp_path, policy=load_default_policy())

    assert report.episodes == []
    [unresolved] = report.unresolved
    assert unresolved.path == no_time
    assert "time axis" in unresolved.reason


def test_a_refusal_with_several_files_gives_one_unresolved_entry_each(tmp_path):
    """Verify each file of one refused source gets its own entry, the source one."""

    root = with_unreadable_v3_parquets(tmp_path / "ds")

    report = pipeline.run(UPath(root), policy=load_default_policy())

    assert [str(u.path) for u in report.unresolved] == [
        str(root / relative) for relative in UNREADABLE_V3_PARQUETS
    ]
    assert {u.code for u in report.unresolved} == {RefusalCode.UNSPECIFIED}
    assert report.inventory is not None
    assert report.inventory.refused_sources == [str(root)]
    assert report.inventory.loaded == 0


def test_a_validation_error_from_a_model_bug_propagates_rather_than_reads_unresolved(
    tmp_path, monkeypatch
):
    """Verify a ValidationError from a bug in Kalanos propagates out of pipeline.run.

    A fake adapter whose `episodes` raises `ValidationError` stands in for a
    model bug reached mid-parse — real fixture data never needs to be broken
    to provoke this, since the fault is in the adapter's own bookkeeping.
    """

    class _BrokenAdapter:
        name = "broken"

        def detect(self, path: UPath) -> float:
            return 1.0

        def describe(self, path: UPath) -> DatasetInfo:
            return DatasetInfo(adapter=self.name, path=path)

        def episodes(self, path: UPath, sample: int | None = None) -> Iterator[Episode]:
            Channel.model_validate({})
            return iter(())

    (tmp_path / "recording.csv").write_text("a,b\n1,2\n")

    monkeypatch.setattr(
        pipeline,
        "discover_adapters",
        lambda: AdapterDiscovery(
            adapters=[
                LoadedAdapter(
                    name="broken",
                    adapter=_BrokenAdapter(),
                    source=PluginSource.ENTRY_POINT,
                    origin="test",
                )
            ],
            failures=[],
        ),
    )

    with pytest.raises(ValidationError):
        pipeline.run(tmp_path, policy=load_default_policy())


def test_two_same_named_files_in_different_folders_get_distinguishable_ids(tmp_path):
    """Verify an episode's id names the file's place under the walked root."""

    body = CSV_FIXTURE.read_bytes()
    for folder in ("a", "b"):
        subfolder = tmp_path / folder
        subfolder.mkdir()
        (subfolder / "joints.csv").write_bytes(body)

    report = pipeline.run(UPath(tmp_path), policy=load_default_policy())

    assert {episode.id for episode in report.episodes} == {
        "a/joints.csv",
        "b/joints.csv",
    }


def test_a_directory_adapter_claims_its_whole_subtree(tmp_path, monkeypatch):
    """Verify a directory-level adapter's win over the root stops its files
    from ever being offered to selection individually.
    """

    for name in ("a.csv", "b.csv"):
        (tmp_path / name).write_text("x,y\n1,2\n")

    monkeypatch.setattr(
        pipeline, "discover_adapters", lambda: _discovery_of(_StubDirectoryAdapter())
    )

    report = pipeline.run(UPath(tmp_path), policy=load_default_policy())

    assert report.skipped == []
    assert len(report.episodes) == 1


def test_a_directory_no_adapter_claims_is_not_reported_as_skipped(tmp_path):
    """Verify an unclaimed folder is reported through its files alone, never itself."""

    (tmp_path / "unclaimed.bin").write_bytes(b"\x00\x01\x02")

    report = pipeline.run(UPath(tmp_path), policy=load_default_policy())

    assert [item.path.name for item in report.skipped] == ["unclaimed.bin"]


def test_the_declared_rate_reaches_the_graded_metric(tmp_path, monkeypatch):
    """Verify describe()'s nominal_rate_hz reaches the policy as a graded target."""

    monkeypatch.setattr(
        pipeline,
        "discover_adapters",
        lambda: _discovery_of(_StubDirectoryAdapter(nominal_rate_hz=100.0)),
    )

    report = pipeline.run(UPath(tmp_path), policy=load_default_policy())

    [episode] = report.episodes
    [stream] = episode.streams
    reason = stream.metrics["effective_hz"].evidence.get("ungraded_reason", "")
    assert "declared under limits" not in reason


def test_a_describe_that_raises_does_not_lose_the_dataset(tmp_path, monkeypatch):
    """Verify a broken describe() still lets the episodes underneath it grade."""

    monkeypatch.setattr(
        pipeline,
        "discover_adapters",
        lambda: _discovery_of(_StubDirectoryAdapter(describe_raises=True)),
    )

    report = pipeline.run(UPath(tmp_path), policy=load_default_policy())

    assert len(report.episodes) == 1


def test_with_declared_limits_reads_only_what_the_policys_own_target_source_names():
    """Verify the fill is entirely policy-driven: no metric name lives in pipeline.py.

    A metric with no `target_source` is left untouched; one whose
    `target_source` names an unset `DatasetInfo` attribute is skipped
    rather than filled with `None`; a policy file that already declared
    the limit keeps its own value.
    """

    policy = Policy(
        schema_version=1,
        metrics={
            "timing.rate_check": MetricPolicy(
                mode=ScoreMode.ABS_DEV,
                target="nominal_hz",
                target_source="nominal_rate_hz",
            ),
            "timing.unset_source": MetricPolicy(
                mode=ScoreMode.ABS_DEV,
                target="episode_count",
                target_source="episode_count",
            ),
            "timing.no_source": MetricPolicy(),
            "timing.already_declared": MetricPolicy(
                mode=ScoreMode.ABS_DEV,
                target="robot_hz",
                target_source="nominal_rate_hz",
                limits={"robot_hz": 999.0},
            ),
        },
        letters={"A": 90.0, "B": 80.0, "C": 70.0, "D": 60.0},
    )
    info = DatasetInfo(
        adapter="stub", path=UPath("."), nominal_rate_hz=30.0, episode_count=None
    )

    filled = with_declared_limits(policy, info)

    assert filled.metrics["timing.rate_check"].limits == {"nominal_hz": 30.0}
    assert filled.metrics["timing.unset_source"].limits == {}
    assert filled.metrics["timing.no_source"].limits == {}
    assert filled.metrics["timing.already_declared"].limits == {"robot_hz": 999.0}


def test_the_report_forwards_what_the_adapter_declared():
    """Verify describe()'s declaration reaches the Report, one entry per path read."""

    report = kalanos.grade(LEROBOT_FIXTURE)

    [info] = report.datasets
    assert info.adapter == "lerobot_v3"
    assert info.episode_count == len(report.episodes)
    assert info.robot_type is not None


@pytest.mark.parametrize("simulator", [None, "robosuite"])
@pytest.mark.parametrize(
    ("vision", "expected_with_simulator", "expected_without"),
    [
        (None, True, False),
        (VisionSpec(), True, False),
        (VisionSpec(footage="auto"), True, False),
        (VisionSpec(footage="real"), False, False),
        (VisionSpec(footage="simulated"), True, True),
    ],
)
def test_footage_is_simulated_by_setting_then_card(
    vision, expected_with_simulator, expected_without, simulator
):
    """`auto` follows the card; `real` and `simulated` override it."""

    info = DatasetInfo(adapter="test", path=UPath("."), simulator=simulator)

    expected = expected_with_simulator if simulator else expected_without
    assert pipeline._simulated(vision, info) is expected


def test_a_card_tagged_dataset_reports_its_simulator(tmp_path):
    """The card's simulator reaches `Report.datasets`."""

    root = tmp_path / "tagged"
    shutil.copytree(str(LEROBOT_FIXTURE), root)
    (root / "README.md").write_text("---\ntags:\n- robosuite\n---\n")

    [info] = kalanos.grade(root).datasets

    assert info.simulator == "robosuite"


def test_a_repeated_label_warns_once_per_feature(tmp_path):
    """Verify two datasets repeating the same name in the same feature warn once."""

    for name in ("first", "second"):
        with_repeated_gripper(LEROBOT_V2_1_FIXTURE, tmp_path / name)

    report = kalanos.grade(UPath(tmp_path))

    assert len(report.datasets) == 2
    assert [
        w.message
        for w in report.dataset_warnings
        if w.code == "duplicate_channel_label"
    ] == [
        'observation.state uses "gripper" at indices 4 and 5. '
        "Both were checked separately; their meanings were not inferred."
    ]


@pytest.mark.parametrize(
    ("data_only", "tail"),
    [
        ([], ""),
        (_DATA_ONLY[1:2], " Episode 1 has 823 rows but no index entry."),
        (
            _DATA_ONLY[:2],
            " Episodes 1 (823 rows) and 4 (810 rows) have no index entry.",
        ),
        (
            _DATA_ONLY[:3],
            " Episodes 1 (823 rows), 4 (810 rows) and 7 (1 row) have no index entry.",
        ),
        (
            _DATA_ONLY,
            " Episodes 1 (823 rows), 3 (790 rows), 4 (810 rows) +2 more"
            " have no index entry.",
        ),
        ([("ds/episode_000001", None)], " Episode 1 has no index entry."),
        (
            [("ds/tail", 3), ("ds/episode_000002", None)],
            " Episodes 2 and ds/tail (3 rows) have no index entry.",
        ),
    ],
)
def test_the_inventory_mismatch_message_names_up_to_three_data_only_episodes(
    data_only, tail
):
    """Verify the message's counts, then its data-only episodes in number order."""

    message = pipeline._inventory_mismatch_message(UPath("ds"), 0, 1, 2, data_only)

    counts = "0 declared, 1 indexed, 2 found in frame data."
    assert message == f"ds: Inventory mismatch: {counts}{tail}"


def test_a_camera_message_without_undeclared_cameras_names_one_set():
    """Verify the camera message names one set when the index names no other."""

    check = CameraIndexCheck(unindexed=["observation.images.up"], undeclared=[])

    message = pipeline._camera_mismatch_message(UPath("ds"), check)

    assert message == (
        "ds: info.json declares cameras the episode index has no columns for: "
        "observation.images.up. They were not graded as video."
    )


@pytest.mark.parametrize(
    ("undeclared", "tail"),
    [
        ([], ". They were not graded as video."),
        (
            ["observation.images.cam1"],
            "; videos/ has folders for cameras info.json does not declare: "
            "observation.images.cam1. Neither set was graded as video, "
            "and no camera was matched to another.",
        ),
    ],
)
def test_a_camera_message_for_video_folders_names_the_folders(undeclared, tail):
    """Verify the camera message names videos/ when folders were compared."""

    check = CameraIndexCheck(
        unindexed=["observation.images.up"],
        undeclared=undeclared,
        source="video_folders",
    )

    message = pipeline._camera_mismatch_message(UPath("ds"), check)

    assert message == (
        "ds: info.json declares cameras videos/ has no folder for: "
        f"observation.images.up{tail}"
    )
