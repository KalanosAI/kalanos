"""Verifies source order, clock evidence and native tick precision."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import json
import shutil
from pathlib import Path

# External
import h5py
import polars as pl
import pytest
from mcap.writer import CompressionType
from mcap_ros2.writer import Writer
from pydantic import ValidationError
from upath import UPath

# Internal
from kalanos.analysis.adapters.csv import CsvAdapter
from kalanos.analysis.adapters.hdf5 import Hdf5Adapter
from kalanos.analysis.adapters.lerobot.v2 import LeRobotV2Adapter
from kalanos.analysis.adapters.lerobot.v3 import LeRobotV3Adapter
from kalanos.analysis.adapters.mcap.adapter import McapAdapter
from kalanos.analysis.clocks import find_sample_gaps, samples
from kalanos.analysis.execution import use_tier
from kalanos.analysis.metrics.registry import run_stream_metrics
from kalanos.analysis.metrics.timing import _usual_interval, sample_gaps
from kalanos.analysis.models.domain import (
    Clock,
    ClockInfo,
    ClockOrigin,
    Kind,
    OriginEvidence,
    SourceOrder,
    Stream,
    TimestampDtype,
)
from kalanos.analysis.models.metrics import MetricStatus, StreamContext
from kalanos.analysis.models.provenance import ExecutionTier
from kalanos.analysis.models.report import Report
from kalanos.api import grade
from kalanos.assets.policy import load_default_policy
from kalanos.benchmark import benchmark_dataset
from kalanos.testing import stream_context


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

FIXTURES = Path(__file__).parent / "fixtures"
ACQUISITION = ("effective_hz", "dt_jitter_ms", "drop_rate")

_STAMPED = """std_msgs/Header header
float64 value
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
"""


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def signal(
    values,
    *,
    origin=ClockOrigin.UNKNOWN,
    evidence=OriginEvidence.NONE,
    native=None,
    native_unit="s",
    order=None,
    regular=True,
):
    return Stream(
        taxonomy_type="unmapped.test",
        kind=Kind.SERIES,
        timestamps=pl.Series(values, dtype=pl.Float64),
        native_timestamps=native,
        clock_info=ClockInfo(
            origin=origin, origin_evidence=evidence, native_unit=native_unit
        ),
        source_order=order or SourceOrder(),
        timestamp_dtype=TimestampDtype.FLOAT64,
        source_path=UPath("clock.csv"),
        is_regular=regular,
    )


def metrics(stream):
    return run_stream_metrics(
        StreamContext(stream=stream, is_regular=stream.is_regular)
    )


def grid(hz, n, missing=()):
    """`n` times at `hz` Hz, without the rows in `missing`."""

    dropped = set(missing)
    return [i / hz for i in range(n) if i not in dropped]


def gap_result(values, *, regular=True, nominal_rate_hz=None, **clock):
    """`sample_gaps` on one stream of times."""

    return sample_gaps(
        stream_context(
            signal(values, regular=regular, **clock),
            is_regular=regular,
            nominal_rate_hz=nominal_rate_hz,
        )
    )


def severity(result):
    """The status the shipped bands give a `sample_gaps` result."""

    band = load_default_policy().metrics["timing.sample_gaps"].thresholds["default"]
    if result.value <= band.good:
        return MetricStatus.GOOD
    return MetricStatus.CRITICAL if result.value >= band.bad else MetricStatus.WARNING


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


@pytest.mark.parametrize("origin", list(ClockOrigin))
def test_non_capture_origins_never_certify_acquisition_even_with_producer_evidence(
    origin,
):
    result = metrics(
        signal(
            [i / 50 for i in range(10)], origin=origin, evidence=OriginEvidence.PRODUCER
        )
    )
    for key in ACQUISITION:
        assert (result[key].value is not None) == (origin == ClockOrigin.CAPTURE)
    assert result["recorded_hz"].value == pytest.approx(50)
    assert result["recorded_hz"].evidence["measurement_scope"] == "recorded_timeline"


@pytest.mark.parametrize(
    "evidence", [OriginEvidence.NONE, OriginEvidence.INFERRED, OriginEvidence.ADAPTER]
)
def test_capture_label_requires_producer_evidence(evidence):
    result = metrics(
        signal(
            [0, 0.02, 0.041, 0.06, 0.081], origin=ClockOrigin.CAPTURE, evidence=evidence
        )
    )
    for key in ACQUISITION:
        assert result[key].status == MetricStatus.NOT_APPLICABLE
        assert "producer" in result[key].evidence["reason"]


def test_declared_uniform_capture_clock_is_measurable_without_generation_heuristic():
    result = metrics(
        signal(
            [0, 0.125, 0.25, 0.375, 0.5],
            origin=ClockOrigin.CAPTURE,
            evidence=OriginEvidence.PRODUCER,
        )
    )
    assert result["effective_hz"].value == 8
    assert result["dt_jitter_ms"].value == 0
    assert result["drop_rate"].value == 0


def test_unknown_jitter_is_not_promoted_to_capture():
    result = metrics(signal([0, 0.0201, 0.04, 0.0601, 0.08]))
    assert result["dt_jitter_ms"].value is None
    spread = result["recorded_dt_spread_ms"].value
    assert spread is not None and spread > 0


def test_generated_gap_is_visible_without_acquisition_claim():
    result = metrics(
        signal(
            [0, 0.02, 0.04, 0.08, 0.1],
            origin=ClockOrigin.GENERATED,
            evidence=OriginEvidence.ADAPTER,
        )
    )
    assert result["recorded_drop_estimate"].value == pytest.approx(1 / 6)
    assert result["recorded_drop_estimate"].evidence["estimate"] is True
    assert all(result[key].value is None for key in ACQUISITION)


@pytest.mark.parametrize("invalid", [None, float("nan"), float("inf"), float("-inf")])
def test_invalid_tick_breaks_adjacency_and_does_not_shift_sample_address(invalid):
    result = metrics(signal([0, invalid, 0.03, 0.02, 0.02]))
    order = result["monotonic_violations"]
    assert order.value == 2
    assert order.evidence["first_sample"] == 3
    assert order.evidence["sample_indices"] == [3, 4]
    assert order.evidence["n_gaps"] == 2
    assert order.evidence["n_invalid_timestamps"] == 1
    assert result["recorded_hz"].value is None
    bridged = metrics(signal([1, invalid, 0]))["monotonic_violations"]
    assert bridged.value is None


def test_native_epoch_nanoseconds_survive_float_rounding_and_unsigned_backwards_step():
    base = 1_700_000_000_000_000_000
    native = pl.Series([base + i for i in (0, 1, 2, 1, 4)], dtype=pl.UInt64)
    stream = signal([float(x) / 1e9 for x in native], native=native, native_unit="ns")
    assert len(set(stream.timestamps.to_list())) == 1  # float64 really lost the ticks
    order = metrics(stream)["monotonic_violations"]
    assert order.evidence["n_repeated"] == 0
    assert order.evidence["n_backwards"] == 1
    assert order.evidence["first_sample"] == 3


def test_native_tick_rate_subtracts_before_conversion():
    base = 1_700_000_000_000_000_000
    ticks = pl.Series([base + i for i in range(5)], dtype=pl.UInt64)
    result = metrics(
        signal(
            [float(x) / 1e9 for x in ticks],
            native=ticks,
            native_unit="ns",
            origin=ClockOrigin.CAPTURE,
            evidence=OriginEvidence.PRODUCER,
        )
    )
    assert result["effective_hz"].value == pytest.approx(1e9)
    assert result["dt_jitter_ms"].value == 0


def test_sorted_view_with_index_map_still_detects_original_backwards_step():
    order = SourceOrder(
        preserved=False, original_index=[0, 2, 1, 3], transform="sorted_by_timestamp"
    )
    result = metrics(signal([0, 1, 2, 3], order=order))["monotonic_violations"]
    assert result.value == 1
    assert result.evidence["first_sample"] == 2


def test_sorted_view_without_index_map_abstains():
    result = metrics(
        signal(
            [0, 1, 2, 3],
            order=SourceOrder(preserved=False, transform="sorted_by_timestamp"),
        )
    )
    assert result["monotonic_violations"].value is None
    assert "source row order" in result["monotonic_violations"].evidence["reason"]


@pytest.mark.parametrize("indices", [[0], [0, 0], [-1, 0]])
def test_bad_row_maps_are_rejected(indices):
    with pytest.raises(ValidationError):
        signal([0, 1], order=SourceOrder(preserved=False, original_index=indices))


def test_native_tick_lengths_are_checked():
    with pytest.raises(ValidationError):
        signal([0, 1], native=pl.Series([0]))


def test_legacy_capture_label_does_not_manufacture_producer_evidence():
    stream = Stream(
        taxonomy_type="unmapped.test",
        kind=Kind.SERIES,
        timestamps=pl.Series([0, 1]),
        clock=Clock.CAPTURE,
        timestamp_dtype=TimestampDtype.FLOAT64,
        source_path=UPath("legacy.csv"),
    )
    assert stream.clock_info is not None
    assert stream.clock_info.origin_evidence == OriginEvidence.INFERRED
    assert not stream.clock_info.certifies_acquisition


def test_explicit_clock_info_controls_compatibility_label():
    stream = signal(
        [0, 1], origin=ClockOrigin.PUBLISH, evidence=OriginEvidence.PRODUCER
    )
    assert stream.clock == Clock.LOG


@pytest.mark.parametrize(
    "version,adapter",
    [("lerobot_v2_0_tiny", LeRobotV2Adapter), ("lerobot_v3_tiny", LeRobotV3Adapter)],
)
@pytest.mark.parametrize("tier", [ExecutionTier.STANDARD, ExecutionTier.METADATA])
def test_lerobot_keeps_bad_recorded_order_and_payload_alignment(
    tmp_path, version, adapter, tier
):
    root = tmp_path / version
    shutil.copytree(FIXTURES / version, root)
    path = sorted((root / "data").rglob("*.parquet"))[0]
    frame = pl.read_parquet(path)
    indices = list(range(frame.height))
    indices[2], indices[3] = indices[3], indices[2]
    frame = frame[indices]
    frame.write_parquet(path)
    expected = frame.filter(pl.col("episode_index") == 0)
    with use_tier(tier):
        episode = next(adapter().episodes(UPath(root)))
    stream = next(s for s in episode.streams if s.source_field == "observation.state")
    assert (
        stream.timestamps.to_list() == expected["timestamp"].cast(pl.Float64).to_list()
    )
    assert stream.native_timestamps.dtype == expected["timestamp"].dtype
    assert stream.clock_info.origin == ClockOrigin.GENERATED
    assert stream.clock_info.origin_evidence == OriginEvidence.INFERRED
    assert stream.source_order.preserved
    assert metrics(stream)["monotonic_violations"].evidence["first_sample"] == 3
    if tier == ExecutionTier.STANDARD:
        assert stream.payload.frame[stream.channels[0].name].to_list() == [
            row[0] for row in expected["observation.state"].to_list()
        ]
    else:
        assert stream.payload is None
    video = next(s for s in episode.streams if s.kind == Kind.VIDEO)
    assert video.clock_info.source_field == "timestamp"  # no pretend decoded PTS


def test_csv_preserves_source_row_order_and_native_ticks(tmp_path):
    path = tmp_path / "recording.csv"
    pl.DataFrame(
        {
            "time_s": [0.0, 0.02, 0.04, 0.03, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18],
            "position": [10 + i for i in range(10)],
        }
    ).write_csv(path)
    [episode] = list(CsvAdapter().episodes(UPath(path)))
    [stream] = episode.streams
    assert stream.timestamps[3] == 0.03
    assert stream.payload.frame["position"][3] == 13
    assert stream.source_order.original_index == list(range(10))
    assert metrics(stream)["monotonic_violations"].value == 1
    assert not stream.clock_info.certifies_acquisition


@pytest.mark.parametrize("recorded", [True, False])
def test_hdf5_distinguishes_adapter_generation_from_recorded_clock(tmp_path, recorded):
    path = tmp_path / "episode.hdf5"
    with h5py.File(path, "w") as f:
        f.create_dataset("qpos", data=[[i] for i in range(10)])
        f.attrs["fps"] = 50
        if recorded:
            f.create_dataset(
                "timestamps",
                data=[0.2, 0.18, 0.16, 0.14, 0.12, 0.10, 0.08, 0.06, 0.04, 0.02],
            )
    [episode] = list(Hdf5Adapter().episodes(UPath(path)))
    stream = episode.streams[0]
    if recorded:
        assert stream.clock_info.origin == ClockOrigin.UNKNOWN
        assert stream.clock_info.native_unit == "unknown"
        assert metrics(stream)["monotonic_violations"].value == 9
        assert stream.timestamps[0] > stream.timestamps[-1]
    else:
        assert stream.clock_info.origin == ClockOrigin.GENERATED
        assert stream.clock_info.origin_evidence == OriginEvidence.ADAPTER
        assert metrics(stream)["recorded_hz"].value == pytest.approx(50)
    assert not stream.clock_info.certifies_acquisition


@pytest.mark.parametrize(
    "mode,origin",
    [
        ("header", ClockOrigin.UNKNOWN),
        ("publish", ClockOrigin.PUBLISH),
        ("log", ClockOrigin.LOG),
    ],
)
def test_mcap_preserves_message_order_and_distinguishes_stamp_semantics(
    tmp_path, mode, origin
):
    path = tmp_path / "source.mcap"
    with path.open("wb") as f:
        writer = Writer(f, compression=CompressionType.NONE)
        schema = writer.register_msgdef("test_msgs/msg/Stamped", _STAMPED)
        for i, ns in enumerate(
            [1_000_000_000, 1_020_000_000, 1_010_000_000, 1_030_000_000, 1_040_000_000]
        ):
            writer.write_message(
                "/recording",
                schema,
                {
                    "header": {
                        "stamp": {
                            "sec": ns // 1_000_000_000 if mode == "header" else 0,
                            "nanosec": ns % 1_000_000_000 if mode == "header" else 0,
                        },
                        "frame_id": "",
                    },
                    "value": float(i),
                },
                log_time=ns,
                publish_time=ns + 100 if mode == "publish" else ns,
            )
        writer.finish()
    [episode] = list(McapAdapter().episodes(UPath(path)))
    [stream] = episode.streams
    assert stream.clock_info.origin == origin
    assert stream.clock_info.epoch is None
    assert stream.payload.frame["value"].to_list() == list(range(5))
    assert metrics(stream)["monotonic_violations"].evidence["first_sample"] == 2
    assert all(metrics(stream)[key].value is None for key in ACQUISITION)
    assert stream.native_timestamps[2] < stream.native_timestamps[1]


@pytest.mark.parametrize("tier", [ExecutionTier.STANDARD, ExecutionTier.METADATA])
def test_report_round_trip_retains_clock_evidence_and_benchmark_agrees(tier):
    root = FIXTURES / "lerobot_v3_tiny"
    report = grade(root, tier=tier)
    restored = Report.model_validate_json(report.model_dump_json())
    for episode in restored.episodes:
        for stream in episode.streams:
            assert stream.clock_info is not None
            assert stream.clock_info.origin == ClockOrigin.GENERATED
            assert stream.clock_info.origin_evidence == OriginEvidence.INFERRED
            assert stream.source_order.preserved
            assert all(stream.metrics[key].value is None for key in ACQUISITION)
    bench = benchmark_dataset(str(root), sample=0, tier=tier)
    assert report.run is not None
    assert report.run.binding == bench.configuration["binding"]
    assert report.scope == bench.scope
    # The JSON records provenance without duplicating entire native arrays.
    assert (
        "native_timestamps"
        not in json.loads(report.model_dump_json())["episodes"][0]["streams"][0]
    )


@pytest.mark.parametrize("operation", ["drop", "repeat", "jitter", "drift"])
def test_injectors_update_native_clock_state_without_promoting_generated_time(
    operation,
):
    from kalanos.analysis.models.domain import Channel, FramePayload
    from kalanos.testing.injectors import (
        drop_samples,
        jitter_clock,
        repeat_timestamps,
        stretch_clock,
    )

    stream = signal(
        [i / 100 for i in range(100)],
        origin=ClockOrigin.GENERATED,
        evidence=OriginEvidence.ADAPTER,
        native=pl.Series([i * 10_000_000 for i in range(100)]),
        native_unit="ns",
    )
    stream = stream.model_copy(
        update={
            "payload": FramePayload(frame=pl.DataFrame({"x": list(range(100))})),
            "channels": [Channel(name="x")],
        }
    )
    changed = {
        "drop": lambda: drop_samples(stream, start=30, count=10),
        "repeat": lambda: repeat_timestamps(stream, start=30, count=3),
        "jitter": lambda: jitter_clock(stream),
        "drift": lambda: stretch_clock(stream),
    }[operation]()
    # Revalidate lengths: a stale native array must never silently mask injection.
    changed = Stream.model_validate(
        {**changed.model_dump(), "payload": changed.payload}
    )
    result = metrics(changed)
    assert all(result[key].value is None for key in ACQUISITION)
    assert changed.clock_info is not None
    assert changed.clock_info.origin == ClockOrigin.GENERATED
    if operation == "drop":
        drop_estimate = result["recorded_drop_estimate"].value
        assert drop_estimate is not None and drop_estimate > 0.09
        assert changed.native_timestamps is not None
        assert len(changed.native_timestamps) == 90
    elif operation == "repeat":
        assert result["monotonic_violations"].value == 3
    elif operation == "jitter":
        spread = result["recorded_dt_spread_ms"].value
        assert spread is not None and spread > 0
    else:
        hz = result["recorded_hz"].value
        assert hz is not None and hz < 100
    assert stream.native_timestamps is not None and len(stream.native_timestamps) == 100


def test_unknown_time_units_abstain_from_seconds_but_still_check_order():
    result = metrics(signal([0, 2, 1, 3, 4], native_unit="unknown"))
    assert result["recorded_hz"].value is None
    assert result["monotonic_violations"].value == 1


@pytest.mark.parametrize("invalid", [None, float("nan"), float("inf")])
def test_lerobot_invalid_timestamp_is_retained_for_audit(tmp_path, invalid):
    root = tmp_path / "recording"
    shutil.copytree(FIXTURES / "lerobot_v3_tiny", root)
    path = root / "data/chunk-000/file-000.parquet"
    frame = pl.read_parquet(path)
    ticks = frame["timestamp"].to_list()
    ticks[2] = invalid
    frame.with_columns(pl.Series("timestamp", ticks, dtype=pl.Float32)).write_parquet(
        path
    )
    report = grade(root)
    stream = report.episodes[0].streams[0]
    result = stream.metrics["monotonic_violations"]
    assert result.evidence["n_invalid_timestamps"] == 1
    assert result.evidence["first_invalid_sample"] == 2
    assert stream.metrics["recorded_hz"].value is None
    assert stream.clock_info is not None
    assert stream.clock_info.origin == ClockOrigin.UNKNOWN


def test_hdf5_nonfinite_named_ticks_are_not_replaced_with_a_generated_grid(tmp_path):
    path = tmp_path / "invalid.hdf5"
    with h5py.File(path, "w") as f:
        f.create_dataset("qpos", data=[[i] for i in range(5)])
        f.create_dataset("timestamps", data=[0.0, 0.02, float("nan"), 0.06, 0.08])
    [episode] = list(Hdf5Adapter().episodes(UPath(path)))
    stream = episode.streams[0]
    assert stream.clock_info.origin == ClockOrigin.UNKNOWN
    result = metrics(stream)["monotonic_violations"]
    assert result.evidence["n_invalid_timestamps"] == 1
    assert result.evidence["n_gaps"] == 2


def test_unknown_native_units_still_preserve_exact_integer_order():
    base = 1_700_000_000_000_000_000
    native = pl.Series([base, base + 1, base + 2, base + 1], dtype=pl.UInt64)
    stream = signal([float(v) for v in native], native=native, native_unit="unknown")
    result = metrics(stream)
    assert result["monotonic_violations"].evidence["n_backwards"] == 1
    assert result["monotonic_violations"].evidence["n_repeated"] == 0
    assert result["recorded_hz"].value is None


def test_a_legacy_reconstructed_clock_migrates_as_inferred_generation():
    info = ClockInfo.from_legacy(Clock.RECONSTRUCTED)
    assert info.origin == ClockOrigin.GENERATED
    assert info.origin_evidence == OriginEvidence.INFERRED
    assert not info.certifies_acquisition
    assert ClockInfo(
        origin=ClockOrigin.CAPTURE, origin_evidence=OriginEvidence.PRODUCER
    ).certifies_acquisition
    assert not ClockInfo(
        origin=ClockOrigin.CAPTURE, origin_evidence=OriginEvidence.INFERRED
    ).certifies_acquisition


def test_publication_and_log_origins_are_distinct_and_never_capture():
    assert ClockOrigin.PUBLISH.compatibility_clock == Clock.LOG
    assert ClockOrigin.PRESENTATION.compatibility_clock == Clock.UNKNOWN
    assert ClockOrigin.GENERATED.compatibility_clock == Clock.RECONSTRUCTED


def test_a_one_second_gap_is_critical_and_says_what_is_missing():
    result = gap_result(grid(30, 180, range(60, 90)))

    assert severity(result) == MetricStatus.CRITICAL
    assert result.evidence["missing_samples"] == 30
    assert result.evidence["observed_samples"] == 150
    assert result.evidence["expected_samples"] == 180
    assert result.evidence["missing_share"] == pytest.approx(1 / 6)
    assert result.evidence["longest_gap_s"] == pytest.approx(31 / 30, abs=1e-6)
    [gap] = result.evidence["gaps"]
    assert gap["start_s"] == pytest.approx(59 / 30, abs=1e-6)
    assert gap["end_s"] == 3.0
    assert gap["missing_from_s"] == 2.0
    assert gap["missing_to_s"] == pytest.approx(89 / 30, abs=1e-6)
    assert gap["end_row"] == 60
    assert result.evidence["runs_s"] == [[gap["start_s"], gap["end_s"]]]


@pytest.mark.parametrize("dtype", [pl.Float64, pl.Float32])
def test_three_missing_samples_at_30_hz_reach_the_limit_despite_rounding(dtype):
    values = pl.Series(grid(30, 180, range(72, 75)), dtype=dtype).to_list()

    result = gap_result(values)

    assert result.evidence["missing_samples"] == 3
    assert severity(result) == MetricStatus.CRITICAL


@pytest.mark.parametrize(
    "values",
    [
        grid(30, 180, [72]),
        grid(200, 400, range(100, 105)),
        grid(10, 20, [10]),
        grid(30, 1800, range(60, 1800, 120)),
    ],
    ids=[
        "one missing at 30 Hz",
        "five missing in 25 ms",
        "over 5% but one missing",
        "fifteen missing over 60 s",
    ],
)
def test_smaller_losses_only_warn(values):
    assert severity(gap_result(values)) == MetricStatus.WARNING


def test_repeated_small_gaps_within_ten_seconds_are_critical():
    result = gap_result(grid(30, 1800, range(600, 900, 20)))

    assert severity(result) == MetricStatus.CRITICAL
    assert all(gap["n_missing"] == 1 for gap in result.evidence["gaps"])
    assert result.evidence["worst_window"]["n_missing"] == 15
    assert result.evidence["worst_window"]["missing_share"] == pytest.approx(0.05)


def test_the_same_gap_reads_the_same_in_a_short_and_a_long_recording():
    short, long = (gap_result(grid(10, n, range(40, 50))) for n in (100, 600))

    assert severity(short) == severity(long) == MetricStatus.CRITICAL
    assert short.evidence["gaps"] == long.evidence["gaps"]
    assert short.evidence["gaps"][0]["gap_s"] == 1.1


def test_a_one_second_gap_is_critical_with_fewer_than_three_missing():
    result = gap_result(grid(1.5, 60, [30]))

    assert result.evidence["missing_samples"] == 1
    assert severity(result) == MetricStatus.CRITICAL


def test_late_samples_are_not_missing():
    values = grid(30, 180)
    # Rows 60-71 wait out a 0.4 s stall, then arrive 1 ms apart.
    for offset, row in enumerate(range(60, 72)):
        values[row] = values[71] + (offset - 11) * 0.001

    result = gap_result(values)

    assert max(b - a for a, b in zip(values, values[1:], strict=False)) > 0.35
    assert result.value == 0
    assert "gaps" not in result.evidence


@pytest.mark.parametrize("speed", [2, 3])
def test_a_faster_stretch_does_not_hide_a_loss(speed):
    """A second is lost, then enough fast samples follow to make up the count."""

    before = grid(30, 90)
    n_fast = 30 * speed // (speed - 1) + 1
    after = [4 + i / (30 * speed) for i in range(n_fast)]
    steady = [after[-1] + i / 30 for i in range(1, 200)]

    result = gap_result(before + after + steady)

    assert severity(result) == MetricStatus.CRITICAL
    assert result.evidence["missing_samples"] == 30


def test_a_stall_that_loses_samples_counts_only_those():
    values = grid(30, 180, range(60, 66))
    # The six samples after the lost ones arrive in a burst.
    for offset, row in enumerate(range(60, 66)):
        values[row] = values[65] + (offset - 5) * 0.001

    [gap] = find_sample_gaps(samples(signal(values))).gaps

    assert gap.n_missing == 6
    assert gap.end_row == 60


@pytest.mark.parametrize("step", [-0.4, None], ids=["backwards", "repeated"])
def test_a_wrong_stamp_loses_no_sample(step):
    values = grid(30, 180)
    values[90] = values[89] if step is None else values[90] + step

    result = gap_result(values)

    assert result.value == 0
    assert result.evidence["missing_samples"] == 0


def test_an_unsteady_stream_needs_a_declared_rate():
    values = grid(30, 300, range(4, 300, 5))

    unknown = gap_result(values, regular=False)
    declared = gap_result(values, regular=False, nominal_rate_hz=30)

    assert unknown.status == MetricStatus.NOT_APPLICABLE
    assert "no steady sampling rate" in unknown.evidence["reason"]
    assert severity(declared) == MetricStatus.CRITICAL
    assert declared.evidence["declared_rate_hz"] == 30


def test_a_declared_rate_the_samples_do_not_keep_is_not_used():
    result = gap_result(grid(15, 100), regular=False, nominal_rate_hz=30)

    assert result.status == MetricStatus.NOT_APPLICABLE
    assert "declared 30 Hz" in result.evidence["reason"]


def test_a_steady_stream_at_half_its_declared_rate_has_no_gap():
    assert gap_result(grid(15, 100), nominal_rate_hz=30).value == 0


@pytest.mark.parametrize("hz", [30, 60, 120])
def test_the_recorded_rate_survives_timestamps_rounded_to_a_millisecond(hz):
    """The samples lost between rows 200 and 260 don't move it either."""

    rounded = [round(t, 3) for t in grid(hz, 600, range(200, 260))]

    result = metrics(signal(rounded))["recorded_hz"]

    assert result.value == pytest.approx(hz, rel=1e-3)
    assert result.evidence["median_gap_s"] == pytest.approx(round(1 / hz, 3))


@pytest.mark.parametrize("hz", [10, 20])
def test_a_clean_stream_has_no_gap(hz):
    result = gap_result(grid(hz, 200))

    assert result.value == 0
    assert result.evidence["missing_share"] == 0
    assert "runs_s" not in result.evidence


@pytest.mark.parametrize(
    ("values", "clock", "reason"),
    [
        ([0, 1, None, 3, 4, 5], {}, "invalid timestamps"),
        ([0, 1, 2, 3], {}, "fewer than five"),
        ([0, 0, 0, 0, 1], {}, "median interval"),
        ([0, 1, 2, 3, 4], {"native_unit": "unknown"}, "units are unknown"),
        (
            [0, 1, 2, 3, 4],
            {"order": SourceOrder(preserved=False)},
            "source row order",
        ),
    ],
)
def test_gaps_are_not_counted_without_usable_times(values, clock, reason):
    result = gap_result(values, **clock)

    assert result.status == MetricStatus.NOT_APPLICABLE
    assert reason in result.evidence["reason"]


def test_gap_times_start_at_the_first_source_row_of_a_sorted_view():
    recorded = grid(10, 100, range(40, 50))
    # The second row is stamped before the first, so a sorted view swaps them.
    recorded[1] = -0.05
    view = sorted(range(len(recorded)), key=recorded.__getitem__)
    order = SourceOrder(
        preserved=False, original_index=view, transform="sorted_by_timestamp"
    )

    sorted_view = gap_result([recorded[row] for row in view], order=order)

    assert sorted_view.evidence["gaps"] == gap_result(recorded).evidence["gaps"]


def test_the_worst_window_stays_inside_a_short_recording():
    window = gap_result(grid(30, 180, range(60, 90))).evidence["worst_window"]

    assert window["start_s"] == 0
    assert window["end_s"] == pytest.approx(179 / 30, abs=1e-6)
    assert window["n_missing"] == 30


def test_the_worst_window_counts_no_more_than_it_holds():
    """A 60 s outage fills the 10 s window that ends with it."""

    window = gap_result(grid(10, 1200, range(100, 700))).evidence["worst_window"]

    assert window["n_missing"] == 100
    assert window["missing_share"] == 1


def test_an_uneven_device_is_not_judged_by_the_steady_ones_in_its_file(tmp_path):
    """A tabular file's regularity pools every device, so each needs its own."""

    rows = [(i / 10, f"arm{arm}", i) for arm in range(6) for i in range(200)]
    rows += [(i * i / 500, "event", i) for i in range(100)]
    path = tmp_path / "recording.csv"
    pl.DataFrame(rows, schema=["time_s", "device_id", "position"], orient="row").sort(
        "time_s", maintain_order=True
    ).write_csv(path)

    report = grade(path)

    [episode] = report.episodes
    results = {s.instance: s.metrics["sample_gaps"] for s in episode.streams}
    assert results["event"].status is MetricStatus.NOT_APPLICABLE
    assert "no steady sampling rate" in results["event"].evidence["reason"]
    assert results["arm0"].value == 0


def test_the_usual_interval_is_the_median_when_no_interval_is_close_to_it():
    assert _usual_interval([0.1, 0.3], 0.2) == 0.2
    assert _usual_interval([0.1, 0.1, 0.3], 0.1) == pytest.approx(0.1)


def test_a_device_with_two_unlike_intervals_grades_with_its_file(tmp_path):
    """The steady devices of a file make a 3-row one pass for regular too."""

    rows = [(i / 10, f"arm{arm}", float(i)) for arm in range(5) for i in range(100)]
    rows += [(t, "short", t) for t in (0.0, 0.1, 0.4)]
    path = tmp_path / "recording.csv"
    pl.DataFrame(rows, schema=["time_s", "device_id", "position"], orient="row").sort(
        "time_s", maintain_order=True
    ).write_csv(path)

    report = grade(path)

    assert report.operational_errors == []
    [episode] = report.episodes
    results = {s.instance: s.metrics["recorded_hz"] for s in episode.streams}
    assert results["short"].value == pytest.approx(5)


@pytest.mark.parametrize("gap_s", [0.16, 0.2, 0.24])
def test_streams_recording_during_a_gap_of_one_sample_are_named(gap_s):
    """A gap under two intervals still gives an ordered range to search."""

    def on_clock(values, name):
        stream = signal(values)
        assert stream.clock_info is not None
        clock = stream.clock_info.model_copy(update={"domain": "bag"})
        return stream.model_copy(update={"clock_info": clock, "source_field": name})

    before = grid(10, 50)
    late = on_clock(before + [4.9 + gap_s + i / 10 for i in range(50)], "/late")
    other = on_clock(grid(10, 100), "/other")

    evidence = sample_gaps(stream_context(late, episode_streams=[late, other])).evidence

    [gap] = evidence["gaps"]
    assert gap["start_s"] < gap["missing_from_s"] <= gap["missing_to_s"] < gap["end_s"]
    assert evidence["recording_during_longest_gap"] == ["/other"]


def test_many_gaps_are_listed_up_to_a_limit():
    result = gap_result(grid(10, 1300, range(5, 1300, 10)))

    assert result.evidence["n_stretches"] == 130
    assert len(result.evidence["gaps"]) == 100
    assert result.evidence["gaps_truncated"] is True


def test_a_backwards_step_gives_its_times_past_an_invalid_row():
    evidence = metrics(signal([0, None, 2, 3, 2.5, 4, 1]))[
        "monotonic_violations"
    ].evidence

    assert evidence["first_backwards"] == {
        "row": 4,
        "previous_time_s": 3.0,
        "time_s": 2.5,
        "step_s": -0.5,
        "recorder_log_regular": None,
    }


@pytest.mark.parametrize(
    ("values", "native_unit"),
    [([0, 1, 1, 2, 3], "s"), ([0, 2, 1, 3, 4], "unknown")],
    ids=["repeated only", "unknown units"],
)
def test_a_step_without_a_time_in_seconds_is_not_located(values, native_unit):
    result = metrics(signal(values, native_unit=native_unit))["monotonic_violations"]

    assert result.value == 1
    assert "first_backwards" not in result.evidence
