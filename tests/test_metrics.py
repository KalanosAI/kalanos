"""Verifies metrics: the registry, Requires filtering, and the timing family."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
from collections.abc import Sequence

# External
import polars as pl
import pytest
from upath import UPath

# Internal
from kalanos.analysis.metrics.registry import (
    metric,
    run_channel_metrics,
    run_episode_metrics,
    run_stream_metrics,
)
from kalanos.analysis.metrics.results import STATIC_REASON
from kalanos.analysis.models.coverage import Availability
from kalanos.analysis.models.domain import (
    Channel,
    Clock,
    ClockInfo,
    ClockOrigin,
    Episode,
    FramePayload,
    Kind,
    OriginEvidence,
    Stream,
    TimestampDtype,
)
from kalanos.analysis.models.metrics import (
    ChannelContext,
    EpisodeContext,
    Family,
    Level,
    MetricResult,
    MetricStatus,
    Requires,
    StreamContext,
)


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀


# A source path for the stand-in streams below — its content is never read.
_SOURCE_PATH = UPath("test_metrics.csv")

# A 100 Hz clock wandering ±2 ms around its own nominal gap — regular enough
# to pass inference's tolerance band, irregular enough to give dt_jitter_ms
# something to measure.
_JITTERY_CLOCK_GAPS = [0.010, 0.012, 0.008, 0.010]

# A 100 Hz clock that otherwise held, save for three samples missing in a
# row midway through — the "burst" a single dropped-sample counter would
# average away.
_BURST_DROP_TIMESTAMPS = [0.0, 0.01, 0.02, 0.03, 0.07, 0.08, 0.09, 0.10]


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _stream_context(
    timestamps: Sequence[float | None],
    *,
    is_regular: bool = True,
    taxonomy_type: str = "unmapped.tcp_pose_x_mm",
    clock: Clock = Clock.CAPTURE,
    timestamp_dtype: TimestampDtype = TimestampDtype.FLOAT64,
) -> StreamContext:
    """Build a StreamContext from a plain list of timestamps.

    The timing family reads only `timestamps`, `is_regular`, `clock` and
    `timestamp_dtype`, so the underlying stream carries no payload.

    Parameters
    ----------
    timestamps : Sequence[float or None]
        The time column, in seconds, row order preserved. A `None` stands
        in for a row whose timestamp did not resolve.
    is_regular : bool
        The regularity verdict to hand the context, bypassing inference entirely.
    taxonomy_type : str
        The stream's taxonomy type, for tests that check evidence or naming.
    clock : Clock
        The label an adapter would have put on the stream's timebase.
    timestamp_dtype : TimestampDtype
        The float format the stamps are taken to have been stored in.

    Returns
    -------
    StreamContext
        A context ready to hand to a metric function or to `run_stream_metrics`.
    """

    stream = Stream(
        taxonomy_type=taxonomy_type,
        kind=Kind.SERIES,
        timestamps=pl.Series("time_s", timestamps),
        source_path=_SOURCE_PATH,
        clock=clock,
        clock_info=ClockInfo(
            origin=ClockOrigin.CAPTURE, origin_evidence=OriginEvidence.PRODUCER
        )
        if clock == Clock.CAPTURE
        else None,
        timestamp_dtype=timestamp_dtype,
    )
    return StreamContext(stream=stream, is_regular=is_regular)


def _timestamps_from_gaps(gaps: list[float]) -> list[float]:
    """Turn a list of gaps into a cumulative timestamp series starting at zero.

    Parameters
    ----------
    gaps : list[float]
        Consecutive gaps to accumulate.

    Returns
    -------
    list[float]
        `len(gaps) + 1` timestamps, `timestamps[0] == 0.0`.
    """

    timestamps = [0.0]
    for gap in gaps:
        timestamps.append(timestamps[-1] + gap)
    return timestamps


def _episode_stream(taxonomy_type: str) -> Stream:
    """Build a bare Stream of one taxonomy type, for an EpisodeContext's own streams.

    Parameters
    ----------
    taxonomy_type : str
        The stream's taxonomy type.

    Returns
    -------
    Stream
        A minimal stream; its timestamps and payload are never read by the
        taxonomy gate itself.
    """

    return Stream(
        taxonomy_type=taxonomy_type,
        kind=Kind.SERIES,
        timestamps=pl.Series("time_s", [0.0, 1.0]),
        source_path=_SOURCE_PATH,
        timestamp_dtype=TimestampDtype.FLOAT64,
    )


def _float32_frame_number_stamps(frames: int) -> list[float]:
    """Stamp frame i at i / 30 s, stored as float32 the way LeRobot writes it."""

    return (
        pl.Series([index / 30 for index in range(frames)], dtype=pl.Float32)
        .cast(pl.Float64)
        .to_list()
    )


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


def test_effective_hz_matches_the_hand_computed_rate_on_a_jittery_clock():
    """Verify the median-gap rate, not the mean, drives effective_hz.

    Gaps sorted are [0.008, 0.010, 0.010, 0.012]; the median of the two
    middle values is exactly 0.010 s, so the rate is exactly 100 Hz.
    """

    ctx = _stream_context(_timestamps_from_gaps(_JITTERY_CLOCK_GAPS))

    results = run_stream_metrics(ctx)

    assert results["effective_hz"].status == MetricStatus.REPORT_ONLY
    assert results["effective_hz"].value == pytest.approx(100.0)
    assert results["effective_hz"].unit == "Hz"


def test_dt_jitter_ms_matches_the_hand_computed_spread_on_a_jittery_clock():
    """Verify the reported spread is the sample standard deviation, in ms.

    Hand-computed from the same four gaps: mean 0.010 s, sample variance
    8e-6 / 3 s², spread ≈ 1.633 ms.
    """

    ctx = _stream_context(_timestamps_from_gaps(_JITTERY_CLOCK_GAPS))

    results = run_stream_metrics(ctx)

    assert results["dt_jitter_ms"].status == MetricStatus.REPORT_ONLY
    assert results["dt_jitter_ms"].value == pytest.approx(1.633, abs=1e-3)
    assert results["dt_jitter_ms"].unit == "ms"


def test_drop_rate_matches_the_hand_computed_fraction_on_a_burst_drop():
    """Verify a three-sample gap in the middle of an otherwise steady clock.

    Median gap stays 0.01 s despite the burst. Duration is 0.10 s, so the
    expected count is 0.10 / 0.01 + 1 = 11 against 8 observed —
    a drop_rate of 3/11.
    """

    ctx = _stream_context(_BURST_DROP_TIMESTAMPS)

    results = run_stream_metrics(ctx)

    assert results["drop_rate"].status == MetricStatus.REPORT_ONLY
    assert results["drop_rate"].value == pytest.approx(3 / 11)
    assert results["drop_rate"].unit == "fraction"


def test_all_three_timing_metrics_are_not_applicable_on_an_irregular_series():
    """Verify the irregular flag alone gates the whole family, without recomputing it.

    The timestamps here are the jitter fixture again — plausible, evenly
    spaced data — but `is_regular=False` must still turn every one of the
    three away, proving the registry trusts the flag rather than judging
    the gaps for itself.
    """

    ctx = _stream_context(_timestamps_from_gaps(_JITTERY_CLOCK_GAPS), is_regular=False)

    results = run_stream_metrics(ctx)

    for name in ("effective_hz", "dt_jitter_ms", "drop_rate"):
        assert results[name].status == MetricStatus.NOT_APPLICABLE
        assert results[name].value is None
        assert "reason" in results[name].evidence


def test_a_collapsed_clock_returns_not_applicable_rather_than_raising_or_zero():
    """Verify duplicate timestamps fail closed instead of dividing by zero.

    Three identical timestamps carry two zero-length gaps: a genuine clock
    would never do this, so the honest answer is "could not evaluate",
    not a jitter of 0 ms or an unbounded rate.
    """

    ctx = _stream_context([0.0, 0.0, 0.0])

    results = run_stream_metrics(ctx)

    for name in ("effective_hz", "dt_jitter_ms", "drop_rate"):
        assert results[name].status == MetricStatus.NOT_APPLICABLE
        assert results[name].value is None


def test_a_null_timestamp_breaks_adjacency_without_inventing_dropout():
    """A missing timestamp cannot create a measured gap across that row."""
    ctx = _stream_context([0.0, 0.01, None, 0.03, 0.04])
    results = run_stream_metrics(ctx)
    for key in ("effective_hz", "dt_jitter_ms", "drop_rate"):
        assert results[key].value is None
        assert "invalid timestamps" in results[key].evidence["reason"]
    assert results["monotonic_violations"].evidence["n_gaps"] == 2


def test_a_stream_rejects_a_payload_and_timestamps_length_mismatch():
    """Verify the Stream itself refuses a payload that cannot pair up index-for-index.

    `StreamContext` reads `timestamps` and `payload` straight through to the
    stream it wraps rather than holding its own copies, so this invariant is
    checked once, here, rather than a second time on the context.
    """

    payload = FramePayload(frame=pl.DataFrame({"tcp_pose_x_mm": [0.0, 1.0]}))

    with pytest.raises(ValueError, match="Stream must carry one timestamp"):
        Stream(
            taxonomy_type="unmapped.tcp_pose_x_mm",
            kind=Kind.SERIES,
            timestamps=pl.Series("time_s", [0.0, 1.0, 2.0]),
            payload=payload,
            source_path=_SOURCE_PATH,
            timestamp_dtype=TimestampDtype.FLOAT64,
        )


def test_channel_context_rejects_a_values_and_timestamps_length_mismatch():
    """Verify the model itself refuses two series that cannot pair up index-for-index.

    Catching this here means no metric function ever has to guard against
    it — a mismatch would otherwise surface many calls later as a
    `StatisticsError` inside whichever function first zipped the two together.
    """

    stream_ctx = _stream_context([0.0, 1.0])

    with pytest.raises(ValueError, match="ChannelContext must carry one timestamp"):
        ChannelContext(
            channel=Channel(name="tcp_pose_x_mm"),
            values=pl.Series("tcp_pose_x_mm", [0.0, 1.0, 2.0]),
            stream=stream_ctx,
        )


def test_the_registry_declines_a_metric_below_its_min_samples_requirement(monkeypatch):
    """Verify min_samples is enforced by the registry, not by a metric's own code.

    A stub metric with an unreasonably high `min_samples` is registered
    against a temporary copy of the registry, so this test cannot leak a
    fake metric into any other test's `run_stream_metrics` call.
    """

    import kalanos.analysis.metrics.registry as registry

    monkeypatch.setattr(registry, "_REGISTRY", list(registry._REGISTRY))

    @registry.metric(
        level=Level.STREAM,
        family=Family.TIMING,
        requires=Requires(min_samples=1000),
    )
    def _needs_a_thousand_samples(ctx: StreamContext) -> MetricResult:
        raise AssertionError("the registry should never have called this")

    ctx = _stream_context(_timestamps_from_gaps(_JITTERY_CLOCK_GAPS))

    results = run_stream_metrics(ctx)

    result = results["_needs_a_thousand_samples"]
    assert result.status == MetricStatus.NOT_APPLICABLE
    assert "1000" in result.evidence["reason"]


def test_run_channel_metrics_routes_a_channel_level_metric_to_its_own_context(
    monkeypatch,
):
    """Verify the channel runner calls a channel-level metric with a ChannelContext.

    Registers a stub against a temporary copy of the registry, alongside
    whatever channel-level metrics are already built in, so the assertion
    checks that the stub ran rather than pinning the full registered set.
    """

    import kalanos.analysis.metrics.registry as registry

    monkeypatch.setattr(registry, "_REGISTRY", list(registry._REGISTRY))

    @registry.metric(level=Level.CHANNEL, family=Family.INTEGRITY)
    def peak_value(ctx: ChannelContext) -> MetricResult:
        return MetricResult(
            value=max(ctx.values.to_list()), unit=None, status=MetricStatus.REPORT_ONLY
        )

    stream_ctx = _stream_context(_timestamps_from_gaps(_JITTERY_CLOCK_GAPS))
    ctx = ChannelContext(
        channel=Channel(name="tcp_pose_x_mm"),
        values=pl.Series("tcp_pose_x_mm", [0.0, 3.0, 1.0, 2.0, 0.5]),
        stream=stream_ctx,
    )

    results = run_channel_metrics(ctx)

    assert "peak_value" in results
    assert results["peak_value"].value == pytest.approx(3.0)


def test_an_unknown_family_is_refused_at_decoration_time():
    """Verify @metric coerces family, so a typo fails at import rather than at grading.

    A family outside the nine has no weight key in the policy, so a metric
    carrying one would compute a number nothing could ever grade.
    """

    with pytest.raises(ValueError, match="not_a_family"):

        @metric(level=Level.STREAM, family="not_a_family")
        def _wrong_family(ctx: StreamContext) -> MetricResult:
            raise AssertionError("the decorator should never have registered this")


def test_stream_taxonomy_gating_is_any_of(monkeypatch):
    """Verify Requires.taxonomy on a stream metric runs on either declared type.

    A metric wanting one of two proprioceptive types runs on a stream of
    the first; on an unrelated type it comes back not_applicable with a
    reason naming both declared types and the type it actually got.
    """

    import kalanos.analysis.metrics.registry as registry

    monkeypatch.setattr(registry, "_REGISTRY", list(registry._REGISTRY))

    @registry.metric(
        level=Level.STREAM,
        family=Family.MOTION,
        requires=Requires(taxonomy=["proprio.joint_position", "proprio.ee_position"]),
    )
    def _wants_proprio(ctx: StreamContext) -> MetricResult:
        return MetricResult(value=1.0, unit=None, status=MetricStatus.REPORT_ONLY)

    matching = run_stream_metrics(
        _stream_context([0.0, 1.0], taxonomy_type="proprio.joint_position")
    )["_wants_proprio"]
    other = run_stream_metrics(_stream_context([0.0, 1.0], taxonomy_type="extero.rgb"))[
        "_wants_proprio"
    ]

    assert matching.status == MetricStatus.REPORT_ONLY
    assert other.status == MetricStatus.NOT_APPLICABLE
    reason = other.evidence["reason"]
    assert "proprio.joint_position" in reason
    assert "proprio.ee_position" in reason
    assert "extero.rgb" in reason


def test_channel_taxonomy_gating_reads_through_to_its_stream(monkeypatch):
    """Verify a channel-level taxonomy gate reads the channel's stream, not its name.

    `ChannelContext.taxonomy_type` reads through to `self.stream`, so the
    same channel name must gate differently depending only on which
    stream it was built against.
    """

    import kalanos.analysis.metrics.registry as registry

    monkeypatch.setattr(registry, "_REGISTRY", list(registry._REGISTRY))

    @registry.metric(
        level=Level.CHANNEL,
        family=Family.MOTION,
        requires=Requires(taxonomy=["proprio.joint_position"]),
    )
    def _wants_joint_position(ctx: ChannelContext) -> MetricResult:
        return MetricResult(value=1.0, unit=None, status=MetricStatus.REPORT_ONLY)

    def _channel_ctx(taxonomy_type: str) -> ChannelContext:
        return ChannelContext(
            channel=Channel(name="tcp_pose_x_mm"),
            values=pl.Series("tcp_pose_x_mm", [0.0, 1.0]),
            stream=_stream_context([0.0, 1.0], taxonomy_type=taxonomy_type),
        )

    matching = run_channel_metrics(_channel_ctx("proprio.joint_position"))[
        "_wants_joint_position"
    ]
    other = run_channel_metrics(_channel_ctx("extero.rgb"))["_wants_joint_position"]

    assert matching.status == MetricStatus.REPORT_ONLY
    assert other.status == MetricStatus.NOT_APPLICABLE


def test_episode_taxonomy_gating_is_all_of(monkeypatch):
    """Verify Requires.taxonomy on an episode metric needs every declared type present.

    An episode carrying only one of two declared types comes back
    not_applicable naming the missing one, in a shape distinct from the
    stream-level any-of reason; carrying both, the metric runs.
    """

    import kalanos.analysis.metrics.registry as registry

    monkeypatch.setattr(registry, "_REGISTRY", list(registry._REGISTRY))

    @registry.metric(
        level=Level.EPISODE,
        family=Family.CONSISTENCY,
        requires=Requires(taxonomy=["proprio.joint_position", "extero.rgb"]),
    )
    def _compares_two_streams(ctx: EpisodeContext) -> MetricResult:
        return MetricResult(value=1.0, unit=None, status=MetricStatus.REPORT_ONLY)

    one_type = Episode(id="e1", streams=[_episode_stream("proprio.joint_position")])
    both_types = Episode(
        id="e2",
        streams=[
            _episode_stream("proprio.joint_position"),
            _episode_stream("extero.rgb"),
        ],
    )

    missing = run_episode_metrics(EpisodeContext(episode=one_type))[
        "_compares_two_streams"
    ]
    complete = run_episode_metrics(EpisodeContext(episode=both_types))[
        "_compares_two_streams"
    ]

    assert missing.status == MetricStatus.NOT_APPLICABLE
    reason = missing.evidence["reason"]
    assert "extero.rgb" in reason
    assert "carries no" in reason
    assert "needs one of" not in reason
    assert complete.status == MetricStatus.REPORT_ONLY


def test_an_episode_metric_with_min_samples_is_refused_at_decoration_time():
    """Verify min_samples or regular_sampling on an EPISODE metric raises at import.

    An episode has no single sample count or regularity verdict, so an
    episode metric must check anything structural itself, inside the
    function, where the reason can name the stream it applies to.
    """

    with pytest.raises(ValueError, match="_needs_min_samples"):

        @metric(
            level=Level.EPISODE,
            family=Family.CONSISTENCY,
            requires=Requires(min_samples=64),
        )
        def _needs_min_samples(ctx: EpisodeContext) -> MetricResult:
            raise AssertionError("the decorator should never have registered this")


def test_an_episode_metric_receives_the_episode_and_can_reach_its_streams(monkeypatch):
    """Verify an episode metric is handed an EpisodeContext it can query by type.

    Returns a value derived from `streams_of` on both declared types,
    proving the function can reach the actual streams, not just that the
    registry called it.
    """

    import kalanos.analysis.metrics.registry as registry

    monkeypatch.setattr(registry, "_REGISTRY", list(registry._REGISTRY))

    @registry.metric(
        level=Level.EPISODE,
        family=Family.CONSISTENCY,
        requires=Requires(taxonomy=["proprio.joint_position", "extero.rgb"]),
    )
    def _stream_count_gap(ctx: EpisodeContext) -> MetricResult:
        assert isinstance(ctx, EpisodeContext)
        joint = ctx.streams_of("proprio.joint_position")
        rgb = ctx.streams_of("extero.rgb")
        return MetricResult(
            value=float(len(joint) - len(rgb)),
            unit=None,
            status=MetricStatus.REPORT_ONLY,
        )

    episode = Episode(
        id="e1",
        streams=[
            _episode_stream("proprio.joint_position"),
            _episode_stream("proprio.joint_position"),
            _episode_stream("extero.rgb"),
        ],
    )

    result = run_episode_metrics(EpisodeContext(episode=episode))["_stream_count_gap"]

    assert result.value == pytest.approx(1.0)


def test_monotonic_violations_counts_repeated_and_backwards_timestamps():
    """Verify a repeat and a backwards step each count once, in row order.

    Rows 3 and 6 repeat their predecessor (a dropped step); row 8 runs backwards
    (a reordered log). Row order is read as given, never sorted, so the backwards
    step is visible.
    """

    stamps = [0.00, 0.01, 0.02, 0.02, 0.03, 0.04, 0.04, 0.05, 0.045, 0.06]
    result = run_stream_metrics(_stream_context(stamps))["monotonic_violations"]

    assert result.status == MetricStatus.REPORT_ONLY
    assert result.unit == "count"
    assert result.value == 3
    assert result.evidence["n_repeated"] == 2
    assert result.evidence["n_backwards"] == 1
    assert result.evidence["first_sample"] == 3
    assert result.evidence["fraction"] == pytest.approx(3 / 9)


def test_monotonic_violations_counts_a_run_of_k_equal_timestamps_as_k_minus_one():
    """Verify the unit is the adjacent step: three equal stamps in a row count two.

    Each row whose stamp equals its predecessor's is one violation,
    so a run of k equal timestamps counts k - 1 and names every row after the first.
    """

    stamps = [0.0, 0.01, 0.01, 0.01, 0.02]
    result = run_stream_metrics(_stream_context(stamps))["monotonic_violations"]

    assert result.value == 2
    assert result.evidence["n_repeated"] == 2
    assert result.evidence["sample_indices"] == [2, 3]


def test_monotonic_violations_is_zero_on_a_clean_clock():
    """Verify a clock that always moves forward has nothing to report."""

    stamps = [index * 0.01 for index in range(20)]
    result = run_stream_metrics(_stream_context(stamps))["monotonic_violations"]

    assert result.value == 0
    assert result.evidence["first_sample"] is None


def test_monotonic_violations_does_not_apply_to_a_static_stream():
    """Verify stamps that go backwards on a static stream are not counted."""

    ctx = _stream_context([0.0, 0.02, 0.01])
    static = ctx.model_copy(
        update={"stream": ctx.stream.model_copy(update={"is_static": True})}
    )
    result = run_stream_metrics(static)["monotonic_violations"]

    assert result.status == MetricStatus.NOT_APPLICABLE
    assert result.availability == Availability.NOT_APPLICABLE
    assert result.evidence["reason"] == STATIC_REASON


def test_monotonic_violations_still_runs_on_an_irregular_series():
    """Verify it does not need regular sampling, unlike the rest of the family.

    A clock broken badly enough to fail the regularity test is exactly the one
    this metric must still see.
    """

    stamps = [0.0, 0.3, 0.3, 0.31, 1.7, 1.7, 2.9]
    results = run_stream_metrics(_stream_context(stamps, is_regular=False))

    assert results["monotonic_violations"].value == 2
    assert results["drop_rate"].status == MetricStatus.NOT_APPLICABLE


@pytest.mark.parametrize("name", ["effective_hz", "dt_jitter_ms", "drop_rate"])
def test_rate_metrics_report_timing_not_observable_on_an_exactly_even_clock(name):
    """Stamps reconstructed from frame numbers carry no timing to measure.

    A converted LeRobot dataset stamps frame i at i / fps: every gap is equal to
    rounding, so a perfect score would claim timing that was never observed.
    """

    stamps = [index / 30.0 for index in range(60)]
    result = run_stream_metrics(_stream_context(stamps, clock=Clock.UNKNOWN))[name]

    assert result.status == MetricStatus.NOT_APPLICABLE
    assert "explicit producer" in result.evidence["reason"]


@pytest.mark.parametrize("name", ["effective_hz", "dt_jitter_ms", "drop_rate"])
def test_float32_frame_number_stamps_are_not_observable_past_a_minute(name):
    """Past about 32 s at 30 Hz, float32 rounding alone moves gaps by over 0.01%."""

    stamps = _float32_frame_number_stamps(1801)
    context = _stream_context(
        stamps, timestamp_dtype=TimestampDtype.FLOAT32, clock=Clock.UNKNOWN
    )
    result = run_stream_metrics(context)[name]

    assert result.status == MetricStatus.NOT_APPLICABLE
    assert "explicit producer" in result.evidence["reason"]


def test_one_dropped_frame_on_a_float32_reconstructed_clock_is_still_measured():
    """The float32 tolerance stays far below the doubled gap a dropped frame leaves."""

    stamps = _float32_frame_number_stamps(1801)
    del stamps[900]
    context = _stream_context(
        stamps, timestamp_dtype=TimestampDtype.FLOAT32, clock=Clock.UNKNOWN
    )
    result = run_stream_metrics(context)["recorded_drop_estimate"]

    assert result.status != MetricStatus.NOT_APPLICABLE
    assert result.value == pytest.approx(1 / 1801, rel=0.1)


def test_a_reconstructed_clock_label_makes_timing_not_observable():
    """An adapter's label wins even over stamps that would pass as measured."""

    stamps = _timestamps_from_gaps(_JITTERY_CLOCK_GAPS)
    results = run_stream_metrics(_stream_context(stamps, clock=Clock.RECONSTRUCTED))

    for name in ("effective_hz", "dt_jitter_ms", "drop_rate"):
        assert results[name].status == MetricStatus.NOT_APPLICABLE, name
        assert "generated" in results[name].evidence["reason"], name
    assert results["monotonic_violations"].value is not None


@pytest.mark.parametrize(
    "timestamp_dtype", [TimestampDtype.FLOAT64, TimestampDtype.FLOAT32]
)
def test_a_real_clocks_jitter_is_still_measured(timestamp_dtype):
    """A realistic 50 µs wobble on a 20 ms period (0.25%) is a measured clock.

    At 60 s the float32 term is the wider bound, so that case tests it.
    """

    import random

    rng = random.Random(3)
    stamps = sorted(index * 0.02 + rng.gauss(0.0, 5e-5) for index in range(3000))
    if timestamp_dtype is TimestampDtype.FLOAT32:
        stamps = pl.Series(stamps, dtype=pl.Float32).cast(pl.Float64).to_list()
    results = run_stream_metrics(
        _stream_context(stamps, timestamp_dtype=timestamp_dtype)
    )

    for name in ("effective_hz", "dt_jitter_ms", "drop_rate"):
        assert results[name].status != MetricStatus.NOT_APPLICABLE, name


def test_repeats_are_still_caught_on_an_otherwise_even_clock():
    """A dropped step on a reconstructed clock is exactly what must stay visible."""

    stamps = [index / 50.0 for index in range(100)]
    stamps[40] = stamps[39]
    results = run_stream_metrics(_stream_context(stamps))

    assert results["monotonic_violations"].value == 1
