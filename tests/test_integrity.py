"""Verifies the integrity family's own logic, beyond what the contract sweep checks."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import math
import statistics
from collections.abc import Mapping, Sequence

# External
import polars as pl
import pytest
from pydantic import ValidationError
from upath import UPath

# Internal
from kalanos.analysis.metrics.integrity import (
    drift,
    flatline_pct,
    hysteresis,
    missing_pct,
    snr_db,
    spike_pct,
)
from kalanos.analysis.models.domain import (
    Channel,
    Clock,
    FramePayload,
    Kind,
    SourceOrder,
    Stream,
    TimestampDtype,
)
from kalanos.analysis.models.metrics import MetricStatus, StreamContext
from kalanos.analysis.models.scoring import SupportKind, TemporalSupport
from kalanos.analysis.models.support import SampleInterval
from kalanos.testing import clean_taxels, skew_unloading, stream_context

# Local
from helpers import channel_ctx as _channel_ctx


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀


_SOURCE_PATH = UPath("test_integrity.csv")

# The resolution of the quantised channels the spike-floor tests build.
_QUANTUM = 0.01

_DENSE_SPIKE_STEPS = (
    [
        13,
        37,
        49,
        60,
        63,
        100,
        102,
        111,
        116,
        122,
        131,
        135,
        142,
        143,
        144,
        164,
        176,
        180,
        188,
        194,
    ],
    [
        5,
        6,
        13,
        16,
        24,
        27,
        39,
        41,
        50,
        56,
        64,
        76,
        111,
        114,
        140,
        153,
        166,
        175,
        190,
        191,
    ],
)


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _taxel_stream_ctx(columns: Mapping[str, Sequence[float | None]]) -> StreamContext:
    """Wrap a dict of cell columns in a StreamContext, on a regular 50 Hz clock."""

    n_samples = len(next(iter(columns.values())))
    timestamps = pl.Series("time_s", [index / 50.0 for index in range(n_samples)])
    stream = Stream(
        taxonomy_type="extero.taxel_pressure",
        kind=Kind.SERIES,
        timestamps=timestamps,
        payload=FramePayload(frame=pl.DataFrame(columns)),
        source_path=_SOURCE_PATH,
        timestamp_dtype=TimestampDtype.FLOAT64,
        clock=Clock.CAPTURE,
        channels=[Channel(name=name) for name in columns],
    )
    return StreamContext(stream=stream, is_regular=True)


def _dense_spikes(steps: list[int], offsets: list[float]) -> list[float]:
    """A 200-sample, 50 Hz slow sine with one offset added at each step.

    Parameters
    ----------
    steps : list[int]
        The sample indices that receive an offset.
    offsets : list[float]
        The offset added at each step, in the same order.

    Returns
    -------
    list[float]
        The channel's samples.
    """

    values = [0.2 * math.sin(2 * math.pi * 0.4 * i / 50.0) for i in range(200)]
    for step, offset in zip(steps, offsets, strict=True):
        values[step] += offset
    return values


def _alternating_offsets(n: int) -> list[float]:
    """Offsets of +2.0 and -2.5 in turn, `n` of them."""

    return [2.0 if index % 2 == 0 else -2.5 for index in range(n)]


def _move_then_still() -> list[float]:
    """150 samples of a sine quantised at `_QUANTUM`, then 150 samples held at 0.

    Returns
    -------
    list[float]
        The channel's samples.
    """

    move = [
        round(math.sin(2 * math.pi * i / 60) / _QUANTUM) * _QUANTUM for i in range(150)
    ]
    return move + [0.0] * 150


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


def test_missing_pct_counts_nan_alongside_null():
    """A NaN and a null both count as missing, not just the null."""

    ctx = _channel_ctx([1.0, float("nan"), None, 2.0, 3.0])

    result = missing_pct(ctx)

    assert result.status == MetricStatus.REPORT_ONLY
    assert result.evidence["n_missing"] == 2
    assert result.value == pytest.approx(100 * 2 / 5)


def test_flatline_pct_reports_the_longest_run_not_the_total():
    """Two separate stuck runs: evidence names the longer one, not their sum."""

    values = [1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 4.0, 5.0]
    ctx = _channel_ctx(values)

    result = flatline_pct(ctx)

    assert result.evidence["longest_run"] == 6
    assert result.value == pytest.approx(100 * 7 / 11)


def test_spike_pct_is_not_applicable_on_a_constant_channel():
    """A channel with no local spread has nothing to measure a spike against."""

    ctx = _channel_ctx([1.0] * 60)

    result = spike_pct(ctx)

    assert result.status == MetricStatus.NOT_APPLICABLE
    assert result.value is None


def test_drift_r_squared_is_near_one_on_a_ramp_and_near_zero_on_a_sine():
    """A pure ramp fits a line almost perfectly; whole cycles of a sine don't."""

    ramp_ctx = _channel_ctx([float(index) for index in range(60)])
    sine_ctx = _channel_ctx([math.sin(2 * math.pi * index / 10) for index in range(60)])

    ramp_result = drift(ramp_ctx)
    sine_result = drift(sine_ctx)

    assert ramp_result.evidence["r_squared"] == pytest.approx(1.0, abs=1e-6)
    assert sine_result.evidence["r_squared"] == pytest.approx(0.0, abs=0.1)


def test_snr_db_is_not_applicable_on_a_noiseless_signal():
    """A pure ramp's centred rolling mean reproduces it exactly: no residual to
    call noise."""

    ctx = _channel_ctx([float(index) for index in range(60)])

    result = snr_db(ctx)

    assert result.status == MetricStatus.NOT_APPLICABLE


def test_hysteresis_grows_with_skew_severity():
    """A harder unloading skew must read as more hysteresis,
    not a value capped by bin width."""

    clean = clean_taxels(samples=101, cells=4)
    mild = hysteresis(stream_context(skew_unloading(clean, factor=1.1)))
    severe = hysteresis(stream_context(skew_unloading(clean, factor=5.0)))

    assert mild.value is not None
    assert severe.value is not None
    assert severe.value > mild.value


def test_hysteresis_pairs_around_the_first_of_two_equal_peaks():
    """A rounding difference between tied peaks must not move the pairing center."""

    # The four cells at sample 1 average to 0.55, matching sample 3.
    ctx = _taxel_stream_ctx(
        {
            f"taxel_{i}": [0.0, value, 0.25, 0.55, 0.4, 0.2, 0.1, 0.0]
            for i, value in enumerate([0.4, 0.5, 0.6, 0.7])
        }
    )

    result = hysteresis(ctx)

    assert result.evidence["peak_index"] == 1
    assert result.evidence["n_pairs_compared"] == 1
    assert result.value == pytest.approx(0.25 / 0.55)


def test_hysteresis_omits_missing_cells_from_the_row_mean():
    """The remaining cell alone sets the peak when its neighbor is missing."""

    ctx = _taxel_stream_ctx(
        {
            "left": [0.0, 1.0, 0.75, 0.5, 0.25, 0.0, 0.0, 0.0],
            "right": [0.0, None, 0.75, 0.5, 0.25, 0.0, 0.0, 0.0],
        }
    )

    result = hysteresis(ctx)

    assert result.evidence["peak_index"] == 1
    assert result.value == pytest.approx(0.75)


def test_hysteresis_is_not_applicable_on_a_monotonic_rise():
    """A recording that only ever loads has no unloading branch to compare against."""

    rising = {
        "taxel_00": [float(index) for index in range(20)],
        "taxel_01": [float(index) * 2 for index in range(20)],
    }
    ctx = _taxel_stream_ctx(rising)

    result = hysteresis(ctx)

    assert result.status == MetricStatus.NOT_APPLICABLE


def test_a_two_valued_channel_is_a_switch_so_flatline_spike_and_snr_stand_down():
    """A gripper open/close command or a done flag takes two values by design.

    Staying on one value for most of the episode is that switch working, not a
    stuck sensor, so flatline, spike and signal-to-noise don't apply to it.
    """

    gripper = [-1.0] * 30 + [1.0] * 30
    ctx = _channel_ctx(gripper)

    for check in (flatline_pct, spike_pct, snr_db):
        result = check(ctx)
        assert result.status == MetricStatus.NOT_APPLICABLE, check.__name__
        assert "two values" in result.evidence["reason"], check.__name__


def test_a_done_flag_with_a_null_is_still_a_switch():
    """Nulls don't count as a third value."""

    ctx = _channel_ctx([0.0] * 58 + [None, 1.0])

    assert flatline_pct(ctx).status == MetricStatus.NOT_APPLICABLE


def test_a_constant_channel_is_still_checked_for_flatline():
    """One value is not a switch: a channel that never moves may be a dead sensor."""

    result = flatline_pct(_channel_ctx([0.5] * 20))

    assert result.status == MetricStatus.REPORT_ONLY
    assert result.value == pytest.approx(100.0)


def test_a_switch_with_glitches_on_it_is_measured_again():
    """A third value (a glitch on the command) makes it a signal to check once more."""

    values = [-1.0] * 30 + [1.0] * 30
    values[10] = 2.7
    ctx = _channel_ctx(values)

    assert flatline_pct(ctx).status == MetricStatus.REPORT_ONLY
    assert spike_pct(ctx).status == MetricStatus.REPORT_ONLY


def _noisy_sine(n: int, rate_hz: float) -> list[float]:
    """A 0.5 Hz motion with a small, fixed-seed noise floor on top."""

    import random

    rng = random.Random(7)
    return [
        math.sin(2 * math.pi * 0.5 * i / rate_hz) + rng.gauss(0.0, 0.01)
        for i in range(n)
    ]


@pytest.mark.parametrize("rate_hz", [50.0, 100.0, 1000.0])
def test_snr_keeps_its_five_sample_window_at_50_hz_and_faster(rate_hz):
    """At 50 Hz and above the window is unchanged: 5 samples, 0.1 s or less."""

    result = snr_db(_channel_ctx(_noisy_sine(400, rate_hz), rate_hz=rate_hz))

    assert result.status == MetricStatus.REPORT_ONLY
    assert result.evidence["smoothing_window"] == 5
    assert result.evidence["smoothing_span_s"] <= 0.1 + 1e-9
    assert result.evidence["rate_hz"] == pytest.approx(rate_hz)


@pytest.mark.parametrize("rate_hz", [5.0, 10.0, 15.0, 30.0])
def test_snr_is_not_applicable_when_sampled_too_slowly_to_tell_noise_from_motion(
    rate_hz,
):
    """Below ~45 Hz five samples span more than 0.1 s and smooth away real motion.

    Found grading real 5-15 Hz LeRobot datasets: the ratio tracked the sampling
    rate rather than the robot, so it is not reported rather than misreported.
    """

    result = snr_db(_channel_ctx(_noisy_sine(200, rate_hz), rate_hz=rate_hz))

    assert result.status == MetricStatus.NOT_APPLICABLE
    assert (
        "too slowly to separate sensor noise from motion" in (result.evidence["reason"])
    )


@pytest.mark.parametrize("invalid", [None, float("nan"), float("inf")])
def test_flatline_intervals_break_at_invalid_rows(invalid):
    ctx = _channel_ctx([1.0, 1.0, invalid, 1.0, 1.0, 2.0, 3.0])
    result = flatline_pct(ctx)
    assert result.support.kind.value == "intervals"
    assert [(i.start, i.end_exclusive) for i in result.support.intervals] == [
        (0, 2),
        (3, 5),
    ]
    assert result.evidence["n_pairs"] == 4
    assert result.value == 50


def test_flatline_addresses_follow_source_map_and_split_gaps():
    ctx = _channel_ctx([1.0, 1.0, 1.0, 2.0, 3.0])
    ctx.stream.stream.source_order = SourceOrder(original_index=[0, 2, 4, 6, 8])
    result = flatline_pct(ctx)
    assert [(i.start, i.end_exclusive) for i in result.support.intervals] == [
        (0, 1),
        (2, 3),
        (4, 5),
    ]


def test_transformed_flatline_without_row_map_abstains():
    ctx = _channel_ctx([1.0, 1.0, 1.0, 2.0, 3.0])
    ctx.stream.stream.source_order = SourceOrder(preserved=False, transform="sorted")
    assert flatline_pct(ctx).value is None


def test_flatline_duration_requires_known_timestamp_units():
    import polars as pl

    from kalanos.analysis.models.domain import ClockInfo

    ctx = _channel_ctx([1.0, 1.0, 1.0, 2.0, 3.0])
    ctx.stream.stream.native_timestamps = pl.Series([0, 1, 2, 3, 4])
    ctx.stream.stream.clock_info = ClockInfo(native_unit="unknown")
    result = flatline_pct(ctx)
    assert result.evidence["longest_run"] == 3
    assert result.evidence["longest_run_s"] is None
    assert result.support.intervals[0].start == 0
    assert result.support.intervals[0].end_exclusive == 3


def test_spike_marks_sample_and_wider_filter_support():
    values = [math.sin(i * 0.13) for i in range(101)]
    values[50] = 100
    result = spike_pct(_channel_ctx(values))
    match = next(i for i in result.support.intervals if i.start == 50)
    assert match.end_exclusive == 51
    assert (match.support_start, match.support_end_exclusive) == (25, 76)


@pytest.mark.parametrize("steps", _DENSE_SPIKE_STEPS)
def test_spike_pct_scores_only_samples_with_a_full_window(steps):
    """Only samples with a full window are scored.

    The first and last 25 of 200 have no full 51-sample window around them.
    """

    ctx = _channel_ctx(
        _dense_spikes(steps, _alternating_offsets(len(steps))), rate_hz=50.0
    )
    result = spike_pct(ctx)

    assert result.evidence["n_scored"] == 150
    assert all(25 <= index <= 174 for index in result.evidence["sample_indices"])


@pytest.mark.parametrize("steps", _DENSE_SPIKE_STEPS)
def test_spike_pct_flags_nothing_outside_dense_injected_spikes(steps):
    """Every flagged sample is an injected step, matched exactly."""

    ctx = _channel_ctx(
        _dense_spikes(steps, _alternating_offsets(len(steps))), rate_hz=50.0
    )

    assert set(spike_pct(ctx).evidence["sample_indices"]) <= set(steps)


@pytest.mark.parametrize(
    ("steps", "flagged"), list(zip(_DENSE_SPIKE_STEPS, ([], [114]), strict=True))
)
def test_spike_pct_misses_most_spikes_when_twenty_share_a_window(steps, flagged):
    """Most of twenty spikes in 200 samples go unflagged.

    The other spikes in each window inflate its mean and spread,
    so few clear 6 standard deviations.
    """

    ctx = _channel_ctx(
        _dense_spikes(steps, _alternating_offsets(len(steps))), rate_hz=50.0
    )
    found = spike_pct(ctx).evidence["sample_indices"]

    assert found == flagged
    assert len(found) / len(steps) < 0.5


def test_empty_or_half_specified_intervals_are_rejected():
    with pytest.raises(ValidationError):
        SampleInterval(start=2, end_exclusive=2)
    with pytest.raises(ValidationError):
        SampleInterval(start=2, end_exclusive=3, support_start=0)


def test_spike_pct_ignores_a_one_tick_change_in_a_still_window():
    """A one-count flicker on a held channel stays inside the channel's resolution."""

    values = _move_then_still()
    values[205] = _QUANTUM
    values[220] += _QUANTUM

    result = spike_pct(_channel_ctx(values))

    assert 220 not in result.evidence["sample_indices"]
    assert result.evidence["spread_floor"] == pytest.approx(_QUANTUM)


def test_spike_pct_flags_a_large_spike_in_a_still_window():
    """A window with no spread at all still scores a spike against the floor."""

    values = _move_then_still()
    values[220] += 10 * statistics.pstdev(values)

    result = spike_pct(_channel_ctx(values))

    assert 220 in result.evidence["sample_indices"]
    assert result.evidence["spread_floor"] == pytest.approx(_QUANTUM)


def test_spike_pct_ignores_two_steps_after_movement():
    """Two counts are small beside the movement inside index 160's window."""

    values = _move_then_still()
    values[160] += 2 * _QUANTUM

    result = spike_pct(_channel_ctx(values))

    assert 160 not in result.evidence["sample_indices"]
    assert result.evidence["spread_floor"] == pytest.approx(_QUANTUM)


def test_whole_episode_support_carries_no_intervals_and_intervals_need_an_index_space():
    assert TemporalSupport().kind == SupportKind.WHOLE_EPISODE
    with pytest.raises(ValueError):
        TemporalSupport(
            kind=SupportKind.WHOLE_EPISODE,
            intervals=[SampleInterval(start=0, end_exclusive=1)],
        )
    with pytest.raises(ValueError):
        TemporalSupport(
            kind=SupportKind.INTERVALS,
            intervals=[SampleInterval(start=0, end_exclusive=1)],
        )
    ok = TemporalSupport(
        kind=SupportKind.INTERVALS,
        index_space="joint_pos",
        intervals=[
            SampleInterval(
                start=50, end_exclusive=60, support_start=45, support_end_exclusive=65
            )
        ],
    )
    assert ok.intervals[0].support_start == 45
    with pytest.raises(ValueError):
        SampleInterval(start=5, end_exclusive=3)
    with pytest.raises(ValueError):
        SampleInterval(start=5, end_exclusive=8, support_start=6)
