"""Recorded timeline diagnostics and acquisition timing have separate claims.

Ordering always uses adjacent source rows.
Recorded cadence/spread/drop estimates are descriptive
and do not establish sensor capture timing.
The historical rate/jitter/drop metrics
require explicit producer evidence for capture time.
Uniformity alone neither proves generation nor disproves measured capture time.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import math
import statistics
from typing import Any

# External
import polars as pl

# Internal
from kalanos.analysis.clocks import (
    SECONDS_PER_UNIT,
    SampleGap,
    SampleGaps,
    clock_evidence,
    find_sample_gaps,
    samples,
)
from kalanos.analysis.inference.regularity import (
    TOLERANCE_FRACTION,
    entity_split_gaps,
    regularity,
)
from kalanos.analysis.metrics.registry import metric
from kalanos.analysis.metrics.results import STATIC_REASON, not_applicable
from kalanos.analysis.models.domain import ClockInfo
from kalanos.analysis.models.metrics import (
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

_UNGRADED_REASON = "grading needs policy thresholds, which this stage does not read"
_RECORDED_REASON = "recorded timeline diagnostic; does not certify acquisition timing"
_UNKNOWN_UNITS_REASON = "timestamp units are unknown; cannot measure cadence in seconds"
_PLANNED_REASON = "timestamps are when planned points are due, not recorded samples"

# Missing samples request review when this many in a row are missing
# and together they cover this long.
_REVIEW_MISSING = 3
_REVIEW_MISSING_S = 0.1
# So does any gap this long, whatever the rate.
_REVIEW_GAP_S = 1.0
# So does this share of the samples missing within one window.
# Candidates, like the tolerance below: none is confirmed on labelled recordings.
_WINDOW_S = 10.0
_WINDOW_SHARE = 0.05
# How close a rate is to the declared one to confirm a guessed time unit.
_UNIT_MATCH = 0.01
# How close it is in another unit to doubt the guess.
# Wider, so a rate slightly off in the right unit isn't graded in the wrong one.
_OTHER_UNIT_MATCH = 0.03
# Absorbs rounded timestamps: 3 missing samples at 30 Hz cover exactly 0.1 s.
_LIMIT_TOLERANCE = 0.02

# The most gaps, and the most other streams, one result lists.
_LISTED_GAPS = 100
_LISTED_STREAMS = 5

# Metrics whose findings on streams that read one timestamp column are one defect,
# so the report keeps one finding for them per episode.
# Bare names, since the policy picks the family.
ONE_FINDING_PER_CLOCK = frozenset(
    {"monotonic_violations", "recorded_hz", "sample_gaps"}
)


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _usual_interval(gaps: list[float], median_gap: float) -> float:
    """Average the intervals close to the median, leaving out gaps and bursts.

    The median of timestamps rounded to a coarse step is itself rounded:
    30 Hz in whole milliseconds has a median interval of 33 ms, or 30.3 Hz.
    The median of two unlike intervals is close to neither, and is returned as is.
    """

    tolerance = TOLERANCE_FRACTION * median_gap
    close = [gap for gap in gaps if abs(gap - median_gap) <= tolerance]
    return statistics.fmean(close) if close else median_gap


def _unit_doubt(ctx: StreamContext, rate_hz: float, median_gap: float) -> str | None:
    """Say why a guessed time unit makes rates and times in seconds unusable.

    Parameters
    ----------
    ctx : StreamContext
        The stream, and the rate its dataset declares.
    rate_hz : float
        The recorded rate, in the guessed unit.
    median_gap : float
        The median interval, in seconds of the guessed unit.

    Returns
    -------
    str or None
        The reason, or `None` when the unit is known, no rate is declared,
        the two rates agree, or no other unit would explain the difference.
    """

    declared = ctx.nominal_rate_hz
    if not ctx.stream.is_unit_guessed or declared is None:
        return None

    def matches(rate: float, tolerance: float) -> bool:
        return abs(rate - declared) <= tolerance * declared

    if matches(rate_hz, _UNIT_MATCH):
        return None
    info = ctx.stream.clock_info or ClockInfo.from_legacy(ctx.stream.clock)
    # A step of 1 can also be a row number, which has no unit.
    counts_rows = math.isclose(
        median_gap, SECONDS_PER_UNIT.get(info.native_unit, 1.0), rel_tol=1e-6
    )
    if counts_rows or any(
        matches(rate_hz * 1000.0**power, _OTHER_UNIT_MATCH)
        for power in (-3, -2, -1, 1, 2, 3)
    ):
        return (
            "the time unit is a guess from the size of the steps, "
            f"which the declared {declared:g} Hz does not settle"
        )
    return None


def _cadence(ctx: StreamContext, *, acquisition: bool, kind: str) -> MetricResult:
    data = samples(ctx.stream)
    info = ctx.stream.clock_info or ClockInfo.from_legacy(ctx.stream.clock)
    evidence = clock_evidence(ctx.stream, data)
    evidence["measurement_scope"] = (
        "acquisition" if acquisition else "recorded_timeline"
    )
    reason = data.reason
    if not reason and acquisition and not info.certifies_acquisition:
        reason = (
            f"capture timing is not observable: clock origin {info.origin.value!r} "
            f"has {info.origin_evidence.value!r} evidence; explicit producer "
            "evidence for capture time is required"
        )
    if not reason and (info.native_unit == "unknown" or not data.seconds):
        reason = _UNKNOWN_UNITS_REASON
    if not reason and data.invalid_rows:
        reason = "invalid timestamps prevent a whole-stream cadence estimate"
    if not reason and len(data.gaps) < (4 if kind == "spread" else 1):
        reason = (
            "fewer than five valid samples"
            if kind == "spread"
            else "fewer than two valid samples"
        )
    if not reason and any(gap <= 0 for gap in data.gaps):
        reason = "repeated/backwards timestamps prevent a whole-stream cadence estimate"
    if not reason and not ctx.is_regular:
        reason = "sampling is not regular"
    if reason:
        return MetricResult(
            value=None,
            unit=None,
            status=MetricStatus.NOT_APPLICABLE,
            evidence={**evidence, "reason": reason},
        )
    median_gap = statistics.median(data.gaps)
    evidence["median_gap_s"] = median_gap
    if kind == "rate":
        interval = median_gap if acquisition else _usual_interval(data.gaps, median_gap)
        value, unit = 1.0 / interval, "Hz"
    elif kind == "spread":
        value, unit = statistics.stdev(data.gaps) * 1000.0, "ms"
    else:
        # An estimate against the observed median cadence, never a hardware
        # frame-loss count. Only a complete, strictly increasing axis gets one.
        expected = sum(data.gaps) / median_gap + 1
        value = max(0.0, (expected - data.n_samples) / expected)
        unit = "fraction"
        evidence.update(
            expected_samples=expected,
            observed_samples=data.n_samples,
            denominator="duration / median adjacent gap + 1",
            estimate=True,
        )
    evidence["ungraded_reason"] = _UNGRADED_REASON if acquisition else _RECORDED_REASON
    return MetricResult(
        value=value, unit=unit, status=MetricStatus.REPORT_ONLY, evidence=evidence
    )


@metric(
    level=Level.STREAM,
    family=Family.TIMING,
    requires=Requires(),
    label="low sample rate",
)
def effective_hz(ctx: StreamContext) -> MetricResult:
    """Capture rate from a producer-declared acquisition clock."""
    return _cadence(ctx, acquisition=True, kind="rate")


@metric(
    level=Level.STREAM, family=Family.TIMING, requires=Requires(), label="timing jitter"
)
def dt_jitter_ms(ctx: StreamContext) -> MetricResult:
    """Acquisition interval spread, requiring producer capture-clock evidence."""
    return _cadence(ctx, acquisition=True, kind="spread")


@metric(
    level=Level.STREAM,
    family=Family.TIMING,
    requires=Requires(),
    label="dropped samples",
)
def drop_rate(ctx: StreamContext) -> MetricResult:
    """Missing-sample estimate on a verified capture timebase."""
    return _cadence(ctx, acquisition=True, kind="drop")


@metric(
    level=Level.STREAM,
    family=Family.TIMING,
    requires=Requires(),
    label="recorded rate off the declared one",
)
def recorded_hz(ctx: StreamContext) -> MetricResult:
    """Usual cadence of the recorded timeline, including generated grids.

    The reciprocal of the mean interval, over those close to the median one.
    A difference from the declared rate does not say which one is wrong,
    or whether samples were lost.
    Not applicable when the time unit is a guess the declared rate does not settle.
    """
    result = _cadence(ctx, acquisition=False, kind="rate")
    if result.value is None:
        return result
    evidence = dict(result.evidence)
    reason = _unit_doubt(ctx, result.value, evidence["median_gap_s"])
    if reason is None:
        return result
    del evidence["ungraded_reason"]
    return MetricResult(
        value=None,
        unit=None,
        status=MetricStatus.NOT_APPLICABLE,
        evidence={**evidence, "reason": reason},
    )


@metric(
    level=Level.STREAM,
    family=Family.TIMING,
    requires=Requires(),
    label="uneven recorded timing",
)
def recorded_dt_spread_ms(ctx: StreamContext) -> MetricResult:
    """Recorded interval spread; zero does not establish perfect capture timing."""
    return _cadence(ctx, acquisition=False, kind="spread")


@metric(
    level=Level.STREAM,
    family=Family.TIMING,
    requires=Requires(),
    label="gaps in recorded timing",
)
def recorded_drop_estimate(ctx: StreamContext) -> MetricResult:
    """Estimated holes in the recorded grid, not verified sensor frame loss."""
    return _cadence(ctx, acquisition=False, kind="drop")


@metric(
    level=Level.STREAM,
    family=Family.TIMING,
    requires=Requires(),
    label="repeated or backwards timestamps",
)
def monotonic_violations(ctx: StreamContext) -> MetricResult:
    """Repeated/backwards adjacent steps, addressed in original source rows.

    Invalid timestamps break adjacency.
    Missing rows are never removed and then bridged to invent a step.
    Clock origin does not suppress structural evidence.
    A static stream is not applicable: its order describes no motion.
    The first backwards step is given its times when the units are known.
    """
    if ctx.stream.is_static:
        return not_applicable(STATIC_REASON, inapplicable=True)
    data = samples(ctx.stream)
    evidence = clock_evidence(ctx.stream, data)
    evidence["measurement_scope"] = "recorded_timeline"
    reason = data.reason or (
        "fewer than two adjacent valid timestamps to take a gap over"
        if not data.gaps
        else None
    )
    if reason:
        return MetricResult(
            value=None,
            unit=None,
            status=MetricStatus.NOT_APPLICABLE,
            evidence={**evidence, "reason": reason},
        )
    repeated = [
        row for row, gap in zip(data.end_rows, data.gaps, strict=True) if gap == 0
    ]
    backwards = [
        row for row, gap in zip(data.end_rows, data.gaps, strict=True) if gap < 0
    ]
    offending = sorted(repeated + backwards)
    evidence.update(
        fraction=len(offending) / len(data.gaps),
        n_repeated=len(repeated),
        n_backwards=len(backwards),
        first_sample=offending[0] if offending else None,
        sample_indices=offending[:100],
        sample_indices_truncated=len(offending) > 100,
        ungraded_reason=_UNGRADED_REASON,
    )
    info = ctx.stream.clock_info or ClockInfo.from_legacy(ctx.stream.clock)
    if backwards and info.native_unit != "unknown" and data.seconds:
        row = backwards[0]
        step_s = data.gaps[data.end_rows.index(row)]
        # Looked up by row, since an invalid row breaks a running sum of the gaps.
        order = ctx.stream.source_order.original_index
        time_s = ctx.stream.timestamps[row if order is None else order.index(row)]
        evidence["first_backwards"] = {
            "row": row,
            "previous_time_s": round(time_s - step_s, 6),
            "time_s": round(time_s, 6),
            "step_s": round(step_s, 6),
            "recorder_log_regular": info.recorder_regular,
        }
    return MetricResult(
        value=float(len(offending)),
        unit="count",
        status=MetricStatus.REPORT_ONLY,
        evidence=evidence,
    )


def _worst_window(
    found: SampleGaps, first_s: float
) -> tuple[int, dict[str, float | int]]:
    """Find the window of `_WINDOW_S` with the most missing samples.

    Parameters
    ----------
    found : SampleGaps
        A stream's gaps, at least one.
    first_s : float
        The time the recording starts at, which the window does not precede.

    Returns
    -------
    tuple[int, dict]
        How many samples are missing in the gaps that end in it, and its evidence:
        its times, that count and the share of its expected samples,
        neither above what the window holds when a gap starts before it.
    """

    worst, end_s = 0, 0.0
    first, held = 0, 0
    for gap in found.gaps:
        held += gap.n_missing
        while found.gaps[first].end_s <= gap.end_s - _WINDOW_S:
            held -= found.gaps[first].n_missing
            first += 1
        if held > worst:
            worst, end_s = held, gap.end_s
    length = min(_WINDOW_S, found.duration_s)
    start_s = max(first_s, end_s - length)
    return worst, {
        "start_s": round(start_s, 6),
        "end_s": round(start_s + length, 6),
        "n_missing": min(worst, round(length / found.interval_s)),
        "missing_share": min(1.0, worst * found.interval_s / length),
    }


def _recording_during(
    ctx: StreamContext, start_s: float, end_s: float
) -> list[str] | None:
    """Name the episode's other streams with a sample in a time range.

    Parameters
    ----------
    ctx : StreamContext
        The stream with the gap, and its episode's streams.
    start_s, end_s : float
        The range, both ends included.

    Returns
    -------
    list[str] or None
        The first `_LISTED_STREAMS` source fields by name,
        or `None` when no clock is known to be shared with this stream's.
    """

    info = ctx.stream.clock_info
    if ctx.episode_streams is None or info is None or info.domain is None:
        return None
    names = {
        other.source_field
        for other in ctx.episode_streams
        if other.source_field not in (None, ctx.stream.source_field)
        and other.clock_info is not None
        and other.clock_info.domain == info.domain
        and not other.is_planned
        and other.timestamps.cast(pl.Float64).round(6).is_between(start_s, end_s).any()
    }
    return sorted(name for name in names if name is not None)[:_LISTED_STREAMS]


@metric(
    level=Level.STREAM,
    family=Family.TIMING,
    requires=Requires(),
    label="missing samples",
)
def sample_gaps(ctx: StreamContext) -> MetricResult:
    """Missing samples on the recorded timeline, against the limits for review.

    The value is the ratio to the nearest limit: 0 without a gap, 1 at a limit.
    It says nothing about why the samples are missing,
    and a rate the samples do not keep makes the count unknown.
    A static stream is not applicable: it has no rate.
    Neither is a planned one: its times are not when samples were recorded,
    nor one whose time unit is a guess the declared rate does not settle.
    """
    if ctx.stream.is_static:
        return not_applicable(STATIC_REASON, inapplicable=True)
    if ctx.stream.is_planned:
        return not_applicable(_PLANNED_REASON, inapplicable=True)
    data = samples(ctx.stream)
    info = ctx.stream.clock_info or ClockInfo.from_legacy(ctx.stream.clock)
    declared = ctx.nominal_rate_hz
    evidence: dict[str, Any] = {
        **clock_evidence(ctx.stream, data),
        "measurement_scope": "recorded_timeline",
        "timestamp_field": info.source_field,
    }
    interval = statistics.median(data.gaps) if data.gaps else 0.0
    keeps_declared = declared is not None and (
        abs(interval * declared - 1) <= TOLERANCE_FRACTION
    )
    # A tabular file's regularity pools every instance, so the stream's own counts too.
    steady = ctx.is_regular and (
        regularity(entity_split_gaps([ctx.stream.timestamps.to_list()])).is_regular
    )
    reason = data.reason
    if not reason and (info.native_unit == "unknown" or not data.seconds):
        reason = _UNKNOWN_UNITS_REASON
    if not reason and data.invalid_rows:
        reason = "invalid timestamps prevent counting missing samples"
    if not reason and data.n_samples < 5:
        reason = "fewer than five valid samples"
    if not reason and interval <= 0:
        reason = "the median interval is not positive, so no rate can be measured"
    if not reason:
        rate_hz = 1.0 / _usual_interval(data.gaps, interval)
        reason = _unit_doubt(ctx, rate_hz, interval)
    if not reason and not steady and not keeps_declared:
        reason = "no steady sampling rate, so missing samples cannot be counted"
        if declared is not None:
            reason += (
                f"; the median interval does not match the declared {declared:g} Hz"
            )
    if reason:
        return MetricResult(
            value=None,
            unit=None,
            status=MetricStatus.NOT_APPLICABLE,
            evidence={**evidence, "reason": reason},
        )

    found = find_sample_gaps(data)
    n_missing = sum(gap.n_missing for gap in found.gaps)
    expected = data.n_samples + n_missing
    evidence.update(
        expected_interval_s=interval,
        declared_rate_hz=declared,
        observed_samples=data.n_samples,
        missing_samples=n_missing,
        expected_samples=expected,
        missing_share=n_missing / expected,
        n_stretches=len(found.gaps),
        longest_gap_s=0.0,
        ungraded_reason=_UNGRADED_REASON,
    )
    value = 0.0
    if found.gaps:

        def length(gap: SampleGap) -> float:
            return gap.end_s - gap.start_s

        longest = max(found.gaps, key=length)
        in_window, window = _worst_window(found, data.start_s or 0.0)
        value = max(
            *(
                min(
                    gap.n_missing / _REVIEW_MISSING,
                    gap.n_missing * interval / _REVIEW_MISSING_S,
                )
                for gap in found.gaps
            ),
            length(longest) / _REVIEW_GAP_S,
            min(in_window / _REVIEW_MISSING, window["missing_share"] / _WINDOW_SHARE),
        )
        if 1 - _LIMIT_TOLERANCE <= value < 1:
            value = 1.0

        # Rounded, so streams on one timeline give equal evidence.
        def described(gap: SampleGap) -> dict[str, float | int]:
            # A gap under two intervals puts the first of these after the second.
            missing = sorted((gap.start_s + interval, gap.end_s - interval))
            return {
                "start_s": round(gap.start_s, 6),
                "end_s": round(gap.end_s, 6),
                "gap_s": round(length(gap), 6),
                "missing_from_s": round(missing[0], 6),
                "missing_to_s": round(missing[1], 6),
                "n_missing": gap.n_missing,
                "end_row": gap.end_row,
            }

        where = described(longest)
        evidence.update(
            longest_gap_s=where["gap_s"],
            gaps=[described(gap) for gap in found.gaps[:_LISTED_GAPS]],
            gaps_truncated=len(found.gaps) > _LISTED_GAPS,
            runs_s=[[where["start_s"], where["end_s"]]],
            worst_window=window,
            recording_during_longest_gap=_recording_during(
                ctx, where["missing_from_s"], where["missing_to_s"]
            ),
        )
    return MetricResult(
        value=value,
        unit="of review limit",
        status=MetricStatus.REPORT_ONLY,
        evidence=evidence,
    )
