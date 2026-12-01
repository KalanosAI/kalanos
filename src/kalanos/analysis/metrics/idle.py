"""The idle metrics of the motion family: where a recording's joints sit still.

Seven report-only metrics read the joint-position streams:

- idle_lead_s, longest_mid_pause_s and idle_tail_s measure the still stretches
  before the task, inside it and after it, across every joint-position stream;
- suggested_inspection_range_s is the range between the lead-in and the tail;
- end_motion_ratio compares the speed in the last half second
  with the usual moving speed;
- robot_idle_s totals the time every joint-position stream is still at once;
- arm_idle_s totals one stream's still time, so each arm reads on its own.

They are an inspection aid, never a defect verdict:
an idle stretch can be an intentional hold, so nothing here is graded.
Stillness is relative to each channel's own motion,
so channels without a declared unit read the same as calibrated ones.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import math
import statistics
from dataclasses import dataclass
from typing import Any

# External
import polars as pl

# Internal
from kalanos.analysis.localization import support_for
from kalanos.analysis.metrics.motion import _channel_values, _every_channel_skipped
from kalanos.analysis.metrics.registry import metric
from kalanos.analysis.metrics.results import not_applicable
from kalanos.analysis.models.domain import FramePayload, Stream
from kalanos.analysis.models.metrics import (
    EpisodeContext,
    Family,
    Level,
    MetricResult,
    MetricStatus,
    Requires,
    StreamContext,
)
from kalanos.analysis.models.support import TemporalSupport


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

_JOINT_POSITION = "proprio.joint_position"

# A step is still when every moving channel runs under this share of its own
# 95th-percentile step speed. An uncalibrated candidate:
# no recordings have been measured against it yet.
_STILL_SPEED_RATIO = 0.05

# The shortest still run that counts as a stretch, so a single slow step at a
# change of direction is not read as idling. An uncalibrated candidate too.
_STILL_MIN_S = 0.5

# How much of the recording's end end_motion_ratio reads.
_END_WINDOW_S = 0.5

# A step longer than this many median steps is a gap in the recording:
# nothing is known about the motion across it.
_GAP_FACTOR = 2.0

# Timestamps are floats, so window edges compare with this much slack.
_TIME_TOLERANCE_S = 1e-9

_REQUIRES_EPISODE = Requires(taxonomy=[_JOINT_POSITION])
_REQUIRES_STREAM = Requires(min_samples=3, taxonomy=[_JOINT_POSITION])

_NEVER_MOVES = "the joints never move"
_START_UNKNOWN = "the recording starts on a gap or a missing value"
_END_UNKNOWN = "the recording ends on a gap or a missing value"


# ░█▄█░█▀█░█▀▄░█▀▀░█░░░█▀▀
# ░█░█░█░█░█░█░█▀▀░█░░░▀▀█
# ░▀░▀░▀▀▀░▀▀░░▀▀▀░▀▀▀░▀▀▀


@dataclass(frozen=True)
class _Stillness:
    """Where one joint-position stream is still, step by step.

    Attributes
    ----------
    timestamps : list[float]
        The stream's timestamps.
    stretches : list[tuple[int, int]]
        The first and last row of each still stretch lasting at least `_STILL_MIN_S`.
    step_speed : list[float or None]
        Per step, the highest speed over the moving channels, each divided by
        that channel's 95th-percentile step speed. `None` for an unknown step.
    median_dt : float
        The stream's median step, in seconds.
    moves : bool
        Whether any channel has a non-zero 95th-percentile step speed.
        When none has, every known step is still.
    """

    timestamps: list[float]
    stretches: list[tuple[int, int]]
    step_speed: list[float | None]
    median_dt: float
    moves: bool

    @property
    def start_s(self) -> float:
        """The stream's first timestamp.

        Returns
        -------
        float
            `timestamps[0]`.
        """

        return self.timestamps[0]

    @property
    def end_s(self) -> float:
        """The stream's last timestamp.

        Returns
        -------
        float
            `timestamps[-1]`.
        """

        return self.timestamps[-1]

    def known_at(self, time_s: float, *, at_start: bool) -> bool:
        """Whether the step at one end of a span is known.

        Parameters
        ----------
        time_s : float
            The span's start or end, in seconds.
        at_start : bool
            `True` to read the first step starting at or after `time_s`,
            `False` the last step ending at or before it.

        Returns
        -------
        bool
            Whether that step is known: no gap, and no value missing at either end.
        """

        steps = range(len(self.step_speed))
        if at_start:
            step = next(
                (k for k in steps if self.timestamps[k] >= time_s - _TIME_TOLERANCE_S),
                None,
            )
        else:
            step = next(
                (
                    k
                    for k in reversed(steps)
                    if self.timestamps[k + 1] <= time_s + _TIME_TOLERANCE_S
                ),
                None,
            )
        return step is not None and self.step_speed[step] is not None

    def stretches_s(self) -> list[tuple[float, float]]:
        """List the still stretches as time ranges.

        Returns
        -------
        list[tuple[float, float]]
            `[start_s, end_s]` of each stretch, in order.
        """

        return [
            (self.timestamps[first], self.timestamps[last])
            for first, last in self.stretches
        ]


@dataclass(frozen=True)
class _RobotStillness:
    """Where every joint-position stream of an episode is still at once.

    Attributes
    ----------
    stretches : list[tuple[float, float]]
        Each shared still stretch lasting at least `_STILL_MIN_S`, in seconds.
    span : tuple[float, float]
        The time every stream covers: the latest start to the earliest end.
    tolerance_s : float
        How close to a span end a stretch must start or stop to touch it:
        the longest median step among the streams.
    streams : list[Stream]
        The joint-position streams read.
    stillness : list[_Stillness]
        Each stream's own stillness, in the order of `streams`.
    moves : bool
        Whether any stream moves.
    start_known, end_known : bool
        Whether every stream's step at the span's start, or at its end, is known.
        Without that, a missing lead-in or tail can't be told from motion.
    """

    stretches: list[tuple[float, float]]
    span: tuple[float, float]
    tolerance_s: float
    streams: list[Stream]
    stillness: list[_Stillness]
    moves: bool
    start_known: bool
    end_known: bool

    def lead(self) -> tuple[float, float] | None:
        """The shared stretch that starts the span, if one does.

        Returns
        -------
        tuple[float, float] or None
            The first stretch when it starts within `tolerance_s` of the span's start.
        """

        if self.stretches and self.stretches[0][0] - self.span[0] <= self.tolerance_s:
            return self.stretches[0]
        return None

    def tail(self) -> tuple[float, float] | None:
        """The shared stretch that ends the span, if one does.

        Returns
        -------
        tuple[float, float] or None
            The last stretch when it ends within `tolerance_s` of the span's end.
        """

        if self.stretches and self.span[1] - self.stretches[-1][1] <= self.tolerance_s:
            return self.stretches[-1]
        return None

    def pauses(self) -> list[tuple[float, float]]:
        """The shared stretches that touch neither end of the span.

        Returns
        -------
        list[tuple[float, float]]
            Every stretch but the lead and the tail, in order.
        """

        lead, tail = self.lead(), self.tail()
        return [stretch for stretch in self.stretches if stretch not in (lead, tail)]

    def support(self, windows: list[tuple[float, float]]) -> TemporalSupport:
        """Locate time windows as rows of the first joint-position stream.

        Parameters
        ----------
        windows : list[tuple[float, float]]
            The `[start_s, end_s]` ranges to locate.

        Returns
        -------
        TemporalSupport
            The rows of the first stream inside each window.
        """

        return _support(self.stillness[0].timestamps, windows)


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _seconds(value: float) -> float:
    """Round a time to the millisecond, the precision every value here reports."""

    return round(value, 3)


def _window(window: tuple[float, float]) -> list[float]:
    """Render a time range as the `[start_s, end_s]` list evidence carries."""

    return [_seconds(window[0]), _seconds(window[1])]


def _support(
    timestamps: list[float], windows: list[tuple[float, float]]
) -> TemporalSupport:
    """Locate time windows as the rows of one stream that fall inside them.

    Parameters
    ----------
    timestamps : list[float]
        The stream's timestamps.
    windows : list[tuple[float, float]]
        The `[start_s, end_s]` ranges to locate.

    Returns
    -------
    TemporalSupport
        One interval per window that holds a row; empty when none does.
    """

    ranges = []
    for start, end in windows:
        rows = [
            index
            for index, time in enumerate(timestamps)
            if start - _TIME_TOLERANCE_S <= time <= end + _TIME_TOLERANCE_S
        ]
        if rows:
            ranges.append((rows[0], rows[-1] + 1))
    return support_for(list(range(len(timestamps))), ranges)


def _aligned(frame_column: pl.Series, values: list[float]) -> list[float | None]:
    """Put a channel's non-null values back on their rows, `None` where one is missing.

    Parameters
    ----------
    frame_column : pl.Series
        The channel's column as the payload stores it, nulls included.
    values : list[float]
        The same column's non-null values, in row order, as `_channel_values` read them.

    Returns
    -------
    list[float or None]
        One entry per row: the value, or `None` where it is null or not finite.

    Raises
    ------
    ValueError
        If there are not exactly as many values as non-null rows.
    """

    present = frame_column.is_not_null().to_list()
    if len(values) != sum(present):
        raise ValueError(
            f"{frame_column.name} has {sum(present)} non-null rows "
            f"but {len(values)} values to put back on them"
        )
    remaining = iter(values)
    aligned: list[float | None] = []
    for is_present in present:
        value = next(remaining) if is_present else None
        aligned.append(
            float(value) if value is not None and math.isfinite(value) else None
        )
    return aligned


def _runs(flags: list[bool]) -> list[tuple[int, int]]:
    """List the first and last index of each run of `True` in `flags`."""

    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, flag in enumerate(flags):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            runs.append((start, index - 1))
            start = None
    if start is not None:
        runs.append((start, len(flags) - 1))
    return runs


def _p95(values: list[float]) -> float:
    """The 95th percentile of a non-empty list, interpolated between ranks."""

    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=20, method="inclusive")[18]


def _stillness(ctx: StreamContext) -> _Stillness | str:
    """Find where one joint-position stream is still, or say why it can't be read.

    A step is unknown when it is longer than `_GAP_FACTOR` median steps,
    does not move forward in time, or misses a value in any channel at either end.
    A channel whose 95th-percentile speed is 0 never moves,
    and is left out of the speeds.
    A still stretch is a run of still steps lasting at least `_STILL_MIN_S`,
    and an unknown step breaks it.

    Parameters
    ----------
    ctx : StreamContext
        The joint-position stream to read.

    Returns
    -------
    _Stillness or str
        The stream's stillness, or the reason it has none when the payload is not a
        `FramePayload`, it has fewer than 3 timestamps, no channel can be read,
        or no step is known.
    """

    # Step 1: the stream must be a table of three rows or more, with a channel to read.
    payload = ctx.payload
    if not isinstance(payload, FramePayload):
        return "payload is not a FramePayload; there is no series to check"
    timestamps = [float(time) for time in ctx.timestamps.to_list()]
    if len(timestamps) < 3:
        return "fewer than 3 samples to measure motion over"
    channel_values, angles = _channel_values(ctx, payload.frame)
    reason = _every_channel_skipped(channel_values, angles)
    if reason:
        return reason
    if not channel_values:
        return "the stream has no channel to read"
    channels = {
        name: _aligned(payload.frame[name], values)
        for name, values in channel_values.items()
    }

    # Step 2: mark the steps nothing is known about.
    dts = [b - a for a, b in zip(timestamps, timestamps[1:], strict=False)]
    median_dt = statistics.median(dts)
    known = [
        0 < dt <= _GAP_FACTOR * median_dt
        and all(
            values[step] is not None and values[step + 1] is not None
            for values in channels.values()
        )
        for step, dt in enumerate(dts)
    ]
    if not any(known):
        return "every step is a gap or misses a value"

    # Step 3: each channel's speed per known step, relative to its own 95th percentile.
    relative: list[list[float]] = []
    for values in channels.values():
        speeds = [0.0] * len(dts)
        for step, dt in enumerate(dts):
            before, after = values[step], values[step + 1]
            if known[step] and before is not None and after is not None:
                speeds[step] = abs(after - before) / dt
        scale = _p95([speed for step, speed in enumerate(speeds) if known[step]])
        if scale > 0:
            relative.append([speed / scale for speed in speeds])
    moves = bool(relative)
    step_speed: list[float | None] = [
        (max(speeds[step] for speeds in relative) if moves else 0.0)
        if known[step]
        else None
        for step in range(len(dts))
    ]

    # Step 4: a run of still steps is a stretch when it lasts long enough.
    still = [speed is not None and speed < _STILL_SPEED_RATIO for speed in step_speed]
    stretches = [
        (first, last + 1)
        for first, last in _runs(still)
        if timestamps[last + 1] - timestamps[first] >= _STILL_MIN_S - _TIME_TOLERANCE_S
    ]
    return _Stillness(
        timestamps=timestamps,
        stretches=stretches,
        step_speed=step_speed,
        median_dt=median_dt,
        moves=moves,
    )


def _intersect(
    a: list[tuple[float, float]], b: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Intersect two sorted lists of disjoint time ranges.

    Parameters
    ----------
    a, b : list[tuple[float, float]]
        Sorted, non-overlapping `[start_s, end_s]` ranges.

    Returns
    -------
    list[tuple[float, float]]
        The ranges covered by both, sorted.
    """

    out: list[tuple[float, float]] = []
    i = j = 0
    while i < len(a) and j < len(b):
        start = max(a[i][0], b[j][0])
        end = min(a[i][1], b[j][1])
        if start < end:
            out.append((start, end))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def _stream_label(stream: Stream) -> str:
    """Name a stream in a reason or in evidence: its source field and its instance."""

    name = stream.source_field or stream.taxonomy_type
    return f"{name} ({stream.instance})" if stream.instance else name


def _robot_stillness(ctx: EpisodeContext) -> _RobotStillness | str:
    """Find where every joint-position stream of an episode is still at once.

    Each stream's still stretches are clipped to the span every stream covers,
    from the latest start to the earliest end, and intersected.
    An intersection shorter than `_STILL_MIN_S` is dropped.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to read.

    Returns
    -------
    _RobotStillness or str
        The shared stillness, or why there is none: a stream that can't be read,
        or streams that share no time.
    """

    streams = ctx.streams_of(_JOINT_POSITION)
    stillness: list[_Stillness] = []
    for stream in streams:
        reading = _stillness(StreamContext(stream=stream, is_regular=stream.is_regular))
        if isinstance(reading, str):
            if len(streams) == 1:
                return reading
            return f"{_stream_label(stream)}: {reading}"
        stillness.append(reading)

    span = (
        max(reading.start_s for reading in stillness),
        min(reading.end_s for reading in stillness),
    )
    if span[1] - span[0] < _STILL_MIN_S:
        return "the joint-position streams share too little time to measure"

    shared = [span]
    for reading in stillness:
        clipped = [
            (max(start, span[0]), min(end, span[1]))
            for start, end in reading.stretches_s()
            if end > span[0] and start < span[1]
        ]
        shared = _intersect(shared, clipped)
    return _RobotStillness(
        stretches=[
            stretch
            for stretch in shared
            if stretch[1] - stretch[0] >= _STILL_MIN_S - _TIME_TOLERANCE_S
        ],
        span=span,
        tolerance_s=max(reading.median_dt for reading in stillness),
        streams=streams,
        stillness=stillness,
        moves=any(reading.moves for reading in stillness),
        start_known=all(r.known_at(span[0], at_start=True) for r in stillness),
        end_known=all(r.known_at(span[1], at_start=False) for r in stillness),
    )


def _moving_robot(ctx: EpisodeContext) -> _RobotStillness | MetricResult:
    """Read the shared stillness, or why it is unavailable."""

    robot = _robot_stillness(ctx)
    if isinstance(robot, str):
        return not_applicable(robot)
    if not robot.moves:
        return not_applicable(_NEVER_MOVES)
    return robot


def _stretch_result(
    robot: _RobotStillness,
    stretch: tuple[float, float] | None,
    evidence: dict[str, Any] | None = None,
) -> MetricResult:
    """Report one stretch's length, with its window when there is one.

    Parameters
    ----------
    robot : _RobotStillness
        The shared stillness the stretch came from.
    stretch : tuple[float, float] or None
        The stretch, or `None` when there is none, which reads 0 s.
    evidence : dict[str, Any] or None
        Further evidence to carry.

    Returns
    -------
    MetricResult
        `report_only`, in seconds.
    """

    evidence = dict(evidence or {})
    if stretch is None:
        return MetricResult(
            value=0.0, unit="s", status=MetricStatus.REPORT_ONLY, evidence=evidence
        )
    evidence["window_s"] = _window(stretch)
    return MetricResult(
        value=_seconds(stretch[1] - stretch[0]),
        unit="s",
        status=MetricStatus.REPORT_ONLY,
        evidence=evidence,
        support=robot.support([stretch]),
    )


@metric(
    level=Level.EPISODE,
    family=Family.MOTION,
    requires=_REQUIRES_EPISODE,
    label="idle lead-in",
)
def idle_lead_s(ctx: EpisodeContext) -> MetricResult:
    """How long every joint sits still before the recording first moves.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to measure.

    Returns
    -------
    MetricResult
        `report_only` in seconds, 0 when the recording moves from its start,
        with the stretch in `evidence["window_s"]` otherwise.
        `not_applicable` when a joint-position stream can't be read,
        the streams share too little time, the joints never move,
        or the recording starts on an unknown step and no lead-in follows it.
    """

    robot = _moving_robot(ctx)
    if isinstance(robot, MetricResult):
        return robot
    lead = robot.lead()
    if lead is None and not robot.start_known:
        return not_applicable(_START_UNKNOWN)
    return _stretch_result(robot, lead)


@metric(
    level=Level.EPISODE,
    family=Family.MOTION,
    requires=_REQUIRES_EPISODE,
    label="in-task pause",
)
def longest_mid_pause_s(ctx: EpisodeContext) -> MetricResult:
    """How long the longest pause between the lead-in and the tail lasts.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to measure.

    Returns
    -------
    MetricResult
        `report_only` in seconds, 0 when the recording never pauses mid-task,
        with the longest pause in `evidence["window_s"]` otherwise
        and the number of pauses in `evidence["n_pauses"]`.
        `not_applicable` when a joint-position stream can't be read,
        the streams share too little time, or the joints never move.
    """

    robot = _moving_robot(ctx)
    if isinstance(robot, MetricResult):
        return robot
    pauses = robot.pauses()
    longest = max(pauses, key=lambda pause: pause[1] - pause[0], default=None)
    return _stretch_result(robot, longest, {"n_pauses": len(pauses)})


@metric(
    level=Level.EPISODE,
    family=Family.MOTION,
    requires=_REQUIRES_EPISODE,
    label="idle tail",
)
def idle_tail_s(ctx: EpisodeContext) -> MetricResult:
    """How long every joint sits still after the recording last moves.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to measure.

    Returns
    -------
    MetricResult
        `report_only` in seconds, 0 when the recording moves up to its end,
        with the stretch in `evidence["window_s"]` otherwise.
        `not_applicable` when a joint-position stream can't be read,
        the streams share too little time, the joints never move,
        or the recording ends on an unknown step and no tail precedes it.
    """

    robot = _moving_robot(ctx)
    if isinstance(robot, MetricResult):
        return robot
    tail = robot.tail()
    if tail is None and not robot.end_known:
        return not_applicable(_END_UNKNOWN)
    return _stretch_result(robot, tail)


@metric(
    level=Level.EPISODE,
    family=Family.MOTION,
    requires=_REQUIRES_EPISODE,
    label="inspection range",
)
def suggested_inspection_range_s(ctx: EpisodeContext) -> MetricResult:
    """The range between the idle lead-in and the idle tail, where the task happens.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to measure.

    Returns
    -------
    MetricResult
        `report_only`: the range's length in seconds, the range itself in
        `evidence["window_s"]`. Without a lead-in it starts at the recording's start,
        and without a tail it ends at the recording's end.
        `not_applicable` when a joint-position stream can't be read,
        the streams share too little time, the joints never move,
        either end without a stretch is an unknown step,
        or the lead-in and the tail meet.
    """

    robot = _moving_robot(ctx)
    if isinstance(robot, MetricResult):
        return robot
    lead, tail = robot.lead(), robot.tail()
    if lead is None and not robot.start_known:
        return not_applicable(_START_UNKNOWN)
    if tail is None and not robot.end_known:
        return not_applicable(_END_UNKNOWN)
    start = lead[1] if lead is not None else robot.span[0]
    end = tail[0] if tail is not None else robot.span[1]
    if end - start <= _TIME_TOLERANCE_S:
        return not_applicable("still from start to end")
    return _stretch_result(robot, (start, end))


@metric(
    level=Level.EPISODE,
    family=Family.MOTION,
    requires=_REQUIRES_EPISODE,
    label="motion at episode end",
)
def end_motion_ratio(ctx: EpisodeContext) -> MetricResult:
    """How fast the joints still move at the recording's end, against their usual speed.

    For each joint-position stream, the median relative speed over the last
    `_END_WINDOW_S` of the shared span, divided by the median over the stream's
    moving steps. The highest ratio across the streams is reported:
    near 1, the recording ends at its usual moving speed; near 0, it ends still.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to measure.

    Returns
    -------
    MetricResult
        `report_only` as a ratio, with the end window in `evidence["window_s"]`
        and the stream that gave it in `evidence["stream"]`.
        `not_applicable` when a joint-position stream can't be read,
        the streams share too little time, the joints never move,
        or the end window holds no known step.
    """

    robot = _moving_robot(ctx)
    if isinstance(robot, MetricResult):
        return robot
    window = (robot.span[1] - _END_WINDOW_S, robot.span[1])

    best: tuple[float, Stream] | None = None
    for stream, reading in zip(robot.streams, robot.stillness, strict=True):
        if not reading.moves:
            continue
        times = reading.timestamps
        in_window = [
            speed
            for step, speed in enumerate(reading.step_speed)
            if speed is not None
            and times[step] >= window[0] - _TIME_TOLERANCE_S
            and times[step + 1] <= window[1] + _TIME_TOLERANCE_S
        ]
        moving = [
            speed
            for speed in reading.step_speed
            if speed is not None and speed >= _STILL_SPEED_RATIO
        ]
        if not in_window or not moving:
            continue
        ratio = statistics.median(in_window) / statistics.median(moving)
        if best is None or ratio > best[0]:
            best = (ratio, stream)

    if best is None:
        return not_applicable(f"the last {_END_WINDOW_S:g} s holds no known step")
    return MetricResult(
        value=round(best[0], 3),
        unit="ratio",
        status=MetricStatus.REPORT_ONLY,
        evidence={"window_s": _window(window), "stream": _stream_label(best[1])},
        support=robot.support([window]),
    )


@metric(
    level=Level.EPISODE,
    family=Family.MOTION,
    requires=_REQUIRES_EPISODE,
    label="robot idle",
)
def robot_idle_s(ctx: EpisodeContext) -> MetricResult:
    """How long every joint-position stream sits still at once, in total.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to measure.

    Returns
    -------
    MetricResult
        `report_only` in seconds, with each shared stretch in `evidence["stretches_s"]`
        and as a support interval. A recording whose joints never move reads its
        whole span, less any gap.
        `not_applicable` when a joint-position stream can't be read,
        or the streams share too little time.
    """

    robot = _robot_stillness(ctx)
    if isinstance(robot, str):
        return not_applicable(robot)
    return MetricResult(
        value=_seconds(sum(end - start for start, end in robot.stretches)),
        unit="s",
        status=MetricStatus.REPORT_ONLY,
        evidence={
            "stretches_s": [_window(stretch) for stretch in robot.stretches],
            "n_streams": len(robot.streams),
        },
        support=robot.support(robot.stretches),
    )


@metric(
    level=Level.STREAM,
    family=Family.MOTION,
    requires=_REQUIRES_STREAM,
    label="arm idle",
)
def arm_idle_s(ctx: StreamContext) -> MetricResult:
    """How long one joint-position stream, one arm when the arms are split, sits still.

    Parameters
    ----------
    ctx : StreamContext
        The joint-position stream to measure.

    Returns
    -------
    MetricResult
        `report_only` in seconds, with each stretch in `evidence["stretches_s"]`
        and as a support interval, and the stream's instance in `evidence["instance"]`.
        A stream that never moves reads its whole duration, less any gap.
        `not_applicable` when the payload is not a `FramePayload`,
        no channel can be read, or no step is known.
    """

    reading = _stillness(ctx)
    if isinstance(reading, str):
        return not_applicable(reading)
    stretches = reading.stretches_s()
    return MetricResult(
        value=_seconds(sum(end - start for start, end in stretches)),
        unit="s",
        status=MetricStatus.REPORT_ONLY,
        evidence={
            "stretches_s": [_window(stretch) for stretch in stretches],
            "instance": ctx.stream.instance,
        },
        support=support_for(
            list(range(len(reading.timestamps))),
            [(first, last + 1) for first, last in reading.stretches],
        ),
    )
