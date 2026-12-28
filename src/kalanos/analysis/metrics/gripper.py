"""The gripper metrics of the motion family: how each gripper opens and closes.

Five report-only metrics read the gripper-width streams:

- gripper_transitions counts every open and every close, per gripper;
- gripper_transitions_per_s divides that count by the recording's duration;
- grasp_attempts counts the closes;
- regrasp_candidates counts a reopen followed by a close near the same arm pose;
- suspected_empty_grasps counts the closes that reach the calibrated closed position
  with no contact or load signal rising.

They are an inspection aid, never a defect verdict:
a retry or an empty close is something to look at,
and moving the gripper says nothing about whether the task succeeded.
Every threshold here is an uncalibrated candidate.
A retry made with an open gripper, by moving the arm away and back, is not detected.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import math
import statistics
from dataclasses import dataclass
from typing import Literal

# External
import polars as pl

# Internal
from kalanos.analysis.metrics.idle import (
    _TIME_TOLERANCE_S,
    _aligned,
    _seconds,
    _stream_label,
    _support,
    _window,
)
from kalanos.analysis.metrics.motion import _channel_values, _every_channel_skipped
from kalanos.analysis.metrics.registry import metric
from kalanos.analysis.metrics.results import not_applicable
from kalanos.analysis.models.binding import ActuatorKind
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


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

_GRIPPER_WIDTH = "proprio.gripper_width"
_JOINT_POSITION = "proprio.joint_position"
_GRASP_CONTACT = "proprio.grasp_contact"

# Streams read whole as a contact or load signal.
_CONTACT_STREAMS = (_GRASP_CONTACT, "extero.taxel_pressure", "proprio.ee_wrench")

# Streams whose gripper channels alone are a load signal.
_GRIPPER_LOAD_STREAMS = ("proprio.joint_torque", "proprio.motor_current")

# A gripper is closed at or below this share of its span from the low end.
# An uncalibrated candidate, like every threshold below.
_CLOSED_BAND = 0.25

# A gripper is open at or above this share of its span.
# Between the two bands it keeps its last state, so a partial close is no transition.
_OPEN_BAND = 0.50

# A new band must hold this long to count, so a one-sample glitch is no transition.
_HOLD_S = 0.1

# Without declared limits, a span under this many noise steps is noise:
# the gripper never moves. A noise step is a non-zero step under half the span.
_MIN_SPAN_STEPS = 10.0

# Two closes are at the same pose when every arm joint moved at most this share
# of its own range over the recording between them.
_SAME_POSE_RATIO = 0.10

# A close settling within this share of the declared span from the lower limit
# reached the position an empty gripper closes to.
_EMPTY_CLOSE_RATIO = 0.10

# A continuous contact signal is in contact when its median magnitude while closed
# exceeds the median over the open stretch before by this share of its p5-p95 range.
_CONTACT_RISE_RATIO = 0.20

_REQUIRES = Requires()

_NO_GRIPPER = "no gripper channel"
_NO_CALIBRATION = "no calibrated closed position"
_NO_CONTACT = "no contact or load signal"


# ░█▄█░█▀█░█▀▄░█▀▀░█░░░█▀▀
# ░█░█░█░█░█░█░█▀▀░█░░░▀▀█
# ░▀░▀░▀▀▀░▀▀░░▀▀▀░▀▀▀░▀▀▀


@dataclass(frozen=True)
class _Transition:
    """One gripper changing band, open to closed or closed to open.

    Attributes
    ----------
    kind : {"open", "close"}
        The band the gripper entered.
    window : tuple[float, float]
        From the first row out of the previous band to the first row in the new one,
        in seconds.
    row : int
        The first row in the new band.
    """

    kind: Literal["open", "close"]
    window: tuple[float, float]
    row: int


@dataclass(frozen=True)
class _Gripper:
    """One gripper channel, read and split into transitions.

    Attributes
    ----------
    label : str
        The channel's declared name,
        prefixed with the stream's instance when it has one.
    stream : Stream
        The gripper-width stream the channel lives in.
    channel : str
        The channel's column name.
    timestamps : list[float]
        The stream's timestamps.
    values : list[float or None]
        One value per row, `None` where it is missing.
    limits : tuple[float, float] or None
        The binding's declared limits, the lower one fully closed.
    moves : bool
        Whether the gripper moves at all; one that doesn't has no transitions.
    transitions : list[_Transition]
        Every transition, in order.
    duration_s : float
        From the first timestamp to the last.
    """

    label: str
    stream: Stream
    channel: str
    timestamps: list[float]
    values: list[float | None]
    limits: tuple[float, float] | None
    moves: bool
    transitions: list[_Transition]
    duration_s: float

    @property
    def closes(self) -> list[_Transition]:
        """The transitions into the closed band.

        Returns
        -------
        list[_Transition]
            Every `close` transition, in order.
        """

        return [t for t in self.transitions if t.kind == "close"]

    def hold(self, index: int) -> tuple[float, float]:
        """The time a transition's band holds: from its end to the next one's start.

        Parameters
        ----------
        index : int
            The transition's position in `transitions`.

        Returns
        -------
        tuple[float, float]
            From the transition's end to the next transition's start,
            or to the last timestamp when it is the last.
        """

        end = (
            self.transitions[index + 1].window[0]
            if index + 1 < len(self.transitions)
            else self.timestamps[-1]
        )
        return (self.transitions[index].window[1], end)

    def before(self, index: int) -> tuple[float, float]:
        """The time before a transition, back to the previous one's end.

        Parameters
        ----------
        index : int
            The transition's position in `transitions`.

        Returns
        -------
        tuple[float, float]
            From the previous transition's end, or the first timestamp,
            to the transition's start.
        """

        start = (
            self.transitions[index - 1].window[1] if index > 0 else self.timestamps[0]
        )
        return (start, self.transitions[index].window[0])


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _band(normalised: float) -> Literal["open", "close"] | None:
    """Name the band a normalised gripper value falls in, `None` between them."""

    if normalised <= _CLOSED_BAND:
        return "close"
    if normalised >= _OPEN_BAND:
        return "open"
    return None


def _transitions(
    timestamps: list[float], values: list[float | None], low: float, span: float
) -> list[_Transition]:
    """Split one gripper channel into transitions between the open and closed bands.

    The state starts unknown and is set by the first sample in either band,
    without counting a transition.
    After that, entering the other band and holding it for `_HOLD_S` is one transition;
    leaving it sooner cancels it.
    Missing samples are skipped, and the state carries across them.

    Parameters
    ----------
    timestamps : list[float]
        The stream's timestamps.
    values : list[float or None]
        The channel's value per row.
    low : float
        The value at the bottom of the span.
    span : float
        The span's width, positive.

    Returns
    -------
    list[_Transition]
        Every transition, in order.
    """

    transitions: list[_Transition] = []
    state: Literal["open", "close"] | None = None
    last_in_state: int | None = None
    entry: int | None = None
    for row, value in enumerate(values):
        if value is None:
            continue
        band = _band((value - low) / span)
        if state is None:
            if band is not None:
                state, last_in_state = band, row
            continue
        if band == state:
            entry, last_in_state = None, row
            continue
        if band is None:
            entry = None
            continue
        if entry is None:
            entry = row
        if timestamps[row] - timestamps[entry] >= _HOLD_S - _TIME_TOLERANCE_S:
            assert last_in_state is not None
            left = min(last_in_state + 1, entry)
            transitions.append(
                _Transition(
                    kind=band, window=(timestamps[left], timestamps[entry]), row=entry
                )
            )
            state, last_in_state, entry = band, row, None
    return transitions


def _label(stream: Stream, name: str) -> str:
    """Name a gripper: the channel's declared name, behind the stream's instance."""

    return f"{stream.instance}:{name}" if stream.instance else name


def _grippers(ctx: EpisodeContext) -> list[_Gripper] | str:
    """Read every gripper channel of an episode, or say why none can be read.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to read.

    Returns
    -------
    list[_Gripper] or str
        One entry per readable gripper channel, in episode order.
        `_NO_GRIPPER` when the episode has no gripper-width stream,
        or the reason none of its channels can be read.
    """

    streams = ctx.streams_of(_GRIPPER_WIDTH)
    if not streams:
        return _NO_GRIPPER
    grippers: list[_Gripper] = []
    reason = "no gripper channel can be read"
    for stream in streams:
        # Step 1: the stream must be a table of three rows or more.
        payload = stream.payload
        if not isinstance(payload, FramePayload):
            reason = f"{_stream_label(stream)}: payload is not a FramePayload"
            continue
        timestamps = [float(time) for time in stream.timestamps.to_list()]
        if len(timestamps) < 3:
            reason = f"{_stream_label(stream)}: fewer than 3 samples"
            continue
        stream_ctx = StreamContext(stream=stream, is_regular=stream.is_regular)
        channel_values, angles = _channel_values(stream_ctx, payload.frame)
        skipped = _every_channel_skipped(channel_values, angles)
        if skipped:
            reason = f"{_stream_label(stream)}: {skipped}"
            continue

        # Step 2: each channel's span, from its limits or its own values.
        for channel in stream.channels:
            if channel.name not in channel_values:
                continue
            values = _aligned(payload.frame[channel.name], channel_values[channel.name])
            known = [value for value in values if value is not None]
            if not known:
                reason = (
                    f"{_stream_label(stream)}: every {channel.name} value is missing"
                )
                continue
            limits = channel.binding.limits if channel.binding is not None else None
            low, high = limits if limits is not None else (min(known), max(known))
            span = high - low
            moves = span > 0
            if moves and limits is None:
                # Steps of half the span or more are moves, not noise:
                # a gripper reporting only open or closed has no noise step at all.
                noise = [
                    abs(b - a)
                    for a, b in zip(known, known[1:], strict=False)
                    if 0 < abs(b - a) < span / 2
                ]
                moves = not noise or span >= _MIN_SPAN_STEPS * statistics.median(noise)

            # Step 3: split a moving gripper into transitions.
            label = _label(stream, channel.declared_name or channel.name)
            taken = {gripper.label for gripper in grippers}
            suffix = 2
            unique = label
            while unique in taken:
                unique, suffix = f"{label}#{suffix}", suffix + 1
            grippers.append(
                _Gripper(
                    label=unique,
                    stream=stream,
                    channel=channel.name,
                    timestamps=timestamps,
                    values=values,
                    limits=limits,
                    moves=moves,
                    transitions=_transitions(timestamps, values, low, span)
                    if moves
                    else [],
                    duration_s=timestamps[-1] - timestamps[0],
                )
            )
    return grippers or reason


def _arm_pose(ctx: EpisodeContext, gripper: _Gripper) -> Stream | None:
    """Find the joint-position stream of a gripper's arm.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to search.
    gripper : _Gripper
        The gripper whose arm is wanted.

    Returns
    -------
    Stream or None
        The joint-position stream with the gripper's instance; when none has it and
        the episode has exactly one joint-position stream, that one; else `None`.
        A stream without a `FramePayload` counts as none.
    """

    joints = [
        stream
        for stream in ctx.streams_of(_JOINT_POSITION)
        if isinstance(stream.payload, FramePayload)
    ]
    matched = [s for s in joints if s.instance == gripper.stream.instance]
    if matched:
        return matched[0]
    return joints[0] if len(joints) == 1 else None


def _nearest(times: list[float], values: list[float | None], time_s: float) -> float:
    """The known value at the row nearest `time_s`; `values` holds at least one."""

    rows = [row for row, value in enumerate(values) if value is not None]
    row = min(rows, key=lambda r: abs(times[r] - time_s))
    value = values[row]
    assert value is not None
    return value


def _column(frame: pl.DataFrame, name: str) -> list[float | None]:
    """Read one column as floats, `None` where a value is missing or not finite."""

    values = frame[name].cast(pl.Float64, strict=False).to_list()
    return [v if v is not None and math.isfinite(v) else None for v in values]


def _pose_near(joints: Stream, t1: float, t2: float) -> bool:
    """Whether an arm sits at the same pose at two times.

    Parameters
    ----------
    joints : Stream
        The arm's joint-position stream, with a `FramePayload`.
    t1, t2 : float
        The two times, in seconds.

    Returns
    -------
    bool
        Whether every joint with a non-zero range over the recording moved
        at most `_SAME_POSE_RATIO` of that range between the samples nearest each time.
    """

    payload = joints.payload
    assert isinstance(payload, FramePayload)
    times = [float(time) for time in joints.timestamps.to_list()]
    for channel in joints.channels:
        values = _column(payload.frame, channel.name)
        known = [value for value in values if value is not None]
        if not known or max(known) == min(known):
            continue
        spread = max(known) - min(known)
        if (
            abs(_nearest(times, values, t1) - _nearest(times, values, t2))
            > _SAME_POSE_RATIO * spread
        ):
            return False
    return True


def _contact_signals(
    ctx: EpisodeContext, gripper: _Gripper
) -> list[tuple[Stream, str]]:
    """List the contact or load channels that can speak for one gripper.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to search.
    gripper : _Gripper
        The gripper they should speak for.

    Returns
    -------
    list[tuple[Stream, str]]
        Each (stream, channel name) pair: every channel of a contact, taxel-pressure
        or wrench stream, and the gripper channels of a torque or current stream.
        Pairs from a stream with the gripper's instance when any exist,
        else those from streams with no instance.
    """

    pairs: list[tuple[Stream, str]] = []
    for stream in ctx.streams:
        if not isinstance(stream.payload, FramePayload):
            continue
        if stream.taxonomy_type in _CONTACT_STREAMS:
            pairs.extend((stream, channel.name) for channel in stream.channels)
        elif stream.taxonomy_type in _GRIPPER_LOAD_STREAMS:
            pairs.extend(
                (stream, channel.name)
                for channel in stream.channels
                if channel.binding is not None
                and channel.binding.actuator == ActuatorKind.GRIPPER
            )
    instance = gripper.stream.instance
    own = [pair for pair in pairs if instance and pair[0].instance == instance]
    return own or [pair for pair in pairs if pair[0].instance is None]


def _p5_p95(values: list[float]) -> float:
    """The range between the 5th and 95th percentiles of a list of two or more."""

    cuts = statistics.quantiles(values, n=20, method="inclusive")
    return cuts[18] - cuts[0]


def _in_contact(
    signals: list[tuple[Stream, str]],
    hold: tuple[float, float],
    before: tuple[float, float],
) -> bool:
    """Whether any contact or load signal shows contact while a gripper is closed.

    A contact-flag stream, or a boolean channel, shows it when any sample
    in `hold` is true.
    A numeric stream shows it when the median of its per-row magnitude, the norm
    across the listed channels, rises during `hold` above its median during `before`
    by more than `_CONTACT_RISE_RATIO` of its p5-p95 range.
    With no sample in `before`, the stream's 5th percentile stands in for it.

    Parameters
    ----------
    signals : list[tuple[Stream, str]]
        The (stream, channel name) pairs to read.
    hold : tuple[float, float]
        The closed stretch, in seconds.
    before : tuple[float, float]
        The open stretch before the close, in seconds.

    Returns
    -------
    bool
        Whether any signal shows contact.
    """

    by_stream: dict[int, tuple[Stream, list[str]]] = {}
    for stream, name in signals:
        by_stream.setdefault(id(stream), (stream, []))[1].append(name)

    def inside(time: float, window: tuple[float, float]) -> bool:
        return window[0] - _TIME_TOLERANCE_S <= time <= window[1] + _TIME_TOLERANCE_S

    for stream, names in by_stream.values():
        payload = stream.payload
        assert isinstance(payload, FramePayload)
        times = [float(time) for time in stream.timestamps.to_list()]
        frame = payload.frame
        flags = stream.taxonomy_type == _GRASP_CONTACT
        if flags or any(frame[name].dtype == pl.Boolean for name in names):
            for name in names:
                values = _column(frame, name)
                if any(
                    value is not None and value > 0.5 and inside(time, hold)
                    for time, value in zip(times, values, strict=True)
                ):
                    return True
            continue
        columns = [_column(frame, name) for name in names]
        magnitude: list[tuple[float, float]] = []
        for row, time in enumerate(times):
            row_values = [column[row] for column in columns]
            if all(value is not None for value in row_values):
                magnitude.append(
                    (time, math.sqrt(sum(v * v for v in row_values if v is not None)))
                )
        if len(magnitude) < 2:
            continue
        spread = _p5_p95([m for _, m in magnitude])
        during = [m for t, m in magnitude if inside(t, hold)]
        if spread <= 0 or not during:
            continue
        prior = [m for t, m in magnitude if inside(t, before)]
        baseline = (
            statistics.median(prior)
            if prior
            else statistics.quantiles([m for _, m in magnitude], n=20)[0]
        )
        if statistics.median(during) - baseline > _CONTACT_RISE_RATIO * spread:
            return True
    return False


def _empty_closes(ctx: EpisodeContext, gripper: _Gripper) -> list[_Transition] | str:
    """Find the closes that reach the calibrated closed position with no contact.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to read.
    gripper : _Gripper
        The gripper to read.

    Returns
    -------
    list[_Transition] or str
        The suspected empty closes, in order,
        or `_NO_CALIBRATION` or `_NO_CONTACT` when the gripper can't be judged.
    """

    if gripper.limits is None:
        return _NO_CALIBRATION
    signals = _contact_signals(ctx, gripper)
    if not signals:
        return _NO_CONTACT
    low, high = gripper.limits
    empty: list[_Transition] = []
    for index, transition in enumerate(gripper.transitions):
        if transition.kind != "close":
            continue
        hold = gripper.hold(index)
        settled = [
            value
            for time, value in zip(gripper.timestamps, gripper.values, strict=True)
            if value is not None
            and hold[0] - _TIME_TOLERANCE_S <= time <= hold[1] + _TIME_TOLERANCE_S
        ]
        if not settled:
            continue
        if (statistics.median(settled) - low) / (
            high - low
        ) > _EMPTY_CLOSE_RATIO or _in_contact(signals, hold, gripper.before(index)):
            continue
        empty.append(transition)
    return empty


def _readable(ctx: EpisodeContext) -> list[_Gripper] | MetricResult:
    """Read the grippers, or the `not_applicable` result saying why none can be read."""

    grippers = _grippers(ctx)
    if isinstance(grippers, str):
        return not_applicable(grippers)
    return grippers


def _count_result(
    grippers: list[_Gripper],
    by_gripper: dict[str, int],
    windows: list[tuple[float, float]],
    evidence: dict | None = None,
) -> MetricResult:
    """Report a count over the grippers, with each window and the first as `window_s`.

    Parameters
    ----------
    grippers : list[_Gripper]
        The grippers counted; the first one's stream locates the windows.
    by_gripper : dict[str, int]
        The count per gripper label.
    windows : list[tuple[float, float]]
        The time window of each counted event, in order.
    evidence : dict or None
        Further evidence to carry.

    Returns
    -------
    MetricResult
        `report_only`, in `count`.
    """

    evidence = {"by_gripper": by_gripper, **(evidence or {})}
    if windows:
        evidence["windows_s"] = [_window(window) for window in windows]
        evidence["window_s"] = _window(windows[0])
    return MetricResult(
        value=float(sum(by_gripper.values())),
        unit="count",
        status=MetricStatus.REPORT_ONLY,
        evidence=evidence,
        support=_support(grippers[0].timestamps, windows),
    )


@metric(
    level=Level.EPISODE,
    family=Family.MOTION,
    requires=_REQUIRES,
    label="gripper transitions",
)
def gripper_transitions(ctx: EpisodeContext) -> MetricResult:
    """How many times the grippers open or close, in total.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to measure.

    Returns
    -------
    MetricResult
        `report_only` as a count, with the count per gripper in `evidence["by_gripper"]`
        and each transition in `evidence["transitions"]`.
        `not_applicable` when the recording has no gripper channel,
        or none can be read.
    """

    grippers = _readable(ctx)
    if isinstance(grippers, MetricResult):
        return grippers
    return MetricResult(
        value=float(sum(len(g.transitions) for g in grippers)),
        unit="count",
        status=MetricStatus.REPORT_ONLY,
        evidence={
            "by_gripper": {g.label: len(g.transitions) for g in grippers},
            "transitions": [
                {"gripper": g.label, "kind": t.kind, "window_s": _window(t.window)}
                for g in grippers
                for t in g.transitions
            ],
        },
        support=_support(
            grippers[0].timestamps,
            [t.window for g in grippers for t in g.transitions],
        ),
    )


@metric(
    level=Level.EPISODE,
    family=Family.MOTION,
    requires=_REQUIRES,
    label="gripper transition rate",
)
def gripper_transitions_per_s(ctx: EpisodeContext) -> MetricResult:
    """How many times per second the grippers open or close.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to measure.

    Returns
    -------
    MetricResult
        `report_only` in `1/s`: every transition over the time the gripper streams
        cover, with each gripper's own rate in `evidence["by_gripper"]`.
        `not_applicable` when the recording has no gripper channel,
        none can be read, or the gripper streams cover no time.
    """

    grippers = _readable(ctx)
    if isinstance(grippers, MetricResult):
        return grippers
    start = min(g.timestamps[0] for g in grippers)
    end = max(g.timestamps[-1] for g in grippers)
    if end - start <= _TIME_TOLERANCE_S:
        return not_applicable("the gripper streams cover no time")
    return MetricResult(
        value=_seconds(sum(len(g.transitions) for g in grippers) / (end - start)),
        unit="1/s",
        status=MetricStatus.REPORT_ONLY,
        evidence={
            "by_gripper": {
                g.label: _seconds(len(g.transitions) / g.duration_s)
                if g.duration_s > 0
                else None
                for g in grippers
            }
        },
    )


@metric(
    level=Level.EPISODE,
    family=Family.MOTION,
    requires=_REQUIRES,
    label="grasp attempts",
)
def grasp_attempts(ctx: EpisodeContext) -> MetricResult:
    """How many times the grippers close, in total.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to measure.

    Returns
    -------
    MetricResult
        `report_only` as a count,
        with the count per gripper in `evidence["by_gripper"]`,
        each close in `evidence["windows_s"]` and the first in `evidence["window_s"]`.
        `not_applicable` when the recording has no gripper channel,
        or none can be read.
    """

    grippers = _readable(ctx)
    if isinstance(grippers, MetricResult):
        return grippers
    windows = sorted(close.window for g in grippers for close in g.closes)
    return _count_result(grippers, {g.label: len(g.closes) for g in grippers}, windows)


@metric(
    level=Level.EPISODE,
    family=Family.MOTION,
    requires=_REQUIRES,
    label="regrasp candidates",
)
def regrasp_candidates(ctx: EpisodeContext) -> MetricResult:
    """How many times a gripper reopens and closes again near the same arm pose.

    A candidate is a close, an open and a close in a row on one gripper,
    whose two closes find every joint of the gripper's arm within
    `_SAME_POSE_RATIO` of that joint's range over the recording.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to measure.

    Returns
    -------
    MetricResult
        `report_only` as a count,
        with the count per gripper in `evidence["by_gripper"]`,
        each candidate from the reopen's start to the reclose's end in
        `evidence["windows_s"]`, and the first in `evidence["window_s"]`.
        `not_applicable` when the recording has no gripper channel, none can be read,
        or a gripper that closes twice or more has no arm pose to compare.
    """

    grippers = _readable(ctx)
    if isinstance(grippers, MetricResult):
        return grippers
    by_gripper: dict[str, int] = {}
    windows: list[tuple[float, float]] = []
    for gripper in grippers:
        by_gripper[gripper.label] = 0
        if len(gripper.closes) < 2:
            continue
        joints = _arm_pose(ctx, gripper)
        if joints is None:
            return not_applicable(f"no arm pose for {gripper.label}")
        steps = gripper.transitions
        for first, reopen, reclose in zip(steps, steps[1:], steps[2:], strict=False):
            if (first.kind, reopen.kind, reclose.kind) != ("close", "open", "close"):
                continue
            if _pose_near(joints, first.window[1], reclose.window[1]):
                by_gripper[gripper.label] += 1
                windows.append((reopen.window[0], reclose.window[1]))
    return _count_result(grippers, by_gripper, sorted(windows))


@metric(
    level=Level.EPISODE,
    family=Family.MOTION,
    requires=_REQUIRES,
    label="suspected empty grasps",
)
def suspected_empty_grasps(ctx: EpisodeContext) -> MetricResult:
    """How many closes reach the calibrated closed position with no contact or load.

    A close counts when the median of the gripper's values while it stays closed
    sits within `_EMPTY_CLOSE_RATIO` of its declared span from the lower limit,
    and no contact or load signal shows contact over that stretch.
    Only grippers with declared limits and a contact or load signal are read.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to measure.

    Returns
    -------
    MetricResult
        `report_only` as a count, with the count per gripper read in
        `evidence["by_gripper"]`, each suspected close in `evidence["windows_s"]`,
        the first in `evidence["window_s"]`, and every gripper left out with its reason
        in `evidence["skipped"]`.
        `not_applicable` when the recording has no gripper channel, none can be read,
        no gripper declares limits, or none of those has a contact or load signal.
    """

    grippers = _readable(ctx)
    if isinstance(grippers, MetricResult):
        return grippers
    calibrated = [g for g in grippers if g.limits is not None]
    if not calibrated:
        return not_applicable(_NO_CALIBRATION)
    skipped = {g.label: _NO_CALIBRATION for g in grippers if g.limits is None}
    signals = {g.label: _contact_signals(ctx, g) for g in calibrated}
    readable = [g for g in calibrated if signals[g.label]]
    if not readable:
        return not_applicable(_NO_CONTACT)
    skipped.update({g.label: _NO_CONTACT for g in calibrated if not signals[g.label]})

    by_gripper: dict[str, int] = {}
    windows: list[tuple[float, float]] = []
    for gripper in readable:
        closes = _empty_closes(ctx, gripper)
        assert not isinstance(closes, str)
        by_gripper[gripper.label] = len(closes)
        windows.extend(close.window for close in closes)
    evidence = {"skipped": skipped} if skipped else None
    return _count_result(readable, by_gripper, sorted(windows), evidence)
