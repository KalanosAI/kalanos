"""How far a tabletop pick and place got: approach, grasp, lift and placement.

One report-only metric, `pick_place_stages`, reads recorded signals alone:
the gripper's position and command, contact signals and the end effector's height.
Each stage is completed, not completed, not reached or unknown.
A stage the recording holds no evidence for is unknown, never a failure or a pass.

The stages say nothing about whether the task succeeded, and nothing here is graded.
Every threshold of the profile is an uncalibrated candidate.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import math
import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

# External
import polars as pl
from pydantic import BaseModel, ConfigDict

# Internal
from kalanos.analysis.metrics.gripper import (
    _CONTACT_RISE_RATIO,
    _EMPTY_CLOSE_RATIO,
    _GRASP_CONTACT,
    _NO_GRIPPER,
    _OPEN_BAND,
    _column,
    _contact_signals,
    _empty_closes,
    _Gripper,
    _grippers,
    _p5_p95,
)
from kalanos.analysis.metrics.idle import (
    _TIME_TOLERANCE_S,
    _seconds,
    _stream_label,
    _support,
    _window,
)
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
)
from kalanos.analysis.models.support import TemporalSupport


# ░█▄█░█▀█░█▀▄░█▀▀░█░░░█▀▀
# ░█░█░█░█░█░█░█▀▀░█░░░▀▀█
# ░▀░▀░▀▀▀░▀▀░░▀▀▀░▀▀▀░▀▀▀


class PickPlaceProfile(BaseModel):
    """What counts as each stage of one kind of pick and place.

    Attributes
    ----------
    id : str
        The profile's name, reported with every result.
    version : int
        Raised whenever a rule or a threshold changes.
    hold_gap : float
        How much more open than commanded a gripper holding something stays,
        as a share of its span, beyond its usual offset while open.
    hold_min_s : float
        The shortest hold.
    hold_join_s : float
        Holds closer together than this are one.
    still_s : float
        How long the gripper and its command must have been still to read a hold.
    still_band : float
        The share of the span either may move within `still_s` and still be still.
    max_open_offset : float
        The largest usual offset between command and state while open, as a share of
        the span. Beyond it the two are on different scales and can't be compared.
    close_step : float
        How far a gripper must have closed from its most open position to hold
        something, as a share of the span.
    release_step : float
        How far the command must open after a hold to be a release,
        as a share of the span.
    release_s : float
        How soon after the hold's end that must happen.
    lift_m : float
        The rise of the end effector during a hold that counts as a lift, in metres.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    version: int
    hold_gap: float
    hold_min_s: float
    hold_join_s: float
    still_s: float
    still_band: float
    max_open_offset: float
    close_step: float
    release_step: float
    release_s: float
    lift_m: float


TABLETOP_PICK_PLACE = PickPlaceProfile(
    id="tabletop_pick_place",
    version=1,
    hold_gap=0.08,
    hold_min_s=0.5,
    hold_join_s=0.3,
    still_s=0.25,
    still_band=0.03,
    max_open_offset=0.05,
    close_step=0.10,
    release_step=0.10,
    release_s=1.0,
    lift_m=0.03,
)

_StageName = Literal["approach", "grasp", "lift", "placement"]
_Status = Literal["Completed", "Not completed", "Not reached", "Unknown"]


@dataclass(frozen=True)
class _Stage:
    """One stage's outcome.

    Attributes
    ----------
    name : _StageName
        The stage.
    status : _Status
        Its outcome.
    reason : str
        What the outcome rests on, or what is missing.
    window : tuple[float, float] or None
        Where to look, in seconds; `None` when no event anchors the stage.
    signals : tuple[str, ...]
        The signals the outcome was read from.
    """

    name: _StageName
    status: _Status
    reason: str
    window: tuple[float, float] | None = None
    signals: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Hold:
    """A stretch over which the gripper holds something.

    Attributes
    ----------
    window : tuple[float, float]
        The stretch, in seconds.
    signals : tuple[str, ...]
        The signals that show it.
    cut : bool
        Whether samples are missing at either end,
        so the hold may have lasted longer than the window.
    contact : bool
        Whether a contact signal shows it, and not only a gripper stopped short.
    """

    window: tuple[float, float]
    signals: tuple[str, ...]
    cut: bool
    contact: bool


@dataclass(frozen=True)
class _Command:
    """The gripper's command, on the gripper's own rows and scale.

    Attributes
    ----------
    values : list[float or None]
        One value per gripper row, `None` where it is missing.
    offset : float
        The median of state minus command while both are open, as a share of the span.
    signal : str
        The command channel's name in the evidence.
    """

    values: list[float | None]
    offset: float
    signal: str


@dataclass(frozen=True)
class _Height:
    """The end effector's height over the recording.

    Attributes
    ----------
    times : list[float]
        The sample times, in seconds.
    values : list[float or None]
        One height per sample, in metres, `None` where it is missing.
    signal : str
        The height channel's name in the evidence.
    """

    times: list[float]
    values: list[float | None]
    signal: str


# ░█░█░█▀▀░█░░░█▀█░█▀▀░█▀▄░█▀▀
# ░█▀█░█▀▀░█░░░█▀▀░█▀▀░█▀▄░▀▀█
# ░▀░▀░▀▀▀░▀▀▀░▀░░░▀▀▀░▀░▀░▀▀▀

_GRIPPER_COMMAND = "action.gripper_command"
_EE_POSE = "proprio.ee_pose"
_CONTACT = (_GRASP_CONTACT, "extero.taxel_pressure")

_HEIGHT_NAME = re.compile(r"(?:^|[._/])z(?:_m)?$", re.IGNORECASE)
_ROTATION_NAME = re.compile(r"rot|quat|euler|angle|orient", re.IGNORECASE)


def _signal(stream: Stream, name: str) -> str:
    """Name one channel in evidence: its stream, then its declared name."""

    declared = {c.name: c.declared_name or c.name for c in stream.channels}
    return f"{_stream_label(stream)}: {declared.get(name, name)}"


def _synchronised(stream: Stream, gripper: _Gripper) -> bool:
    """Whether a stream is a table sampled at exactly the gripper's times."""

    return (
        isinstance(stream.payload, FramePayload)
        and stream.timestamps.cast(pl.Float64).to_list() == gripper.timestamps
    )


def _span(gripper: _Gripper) -> tuple[float, float]:
    """The low end and width of a gripper's span: its limits, else its own range."""

    if gripper.limits is not None:
        return gripper.limits[0], gripper.limits[1] - gripper.limits[0]
    known = [value for value in gripper.values if value is not None]
    return min(known), max(known) - min(known)


def _command_values(
    ctx: EpisodeContext, gripper: _Gripper
) -> tuple[list[float | None], str] | str:
    """Read the command that drives a gripper on the gripper's own rows.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to read.
    gripper : _Gripper
        The gripper the command should drive.

    Returns
    -------
    tuple[list[float or None], str] or str
        One value per row and the channel's name in the evidence,
        or the reason there is none.
    """

    channels = [
        (stream, channel.name)
        for stream in ctx.streams_of(_GRIPPER_COMMAND)
        if stream.instance == gripper.stream.instance
        for channel in stream.channels
    ]
    if not channels:
        return "no gripper command"
    if len(channels) > 1:
        return "more than one gripper command"
    stream, name = channels[0]
    if not isinstance(stream.payload, FramePayload):
        return "the gripper command can't be read"
    if not _synchronised(stream, gripper):
        return "the gripper command and state are not synchronised"
    return _column(stream.payload.frame, name), _signal(stream, name)


def _command(
    ctx: EpisodeContext, gripper: _Gripper, profile: PickPlaceProfile
) -> _Command | str:
    """Read a gripper's command and check that the two can be compared.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to read.
    gripper : _Gripper
        The gripper the command should drive.
    profile : PickPlaceProfile
        The profile whose `max_open_offset` bounds the offset while open.

    Returns
    -------
    _Command or str
        The command, or the reason there is none to compare with the gripper.
    """

    read = _command_values(ctx, gripper)
    if isinstance(read, str):
        return read
    values, signal = read
    low, span = _span(gripper)
    if span <= 0:
        return "the gripper reads one constant value"
    offsets = [
        (state - command) / span
        for state, command in zip(gripper.values, values, strict=True)
        if state is not None
        and command is not None
        and min(state - low, command - low) / span >= _OPEN_BAND
    ]
    if not offsets:
        return "the gripper command and state are never open together"
    offset = statistics.median(offsets)
    if abs(offset) > profile.max_open_offset:
        return "the gripper command and state are on different scales"
    return _Command(values=values, offset=offset, signal=signal)


def _holds(
    held: Sequence[bool | None],
    times: list[float],
    signals: tuple[str, ...],
    profile: PickPlaceProfile,
    lead: int = 0,
    *,
    contact: bool,
) -> list[_Hold]:
    """Group held rows into holds, joining close ones and dropping short ones.

    Parameters
    ----------
    held : Sequence[bool or None]
        Whether each row shows something held, `None` where a sample is missing.
    times : list[float]
        The rows' times, in seconds.
    signals : tuple[str, ...]
        The signals the rows were read from.
    profile : PickPlaceProfile
        The profile whose `hold_join_s` and `hold_min_s` apply.
    lead : int
        How many rows before its first held row a hold starts.
    contact : bool
        Whether the rows come from a contact signal.

    Returns
    -------
    list[_Hold]
        Every hold, in order.
    """

    longest_gap = profile.hold_join_s + _TIME_TOLERANCE_S
    runs: list[tuple[int, int]] = []
    for row, is_held in enumerate(held):
        if not is_held:
            continue
        if runs and times[row] - times[runs[-1][1]] <= longest_gap:
            runs[-1] = (runs[-1][0], row)
        else:
            runs.append((row, row))

    def missing(first: int, last: int) -> bool:
        """Whether a sample, or a stretch of rows, is missing between two rows."""

        return any(held[row] is None for row in range(first, last + 1)) or any(
            times[row + 1] - times[row] > longest_gap for row in range(first, last)
        )

    holds = []
    for first, last in runs:
        if times[last] - times[first] < profile.hold_min_s - _TIME_TOLERANCE_S:
            continue
        before = first - lead
        while before > 0 and times[first] - times[before] <= longest_gap:
            before -= 1
        after = last
        while after < len(times) - 1 and times[after] - times[last] <= longest_gap:
            after += 1
        holds.append(
            _Hold(
                window=(times[max(0, first - lead)], times[last]),
                signals=signals,
                cut=missing(max(0, before), first) or missing(last, after),
                contact=contact,
            )
        )
    return holds


def _command_holds(
    gripper: _Gripper, command: _Command, profile: PickPlaceProfile
) -> list[_Hold]:
    """Find where a gripper that closed stays more open than its command.

    An object between the fingers stops them short of the commanded position.
    Both must be still for a hold to start,
    because a moving gripper always trails its command.

    Parameters
    ----------
    gripper : _Gripper
        The gripper to read.
    command : _Command
        Its command.
    profile : PickPlaceProfile
        The profile whose thresholds apply.

    Returns
    -------
    list[_Hold]
        Every hold, in order.
    """

    times = gripper.timestamps
    low, span = _span(gripper)
    step = statistics.median(b - a for a, b in zip(times, times[1:], strict=False))
    if step <= 0:
        return []
    rows = max(2, round(profile.still_s / step))
    state, commanded = pl.col("state"), pl.col("command")

    def still(column: pl.Expr) -> pl.Expr:
        moved = column.rolling_max(rows) - column.rolling_min(rows)
        return moved < profile.still_band * span

    # Near the declared closed position an empty gripper can stop short too.
    lowest = -math.inf
    if gripper.limits is not None:
        lowest = low + _EMPTY_CLOSE_RATIO * span
    frame = pl.DataFrame(
        {"time": times, "state": gripper.values, "command": command.values},
        schema={"time": pl.Float64, "state": pl.Float64, "command": pl.Float64},
    ).select(
        apart=((state - commanded) / span - command.offset > profile.hold_gap)
        & (state > lowest),
        starts=still(state)
        & still(commanded)
        & (state.cum_max() - state >= profile.close_step * span)
        & (pl.col("time") - pl.col("time").shift(rows - 1) <= 2 * profile.still_s),
    )
    # Stillness is needed to start a hold only: the command may move a little
    # while the object is carried.
    held: list[bool | None] = []
    holding = False
    for apart, starts in frame.iter_rows():
        holding = bool(apart) and (holding or bool(starts))
        held.append(None if apart is None else holding)
    signals = (_signal(gripper.stream, gripper.channel), command.signal)
    # A row is still when the rows of `still_s` before it are,
    # so each hold starts that much before its first held row.
    return _holds(held, times, signals, profile, lead=rows - 1, contact=False)


def _contact_rows(
    stream: Stream, names: list[str], gripper: _Gripper
) -> list[bool | None]:
    """Say at which rows a contact signal shows contact while the gripper is closed.

    A contact flag shows it when any channel is true.
    A pressure shows it when the norm across its channels is above its median over
    the open stretch before the close by more than `_CONTACT_RISE_RATIO`
    of its p5-p95 range.

    Parameters
    ----------
    stream : Stream
        The contact stream, synchronised with the gripper.
    names : list[str]
        Its channels.
    gripper : _Gripper
        The gripper it speaks for.

    Returns
    -------
    list[bool or None]
        One value per row, `None` where the signal is missing.
    """

    assert isinstance(stream.payload, FramePayload)
    frame = stream.payload.frame
    columns = [_column(frame, name) for name in names]
    flags = stream.taxonomy_type == _GRASP_CONTACT or any(
        frame[name].dtype == pl.Boolean for name in names
    )
    rows: list[float | None] = []
    for values in zip(*columns, strict=True):
        known = [value for value in values if value is not None]
        if flags:
            rows.append(max(known) if known else None)
        else:
            rows.append(
                math.sqrt(sum(v * v for v in known))
                if len(known) == len(values)
                else None
            )
    readings = [value for value in rows if value is not None]
    contact = [None if value is None else False for value in rows]
    if len(readings) < 2:
        return contact
    spread = _p5_p95(readings)
    if not flags and spread <= 0:
        return contact

    def inside(row: int, window: tuple[float, float]) -> bool:
        return window[0] <= gripper.timestamps[row] <= window[1]

    for index, transition in enumerate(gripper.transitions):
        if transition.kind != "close":
            continue
        threshold = 0.5
        if not flags:
            before = gripper.before(index)
            prior = [
                value
                for row, value in enumerate(rows)
                if value is not None and inside(row, before)
            ]
            if not prior:
                continue
            threshold = statistics.median(prior) + _CONTACT_RISE_RATIO * spread
        hold = gripper.hold(index)
        for row, value in enumerate(rows):
            if value is not None and value > threshold and inside(row, hold):
                contact[row] = True
    return contact


def _contact_holds(
    ctx: EpisodeContext, gripper: _Gripper, profile: PickPlaceProfile
) -> list[_Hold] | None:
    """Find where a contact or pressure signal shows something in a closed gripper.

    Torque and current are left out: fingers closing on each other raise them too.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to read.
    gripper : _Gripper
        The gripper to read.
    profile : PickPlaceProfile
        The profile whose thresholds apply.

    Returns
    -------
    list[_Hold] or None
        Every hold, stream by stream, or `None` when no such signal can be used.
    """

    by_stream: dict[int, tuple[Stream, list[str]]] = {}
    for stream, name in _contact_signals(ctx, gripper):
        if stream.taxonomy_type in _CONTACT and _synchronised(stream, gripper):
            by_stream.setdefault(id(stream), (stream, []))[1].append(name)
    if not by_stream:
        return None
    times = gripper.timestamps
    holds: list[_Hold] = []
    for stream, names in by_stream.values():
        signals = (
            _signal(gripper.stream, gripper.channel),
            _signal(stream, names[0]) if len(names) == 1 else _stream_label(stream),
        )
        rows = _contact_rows(stream, names, gripper)
        holds += _holds(rows, times, signals, profile, contact=True)
    return holds


def _contact_known(ctx: EpisodeContext, gripper: _Gripper) -> bool:
    """Whether every contact or load sample is there to say a close was empty.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to read.
    gripper : _Gripper
        The gripper whose closes are judged.

    Returns
    -------
    bool
        Whether each signal shares the gripper's timestamps,
        and neither it nor the gripper misses a sample.
    """

    for stream, name in _contact_signals(ctx, gripper):
        payload = stream.payload
        if not isinstance(payload, FramePayload) or not _synchronised(stream, gripper):
            return False
        if None in _column(payload.frame, name):
            return False
    return None not in gripper.values


def _never_closes(
    ctx: EpisodeContext, gripper: _Gripper, profile: PickPlaceProfile
) -> bool:
    """Whether a gripper is known to stay open, or at one position, throughout.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to read.
    gripper : _Gripper
        The gripper to read.
    profile : PickPlaceProfile
        The profile whose `still_band` applies.

    Returns
    -------
    bool
        With declared limits, whether it stays still in the open band.
        Without them, whether neither the gripper nor its command, when it can be
        read, moves by more than noise.
        `False` when a sample is missing.
    """

    known = [value for value in gripper.values if value is not None]
    if len(known) < len(gripper.values):
        return False
    low, span = _span(gripper)
    if gripper.limits is not None:
        return (
            span > 0
            and (min(known) - low) / span >= _OPEN_BAND
            and (max(known) - min(known)) / span < profile.still_band
        )
    if gripper.moves:
        return False
    read = _command_values(ctx, gripper)
    if not isinstance(read, str) and (None in read[0] or len(set(read[0])) > 1):
        return False
    # The noise rule behind `moves` also catches a short clean ramp.
    # Unlike noise, a ramp leaves the gripper at another level.
    third = max(1, len(known) // 3)
    levels = [
        statistics.median(part)
        for part in (known[:third], known[third:-third] or known, known[-third:])
    ]
    return max(levels) - min(levels) <= span / 2


def _release(
    gripper: _Gripper,
    command: _Command | None,
    hold: _Hold,
    profile: PickPlaceProfile,
) -> float | None:
    """Find when the gripper was opened after a hold.

    Parameters
    ----------
    gripper : _Gripper
        The gripper holding.
    command : _Command or None
        Its command, when it can be used.
    hold : _Hold
        The hold.
    profile : PickPlaceProfile
        The profile whose `release_step` and `release_s` apply.

    Returns
    -------
    float or None
        When the command, or without one the gripper itself, starts opening,
        within `release_s` of the hold's end; `None` when neither does.
    """

    start, end = hold.window
    latest = end + profile.release_s + _TIME_TOLERANCE_S
    if command is None:
        return next(
            (
                t.window[0]
                for t in gripper.transitions
                if t.kind == "open" and end - _TIME_TOLERANCE_S <= t.window[1] <= latest
            ),
            None,
        )
    pairs = [
        (time, value)
        for time, value in zip(gripper.timestamps, command.values, strict=True)
        if value is not None
    ]
    during = [value for time, value in pairs if start <= time <= end]
    if not during:
        return None
    opened = statistics.median(during) + profile.release_step * _span(gripper)[1]
    return next(
        (time for time, value in pairs if end <= time <= latest and value > opened),
        None,
    )


def _height(ctx: EpisodeContext, gripper: _Gripper) -> _Height | str:
    """Read the height of a gripper's end effector, or say why it can't be read.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to read.
    gripper : _Gripper
        The gripper whose end effector is wanted.

    Returns
    -------
    _Height or str
        The height in metres, or the reason there is none.
    """

    channels = [
        (stream, channel)
        for stream in ctx.streams_of(_EE_POSE)
        if stream.instance == gripper.stream.instance
        for channel in stream.channels
        if _HEIGHT_NAME.search(channel.declared_name or channel.name)
        and not _ROTATION_NAME.search(channel.declared_name or channel.name)
    ]
    if not channels:
        return "no end-effector height"
    if len(channels) > 1:
        return "more than one end-effector height"
    stream, channel = channels[0]
    unit = channel.binding.unit if channel.binding is not None else None
    name = channel.declared_name or channel.name
    if unit != "m" and not (unit is None and name.lower().endswith("_m")):
        return "the end-effector height is not declared in metres"
    if not isinstance(stream.payload, FramePayload):
        return "the end-effector height can't be read"
    if not _synchronised(stream, gripper):
        return "the end-effector height and the gripper are not synchronised"
    return _Height(
        times=gripper.timestamps,
        values=_column(stream.payload.frame, channel.name),
        signal=_signal(stream, channel.name),
    )


def _lift(
    hold: _Hold, height: _Height | str, still_holding: bool, profile: PickPlaceProfile
) -> _Stage:
    """Judge whether the end effector rose while the gripper held something.

    Parameters
    ----------
    hold : _Hold
        The hold.
    height : _Height or str
        The end effector's height, or why there is none.
    still_holding : bool
        Whether the recording ends during the hold.
    profile : PickPlaceProfile
        The profile whose `lift_m` applies.

    Returns
    -------
    _Stage
        The lift stage.
    """

    if isinstance(height, str):
        return _Stage("lift", "Unknown", height)
    start, end = hold.window
    readings = [
        (time, value)
        for time, value in zip(height.times, height.values, strict=True)
        if start <= time <= end
    ]
    known = [(time, value) for time, value in readings if value is not None]
    if not known or known[0][0] != start:
        return _Stage("lift", "Unknown", "the height at the grasp is missing")
    signals = (*hold.signals, height.signal)
    base = known[0][1]
    for time, value in known:
        if value - base >= profile.lift_m:
            reason = f"rose {profile.lift_m:g} m while holding"
            return _Stage("lift", "Completed", reason, (start, time), signals)
    if len(known) < len(readings):
        return _Stage("lift", "Unknown", "part of the height while holding is missing")
    if hold.cut:
        return _Stage("lift", "Unknown", "samples are missing next to the hold")
    rise = max(value for _, value in known) - base
    ended = "the recording" if still_holding else "the hold"
    reason = f"rose {rise:.3f} m before {ended} ended"
    return _Stage("lift", "Not completed", reason, hold.window, signals)


def _placement(
    gripper: _Gripper,
    hold: _Hold,
    lift: _Stage,
    released: float | None,
    still_holding: bool,
) -> _Stage:
    """Say what the recording shows after a hold; nothing recorded proves a placement.

    Parameters
    ----------
    gripper : _Gripper
        The gripper.
    hold : _Hold
        The hold.
    lift : _Stage
        The lift stage.
    released : float or None
        When the gripper was opened after the hold.
    still_holding : bool
        Whether the recording ends during the hold.

    Returns
    -------
    _Stage
        The placement stage: `Not reached` or `Unknown`.
    """

    if lift.status == "Not completed":
        return _Stage("placement", "Not reached", "the lift was not completed")
    end = hold.window[1]
    if still_holding:
        reason = "the recording ends with the gripper still holding"
        return _Stage(
            "placement",
            "Not reached",
            reason,
            (end, gripper.timestamps[-1]),
            hold.signals,
        )
    if released is None and hold.cut:
        reason = "samples are missing next to the hold"
        return _Stage("placement", "Unknown", reason, (end, end), hold.signals)
    if released is None:
        reason = "the hold ended without the gripper being opened; no object position"
        return _Stage("placement", "Unknown", reason, (end, end), hold.signals)
    reason = "the gripper opened, but no object position says where"
    window = (min(end, released), max(end, released))
    return _Stage("placement", "Unknown", reason, window, hold.signals)


def _judge(
    ctx: EpisodeContext, gripper: _Gripper, profile: PickPlaceProfile
) -> tuple[list[_Stage], float | None]:
    """Judge the four stages of one gripper's recording.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to read.
    gripper : _Gripper
        Its gripper.
    profile : PickPlaceProfile
        The profile to judge against.

    Returns
    -------
    tuple[list[_Stage], float or None]
        The stages in order, and when progress stopped:
        the end of the hold judged, or of the last empty close.
    """

    # Step 1: a gripper that never closes grasps nothing.
    gripper_signal = (_signal(gripper.stream, gripper.channel),)
    if _never_closes(ctx, gripper, profile):
        reason = "the gripper never closes"
        return [
            _Stage("approach", "Unknown", "no grasp shows the object was reached"),
            _Stage("grasp", "Not reached", reason, signals=gripper_signal),
            _Stage("lift", "Not reached", reason),
            _Stage("placement", "Not reached", reason),
        ], None

    # Step 2: find every hold the recording shows.
    command = _command(ctx, gripper, profile)
    usable = command if isinstance(command, _Command) else None
    touched = _contact_holds(ctx, gripper, profile)
    holds = list(touched or [])
    if usable is not None:
        holds += _command_holds(gripper, usable, profile)
    holds.sort(key=lambda hold: hold.window)

    # Step 3: without one, only closes shown to be empty are a failed grasp.
    if not holds:
        approach = _Stage(
            "approach", "Unknown", "no grasp shows the object was reached"
        )
        empty = _empty_closes(ctx, gripper)
        if (
            empty
            and not isinstance(empty, str)
            and len(empty) == len(gripper.closes)
            and _contact_known(ctx, gripper)
        ):
            window = (empty[0].window[0], empty[-1].window[1])
            reason = "every close reached the empty position without contact"
            return [
                approach,
                _Stage("grasp", "Not completed", reason, window, gripper_signal),
                _Stage("lift", "Not reached", "the grasp was not completed"),
                _Stage("placement", "Not reached", "the grasp was not completed"),
            ], window[1]
        reason = "no sign of a held object"
        if isinstance(command, str) and touched is None:
            reason = command
        return [
            approach,
            _Stage("grasp", "Unknown", reason),
            _Stage("lift", "Unknown", "the grasp is unknown"),
            _Stage("placement", "Unknown", "the grasp is unknown"),
        ], None

    # Step 4: judge the last hold that lifts, else the last one.
    height = _height(ctx, gripper)
    last_time = gripper.timestamps[-1]
    judged = []
    for hold in holds:
        released = _release(gripper, usable, hold, profile)
        still_holding = (
            released is None and last_time - hold.window[1] < profile.hold_join_s
        )
        lift = _lift(hold, height, still_holding, profile)
        judged.append((hold, still_holding, released, lift))
    hold, still_holding, released, lift = next(
        (entry for entry in reversed(judged) if entry[3].status == "Completed"),
        judged[-1],
    )
    # An earlier hold may have lifted unseen, so the last one can't rule a lift out.
    unseen = [entry[3] for entry in judged if entry[3].status == "Unknown"]
    if lift.status == "Not completed" and unseen:
        lift = unseen[-1]
    return [
        _Stage(
            "approach",
            "Completed",
            "the gripper closed on something",
            (gripper.timestamps[0], hold.window[0]),
            hold.signals,
        ),
        _Stage(
            "grasp",
            "Completed",
            "a contact signal shows something in the gripper"
            if hold.contact
            else "something stopped the gripper from closing",
            hold.window,
            hold.signals,
        ),
        lift,
        _placement(gripper, hold, lift, released, still_holding),
    ], hold.window[1]


def _stage_evidence(stage: _Stage) -> dict[str, Any]:
    """Render one stage for the report; an unanchored one has no window or replay."""

    evidence: dict[str, Any] = {"stage": stage.name, "status": stage.status}
    if stage.window is not None:
        evidence["window_s"] = _window(stage.window)
        evidence["replay_s"] = _seconds(stage.window[0])
    evidence["signals"] = list(stage.signals)
    evidence["reason"] = stage.reason
    return evidence


# ░█▄█░█▀▀░▀█▀░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░█░█▀▀░░█░░█▀▄░░█░░█░░░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀▀░▀▀▀


@metric(
    level=Level.EPISODE,
    family=Family.MOTION,
    requires=Requires(),
    label="pick and place stages",
)
def pick_place_stages(ctx: EpisodeContext) -> MetricResult:
    """How many stages of a tabletop pick and place the recording shows completed.

    Parameters
    ----------
    ctx : EpisodeContext
        The recording to measure.

    Returns
    -------
    MetricResult
        `report_only` as a count, with each stage's status, window, replay point,
        signals and reason in `evidence["stages"]`, the last completed stage in
        `evidence["last_completed"]`, and when progress stopped in
        `evidence["stopped_s"]`.
        `not_applicable` when the recording has no gripper channel, or several,
        which the profile doesn't cover.
    """

    profile = TABLETOP_PICK_PLACE
    if sum(len(s.channels) for s in ctx.streams_of("proprio.gripper_width")) > 1:
        return not_applicable("the profile covers one gripper channel")
    grippers = _grippers(ctx)
    if grippers == _NO_GRIPPER:
        return not_applicable(_NO_GRIPPER)
    stopped: float | None = None
    support = TemporalSupport()
    if isinstance(grippers, str):
        names: tuple[_StageName, ...] = ("approach", "grasp", "lift", "placement")
        stages = [_Stage(name, "Unknown", grippers) for name in names]
    else:
        stages, stopped = _judge(ctx, grippers[0], profile)
        windows = [stage.window for stage in stages if stage.window is not None]
        support = _support(grippers[0].timestamps, windows)
    completed = [stage.name for stage in stages if stage.status == "Completed"]
    evidence: dict[str, Any] = {
        "profile": profile.id,
        "version": profile.version,
        "last_completed": completed[-1] if completed else None,
        "stages": [_stage_evidence(stage) for stage in stages],
    }
    if stopped is not None:
        evidence["stopped_s"] = _seconds(stopped)
    return MetricResult(
        value=float(len(completed)),
        unit="count",
        status=MetricStatus.REPORT_ONLY,
        evidence=evidence,
        support=support,
    )
