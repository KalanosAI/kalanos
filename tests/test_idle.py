"""The idle metrics of the motion family, on synthetic joint-position recordings."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
from collections.abc import Callable, Sequence

# External
import polars as pl
import pytest

# Internal
from kalanos.analysis.bindings import resolve_episodes
from kalanos.analysis.metrics import idle
from kalanos.analysis.metrics.idle import (
    arm_idle_s,
    end_motion_ratio,
    idle_lead_s,
    idle_tail_s,
    longest_mid_pause_s,
    robot_idle_s,
    suggested_inspection_range_s,
)
from kalanos.analysis.models.binding import ChannelBinding
from kalanos.analysis.models.coverage import Availability
from kalanos.analysis.models.domain import (
    Channel,
    Episode,
    FramePayload,
    Stream,
)
from kalanos.analysis.models.metrics import (
    EpisodeContext,
    MetricResult,
    MetricStatus,
    StreamContext,
)
from kalanos.analysis.models.report import GradedEpisode
from kalanos.analysis.reporting.assemble import grade_episode
from kalanos.analysis.reporting.render import _metric_text
from kalanos.assets.dictionary import load_default_dictionary
from kalanos.assets.policy import load_default_policy
from kalanos.testing import clean_recording


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

_JOINT_POSITION = "proprio.joint_position"

# The 12 s fixture: still at 0-2 s, 5-6.5 s and 9-12 s, ramping in between.
_HZ = 30.0
_FRAME_S = 1 / _HZ
_STILL = [(0.0, 2.0), (5.0, 6.5), (9.0, 12.0)]

_EPISODE_METRICS: dict[str, Callable[[EpisodeContext], MetricResult]] = {
    "idle_lead_s": idle_lead_s,
    "longest_mid_pause_s": longest_mid_pause_s,
    "idle_tail_s": idle_tail_s,
    "suggested_inspection_range_s": suggested_inspection_range_s,
    "end_motion_ratio": end_motion_ratio,
    "robot_idle_s": robot_idle_s,
}
_IDLE_METRIC_IDS = {f"motion.{name}" for name in [*_EPISODE_METRICS, "arm_idle_s"]}


# ░█▀▀░▀█▀░█░█░▀█▀░█░█░█▀▄░█▀▀░█▀▀
# ░█▀▀░░█░░▄▀▄░░█░░█░█░█▀▄░█▀▀░▀▀█
# ░▀░░░▀▀▀░▀░▀░░▀░░▀▀▀░▀░▀░▀▀▀░▀▀▀


def _joint_stream(
    timestamps: Sequence[float],
    columns: dict[str, Sequence[float | None]],
    *,
    instance: str | None = None,
) -> Stream:
    """Build a joint-position stream from timestamps and one column per channel.

    Parameters
    ----------
    timestamps : Sequence[float]
        The sample times, in seconds.
    columns : dict[str, Sequence[float or None]]
        Each channel's values, `None` for a missing one.
    instance : str or None
        The arm the stream belongs to.

    Returns
    -------
    Stream
        A joint-position stream with a `FramePayload`.
    """

    template = clean_recording(
        samples=3, taxonomy_type=_JOINT_POSITION, instance=instance
    )
    return template.model_copy(
        update={
            "timestamps": pl.Series("time_s", list(timestamps), dtype=pl.Float64),
            "payload": FramePayload(
                frame=pl.DataFrame(
                    {name: list(values) for name, values in columns.items()},
                    schema={name: pl.Float64 for name in columns},
                )
            ),
            "channels": [Channel(name=name) for name in columns],
        }
    )


def _times(duration_s: float, hz: float) -> list[float]:
    """Evenly spaced timestamps from 0 to `duration_s` inclusive."""

    return [index / hz for index in range(round(duration_s * hz) + 1)]


def _held_ramp(times: Sequence[float], slope: float) -> list[float]:
    """A position ramping at `slope` per second, held through every still range."""

    values = [0.0]
    for before, after in zip(times, times[1:], strict=False):
        middle = (before + after) / 2
        still = any(start <= middle <= end for start, end in _STILL)
        values.append(values[-1] + (0.0 if still else slope * (after - before)))
    return values


def _twelve_second_episode(scale: float = 1.0) -> Episode:
    """The 12 s, 30 Hz, three-channel recording, still at 0-2, 5-6.5 and 9-12 s."""

    times = _times(12.0, _HZ)
    stream = _joint_stream(
        times,
        {
            f"joint_{k}": [scale * value for value in _held_ramp(times, slope)]
            for k, slope in enumerate([0.4, -0.7, 1.3])
        },
    )
    return Episode(id="twelve", streams=[stream])


def _ctx(episode: Episode) -> EpisodeContext:
    """Wrap an episode in the context an episode metric is handed."""

    return EpisodeContext(episode=episode)


def _stream_ctx(stream: Stream) -> StreamContext:
    """Wrap a stream in the context a stream metric is handed."""

    return StreamContext(stream=stream, is_regular=True)


def _two_arms() -> tuple[Stream, Stream]:
    """Two 4 s, 50 Hz arms: the left held still, the right moving throughout."""

    times = _times(4.0, 50.0)
    left = _joint_stream(
        times, {"j0": [0.3] * len(times), "j1": [-1.0] * len(times)}, instance="left"
    )
    right = _joint_stream(
        times,
        {"j0": [0.5 * t for t in times], "j1": [-0.2 * t for t in times]},
        instance="right",
    )
    return left, right


def _grade(episode: Episode) -> GradedEpisode:
    """Grade an episode with the default policy; no idle metric may raise a finding."""

    graded, findings = grade_episode(
        episode,
        adapter="synthetic",
        adapter_confidence=1.0,
        policy=load_default_policy(),
        dictionary=load_default_dictionary(),
    )
    assert not [f for f in findings if f.metric_id in _IDLE_METRIC_IDS]
    return graded


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


def test_idle_stretches_on_twelve_second_episode():
    """The lead-in, the pause, the tail and the range between them, within one frame."""

    graded = _grade(_twelve_second_episode())
    dumped = graded.model_dump(mode="json")
    metrics = dumped["metrics"]

    assert dumped["id"] == "twelve"
    assert metrics["idle_lead_s"]["value"] == pytest.approx(2.0, abs=_FRAME_S)
    assert metrics["idle_lead_s"]["unit"] == "s"
    assert metrics["idle_lead_s"]["evidence"]["window_s"] == pytest.approx(
        [0.0, 2.0], abs=_FRAME_S
    )
    assert metrics["longest_mid_pause_s"]["value"] == pytest.approx(1.5, abs=_FRAME_S)
    assert metrics["longest_mid_pause_s"]["evidence"]["window_s"] == pytest.approx(
        [5.0, 6.5], abs=_FRAME_S
    )
    assert metrics["longest_mid_pause_s"]["evidence"]["n_pauses"] == 1
    assert metrics["idle_tail_s"]["value"] == pytest.approx(3.0, abs=_FRAME_S)
    assert metrics["suggested_inspection_range_s"]["value"] == pytest.approx(
        7.0, abs=2 * _FRAME_S
    )
    assert metrics["suggested_inspection_range_s"]["evidence"][
        "window_s"
    ] == pytest.approx([2.0, 9.0], abs=_FRAME_S)
    assert metrics["robot_idle_s"]["value"] == pytest.approx(6.5, abs=3 * _FRAME_S)
    for name in _EPISODE_METRICS:
        assert metrics[name]["status"] == "report_only"


def test_intentional_hold_is_a_pause_not_a_finding():
    """A deliberate hold mid-task reads as a pause, and grading raises nothing on it."""

    graded = _grade(_twelve_second_episode())

    pause = graded.metrics["longest_mid_pause_s"]
    assert pause.value == pytest.approx(1.5, abs=_FRAME_S)
    assert pause.points is None
    assert _metric_text(pause) == "1.5 s (5-6.5 s)"


def test_end_motion_ratio_at_normal_speed():
    """A recording moving at its usual speed up to its last row ends near ratio 1."""

    times = _times(6.0, _HZ)
    episode = Episode(
        id="moving",
        streams=[_joint_stream(times, {"j0": [0.5 * t for t in times]})],
    )

    graded = _grade(episode)
    result = graded.metrics["end_motion_ratio"]

    assert result.value is not None and result.value >= 0.9
    assert result.status == MetricStatus.REPORT_ONLY
    assert result.evidence["window_s"] == pytest.approx([5.5, 6.0])


def test_end_motion_ratio_after_idle_tail():
    """A recording that ends in a still tail ends near ratio 0."""

    result = end_motion_ratio(_ctx(_twelve_second_episode()))

    assert result.value is not None
    assert result.value < idle._STILL_SPEED_RATIO


def test_two_arms_left_still_right_moving():
    """A still arm beside a moving one idles alone; the robot is not idle."""

    left, right = _two_arms()
    ctx = _ctx(Episode(id="arms", streams=[left, right]))

    assert arm_idle_s(_stream_ctx(left)).value == pytest.approx(4.0)
    assert arm_idle_s(_stream_ctx(left)).evidence["instance"] == "left"
    assert arm_idle_s(_stream_ctx(right)).value == 0.0
    assert robot_idle_s(ctx).value == 0.0
    assert idle_lead_s(ctx).value == 0.0


def test_device_binding_splits_arms():
    """A declared device per channel splits one state stream into two arms."""

    left, right = _two_arms()
    assert isinstance(left.payload, FramePayload)
    assert isinstance(right.payload, FramePayload)
    state = _joint_stream(
        left.timestamps.to_list(),
        {
            "l0": left.payload.frame["j0"].to_list(),
            "l1": left.payload.frame["j1"].to_list(),
            "r0": right.payload.frame["j0"].to_list(),
            "r1": right.payload.frame["j1"].to_list(),
        },
    ).model_copy(
        update={
            "taxonomy_type": "unmapped.state",
            "mapping_source": None,
            "source_field": "observation.state",
            "channels": [
                Channel(name=name, source_index=index)
                for index, name in enumerate(["l0", "l1", "r0", "r1"])
            ],
        }
    )
    bindings = [
        ChannelBinding(
            feature="observation.state",
            index=index,
            taxonomy_type=_JOINT_POSITION,
            device="left" if index < 2 else "right",
        )
        for index in range(4)
    ]

    [episode] = resolve_episodes(
        [Episode(id="state", streams=[state])],
        dictionary=load_default_dictionary(),
        channels=bindings,
    )
    arms = {stream.instance: stream for stream in episode.streams}

    assert set(arms) == {"left", "right"}
    assert arm_idle_s(_stream_ctx(arms["left"])).value == pytest.approx(4.0)
    assert arm_idle_s(_stream_ctx(arms["right"])).value == 0.0
    assert robot_idle_s(_ctx(episode)).value == 0.0


def _never_moves() -> Episode:
    """A 4 s recording whose joints hold one position throughout."""

    times = _times(4.0, _HZ)
    return Episode(
        id="never", streams=[_joint_stream(times, {"j0": [1.0] * len(times)})]
    )


def _no_payload() -> Episode:
    """A joint-position stream whose payload was never read, so there is no series."""

    stream = clean_recording(samples=30, taxonomy_type=_JOINT_POSITION)
    return Episode(id="unread", streams=[stream.model_copy(update={"payload": None})])


def _two_samples() -> Episode:
    """A recording of two rows, one step to measure."""

    return Episode(id="short", streams=[_joint_stream([0.0, 0.1], {"j0": [0.0, 1.0]})])


def _all_null() -> Episode:
    """A recording whose channels have no value on any row."""

    times = _times(2.0, _HZ)
    return Episode(
        id="nulls",
        streams=[_joint_stream(times, {"j0": [None] * len(times)})],
    )


@pytest.mark.parametrize(
    "build",
    [_never_moves, _no_payload, _two_samples, _all_null],
    ids=["never_moves", "no_payload", "two_samples", "all_null"],
)
@pytest.mark.parametrize("name", [*_EPISODE_METRICS, "arm_idle_s"])
def test_unavailable_never_zero(build, name):
    """A check that can't run says why, and never reads as 0.

    Joints that never move are the exception for the idle totals:
    still the whole time, they read the whole duration.
    """

    episode = build()
    if name == "arm_idle_s":
        result = arm_idle_s(_stream_ctx(episode.streams[0]))
    else:
        result = _EPISODE_METRICS[name](_ctx(episode))

    if build is _never_moves and name in ("robot_idle_s", "arm_idle_s"):
        assert result.value == pytest.approx(4.0)
        return
    assert result.value is None
    assert result.availability == Availability.UNAVAILABLE
    assert isinstance(result.evidence["reason"], str) and result.evidence["reason"]


def test_gap_breaks_a_stretch():
    """A timestamp gap inside a still run splits it: nothing is known across it."""

    # Still from 0 to 3 s at 30 Hz, but with no rows between 1.2 and 1.5 s,
    # then a ramp to give the channel a speed to compare against.
    times = [t for t in _times(5.0, _HZ) if not 1.2 < t < 1.5]
    values = [0.0 if t <= 3.0 else t - 3.0 for t in times]
    stream = _joint_stream(times, {"j0": values})

    result = arm_idle_s(_stream_ctx(stream))

    for start, end in result.evidence["stretches_s"]:
        assert not (start < 1.3 < end)
    bounds = [bound for stretch in result.evidence["stretches_s"] for bound in stretch]
    assert bounds == pytest.approx([0.0, 1.2, 1.5, 3.0], abs=_FRAME_S)


def test_null_rows_break_a_stretch():
    """Missing values inside a still run split it, at the rows that miss them."""

    times = _times(5.0, _HZ)
    values: list[float | None] = [
        None if 1.2 < t < 1.5 else (0.0 if t <= 3.0 else t - 3.0) for t in times
    ]
    stream = _joint_stream(times, {"j0": values})

    result = arm_idle_s(_stream_ctx(stream))

    bounds = [bound for stretch in result.evidence["stretches_s"] for bound in stretch]
    assert bounds == pytest.approx([0.0, 1.2, 1.5, 3.0], abs=_FRAME_S)


def test_lead_on_unknown_start_is_unavailable():
    """A recording that opens on missing values has no lead-in to report as 0."""

    times = _times(6.0, _HZ)
    values: list[float | None] = [
        None if t < 1.5 else (0.0 if t <= 3.0 else t - 3.0) for t in times
    ]
    ctx = _ctx(Episode(id="late", streams=[_joint_stream(times, {"j0": values})]))

    lead = idle_lead_s(ctx)
    assert lead.value is None
    assert lead.evidence["reason"] == idle._START_UNKNOWN
    assert suggested_inspection_range_s(ctx).value is None
    assert idle_tail_s(ctx).value == 0.0


def test_scale_invariance():
    """Scaling every position by 1000 leaves every value unchanged."""

    plain = _ctx(_twelve_second_episode())
    scaled = _ctx(_twelve_second_episode(scale=1000.0))

    for name, func in _EPISODE_METRICS.items():
        assert func(scaled).value == pytest.approx(func(plain).value), name
