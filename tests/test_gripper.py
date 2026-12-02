"""The gripper metrics of the motion family, on synthetic gripper recordings."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import math
from collections.abc import Callable, Mapping, Sequence

# External
import polars as pl
import pytest

# Internal
from kalanos.analysis.bindings import resolve_episodes
from kalanos.analysis.metrics import gripper
from kalanos.analysis.metrics.gripper import (
    grasp_attempts,
    gripper_transitions,
    gripper_transitions_per_s,
    regrasp_candidates,
    suspected_empty_grasps,
)
from kalanos.analysis.models.binding import ActuatorKind, ChannelBinding
from kalanos.analysis.models.coverage import Availability
from kalanos.analysis.models.domain import Channel, Episode, FramePayload, Stream
from kalanos.analysis.models.metrics import (
    EpisodeContext,
    MetricResult,
    MetricStatus,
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

_GRIPPER_WIDTH = "proprio.gripper_width"
_JOINT_POSITION = "proprio.joint_position"

_HZ = 30.0
_FRAME_S = 1 / _HZ

# The 10 s fixture's closed stretches: a grasp, then a regrasp after a reopen.
_CLOSED = [(2.0, 4.0), (5.0, 8.0)]

_METRICS: dict[str, Callable[[EpisodeContext], MetricResult]] = {
    "gripper_transitions": gripper_transitions,
    "gripper_transitions_per_s": gripper_transitions_per_s,
    "grasp_attempts": grasp_attempts,
    "regrasp_candidates": regrasp_candidates,
    "suspected_empty_grasps": suspected_empty_grasps,
}
_GRIPPER_METRIC_IDS = {f"motion.{name}" for name in _METRICS}


# ░█▀▀░▀█▀░█░█░▀█▀░█░█░█▀▄░█▀▀░█▀▀
# ░█▀▀░░█░░▄▀▄░░█░░█░█░█▀▄░█▀▀░▀▀█
# ░▀░░░▀▀▀░▀░▀░░▀░░▀▀▀░▀░▀░▀▀▀░▀▀▀


def _stream(
    taxonomy_type: str,
    timestamps: Sequence[float],
    columns: Mapping[str, Sequence[float | bool | None]],
    *,
    instance: str | None = None,
    bindings: dict[str, ChannelBinding] | None = None,
    dtype: type[pl.DataType] = pl.Float64,
) -> Stream:
    """Build a stream from timestamps and one column per channel.

    Parameters
    ----------
    taxonomy_type : str
        What the stream is.
    timestamps : Sequence[float]
        The sample times, in seconds.
    columns : Mapping[str, Sequence[float or bool or None]]
        Each channel's values, `None` for a missing one.
    instance : str or None
        The arm the stream belongs to.
    bindings : dict[str, ChannelBinding] or None
        A binding per channel name, for the channels that carry one.
    dtype : type[pl.DataType]
        The columns' dtype.

    Returns
    -------
    Stream
        A stream with a `FramePayload`.
    """

    bindings = bindings or {}
    template = clean_recording(
        samples=3, taxonomy_type=taxonomy_type, instance=instance
    )
    return template.model_copy(
        update={
            "timestamps": pl.Series("time_s", list(timestamps), dtype=pl.Float64),
            "payload": FramePayload(
                frame=pl.DataFrame(
                    {name: list(values) for name, values in columns.items()},
                    schema={name: dtype for name in columns},
                )
            ),
            "channels": [
                Channel(name=name, binding=bindings.get(name)) for name in columns
            ],
        }
    )


def _gripper_binding(name: str, limits: tuple[float, float] | None) -> ChannelBinding:
    """A gripper channel's binding, with its declared limits."""

    return ChannelBinding(
        feature=name,
        name=name,
        taxonomy_type=_GRIPPER_WIDTH,
        actuator=ActuatorKind.GRIPPER,
        limits=limits,
    )


def _times(duration_s: float, hz: float = _HZ) -> list[float]:
    """Evenly spaced timestamps from 0 to `duration_s` inclusive."""

    return [index / hz for index in range(round(duration_s * hz) + 1)]


def _width(
    times: Sequence[float],
    closed: Sequence[tuple[float, float]],
    *,
    shut: float = 0.0,
) -> list[float]:
    """A gripper at 1 (open), at `shut` inside each closed range."""

    return [
        shut if any(start <= t < end for start, end in closed) else 1.0 for t in times
    ]


def _arm(times: Sequence[float], *, moved_after_s: float | None = None) -> Stream:
    """A six-joint arm on a 3 s cycle, so it sits at one pose at 2 s and at 5 s.

    With `moved_after_s`, every joint shifts by 60% of its amplitude from then on.
    """

    columns = {
        f"j{k}": [
            amplitude * math.sin(2 * math.pi * t / 3.0)
            + (
                0.6 * amplitude
                if moved_after_s is not None and t >= moved_after_s
                else 0.0
            )
            for t in times
        ]
        for k, amplitude in enumerate([0.5, 1.0, 1.5, 0.8, 0.3, 2.0])
    }
    return _stream(_JOINT_POSITION, times, columns)


def _gripper(
    times: Sequence[float],
    values: Sequence[float | None],
    *,
    limits: tuple[float, float] | None = None,
    name: str = "gripper",
) -> Stream:
    """A one-channel gripper-width stream."""

    bindings = {name: _gripper_binding(name, limits)} if limits else None
    return _stream(_GRIPPER_WIDTH, times, {name: values}, bindings=bindings)


def _ten_second_episode(*, moved_after_s: float | None = None) -> Episode:
    """The 10 s, 30 Hz recording: closes at 2 s and 5 s, opens at 4 s and 8 s."""

    times = _times(10.0)
    return Episode(
        id="ten",
        streams=[
            _arm(times, moved_after_s=moved_after_s),
            _gripper(times, _width(times, _CLOSED)),
        ],
    )


def _ctx(episode: Episode) -> EpisodeContext:
    """Wrap an episode in the context an episode metric is handed."""

    return EpisodeContext(episode=episode)


def _grade(episode: Episode) -> GradedEpisode:
    """Grade an episode with the default policy; no gripper metric raises a finding."""

    graded, findings = grade_episode(
        episode,
        adapter="synthetic",
        adapter_confidence=1.0,
        policy=load_default_policy(),
        dictionary=load_default_dictionary(),
    )
    assert not [f for f in findings if f.metric_id in _GRIPPER_METRIC_IDS]
    return graded


def _empty_close_episode(
    *,
    limits: tuple[float, float] | None = (0.0, 1.0),
    contact: Stream | None | Callable[[list[float]], Stream] = None,
) -> Episode:
    """A 6 s recording whose gripper closes to 0.02 from 2 s to 4 s.

    Parameters
    ----------
    limits : tuple[float, float] or None
        The gripper's declared limits.
    contact : callable or None
        Builds the contact stream from the timestamps; `None` adds none.

    Returns
    -------
    Episode
        The arm, the gripper and, when given, the contact stream.
    """

    times = _times(6.0)
    streams = [
        _arm(times),
        _gripper(times, _width(times, [(2.0, 4.0)], shut=0.02), limits=limits),
    ]
    if callable(contact):
        streams.append(contact(times))
    return Episode(id="empty", streams=streams)


def _contact_flag(touching: bool) -> Callable[[list[float]], Stream]:
    """A grasp-contact flag, true while the gripper is closed when `touching`."""

    def build(times: list[float]) -> Stream:
        flags = [touching and 2.0 <= t < 4.0 for t in times]
        return _stream(
            "proprio.grasp_contact", times, {"contact": flags}, dtype=pl.Boolean
        )

    return build


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


def test_ten_second_episode_counts_and_regrasp():
    """Four transitions in 10 s, two closes, one reclose at the same pose."""

    graded = _grade(_ten_second_episode())
    metrics = graded.metrics

    assert metrics["gripper_transitions"].value == 4
    assert metrics["gripper_transitions"].unit == "count"
    assert metrics["gripper_transitions_per_s"].value == pytest.approx(0.4)
    assert metrics["gripper_transitions_per_s"].unit == "1/s"
    assert metrics["grasp_attempts"].value == 2
    regrasp = metrics["regrasp_candidates"]
    assert regrasp.value == 1
    assert regrasp.evidence["window_s"] == pytest.approx([4.0, 5.0], abs=_FRAME_S)
    assert regrasp.evidence["by_gripper"] == {"gripper": 1}
    start, end = regrasp.evidence["window_s"]
    assert _metric_text(regrasp) == f"1 count ({start:g}-{end:g} s)"
    for name in _METRICS:
        assert metrics[name].status in (
            MetricStatus.REPORT_ONLY,
            MetricStatus.NOT_APPLICABLE,
        )
    for name in ("gripper_transitions", "grasp_attempts", "regrasp_candidates"):
        assert metrics[name].status == MetricStatus.REPORT_ONLY


def test_reclose_at_another_pose_is_not_a_regrasp():
    """A reclose after the arm moved by much of its range is a new grasp."""

    ctx = _ctx(_ten_second_episode(moved_after_s=4.5))

    assert grasp_attempts(ctx).value == 2
    assert regrasp_candidates(ctx).value == 0


def test_preshaping_is_not_an_attempt():
    """Partly closing before the grasp leaves the open band only once."""

    times = _times(8.0)
    # Levels held between moves, each move a 0.3 s ramp as a real gripper makes.
    levels = [(0.0, 1.0), (2.0, 0.4), (4.0, 0.0), (6.0, 1.0)]
    values = []
    for t in times:
        start, level = max((s, v) for s, v in levels if s <= t)
        previous = max(((s, v) for s, v in levels if s < start), default=(0.0, level))
        share = min((t - start) / 0.3, 1.0)
        values.append(previous[1] + share * (level - previous[1]))
    ctx = _ctx(Episode(id="preshape", streams=[_arm(times), _gripper(times, values)]))

    assert grasp_attempts(ctx).value == 1
    assert gripper_transitions(ctx).value == 2
    assert regrasp_candidates(ctx).value == 0


def test_calibrated_empty_close():
    """A calibrated close to the lower limit without contact is suspected empty."""

    result = suspected_empty_grasps(
        _ctx(_empty_close_episode(contact=_contact_flag(False)))
    )

    assert result.value == 1
    assert result.status == MetricStatus.REPORT_ONLY
    assert result.evidence["window_s"] == pytest.approx([2.0, 2.0], abs=_FRAME_S)


def test_contact_close_is_not_empty():
    """The same close with the contact flag set while closed is not empty."""

    result = suspected_empty_grasps(
        _ctx(_empty_close_episode(contact=_contact_flag(True)))
    )

    assert result.value == 0


@pytest.mark.parametrize(
    ("episode", "reason"),
    [
        (
            _empty_close_episode(limits=None, contact=_contact_flag(False)),
            gripper._NO_CALIBRATION,
        ),
        (_empty_close_episode(contact=None), gripper._NO_CONTACT),
    ],
    ids=["no_limits", "no_contact"],
)
def test_empty_grasp_unavailable_without_evidence(episode, reason):
    """Without calibration or a contact signal the check says why, never 0."""

    result = suspected_empty_grasps(_ctx(episode))

    assert result.value is None
    assert result.status == MetricStatus.NOT_APPLICABLE
    assert result.evidence["reason"] == reason


def test_force_signal_counts_as_contact():
    """A taxel pressure that rises while the gripper is closed is contact."""

    def taxels(times: list[float]) -> Stream:
        return _stream(
            "extero.taxel_pressure",
            times,
            {
                f"t{k}": [5.0 if 2.0 <= t < 4.0 else 0.1 for t in times]
                for k in range(3)
            },
        )

    def flat(times: list[float]) -> Stream:
        return _stream(
            "extero.taxel_pressure",
            times,
            {
                f"t{k}": [0.1 + 0.01 * math.sin(t * 7.0) for t in times]
                for k in range(3)
            },
        )

    assert suspected_empty_grasps(_ctx(_empty_close_episode(contact=taxels))).value == 0
    assert suspected_empty_grasps(_ctx(_empty_close_episode(contact=flat))).value == 1


def test_no_gripper_channel():
    """A recording with no gripper says so on every gripper metric."""

    episode = Episode(id="arm", streams=[_arm(_times(4.0))])
    graded = _grade(episode)

    for name in _METRICS:
        result = graded.metrics[name]
        assert result.value is None
        assert result.status == MetricStatus.NOT_APPLICABLE
        assert result.evidence["reason"] == "no gripper channel"
        assert _metric_text(result) == "— (no gripper channel)"


def test_two_arm_grippers():
    """Each gripper channel counts on its own: the left one still, the right moving."""

    times = _times(4.0)
    stream = _stream(
        _GRIPPER_WIDTH,
        times,
        {
            "left_gripper": [1.0] * len(times),
            "right_gripper": _width(times, [(1.5, 3.0)]),
        },
    )
    ctx = _ctx(Episode(id="arms", streams=[_arm(times), stream]))

    assert gripper_transitions(ctx).evidence["by_gripper"] == {
        "left_gripper": 0,
        "right_gripper": 2,
    }
    assert grasp_attempts(ctx).evidence["by_gripper"]["right_gripper"] == 1


def test_device_binding_labels_grippers():
    """A declared device per gripper channel names each gripper after its arm."""

    times = _times(4.0)
    state = _stream(
        "unmapped.state",
        times,
        {"g0": [1.0] * len(times), "g1": _width(times, [(1.5, 3.0)])},
    ).model_copy(
        update={
            "mapping_source": None,
            "source_field": "observation.state",
            "channels": [
                Channel(name=name, source_index=index)
                for index, name in enumerate(["g0", "g1"])
            ],
        }
    )
    bindings = [
        ChannelBinding(
            feature="observation.state",
            index=index,
            taxonomy_type=_GRIPPER_WIDTH,
            actuator=ActuatorKind.GRIPPER,
            device=device,
        )
        for index, device in enumerate(["left", "right"])
    ]

    [episode] = resolve_episodes(
        [Episode(id="state", streams=[state])],
        dictionary=load_default_dictionary(),
        channels=bindings,
    )
    by_gripper = gripper_transitions(_ctx(episode)).evidence["by_gripper"]

    assert set(by_gripper) == {"left:g0", "right:g1"}
    assert by_gripper["right:g1"] == 2


def test_held_gripper_with_noise_never_moves():
    """A gripper held still under sensor noise reads 0 transitions, not unavailable."""

    # Five levels 0.0005 apart, each held for 5 frames: long enough to pass the hold,
    # so only the motion floor keeps this noise from reading as transitions.
    times = _times(4.0)
    values = [0.5 + 0.0005 * ((k // 5) % 5) for k in range(len(times))]
    ctx = _ctx(Episode(id="held", streams=[_gripper(times, values)]))

    result = gripper_transitions(ctx)
    assert result.value == 0
    assert result.status == MetricStatus.REPORT_ONLY
    assert result.availability != Availability.UNAVAILABLE


def test_binary_gripper_moves():
    """A gripper reporting only 0 or 1 moves: its jumps are moves, not noise."""

    times = _times(4.0)
    ctx = _ctx(
        Episode(id="binary", streams=[_gripper(times, _width(times, [(1.0, 3.0)]))])
    )

    assert gripper_transitions(ctx).value == 2
    assert grasp_attempts(ctx).value == 1


def test_one_sample_glitch_is_not_a_transition():
    """A single sample dipping into the closed band is no close; a held close is one."""

    times = _times(4.0)
    values = _width(times, [(2.5, 3.5)])
    values[30] = 0.0
    # Declared limits skip the motion floor, so only the hold can drop the glitch.
    ctx = _ctx(
        Episode(id="glitch", streams=[_gripper(times, values, limits=(0.0, 1.0))])
    )

    assert gripper_transitions(ctx).value == 2
    assert grasp_attempts(ctx).evidence["window_s"] == pytest.approx(
        [2.5, 2.5], abs=_FRAME_S
    )


def test_scores_unchanged(monkeypatch):
    """The gripper metrics leave the score and the eligibility as they were."""

    episode = _ten_second_episode()
    with_metrics = _grade(episode)
    monkeypatch.setattr(gripper, "_grippers", lambda ctx: gripper._NO_GRIPPER)
    without = _grade(episode)

    assert with_metrics.metrics["grasp_attempts"].value == 2
    assert without.metrics["grasp_attempts"].value is None
    assert with_metrics.score == without.score
    assert with_metrics.eligibility == without.eligibility
