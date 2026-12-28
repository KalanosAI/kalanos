"""Verifies `pick_place_stages`: how far a pick and place got, or why it is unknown."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import math
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from importlib.metadata import entry_points
from typing import Any

# External
import polars as pl
import pytest
from upath import UPath

# Internal
from kalanos.analysis.metrics.pick_place import pick_place_stages
from kalanos.analysis.models.binding import ActuatorKind, ChannelBinding
from kalanos.analysis.models.domain import Channel, Episode, FramePayload, Stream
from kalanos.analysis.models.metrics import EpisodeContext, MetricStatus
from kalanos.analysis.models.report import AnalysedEpisode
from kalanos.analysis.reporting.assemble import assemble_report
from kalanos.analysis.reporting.render import render_html
from kalanos.assets.policy import load_default_policy
from kalanos.testing import clean_recording


# ░█▀▀░▀█▀░█░█░▀█▀░█░█░█▀▄░█▀▀░█▀▀
# ░█▀▀░░█░░▄▀▄░░█░░█░█░█▀▄░█▀▀░▀▀█
# ░▀░░░▀▀▀░▀░▀░░▀░░▀▀▀░▀░▀░▀▀▀░▀▀▀


_WIDTH = "proprio.gripper_width"
_COMMAND = "action.gripper_command"
_POSE = "proprio.ee_pose"
_TIMES = [index / 30 for index in range(8 * 30 + 1)]

# The gripper is commanded shut from 2 s to 6 s, and the arm rises from 3 s to 4 s.
_CLOSE_S, _OPEN_S = 2.0, 6.0

_Signal = Callable[[float], float | None]


def _stream(
    taxonomy_type: str,
    columns: Mapping[str, Sequence[float | None]],
    *,
    times: Sequence[float] = _TIMES,
    bindings: Mapping[str, ChannelBinding] | None = None,
) -> Stream:
    """Build a stream with one column per channel."""

    bindings = bindings or {}
    template = clean_recording(samples=3, taxonomy_type=taxonomy_type)
    return template.model_copy(
        update={
            "source_field": taxonomy_type,
            "timestamps": pl.Series("time_s", list(times), dtype=pl.Float64),
            "payload": FramePayload(
                frame=pl.DataFrame(
                    {name: list(values) for name, values in columns.items()},
                    schema={name: pl.Float64 for name in columns},
                )
            ),
            "channels": [
                Channel(name=name, binding=bindings.get(name)) for name in columns
            ],
        }
    )


def _command(time: float) -> float:
    """Open, shut from 2 s to 6 s, open again."""

    return 0.0 if _CLOSE_S <= time < _OPEN_S else 1.0


def _holding(time: float) -> float:
    """A gripper that an object stops at 0.3 until it opens."""

    return 0.3 if _CLOSE_S <= time < _OPEN_S else 1.0


def _slipping(at: float) -> _Signal:
    """A gripper that holds until `at`, then closes on nothing over 0.2 s."""

    def state(time: float) -> float:
        if at <= time < _OPEN_S:
            return max(0.0, 0.3 - 1.5 * (time - at))
        return _holding(time)

    return state


def _rising(time: float) -> float:
    """A height of 0.1 m, rising to 0.3 m between 3 s and 4 s."""

    return 0.1 + 0.2 * min(max(time - 3.0, 0.0), 1.0)


def _episode(
    *,
    state: _Signal = _holding,
    command: _Signal | None = _command,
    height: _Signal | None = _rising,
    limits: tuple[float, float] | None = None,
    extra: Sequence[Stream] = (),
) -> Episode:
    """Build a recording from a function of time per signal; `None` leaves one out."""

    binding = ChannelBinding(
        feature=_WIDTH,
        name="gripper",
        taxonomy_type=_WIDTH,
        actuator=ActuatorKind.GRIPPER,
        limits=limits,
    )
    streams = [
        _stream(
            _WIDTH,
            {"gripper": [state(time) for time in _TIMES]},
            bindings={"gripper": binding},
        )
    ]
    if command is not None:
        streams.append(
            _stream(_COMMAND, {"gripper": [command(time) for time in _TIMES]})
        )
    if height is not None:
        columns = {
            "eef_pos_z_m": [height(time) for time in _TIMES],
            "eef_rot_euler_z_rad": [0.0 for _ in _TIMES],
        }
        streams.append(_stream(_POSE, columns))
    return Episode(id="rollout", streams=[*streams, *extra])


def _contact(
    values: _Signal,
    taxonomy_type: str = "proprio.grasp_contact",
    *,
    shift_s: float = 0.0,
) -> Stream:
    """A one-channel contact or load stream."""

    binding = ChannelBinding(
        feature=taxonomy_type,
        name="gripper",
        taxonomy_type=taxonomy_type,
        actuator=ActuatorKind.GRIPPER,
    )
    return _stream(
        taxonomy_type,
        {"gripper": [values(time) for time in _TIMES]},
        times=[time + shift_s for time in _TIMES],
        bindings={"gripper": binding},
    )


def _missing(signal: _Signal, start: float, end: float) -> _Signal:
    """A signal with its samples from `start` to `end` missing."""

    return lambda time: None if start <= time < end else signal(time)


def _evidence(episode: Episode) -> dict[str, Any]:
    """Measure an episode and return the evidence of its stages."""

    result = pick_place_stages(EpisodeContext(episode=episode))
    assert result.status == MetricStatus.REPORT_ONLY
    return result.evidence


def _statuses(episode: Episode) -> list[str]:
    """The status of approach, grasp, lift and placement, in order."""

    return [stage["status"] for stage in _evidence(episode)["stages"]]


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


def test_released_object():
    """An object held, lifted and released completes all but the placement."""

    evidence = _evidence(_episode())
    approach, grasp, lift, placement = evidence["stages"]

    assert [s["status"] for s in evidence["stages"]] == [
        "Completed",
        "Completed",
        "Completed",
        "Unknown",
    ]
    assert evidence["last_completed"] == "lift"
    assert grasp["reason"] == "something stopped the gripper from closing"
    assert evidence["stopped_s"] == pytest.approx(_OPEN_S, abs=0.05)
    assert grasp["window_s"] == pytest.approx([_CLOSE_S, _OPEN_S], abs=0.05)
    assert approach["window_s"][1] == grasp["replay_s"] == grasp["window_s"][0]
    # The arm rises 0.2 m/s from 3 s, so it is 3 cm up at 3.15 s.
    assert lift["window_s"][1] == pytest.approx(3.15, abs=0.05)
    assert f"{_POSE}: eef_pos_z_m" in lift["signals"]
    assert placement["window_s"][1] == pytest.approx(_OPEN_S, abs=0.05)


@pytest.mark.parametrize("limits", [None, (0.0, 1.0)])
def test_missed_approach(limits):
    """A gripper that never closes grasps nothing, and nothing says how near it got."""

    episode = _episode(state=lambda _: 1.0, command=lambda _: 1.0, limits=limits)

    assert _statuses(episode) == ["Unknown"] + ["Not reached"] * 3


def test_failed_grasp():
    """A close to the calibrated empty position with no contact is a failed grasp."""

    episode = _episode(
        state=_command, limits=(0.0, 1.0), extra=[_contact(lambda _: 0.0)]
    )
    evidence = _evidence(episode)

    assert _statuses(episode) == [
        "Unknown",
        "Not completed",
        "Not reached",
        "Not reached",
    ]
    assert evidence["last_completed"] is None
    assert evidence["stopped_s"] == pytest.approx(_CLOSE_S, abs=0.05)


def test_object_lost_before_the_lift():
    """A hold that ends at 2.9 s, before the arm rises at 3 s, is no lift."""

    episode = _episode(state=_slipping(2.9))
    evidence = _evidence(episode)

    assert _statuses(episode) == [
        "Completed",
        "Completed",
        "Not completed",
        "Not reached",
    ]
    assert evidence["stopped_s"] == pytest.approx(3.0, abs=0.11)


def test_never_released():
    """A recording that ends with the object held never reaches the placement."""

    episode = _episode(
        state=lambda time: _holding(min(time, 5.0)),
        command=lambda time: _command(min(time, 5.0)),
    )

    assert _statuses(episode) == ["Completed", "Completed", "Completed", "Not reached"]


def test_hold_ending_without_an_open_command():
    """A hold that ends by itself after the lift is noted, never a failed placement."""

    placement = _evidence(_episode(state=_slipping(4.5)))["stages"][3]

    assert placement["status"] == "Unknown"
    assert "without the gripper being opened" in placement["reason"]


@pytest.mark.parametrize(
    ("episode", "reason"),
    [
        (_episode(command=None), "no gripper command"),
        (_episode(state=_command), "no sign of a held object"),
        (
            _episode(command=None, extra=[_contact(lambda _: 0.0)]),
            "no sign of a held object",
        ),
        (
            _episode(command=lambda time: 0.2 * _command(time)),
            "the gripper command and state are never open together",
        ),
        (
            _episode(command=lambda time: 0.8 * _command(time)),
            "the gripper command and state are on different scales",
        ),
        (
            _episode(
                command=None,
                extra=[
                    _stream(
                        _COMMAND,
                        {"gripper": [_command(time) for time in _TIMES]},
                        times=[time + 0.01 for time in _TIMES],
                    )
                ],
            ),
            "the gripper command and state are not synchronised",
        ),
        (
            _episode(
                command=None,
                extra=[_contact(lambda t: 1.0 - _command(t), "proprio.joint_torque")],
            ),
            "no gripper command",
        ),
    ],
    ids=[
        "no-command",
        "no-gap",
        "no-contact",
        "smaller-scale",
        "other-scale",
        "unsynchronised",
        "torque-alone",
    ],
)
def test_no_evidence_of_a_grasp_is_unknown(episode, reason):
    """Evidence that is missing or can't be compared is no failure and no pass."""

    assert _statuses(episode) == ["Unknown"] * 4
    grasp = _evidence(episode)["stages"][1]
    assert grasp["reason"] == reason
    assert "window_s" not in grasp


@pytest.mark.parametrize("height", [None, _rising])
def test_unreadable_height_leaves_the_lift_unknown(height):
    """No height, or one on other timestamps, leaves the lift alone unknown."""

    episode = _episode(height=None)
    if height is not None:
        shifted = [time + 0.01 for time in _TIMES]
        pose = _stream(
            _POSE, {"eef_pos_z_m": [height(time) for time in shifted]}, times=shifted
        )
        episode = Episode(id="rollout", streams=[*episode.streams, pose])

    assert _statuses(episode) == ["Completed", "Completed", "Unknown", "Unknown"]


def test_height_without_metres_is_not_read():
    """A height in an undeclared unit can't be compared with 3 cm."""

    pose = _stream(_POSE, {"z": [_rising(time) for time in _TIMES]})
    lift = _evidence(_episode(height=None, extra=[pose]))["stages"][2]

    assert lift["status"] == "Unknown"
    assert lift["reason"] == "the end-effector height is not declared in metres"


def test_wide_object():
    """An object that stops the gripper above its closed band still counts as held."""

    def held(value: float) -> _Signal:
        return lambda time: value if _CLOSE_S <= time < 7.0 else 1.0

    episode = _episode(state=held(0.6), command=held(0.0), limits=(0.0, 1.0))
    assert _statuses(episode)[1] == "Completed"


def test_contact_flag_shows_a_grasp():
    """A contact flag shows a thin object that leaves no gap with the command."""

    episode = _episode(
        state=_command, command=None, extra=[_contact(lambda t: float(2.5 <= t < 5.0))]
    )
    grasp = _evidence(episode)["stages"][1]

    assert grasp["status"] == "Completed"
    assert grasp["reason"] == "a contact signal shows something in the gripper"
    assert grasp["window_s"] == pytest.approx([2.5, 5.0], abs=0.05)


def test_last_lifted_hold_is_judged():
    """A failed first attempt gives way to the attempt that lifted the object."""

    def retried(time: float) -> float:
        # Holds from 2 s, reopens at 3 s, and holds again from 4 s to 7 s.
        return 0.3 if 2.0 <= time < 3.0 or 4.0 <= time < 7.0 else 1.0

    def command(time: float) -> float:
        return 1.0 if retried(time) == 1.0 else 0.0

    episode = _episode(
        state=retried, command=command, height=lambda time: _rising(time - 2.0)
    )
    evidence = _evidence(episode)

    assert evidence["last_completed"] == "lift"
    assert evidence["stages"][1]["window_s"] == pytest.approx([4.0, 7.0], abs=0.05)


def test_not_applicable_without_one_gripper():
    """The profile covers one gripper: none, or two, is not applicable."""

    values = [_holding(time) for time in _TIMES]
    pair = _stream(_WIDTH, {"left": values, "right": values})
    for streams in ([], [pair]):
        result = pick_place_stages(
            EpisodeContext(episode=Episode(id="rollout", streams=streams))
        )
        assert result.status == MetricStatus.NOT_APPLICABLE


def test_unreadable_gripper_is_unknown():
    """A gripper with no known value leaves every stage unknown."""

    stream = _stream(_WIDTH, {"gripper": [None for _ in _TIMES]})

    assert _statuses(Episode(id="rollout", streams=[stream])) == ["Unknown"] * 4


def test_report_shows_the_stages():
    """The HTML report shows each stage and its replay point, and grades nothing."""

    report = assemble_report(
        root=UPath("rollouts"),
        analysed=[
            AnalysedEpisode(
                episode=_episode(height=None),
                adapter="synthetic",
                adapter_confidence=1.0,
                policy=load_default_policy(),
            )
        ],
        policy=load_default_policy(),
    )
    html = render_html(report)

    assert "replay from" in html
    assert "the gripper opened, but no object position says where" in html
    assert "no end-effector height" in html
    assert not [f for f in report.findings if f.metric_id.endswith("pick_place_stages")]


@pytest.mark.parametrize(
    "contact",
    [
        _contact(lambda _: None),
        _contact(_missing(lambda _: 0.0, 3.0, 3.5)),
        _contact(lambda _: 1.0, shift_s=1000.0),
        _contact(lambda _: 0.0, shift_s=0.01),
    ],
    ids=["all-missing", "partly-missing", "other-clock", "shifted"],
)
def test_unusable_contact_is_no_failed_grasp(contact):
    """An empty close needs contact samples that say so, on the gripper's clock."""

    episode = _episode(state=_command, limits=(0.0, 1.0), extra=[contact])

    assert _statuses(episode) == ["Unknown"] * 4


@pytest.mark.parametrize(
    "signals",
    [
        {"command": _missing(_command, 2.9, 4.2)},
        {"state": _missing(_holding, 2.9, 4.2)},
        {"state": _missing(_holding, 2.9, 9.0)},
    ],
    ids=["command", "state", "state-to-the-end"],
)
def test_samples_missing_during_the_lift(signals):
    """A hold cut by missing samples can't rule the lift or the placement out."""

    assert _statuses(_episode(**signals)) == [
        "Completed",
        "Completed",
        "Unknown",
        "Unknown",
    ]


def test_rows_missing_during_the_lift():
    """A hold isn't joined across a stretch with no rows, and the lift is unknown."""

    kept = [time for time in _TIMES if not 2.9 <= time < 4.2]
    episode = Episode(
        id="rollout",
        streams=[
            _stream(_WIDTH, {"gripper": [_holding(t) for t in kept]}, times=kept),
            _stream(_COMMAND, {"gripper": [_command(t) for t in kept]}, times=kept),
            _stream(_POSE, {"eef_pos_z_m": [0.1 for _ in kept]}, times=kept),
        ],
    )

    assert _statuses(episode)[2:] == ["Unknown", "Unknown"]


def test_command_moving_while_carrying():
    """A command that wobbles as the object is carried doesn't end the hold."""

    def wobbling(time: float) -> float:
        carried = 2.8 <= time < 5.0
        return _command(time) + (0.04 * math.sin(4 * math.pi * time) if carried else 0)

    assert _statuses(_episode(command=wobbling))[2] == "Completed"


@pytest.mark.parametrize(
    "episode",
    [
        _episode(state=lambda time: _command(time - 1.0)),
        _episode(
            state=lambda _: 1.0,
            command=lambda time: float(time >= 1.5),
            height=lambda time: _rising(time + 3.0),
        ),
        _episode(
            state=lambda time: max(0.09, _command(time)),
            limits=(0.0, 1.0),
        ),
    ],
    ids=["late-gripper", "never-closed", "empty-stop"],
)
def test_gap_without_an_object_is_no_grasp(episode):
    """A gripper still open, or stopped at its empty position, holds nothing."""

    assert _evidence(episode)["last_completed"] is None


def test_gripper_with_missing_samples_may_have_closed():
    """A gripper that stays open while recorded may close where samples are missing."""

    episode = _episode(
        state=_missing(lambda _: 1.0, 1.9, 9.0), command=lambda _: 1.0, height=None
    )

    assert _statuses(episode) == ["Unknown"] * 4


def test_short_clean_close_is_a_movement():
    """A smooth close with no sensor noise isn't taken for a gripper that stays put."""

    def ramp(time: float) -> float:
        return min(1.0, max(0.0, 1.0 - 4.0 * (time - _CLOSE_S)))

    assert _statuses(_episode(state=ramp, command=None)) == ["Unknown"] * 4


def test_release_just_before_the_end():
    """A gripper opened 0.2 s before the recording ends isn't still holding."""

    def late(signal: _Signal) -> _Signal:
        return lambda time: 1.0 if time >= 7.8 else signal(min(time, 5.0))

    placement = _evidence(_episode(state=late(_holding), command=late(_command)))[
        "stages"
    ][3]

    assert placement["status"] == "Unknown"
    assert "the gripper opened" in placement["reason"]


def test_every_built_in_metric_module_is_graded():
    """Importing the metrics package loads each module the entry points name.

    An entry point alone lists a metric without grading with it.
    A fresh interpreter is needed, since the tests import the modules themselves.
    """

    script = "import sys, kalanos.analysis.metrics; print(*sys.modules)"
    loaded = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    ).stdout.split()
    built_in = {
        entry.value
        for entry in entry_points(group="kalanos.metrics")
        if entry.value.startswith("kalanos.")
    }

    assert built_in <= set(loaded)
