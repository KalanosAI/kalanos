"""Shared test-only helpers: fixture paths, synthetic inputs, HTML-vs-model checks."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import base64
import json
import math
import random
import shutil
import struct
from collections.abc import Container, Sequence
from html.parser import HTMLParser
from pathlib import Path
from typing import TYPE_CHECKING

# External
import polars as pl
from upath import UPath

# Internal
from kalanos.analysis.inference.dialect import sniff_dialect
from kalanos.analysis.inference.infer import infer_schema
from kalanos.analysis.models.binding import ChannelBinding, Representation
from kalanos.analysis.models.domain import (
    Channel,
    Clock,
    FramePayload,
    Kind,
    Stream,
    TimestampDtype,
)
from kalanos.analysis.models.metrics import ChannelContext, StreamContext
from kalanos.analysis.models.policy import Policy
from kalanos.analysis.models.report import GradedEpisode
from kalanos.analysis.models.schema import SourceSchema
from kalanos.analysis.models.scoring import ScoreResult
from kalanos.assets.policy import load_policy
from kalanos.testing import clean_frames
from kalanos.testing.injectors import SyntheticFrames


if TYPE_CHECKING:
    import numpy as np


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀


FIXTURES_DIR = UPath(__file__).parent / "fixtures"
CSV_FIXTURE = FIXTURES_DIR / "arm_multi_device.csv"
IMU_FIXTURE = FIXTURES_DIR / "imu_stream.txt"
POSE_FIXTURE = FIXTURES_DIR / "pose_log.txt"
CAPTURE_INDEX_FIXTURE = FIXTURES_DIR / "capture_index.json"
LEROBOT_FIXTURE = FIXTURES_DIR / "lerobot_v3_tiny"
LEROBOT_V2_0_FIXTURE = FIXTURES_DIR / "lerobot_v2_0_tiny"
LEROBOT_V2_1_FIXTURE = FIXTURES_DIR / "lerobot_v2_1_tiny"
HDF5_FIXTURE = FIXTURES_DIR / "hdf5_tiny.hdf5"
MCAP_FIXTURE = FIXTURES_DIR / "mcap_tiny.mcap"

# A flat metadata blob with no time index, expected to be skipped rather than analysed.
NO_TIMESERIES_FIXTURE = FIXTURES_DIR / "video_meta.json"

_CHANNEL_SOURCE_PATH = UPath("test_integrity.csv")

# ROS 2 msgdefs for the two image types, each followed by its nested types.
_ROS2_SEPARATOR = "=" * 80
_ROS2_HEADER = [
    "std_msgs/Header header",
    _ROS2_SEPARATOR,
    "MSG: std_msgs/Header",
    "builtin_interfaces/Time stamp",
    "string frame_id",
    _ROS2_SEPARATOR,
    "MSG: builtin_interfaces/Time",
    "int32 sec",
    "uint32 nanosec",
]
IMAGE_MSGDEF = "\n".join(
    [
        _ROS2_HEADER[0],
        "uint32 height",
        "uint32 width",
        "string encoding",
        "uint8 is_bigendian",
        "uint32 step",
        "uint8[] data",
        *_ROS2_HEADER[1:],
    ]
)
COMPRESSED_IMAGE_MSGDEF = "\n".join(
    [_ROS2_HEADER[0], "string format", "uint8[] data", *_ROS2_HEADER[1:]]
)

# The two parquet files `with_unreadable_v3_parquets` breaks, relative to the root.
UNREADABLE_V3_PARQUETS = (
    "meta/episodes/chunk-000/file-000.parquet",
    "data/chunk-000/file-000.parquet",
)


# ░█▀▀░█░░░█▀█░█▀▀░█▀▀░█▀▀░█▀▀
# ░█░░░█░░░█▀█░▀▀█░▀▀█░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░▀▀▀░▀▀▀░▀▀▀


class ScoreAttributeCollector(HTMLParser):
    """Collects every `data-level`/`data-name`/`data-score` triple, in document order.

    Attributes
    ----------
    rows : list[tuple[str, str, str]]
        Every `(level, name, score)` triple seen so far, in document order.
    """

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[tuple[str, str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Record one element's score attributes, if it carries any.

        Parameters
        ----------
        tag : str
            The element's tag name; unused, every level uses a different tag.
        attrs : list[tuple[str, str or None]]
            The element's attributes, as `HTMLParser` hands them over.
        """

        attr = dict(attrs)
        if "data-level" in attr:
            self.rows.append(
                (
                    attr["data-level"] or "",
                    attr.get("data-name") or "",
                    attr.get("data-score") or "",
                )
            )


class DisclosureStateCollector(HTMLParser):
    """Collects every tree node's `(level, name, instance, open)` state, in order.

    Attributes
    ----------
    rows : list[tuple[str, str, str, bool]]
        Every `(level, name, instance, open)` state seen so far, in document order.
    """

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[tuple[str, str, str, bool]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Record one tree node's disclosure state, if it carries one.

        Parameters
        ----------
        tag : str
            The element's tag name; unused, every node uses `<details>`.
        attrs : list[tuple[str, str or None]]
            The element's attributes, as `HTMLParser` hands them over.
        """

        attr = dict(attrs)
        if "data-level" in attr and "data-node" in attr:
            self.rows.append(
                (
                    attr["data-level"] or "",
                    attr.get("data-name") or "",
                    attr.get("data-instance") or "",
                    "open" in attr,
                )
            )


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def copy_to_memory(source: UPath, name: str) -> UPath:
    """Copy a fixture tree onto fsspec's in-memory filesystem, which reads as remote.

    Parameters
    ----------
    source : UPath
        The local directory to copy.
    name : str
        The directory under `memory://` to copy it into, unique to the caller.

    Returns
    -------
    UPath
        The copy's root. Remove it with `rmtree` when done.
    """

    root = UPath(f"memory://{name}")
    for file in source.rglob("*"):
        if file.is_file():
            (root / file.relative_to(source).as_posix()).write_bytes(file.read_bytes())
    return root


def with_repeated_gripper(source: UPath, root: Path) -> Path:
    """Copy a LeRobot fixture whose `observation.state` names indices 4 and 5 `gripper`.

    Parameters
    ----------
    source : UPath
        The LeRobot fixture to copy; its `observation.state` has 6 members.
    root : Path
        Where to put the copy. It must not exist yet.

    Returns
    -------
    Path
        The copy's root.
    """

    shutil.copytree(str(source), root)
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    names = info["features"]["observation.state"]["names"]
    info["features"]["observation.state"]["names"] = [*names[:4], "gripper", "gripper"]
    info_path.write_text(json.dumps(info))
    return root


def with_action(source: UPath, root: Path, offsets: Sequence[float]) -> Path:
    """Copy a LeRobot fixture with an `action` column offset from `observation.state`.

    Parameters
    ----------
    source : UPath
        The LeRobot v3 fixture to copy; its `observation.state` is a fixed-width array.
    root : Path
        Where to put the copy. It must not exist yet.
    offsets : Sequence[float]
        Added to each `observation.state` channel to make its action,
        one per channel.

    Returns
    -------
    Path
        The copy's root. Its `action` has the state's names, shape and dtype.
    """

    shutil.copytree(str(source), root)
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    state = info["features"]["observation.state"]
    info["features"]["action"] = dict(state)
    info_path.write_text(json.dumps(info))
    for data in (root / "data").rglob("*.parquet"):
        frame = pl.read_parquet(data)
        dtype = frame.schema["observation.state"]
        shift = pl.Series([list(offsets)] * frame.height).cast(dtype)
        frame = frame.with_columns(
            (pl.col("observation.state") + shift).cast(dtype).alias("action")
        )
        frame.write_parquet(data)
    return root


def with_variable_length_velocity(
    source: UPath, root: Path, *, named: bool = True
) -> Path:
    """Copy a LeRobot fixture whose `observation.velocity` declares shape `[-1]`.

    Parameters
    ----------
    source : UPath
        The LeRobot fixture to copy; its `observation.velocity` is stored as a List.
    root : Path
        Where to put the copy. It must not exist yet.
    named : bool
        Whether the feature keeps its 6 declared names. Without them, the copy's
        `observation.velocity` declares no channel count at all.

    Returns
    -------
    Path
        The copy's root.
    """

    shutil.copytree(str(source), root)
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["features"]["observation.velocity"]["shape"] = [-1]
    if not named:
        del info["features"]["observation.velocity"]["names"]
    info_path.write_text(json.dumps(info))
    return root


def with_narrowed_velocity(source: UPath, root: Path) -> Path:
    """Copy a LeRobot fixture whose `observation.velocity` declares 4 of its 6 values.

    Parameters
    ----------
    source : UPath
        The LeRobot fixture to copy; its `observation.velocity` stores 6 values.
    root : Path
        Where to put the copy. It must not exist yet.

    Returns
    -------
    Path
        The copy's root. Its `observation.velocity` declares shape `[4]` and its first
        4 names, while every frame still stores 6 values.
    """

    shutil.copytree(str(source), root)
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    velocity = info["features"]["observation.velocity"]
    velocity["shape"] = [4]
    velocity["names"] = velocity["names"][:4]
    info_path.write_text(json.dumps(info))
    return root


def with_unreadable_v3_parquets(root: Path) -> Path:
    """Copy the LeRobot v3 fixture with its index and data parquet cut short.

    Each file in `UNREADABLE_V3_PARQUETS` keeps only its first 100 bytes,
    so its footer can't be read.

    Parameters
    ----------
    root : Path
        Where to put the copy. It must not exist yet.

    Returns
    -------
    Path
        The copy's root.
    """

    shutil.copytree(str(LEROBOT_FIXTURE), root)
    for relative in UNREADABLE_V3_PARQUETS:
        parquet_path = root / relative
        parquet_path.write_bytes(parquet_path.read_bytes()[:100])
    return root


def csv_schema(path: UPath) -> SourceSchema:
    """Sniff, read, and infer a CSV file's schema.

    Parameters
    ----------
    path : UPath
        The CSV file to resolve.

    Returns
    -------
    SourceSchema
        The resolved schema, dialect included.
    """

    dialect = sniff_dialect(path)
    with path.open("rb") as handle:
        frame = pl.read_csv(
            source=handle, separator=dialect.delimiter, has_header=dialect.has_header
        )
    return infer_schema(frame).model_copy(update={"dialect": dialect})


def score_attr(score: ScoreResult) -> str:
    """Reproduce the HTML renderer's own `data-score` formatting rule.

    Parameters
    ----------
    score : ScoreResult
        The score an element in the page carries.

    Returns
    -------
    str
        `repr(score.score)`, or an empty string when `score.score` is `None` —
        the same rule `render_html` uses, kept here independently so a test
        does not import the renderer's private formatting helper.
    """

    return "" if score.score is None else repr(score.score)


def decided(episode: GradedEpisode) -> GradedEpisode:
    """Give a hand-built GradedEpisode the eligibility its stand-in score implies.

    Test fixtures build graded episodes directly, without running the
    evaluator. Schema 7 refuses an episode without an eligibility and refuses
    a `train_ready` that contradicts it, so the stand-in is derived from the
    score's own `train_ready`: `True` passes, `False` is blocked on a synthetic
    reason, `None` is unknown for want of a graded result.

    Parameters
    ----------
    episode : GradedEpisode
        The episode, `eligibility` unset.

    Returns
    -------
    GradedEpisode
        A copy carrying a consistent eligibility.
    """

    from kalanos.analysis.models.eligibility import (
        Consequence,
        EligibilityReason,
        EligibilityStatus,
        EpisodeEligibility,
        ReasonKind,
    )

    match episode.score.train_ready:
        case True:
            reasons = []
            status = EligibilityStatus.PASS
        case False:
            reasons = [
                EligibilityReason(
                    id="stand-in.blocking",
                    kind=ReasonKind.FINDING,
                    status=EligibilityStatus.BLOCKED,
                    consequence=Consequence.BLOCK,
                    detail="test stand-in: the score's train_ready was False",
                )
            ]
            status = EligibilityStatus.BLOCKED
        case _:
            reasons = [
                EligibilityReason(
                    id="graded_result",
                    kind=ReasonKind.REQUIREMENT,
                    status=EligibilityStatus.UNKNOWN,
                    detail="test stand-in: nothing graded",
                )
            ]
            status = EligibilityStatus.UNKNOWN
    return episode.model_copy(
        update={
            "eligibility": EpisodeEligibility(
                status=status,
                scope_id="test-scope",
                policy_id="test-policy",
                reasons=reasons,
            )
        }
    )


def write_arm(
    path: Path,
    n_episodes: int,
    glitched: set[int],
    tasks=None,
    jittered: Container[int] = frozenset(),
    repeated: Container[int] = frozenset(),
) -> None:
    """Write an HDF5 arm recording of smooth 50 Hz joint commands.

    Each episode's motion starts 0.1 rad further along than the previous one's.
    `glitched` episodes get large command jumps.
    `jittered` episodes get a physical clock's 50 µs timestamp jitter, so they grade.
    The rest are exactly even, so their timing is not observable.
    `repeated` episodes repeat the timestamp at rows 50, 51 and 120:
    three violations, with rows 49-51 one run of three equal timestamps.

    Parameters
    ----------
    path : Path
        Where to write the file.
    n_episodes : int
        How many episodes to write.
    glitched : set[int]
        The indices of the episodes that get command jumps.
    tasks : list[str or None], optional
        One task instruction per episode, stored when not `None`.
    jittered : Container[int]
        The indices of the episodes whose timestamps get clock jitter.
    repeated : Container[int]
        The indices of the episodes whose timestamps repeat at rows 50, 51 and 120.
    """

    # Optional extras: importing the other helpers must not need them.
    import h5py
    import numpy as np

    rng = np.random.default_rng(0)
    t = np.arange(200) * 0.02
    with h5py.File(str(path), "w") as store:
        data = store.create_group("data")
        data.attrs["fps"] = 50.0
        for index in range(n_episodes):
            group = data.create_group(f"demo_{index}")
            # Each episode starts a little later in the motion, so no two are copies.
            actions = np.stack(
                [
                    0.2 * np.sin(2 * np.pi * 0.4 * t + phase + 0.1 * index)
                    for phase in range(6)
                ],
                1,
            )
            if index in glitched:
                rows = rng.choice(np.arange(1, 199), size=20, replace=False)
                actions[rows] += rng.choice([-1, 1], (20, 6)) * rng.uniform(
                    2, 3, (20, 6)
                )
            group.create_dataset("actions", data=actions)
            stamps = t
            if index in jittered:
                stamps = t + rng.normal(0, 5e-5, t.shape)
                stamps[0] = 0.0
            if index in repeated:
                stamps = stamps.copy()
                stamps[50] = stamps[49]
                stamps[51] = stamps[50]
                stamps[120] = stamps[119]
            group.create_dataset("timestamps", data=stamps)
            if tasks is not None and tasks[index] is not None:
                group.attrs["task"] = tasks[index]


def write_spiked_arm(path: Path, n_episodes: int, glitched: set[int]) -> None:
    """Write an HDF5 recording of one noisy sine joint, spiked in `glitched` episodes.

    Parameters
    ----------
    path : Path
        Where to write the file.
    n_episodes : int
        How many episodes to write.
    glitched : set[int]
        The indices of the episodes that get a ten-sample spike of +40.
    """

    # Optional extras: importing the other helpers must not need them.
    import h5py
    import numpy as np

    rng = np.random.default_rng(0)
    with h5py.File(str(path), "w") as store:
        for index in range(n_episodes):
            group = store.create_group(f"data/demo_{index}")
            t = np.arange(200) / 50.0
            signal = np.sin(t) + rng.normal(0, 0.01, 200)
            if index in glitched:
                signal[50:60] += 40.0
            group.create_dataset("joint_pos", data=signal)
            group.create_dataset("timestamp", data=t)


def no_gate_policy(tmp_path: Path) -> Policy:
    """The default policy with its dataset gate switched off.

    Parameters
    ----------
    tmp_path : Path
        The directory to write the policy file into.

    Returns
    -------
    Policy
        The default policy, with `gate` set to `None`.
    """

    path = tmp_path / "no-gate-policy.yaml"
    path.write_text("extends: default\ngate: null\n")
    return load_policy(path)


def channel_ctx(
    values: Sequence[float | None], *, rate_hz: float = 100.0
) -> ChannelContext:
    """Wrap a plain list of values in a ChannelContext, on a regular clock.

    Parameters
    ----------
    values : Sequence[float or None]
        The channel's samples.
    rate_hz : float
        The sample rate of the regular clock the samples sit on.

    Returns
    -------
    ChannelContext
        One channel named `value`, on a capture clock.
    """

    timestamps = pl.Series("time_s", [index / rate_hz for index in range(len(values))])
    payload = FramePayload(frame=pl.DataFrame({"value": values}))
    stream = Stream(
        taxonomy_type="unmapped.test",
        kind=Kind.SERIES,
        timestamps=timestamps,
        payload=payload,
        source_path=_CHANNEL_SOURCE_PATH,
        timestamp_dtype=TimestampDtype.FLOAT64,
        clock=Clock.CAPTURE,
        channels=[Channel(name="value")],
    )
    stream_ctx = StreamContext(stream=stream, is_regular=True)
    return ChannelContext(
        channel=stream.channels[0], values=payload.frame["value"], stream=stream_ctx
    )


def angle_ctx(
    values: Sequence[float | None],
    *,
    unit: str | None,
    representation: Representation = Representation.ANGLE,
) -> ChannelContext:
    """Bind a yaw channel on a 100 Hz clock, as an angle by default.

    Parameters
    ----------
    values : Sequence[float or None]
        The channel's samples.
    unit : str or None
        The unit the binding declares.
    representation : Representation
        How the binding says the yaw is encoded.

    Returns
    -------
    ChannelContext
        The channel from `channel_ctx`, with the binding set.
    """

    ctx = channel_ctx(values, rate_hz=100.0)
    ctx.channel.binding = ChannelBinding(
        feature="observation.yaw",
        index=0,
        taxonomy_type="unmapped.observation.yaw",
        representation=representation,
        unit=unit,
    )
    return ctx


def yaw_swing(scale: float) -> list[float]:
    """Swing a yaw slowly through 2.5 ± 1 rad, well clear of its seeded noise.

    Parameters
    ----------
    scale : float
        How many of the unit make one radian.

    Returns
    -------
    list[float]
        800 samples at 100 Hz, crossing π several times.
    """

    rng = random.Random(11)
    return [
        scale * (2.5 + math.sin(math.pi * i / 100)) + rng.gauss(0, scale * 0.001)
        for i in range(800)
    ]


def wrap_angle(values: Sequence[float], half: float) -> list[float]:
    """Map each value into (-half, half], as a wrapping angle sensor reports it.

    Parameters
    ----------
    values : Sequence[float]
        The angle as continuous motion.
    half : float
        Half the period the angle wraps by.

    Returns
    -------
    list[float]
        The wrapped values.
    """

    return [((v + half) % (2 * half)) - half for v in values]


def _numpy():
    """Import numpy, skipping the test that needs it when the video extra is absent."""

    import pytest

    return pytest.importorskip("numpy")


def scene_frames(frames: int, size: int = 64, seed: int = 0) -> Stream:
    """A camera stream of structured frames: a gradient with a moving filled disc.

    The frames are smooth apart from the disc's edge, so they hold detail
    without pixel noise.
    """

    numpy = _numpy()
    rng = numpy.random.default_rng(seed)
    rows, cols = numpy.mgrid[0:size, 0:size]
    gradient = 255 * cols / (size - 1)
    stream = clean_frames(frames=frames, height=size, width=size)
    made = []
    for index in range(frames):
        centre = (size / 4 + (size / 2) * index / max(frames - 1, 1), size / 2)
        inside = (rows - centre[1]) ** 2 + (cols - centre[0]) ** 2 < (size / 5) ** 2
        scene = numpy.where(inside, 255, gradient + rng.uniform(-0.4, 0.4))
        made.append(
            numpy.repeat(scene[:, :, None], 3, axis=2)
            .round()
            .clip(0, 255)
            .astype("uint8")
        )
    return stream.model_copy(update={"payload": SyntheticFrames(frames=made)})


def noise_frame(size: int, seed: int) -> "np.ndarray":
    """One frame of seeded uniform noise."""

    numpy = _numpy()
    return numpy.random.default_rng(seed).integers(
        0, 256, (size, size, 3), dtype=numpy.uint8
    )


def shapes_scene(seed: int, side: int = 1452) -> "np.ndarray":
    """One RGB frame of filled circles and rectangles at random gray levels on gray 128.

    Hard edges over flat regions, so a blur reads as blurry
    and the sharp frame holds no pixel noise that could read as corruption.

    Parameters
    ----------
    seed : int
        Seeds the shapes' places, sizes and levels.
    side : int
        The frame's height and width, in pixels.

    Returns
    -------
    numpy.ndarray
        A `(side, side, 3)` uint8 frame.
    """

    import cv2

    numpy = _numpy()
    rng = numpy.random.default_rng(seed)
    gray = numpy.full((side, side), 128, dtype=numpy.uint8)
    for _ in range(40):
        centre = (int(rng.integers(0, side)), int(rng.integers(0, side)))
        radius = int(rng.integers(20, 151))
        cv2.circle(gray, centre, radius, int(rng.integers(0, 256)), -1)
    for _ in range(40):
        corner = (int(rng.integers(0, side)), int(rng.integers(0, side)))
        extent = (int(rng.integers(40, 301)), int(rng.integers(40, 301)))
        opposite = (corner[0] + extent[0], corner[1] + extent[1])
        cv2.rectangle(gray, corner, opposite, int(rng.integers(0, 256)), -1)
    return numpy.repeat(gray[:, :, None], 3, axis=2)


def replaced_frames(stream: Stream, frames: dict[int, "np.ndarray"]) -> Stream:
    """Copy `stream` with the frames at the given positions replaced."""

    assert isinstance(stream.payload, SyntheticFrames)
    spliced = list(stream.payload.frames)
    for index, frame in frames.items():
        spliced[index] = frame
    return stream.model_copy(update={"payload": SyntheticFrames(frames=spliced)})


def all_noise(stream: Stream) -> Stream:
    """Copy `stream` with every frame replaced by seeded uniform noise."""

    assert isinstance(stream.payload, SyntheticFrames)
    size = stream.payload.frames[0].shape[0]
    return replaced_frames(
        stream, {i: noise_frame(size, i) for i in range(len(stream.payload.frames))}
    )


def _as_float32(value: float) -> float:
    """Round a float through float32, as LeRobot stores its stats.

    Parameters
    ----------
    value : float
        The value to round.

    Returns
    -------
    float
        The nearest float32, as a Python float.
    """

    return struct.unpack("f", struct.pack("f", value))[0]


def _flat(value: object) -> list[float]:
    """Flatten a scalar or nested lists to a flat list of floats.

    Parameters
    ----------
    value : object
        A cell of a numeric column.

    Returns
    -------
    list[float]
        Its numbers in row-major order.
    """

    if isinstance(value, (list, tuple)):
        return [x for item in value for x in _flat(item)]
    return [float(value)]  # type: ignore[arg-type]


def lerobot_stats(frame: pl.DataFrame, keys: Sequence[str]) -> dict[str, dict]:
    """Compute per-episode stats the way LeRobot writes them.

    Each element's min, max, mean and population std, rounded through float32,
    and the row count as a one-element list.

    Parameters
    ----------
    frame : pl.DataFrame
        One episode's rows.
    keys : Sequence[str]
        The numeric columns to describe.

    Returns
    -------
    dict[str, dict]
        `{feature: {stat: list}}`, as `meta/episodes_stats.jsonl` holds it.
    """

    stats: dict[str, dict] = {}
    for key in keys:
        rows = [_flat(cell) for cell in frame[key].to_list()]
        columns = list(zip(*rows, strict=True))
        means = [sum(c) / len(c) for c in columns]
        stats[key] = {
            "min": [_as_float32(min(c)) for c in columns],
            "max": [_as_float32(max(c)) for c in columns],
            "mean": [_as_float32(m) for m in means],
            "std": [
                _as_float32(math.sqrt(sum((x - m) ** 2 for x in c) / len(c)))
                for c, m in zip(columns, means, strict=True)
            ],
            "count": [frame.height],
        }
    return stats


def write_image_bag(
    path: Path,
    schema_name: str,
    messages: Sequence[dict],
    topic: str = "/camera/color/image_raw",
) -> None:
    """Write an MCAP bag with one image topic, its messages 1/30 s apart.

    Parameters
    ----------
    path : Path
        Where to write the bag.
    schema_name : str
        `sensor_msgs/msg/Image` or `sensor_msgs/msg/CompressedImage`,
        with or without the `msg/`.
    messages : Sequence[dict]
        Each message's fields other than `header`.
    topic : str
        The image topic's name.
    """

    from mcap_ros2.writer import Writer

    msgdef = IMAGE_MSGDEF if schema_name.endswith("/Image") else COMPRESSED_IMAGE_MSGDEF
    with path.open("wb") as handle:
        writer = Writer(handle)
        schema = writer.register_msgdef(schema_name, msgdef)
        for i, fields in enumerate(messages):
            ns = 1_000_000_000 + i * (1_000_000_000 // 30)
            stamp = {"sec": ns // 1_000_000_000, "nanosec": ns % 1_000_000_000}
            writer.write_message(
                topic=topic,
                schema=schema,
                message={"header": {"stamp": stamp, "frame_id": "camera"}, **fields},
                log_time=ns,
                publish_time=ns,
                sequence=i,
            )
        writer.finish()


def raw_image(pixels: "np.ndarray", encoding: str, padding: int = 0) -> dict:
    """Lay out `pixels` as the fields of a `sensor_msgs/msg/Image`.

    Parameters
    ----------
    pixels : numpy.ndarray
        `(height, width, channels)` uint8, already in `encoding`'s channel order.
    encoding : str
        The message's `encoding`.
    padding : int
        Bytes of `0xAB` appended to each row, so `step` exceeds the row width.

    Returns
    -------
    dict
        `height`, `width`, `encoding`, `is_bigendian`, `step` and `data`.
    """

    import numpy

    height, width, channels = pixels.shape
    pad = numpy.full((height, padding), 0xAB, dtype=numpy.uint8)
    rows = numpy.hstack([pixels.reshape(height, width * channels), pad])
    return {
        "height": height,
        "width": width,
        "encoding": encoding,
        "is_bigendian": 0,
        "step": width * channels + padding,
        "data": rows.tobytes(),
    }


# Each Foxglove image type's fields other than `timestamp`, in their published order,
# as `(name, ros2msg type, protobuf type)`.
_FOXGLOVE_IMAGE_FIELDS = {
    "CompressedImage": [
        ("frame_id", "string", "TYPE_STRING"),
        ("data", "uint8[]", "TYPE_BYTES"),
        ("format", "string", "TYPE_STRING"),
    ],
    "RawImage": [
        ("frame_id", "string", "TYPE_STRING"),
        ("width", "uint32", "TYPE_FIXED32"),
        ("height", "uint32", "TYPE_FIXED32"),
        ("encoding", "string", "TYPE_STRING"),
        ("step", "uint32", "TYPE_FIXED32"),
        ("data", "uint8[]", "TYPE_BYTES"),
    ],
}


def _foxglove_encoder(encoding: str, name: str) -> tuple:
    """Build the MCAP schema of a Foxglove image type and its message encoder.

    Parameters
    ----------
    encoding : str
        `cdr`, `protobuf` or `json`.
    name : str
        `CompressedImage` or `RawImage`.

    Returns
    -------
    tuple
        The schema's name, encoding and bytes,
        and a function from a timestamp in nanoseconds and the message's other fields
        to the message's bytes.
    """

    fields = _FOXGLOVE_IMAGE_FIELDS[name]
    if encoding == "json":

        def encode_json(ns: int, message: dict) -> bytes:
            """Write one message, its image bytes in base64 unless given as text."""

            data = message["data"]
            if isinstance(data, bytes):
                data = base64.b64encode(data).decode()
            stamp = {"sec": ns // 10**9, "nsec": ns % 10**9}
            return json.dumps({"timestamp": stamp, **message, "data": data}).encode()

        return f"foxglove.{name}", "jsonschema", b'{"type": "object"}', encode_json

    if encoding == "cdr":
        from mcap_ros2._dynamic import serialize_dynamic

        schema_name = f"foxglove_msgs/msg/{name}"
        msgdef = "\n".join(
            [
                "builtin_interfaces/Time timestamp",
                *(f"{kind} {field}" for field, kind, _ in fields),
                *_ROS2_HEADER[-4:],
            ]
        )
        serialize = serialize_dynamic(schema_name, msgdef)[schema_name]

        def encode_cdr(ns: int, message: dict) -> bytes:
            """Write one message."""

            stamp = {"sec": ns // 10**9, "nanosec": ns % 10**9}
            return serialize({"timestamp": stamp, **message})

        return schema_name, "ros2msg", msgdef.encode(), encode_cdr

    from google.protobuf import descriptor_pb2, message_factory, timestamp_pb2
    from google.protobuf.descriptor_pool import DescriptorPool

    field_type = descriptor_pb2.FieldDescriptorProto
    files = descriptor_pb2.FileDescriptorSet()
    timestamp_pb2.DESCRIPTOR.CopyToProto(files.file.add())
    file = files.file.add(
        name=f"foxglove/{name}.proto",
        package="foxglove",
        syntax="proto3",
        dependency=["google/protobuf/timestamp.proto"],
    )
    image = file.message_type.add(name=name)
    image.field.add(
        name="timestamp",
        number=1,
        type=field_type.TYPE_MESSAGE,
        type_name=".google.protobuf.Timestamp",
        label=1,
    )
    for number, (field, _, kind) in enumerate(fields, start=2):
        image.field.add(
            name=field, number=number, type=getattr(field_type, kind), label=1
        )
    pool = DescriptorPool()
    for each in files.file:
        pool.Add(each)
    message_class = message_factory.GetMessageClass(
        pool.FindMessageTypeByName(f"foxglove.{name}")
    )

    def encode_protobuf(ns: int, message: dict) -> bytes:
        """Write one message."""

        stamp = {"seconds": ns // 10**9, "nanos": ns % 10**9}
        return message_class(timestamp=stamp, **message).SerializeToString()

    return f"foxglove.{name}", "protobuf", files.SerializeToString(), encode_protobuf


def write_foxglove_bag(
    path: Path,
    encoding: str,
    messages: Sequence[dict],
    topic: str = "/camera/color/image_raw",
    stamps_ns: Sequence[int] | None = None,
) -> None:
    """Write an MCAP file with one Foxglove image topic beside joint states.

    Both topics hold one message per index, 1/30 s apart from 1 s.
    `/joint_states` is a JSON topic: the vision profile grades a camera
    only next to a joint-state stream.

    Parameters
    ----------
    path : Path
        Where to write the file.
    encoding : str
        `cdr`, `protobuf` or `json`.
    messages : Sequence[dict]
        Each image message's fields other than `timestamp`.
        One with an `encoding` is written as a `RawImage`,
        and any other as a `CompressedImage`.
    topic : str
        The image topic's name.
    stamps_ns : Sequence[int] or None
        Each message's `timestamp`; its log time when `None`.
    """

    import numpy
    from mcap.writer import Writer

    name = "RawImage" if "encoding" in messages[0] else "CompressedImage"
    kept = {field for field, _, _ in _FOXGLOVE_IMAGE_FIELDS[name]}
    schema_name, schema_encoding, schema, encode = _foxglove_encoder(encoding, name)
    joints = numpy.random.default_rng(0).normal(0, 0.01, (len(messages), 3))
    positions = numpy.cumsum(joints, axis=0).tolist()

    with path.open("wb") as handle:
        writer = Writer(handle)
        writer.start()
        images = writer.register_channel(
            topic,
            encoding,
            writer.register_schema(schema_name, schema_encoding, schema),
        )
        states = writer.register_channel(
            "/joint_states",
            "json",
            writer.register_schema("Joints", "jsonschema", b'{"type": "object"}'),
        )
        for i, message in enumerate(messages):
            ns = 1_000_000_000 + i * (1_000_000_000 // 30)
            fields = {key: value for key, value in message.items() if key in kept}
            data = encode(
                ns if stamps_ns is None else stamps_ns[i],
                {"frame_id": "camera", **fields},
            )
            writer.add_message(images, ns, data, ns)
            row = json.dumps({"position": positions[i]}).encode()
            writer.add_message(states, ns, row, ns)
        writer.finish()
