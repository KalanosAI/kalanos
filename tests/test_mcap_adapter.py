"""Verifies the MCAP adapter: one stream per topic on its own clock, the
message-type-then-topic-name taxonomy lookup, the lazy frame payload of an
image topic and its depth typing, that frames decode only for a camera check,
that an undecodable channel is skipped rather than fatal,
and that topics ROS 2 writes for itself are left out.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import base64
import json
import logging
import math
from collections.abc import Sequence
from types import SimpleNamespace

# External
import cv2
import numpy
import pytest
from google.protobuf import (
    descriptor_pb2,
    duration_pb2,
    message_factory,
    timestamp_pb2,
)
from google.protobuf.descriptor_pool import DescriptorPool
from mcap.exceptions import McapError
from mcap.reader import SeekingReader, make_reader
from mcap.writer import CompressionType
from mcap.writer import Writer as McapWriter
from mcap_ros2.decoder import DecoderFactory
from mcap_ros2.writer import Writer as Ros2Writer
from typer.testing import CliRunner
from upath import UPath

# Internal
from kalanos.analysis.adapters.mcap import adapter as mcap_adapter
from kalanos.analysis.adapters.mcap import elements as mcap_elements
from kalanos.analysis.adapters.mcap import images as mcap_images
from kalanos.analysis.adapters.mcap.adapter import (
    McapAdapter,
    _field_dtypes,
    _long_type_name,
)
from kalanos.analysis.adapters.mcap.messages import json_schema
from kalanos.analysis.adapters.video import DecodeFailed, SampledFrames
from kalanos.analysis.bindings import resolve_stream, typed_views
from kalanos.analysis.metrics import vision
from kalanos.analysis.metrics.vision import is_camera_footage
from kalanos.analysis.models.adapters import AdapterRefusal
from kalanos.analysis.models.coverage import Availability
from kalanos.analysis.models.dictionary import Dictionary
from kalanos.analysis.models.domain import (
    Clock,
    ClockOrigin,
    FramePayload,
    Kind,
    LongArray,
    OriginEvidence,
    Stream,
)
from kalanos.analysis.models.mapping import MappingOverride, OverrideOrigin
from kalanos.analysis.models.metrics import MetricStatus
from kalanos.analysis.models.provenance import ExecutionTier
from kalanos.analysis.models.report import Report
from kalanos.analysis.reporting.card import render_terminal
from kalanos.api import grade
from kalanos.assets.dictionary import load_default_dictionary
from kalanos.cli import app
from kalanos.testing import check_adapter

# Local
from helpers import (
    COMPRESSED_IMAGE_MSGDEF,
    CSV_FIXTURE,
    IMAGE_MSGDEF,
    MCAP_FIXTURE,
    raw_image,
    write_foxglove_bag,
    write_image_bag,
)


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

# A ROS 2 msgdef lists the main type's fields, then each nested type after a separator.
_SEPARATOR = "=" * 80
_TIME = [_SEPARATOR, "MSG: builtin_interfaces/Time", "int32 sec", "uint32 nanosec"]
_HEADER = [
    _SEPARATOR,
    "MSG: std_msgs/Header",
    "builtin_interfaces/Time stamp",
    "string frame_id",
]

_TWIST_MSGDEF = "\n".join(
    [
        "geometry_msgs/Vector3 linear",
        "geometry_msgs/Vector3 angular",
        _SEPARATOR,
        "MSG: geometry_msgs/Vector3",
        "float64 x",
        "float64 y",
        "float64 z",
    ]
)
_STAMPED_MSGDEF = "\n".join(
    ["std_msgs/Header header", "float64 value", *_HEADER, *_TIME]
)

# Trimmed to the fields under test, but each keeps a numeric stamp:
# a message that flattened to nothing would be skipped without the filter.
_LOG_MSGDEF = "\n".join(
    [
        "builtin_interfaces/Time stamp",
        "uint8 level",
        "string name",
        "string msg",
        "string file",
        "string function",
        "uint32 line",
        *_TIME,
    ]
)
_PARAMETER_EVENT_MSGDEF = "\n".join(
    ["builtin_interfaces/Time stamp", "string node", *_TIME]
)
_CLOCK_MSGDEF = "\n".join(["builtin_interfaces/Time clock", *_TIME])
# The full definition. It holds only text, so it builds no stream with or without
# the filter, and the refusal reason is what shows the topic was skipped.
_WRITE_SPLIT_EVENT_MSGDEF = "\n".join(["string closed_file", "string opened_file"])
_JOINT_STATE_MSGDEF = "\n".join(
    [
        "std_msgs/Header header",
        "string[] name",
        "float64[] position",
        "float64[] velocity",
        "float64[] effort",
        *_HEADER,
        *_TIME,
    ]
)
_JOINT_TRAJECTORY_MSGDEF = "\n".join(
    [
        "std_msgs/Header header",
        "string[] joint_names",
        "JointTrajectoryPoint[] points",
        _SEPARATOR,
        "MSG: trajectory_msgs/JointTrajectoryPoint",
        "float64[] positions",
        "float64[] velocities",
        "float64[] accelerations",
        "float64[] effort",
        "builtin_interfaces/Duration time_from_start",
        _SEPARATOR,
        "MSG: builtin_interfaces/Duration",
        "int32 sec",
        "uint32 nanosec",
        *_HEADER,
        *_TIME,
    ]
)
_LASER_SCAN = "sensor_msgs/msg/LaserScan"
_LASER_SCAN_MSGDEF = "\n".join(
    [
        "std_msgs/Header header",
        "float32 angle_min",
        "float32 ranges_offset",
        "float32[] ranges",
        *_HEADER,
        *_TIME,
    ]
)
_FLOAT_ARRAY = "std_msgs/msg/Float32MultiArray"
_POINT_CLOUD_MSGDEF = "\n".join(
    [
        "std_msgs/Header header",
        "uint32 height",
        "uint32 width",
        "sensor_msgs/PointField[] fields",
        "bool is_bigendian",
        "uint32 point_step",
        "uint32 row_step",
        "uint8[] data",
        "bool is_dense",
        *_HEADER,
        *_TIME,
        _SEPARATOR,
        "MSG: sensor_msgs/PointField",
        "string name",
        "uint32 offset",
        "uint8 datatype",
        "uint32 count",
    ]
)

_STAMP = {"sec": 1, "nanosec": 0}

# One point, the fields of a `sensor_msgs/msg/PointCloud2` other than `header`.
_POINT_CLOUD = {
    "height": 1,
    "width": 1,
    "fields": [{"name": "x", "offset": 0, "datatype": 7, "count": 1}],
    "is_bigendian": False,
    "point_step": 4,
    "row_step": 4,
    "data": bytes(4),
    "is_dense": True,
}

_WRIST = "/camera/wrist/image_raw/compressed"
_COMPRESSED = "sensor_msgs/msg/CompressedImage"

# A JPEG start-of-image marker with nothing decodable after it.
_CORRUPT_JPEG = {"format": "jpeg", "data": b"\xff\xd8\xff" + bytes(64)}

_LOG = (
    "rcl_interfaces/msg/Log",
    _LOG_MSGDEF,
    {
        "stamp": _STAMP,
        "level": 20,
        "name": "talker",
        "msg": "hello",
        "file": "talker.cpp",
        "function": "main",
        "line": 42,
    },
)
_PARAMETER_EVENT = (
    "rcl_interfaces/msg/ParameterEvent",
    _PARAMETER_EVENT_MSGDEF,
    {"stamp": _STAMP, "node": "/talker"},
)
_CLOCK = ("rosgraph_msgs/msg/Clock", _CLOCK_MSGDEF, {"clock": _STAMP})
_WRITE_SPLIT_EVENT = (
    "rosbag2_interfaces/msg/WriteSplitEvent",
    _WRITE_SPLIT_EVENT_MSGDEF,
    {"closed_file": "bag_0.mcap", "opened_file": "bag_1.mcap"},
)
_JOINT_STATES = (
    "/joint_states",
    "sensor_msgs/msg/JointState",
    _JOINT_STATE_MSGDEF,
    {
        "header": {"stamp": _STAMP, "frame_id": "base"},
        "name": ["shoulder", "elbow"],
        "position": [0.1, 0.2],
        "velocity": [0.0, 0.0],
        "effort": [0.0, 0.0],
    },
)

_SYSTEM_ONLY_REASON = (
    "no topic yielded a stream apart from ROS 2 system topics, "
    "which are not graded: /events/write_split, /parameter_events, /rosout"
)

_POINT = [_SEPARATOR, "MSG: geometry_msgs/Point", "float64 x", "float64 y", "float64 z"]
_QUATERNION = [
    _SEPARATOR,
    "MSG: geometry_msgs/Quaternion",
    "float64 x",
    "float64 y",
    "float64 z",
    "float64 w",
]
_POSE = [
    _SEPARATOR,
    "MSG: geometry_msgs/Pose",
    "Point position",
    "Quaternion orientation",
    *_POINT,
    *_QUATERNION,
]
_TF = "tf2_msgs/msg/TFMessage"
_TF_MSGDEF = "\n".join(
    [
        "geometry_msgs/TransformStamped[] transforms",
        _SEPARATOR,
        "MSG: geometry_msgs/TransformStamped",
        "std_msgs/Header header",
        "string child_frame_id",
        "Transform transform",
        _SEPARATOR,
        "MSG: geometry_msgs/Transform",
        "Vector3 translation",
        "Quaternion rotation",
        _SEPARATOR,
        "MSG: geometry_msgs/Vector3",
        "float64 x",
        "float64 y",
        "float64 z",
        *_QUATERNION,
        *_HEADER,
        *_TIME,
    ]
)
# The seven channels each TF frame pair gives, after its `<parent>-><child>` name.
_TRANSFORM_LEAVES = [
    *(f"transform.translation.{axis}" for axis in "xyz"),
    *(f"transform.rotation.{axis}" for axis in "xyzw"),
]
_DYNAMIC_JOINT_STATE_MSGDEF = "\n".join(
    [
        "std_msgs/Header header",
        "string[] joint_names",
        "control_msgs/InterfaceValue[] interface_values",
        _SEPARATOR,
        "MSG: control_msgs/InterfaceValue",
        "string[] interface_names",
        "float64[] values",
        *_HEADER,
        *_TIME,
    ]
)
# `mocap4r2_msgs/msg/RigidBodies`, its markers named by a string a recorder may leave
# blank.
_RIGID_BODIES_MSGDEF = "\n".join(
    [
        "std_msgs/Header header",
        "uint32 frame_number",
        "RigidBody[] rigidbodies",
        _SEPARATOR,
        "MSG: mocap4r2_msgs/RigidBody",
        "string rigid_body_name",
        "Marker[] markers",
        "geometry_msgs/Pose pose",
        _SEPARATOR,
        "MSG: mocap4r2_msgs/Marker",
        "int8 id_type",
        "int32 marker_index",
        "string marker_name",
        "geometry_msgs/Point translation",
        *_POSE,
        *_HEADER,
        *_TIME,
    ]
)
_MULTI_ARRAY_MSGDEF = "\n".join(
    [
        "std_msgs/MultiArrayLayout layout",
        "float64[] data",
        _SEPARATOR,
        "MSG: std_msgs/MultiArrayLayout",
        "MultiArrayDimension[] dim",
        "uint32 data_offset",
        _SEPARATOR,
        "MSG: std_msgs/MultiArrayDimension",
        "string label",
        "uint32 size",
        "uint32 stride",
    ]
)
# Two publishers on `/tf` taking turns: a->b alone in 4 messages,
# c->d with e->f in the 3 between them.
_TWO_PUBLISHERS = [[("a", "b")], [("c", "d"), ("e", "f")]] * 3 + [[("a", "b")]]
_NUMBER = {"type": "number"}
_STRING = {"type": "string"}
_JSON_STAMP = {
    "type": "object",
    "properties": {"sec": {"type": "integer"}, "nsec": {"type": "integer"}},
}
_JSON_XYZW = {
    "type": "object",
    "properties": {"x": _NUMBER, "y": _NUMBER, "z": _NUMBER, "w": _NUMBER},
}
_JSON_JOINT = {
    "type": "object",
    "properties": {
        "name": _STRING,
        "confidence": _NUMBER,
        "pose": {
            "type": "object",
            "properties": {
                "position": {"type": "array", "items": _NUMBER},
                "orientation": _JSON_XYZW,
            },
        },
    },
}


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _episode_streams() -> dict[str, Stream]:
    """Read the fixture's one episode, keyed by topic.

    Returns
    -------
    dict[str, Stream]
        Every stream, keyed by `source_field`.
    """

    [episode] = list(McapAdapter().episodes(MCAP_FIXTURE))
    return {stream.source_field: stream for stream in episode.streams}


def _write_bag(
    path, topics: list[tuple[str, str, str, dict]], empty: tuple[str, ...] = ()
) -> None:
    """Write an MCAP bag with three messages on each topic.

    Parameters
    ----------
    path : Path
        Where to write the bag.
    topics : list of (str, str, str, dict)
        Each topic as its name, message type, msgdef and message.
    empty : tuple of str
        Topics among `topics` registered as channels with no message.
    """

    with path.open("wb") as handle:
        writer = Ros2Writer(handle, compression=CompressionType.NONE)
        for topic, schema_name, msgdef, message in topics:
            schema = writer.register_msgdef(schema_name, msgdef)
            if topic in empty:
                # A channel with no message, as rosbag2 records an idle topic.
                writer._writer.register_channel(
                    topic=topic, message_encoding="cdr", schema_id=schema.id
                )
                continue
            for i in range(3):
                log_time = 2_000_000_000 + i * 10_000_000
                writer.write_message(
                    topic=topic,
                    schema=schema,
                    message=message,
                    log_time=log_time,
                    publish_time=log_time,
                )
        writer.finish()


def _point(
    offset_ns: int = 0,
    positions: tuple[float, ...] = (1.0, 2.0),
    velocities: tuple[float, ...] = (),
    accelerations: tuple[float, ...] = (),
    effort: tuple[float, ...] = (),
) -> dict:
    """Build one JointTrajectoryPoint, `offset_ns` after its trajectory's start.

    Returns
    -------
    dict
        The point, its `time_from_start` split into whole seconds and nanoseconds.
    """

    sec, nanosec = divmod(offset_ns, 1_000_000_000)
    return {
        "positions": list(positions),
        "velocities": list(velocities),
        "accelerations": list(accelerations),
        "effort": list(effort),
        "time_from_start": {"sec": sec, "nanosec": nanosec},
    }


def _trajectory(points: list[dict], joint_names: tuple[str, ...] = ("a", "b")) -> dict:
    """Build one JointTrajectory message with an unset header stamp.

    Returns
    -------
    dict
        The message, so the topic runs on the log clock.
    """

    return {
        "header": {"stamp": {"sec": 0, "nanosec": 0}, "frame_id": ""},
        "joint_names": list(joint_names),
        "points": points,
    }


def _write_trajectory_bag(
    path,
    messages: list[tuple[int, dict]],
    topic: str = "/cmd",
    schema_name: str = "trajectory_msgs/msg/JointTrajectory",
    extra: tuple[tuple[str, str, str, dict], ...] = (),
) -> None:
    """Write an MCAP bag of JointTrajectory messages that vary from one to the next.

    Parameters
    ----------
    path : Path
        Where to write the bag.
    messages : list of (int, dict)
        Each message's log time in nanoseconds, and the message.
    topic : str
        The trajectory topic.
    schema_name : str
        The trajectory topic's message type.
    extra : tuple of (str, str, str, dict)
        Other topics, each as its name, message type, msgdef and message,
        written three times as `_write_bag` does.
    """

    with path.open("wb") as handle:
        writer = Ros2Writer(handle, compression=CompressionType.NONE)
        schema = writer.register_msgdef(schema_name, _JOINT_TRAJECTORY_MSGDEF)
        for log_time, message in messages:
            writer.write_message(
                topic=topic,
                schema=schema,
                message=message,
                log_time=log_time,
                publish_time=log_time,
            )
        for name, other_schema_name, msgdef, message in extra:
            other = writer.register_msgdef(other_schema_name, msgdef)
            for i in range(3):
                log_time = 2_000_000_000 + i * 10_000_000
                writer.write_message(
                    topic=name,
                    schema=other,
                    message=message,
                    log_time=log_time,
                    publish_time=log_time,
                )
        writer.finish()


def _trajectory_stream(path) -> Stream:
    """Read a bag and return its `/cmd` stream."""

    [episode] = list(McapAdapter().episodes(UPath(path)))
    [stream] = [s for s in episode.streams if s.source_field == "/cmd"]
    return stream


def _first_joint_positions(stream: Stream) -> list[float]:
    """Return a trajectory stream's `position.a` values, one per sample."""

    assert isinstance(stream.payload, FramePayload)
    return stream.payload.frame["position.a"].to_list()


def _system_only_bag(path) -> None:
    """Write a bag whose messages are all on ROS 2 system topics.

    `/rosout`, `/parameter_events` and `/events/write_split` hold messages.
    `/clock` is registered with no message, so `_SYSTEM_ONLY_REASON` leaves it out.

    Parameters
    ----------
    path : Path
        Where to write the bag.
    """

    _write_bag(
        path,
        [
            ("/rosout", *_LOG),
            ("/parameter_events", *_PARAMETER_EVENT),
            ("/events/write_split", *_WRITE_SPLIT_EVENT),
            ("/clock", *_CLOCK),
        ],
        empty=("/clock",),
    )


def _moving_frames(n_frames: int) -> list[numpy.ndarray]:
    """Draw a colour gradient with a disc moving across it, one frame per index.

    Parameters
    ----------
    n_frames : int
        How many frames to draw.

    Returns
    -------
    list of numpy.ndarray
        Each frame as `(96, 96, 3)` uint8.
    """

    rows, columns = numpy.mgrid[0:96, 0:96]
    frames = []
    for i in range(n_frames):
        frame = numpy.dstack(
            [(columns * 2 + i) % 256, (rows * 2) % 256, numpy.full_like(rows, 128)]
        ).astype(numpy.uint8)
        cv2.circle(frame, (10 + i % 70, 48), 8, (255, 255, 255), -1)
        frames.append(frame)
    return frames


def _jpeg(frame: numpy.ndarray) -> dict:
    """Lay out one frame as the fields of a JPEG `sensor_msgs/msg/CompressedImage`.

    Parameters
    ----------
    frame : numpy.ndarray
        `(height, width, 3)` uint8.

    Returns
    -------
    dict
        `format` and `data`.
    """

    return {"format": "jpeg", "data": cv2.imencode(".jpg", frame)[1].tobytes()}


def _corrupt_jpegs(n_frames: int, corrupt_at: int) -> list[dict]:
    """Lay out `_moving_frames` as JPEG messages with one frame that cannot decode.

    Parameters
    ----------
    n_frames : int
        How many messages to lay out.
    corrupt_at : int
        The frame replaced by `_CORRUPT_JPEG`.

    Returns
    -------
    list of dict
        Each message's `format` and `data`.
    """

    camera = [_jpeg(frame) for frame in _moving_frames(n_frames)]
    camera[corrupt_at] = _CORRUPT_JPEG
    return camera


def _write_camera_bag(
    folder,
    camera: list[dict],
    schema_name: str = _COMPRESSED,
    topic: str = _WRIST,
    name: str = "camera.mcap",
) -> None:
    """Write a bag with joint states and one camera topic, both at 30 Hz.

    The vision profile grades a camera only next to a joint-state stream.
    The bag goes in `folder / "bag"`, which `_grade_bag(folder)` grades.

    Parameters
    ----------
    folder : Path
        The folder to create the `bag` folder in.
    camera : list of dict
        Each camera message's fields other than `header`, one per joint-state message.
    schema_name : str
        `sensor_msgs/msg/Image` or `sensor_msgs/msg/CompressedImage`,
        with or without the `msg/`.
    topic : str
        The camera topic's name.
    name : str
        The bag's file name.
    """

    (folder / "bag").mkdir(parents=True)
    step_ns, start_ns = 1_000_000_000 // 30, 1_700_000_000 * 10**9
    positions = numpy.cumsum(
        numpy.random.default_rng(0).normal(0, 0.01, (len(camera), 3)), axis=0
    )
    with (folder / "bag" / name).open("wb") as handle:
        writer = Ros2Writer(handle)
        joints = writer.register_msgdef(
            "sensor_msgs/msg/JointState", _JOINT_STATE_MSGDEF
        )
        images = writer.register_msgdef(
            schema_name,
            IMAGE_MSGDEF if schema_name.endswith("/Image") else COMPRESSED_IMAGE_MSGDEF,
        )
        for i, fields in enumerate(camera):
            ns = start_ns + i * step_ns
            header = {
                "stamp": {"sec": ns // 10**9, "nanosec": ns % 10**9},
                "frame_id": "base",
            }
            writer.write_message(
                "/joint_states",
                joints,
                {
                    "header": header,
                    "name": ["a", "b", "c"],
                    "position": positions[i].tolist(),
                    "velocity": [],
                    "effort": [],
                },
                log_time=ns,
                publish_time=ns,
                sequence=i,
            )
            writer.write_message(
                topic,
                images,
                {"header": header, **fields},
                log_time=ns,
                publish_time=ns,
                sequence=i,
            )
        writer.finish()


def _write_cameras_bag(folder, cameras: dict[str, list[dict]]) -> None:
    """Write a bag with joint states, a moving `/cmd_vel` and several cameras.

    Every topic is at 30 Hz, one message per index at the same log time.
    `/cmd_vel` moves throughout, so `frozen_frame_pct` has the action stream it needs.
    It goes in `folder / "bag" / "cameras.mcap"`, which `_grade_bag(folder)` grades.

    Parameters
    ----------
    folder : Path
        The folder to create the `bag` folder in.
    cameras : dict of str to list of dict
        Each JPEG camera topic's messages, fields other than `header`,
        all of the same length.
    """

    (folder / "bag").mkdir(parents=True)
    n_messages = len(next(iter(cameras.values())))
    step_ns, start_ns = 1_000_000_000 // 30, 1_700_000_000 * 10**9
    rng = numpy.random.default_rng(0)
    positions = numpy.cumsum(rng.normal(0, 0.01, (n_messages, 3)), axis=0)
    speeds = rng.normal(size=n_messages)
    with (folder / "bag" / "cameras.mcap").open("wb") as handle:
        writer = Ros2Writer(handle)
        joints = writer.register_msgdef(
            "sensor_msgs/msg/JointState", _JOINT_STATE_MSGDEF
        )
        twist = writer.register_msgdef("geometry_msgs/msg/Twist", _TWIST_MSGDEF)
        images = writer.register_msgdef(_COMPRESSED, COMPRESSED_IMAGE_MSGDEF)
        for i in range(n_messages):
            ns = start_ns + i * step_ns
            header = {
                "stamp": {"sec": ns // 10**9, "nanosec": ns % 10**9},
                "frame_id": "base",
            }
            times = {"log_time": ns, "publish_time": ns, "sequence": i}
            writer.write_message(
                "/joint_states",
                joints,
                {
                    "header": header,
                    "name": ["a", "b", "c"],
                    "position": positions[i].tolist(),
                    "velocity": [],
                    "effort": [],
                },
                **times,
            )
            writer.write_message(
                "/cmd_vel",
                twist,
                {
                    "linear": {"x": float(speeds[i]), "y": 0.0, "z": 0.0},
                    "angular": {"x": 0.0, "y": 0.0, "z": 0.0},
                },
                **times,
            )
            for topic, messages in cameras.items():
                writer.write_message(
                    topic, images, {"header": header, **messages[i]}, **times
                )
        writer.finish()


def _grade_bag(
    tmp_path, tier: str = "full", exit_code: int | None = None, options: Sequence = ()
) -> Report:
    """Grade `tmp_path / "bag"` through the CLI under the vision profile.

    Parameters
    ----------
    tmp_path : Path
        The folder holding the `bag` folder; the report is written next to it.
    tier : str
        The execution tier to grade under.
    exit_code : int or None
        The exit code the grade must end with; `None` accepts 0 or 1.
    options : Sequence of str
        More options for the command.

    Returns
    -------
    Report
        The report the CLI wrote.
    """

    vision.clear_cache()
    report_path = tmp_path / "r.json"
    result = CliRunner().invoke(
        app,
        [
            "grade",
            str(tmp_path / "bag"),
            "--profile",
            "vision-imitation-v1",
            "--tier",
            tier,
            "--report",
            str(report_path),
            "--no-color",
            *options,
        ],
    )
    expected = (0, 1) if exit_code is None else (exit_code,)
    assert result.exit_code in expected, result.output
    return Report.model_validate_json(report_path.read_text())


def _readable_findings(report: Report) -> list:
    """Return the report's `frames_readable` findings."""

    return [f for f in report.findings if f.metric_id == "vision.frames_readable"]


def _assert_blocked_by_frame(report: Report, frame: int, topic: str = _WRIST) -> None:
    """Assert the one episode is blocked by `frames_readable` naming `frame`.

    Parameters
    ----------
    report : Report
        The graded report.
    frame : int
        The frame the reason must name.
    topic : str
        The camera topic the reason must name.
    """

    assert report.gate is not None
    [episode] = report.episodes
    [failing] = report.gate.failing_episodes
    [finding] = _readable_findings(report)

    assert episode.eligibility is not None
    assert episode.eligibility.status == "blocked"
    assert any(r.endswith(".vision.frames_readable") for r in failing.reasons)
    assert finding.evidence["stage"] == "decode"
    assert f"{topic}: frame {frame}:" in finding.evidence["reason"]
    assert finding.source_path


def _joint_state_views(path, dictionary: Dictionary | None = None) -> dict:
    """Read a one-topic per-joint bag and map each typed view to its channel names.

    Parameters
    ----------
    path : Path
        The bag to read.
    dictionary : Dictionary or None
        The taxonomy to read and resolve with; the default dictionary when `None`.

    Returns
    -------
    dict
        Each view's taxonomy type, mapped to its channel names in order.
    """

    dictionary = dictionary or load_default_dictionary()
    [episode] = list(McapAdapter(dictionary=dictionary).episodes(UPath(path)))
    [stream] = episode.streams
    views = typed_views(resolve_stream(stream, dictionary=dictionary))
    return {v.taxonomy_type: [c.name for c in v.channels] for v in views}


def _write_timed_bag(
    path, topics: list[tuple[str, str, str, list[tuple[int, int, dict]]]]
) -> None:
    """Write an MCAP bag whose messages each carry their own times.

    Parameters
    ----------
    path : Path
        Where to write the bag.
    topics : list of (str, str, str, list of (int, int, dict))
        Each topic as its name, message type and msgdef,
        and its messages as log time and publish time in nanoseconds, and message.
    """

    with path.open("wb") as handle:
        writer = Ros2Writer(handle, compression=CompressionType.NONE)
        for topic, schema_name, msgdef, messages in topics:
            schema = writer.register_msgdef(schema_name, msgdef)
            for log_time, publish_time, message in messages:
                writer.write_message(
                    topic=topic,
                    schema=schema,
                    message=message,
                    log_time=log_time,
                    publish_time=publish_time,
                )
        writer.finish()


def _stamp(ns: int) -> dict:
    """Split a time in nanoseconds into a ROS 2 `builtin_interfaces/Time`."""

    sec, nanosec = divmod(ns, 1_000_000_000)
    return {"sec": sec, "nanosec": nanosec}


def _joint_state_messages(
    n: int, period_ns: int, positions, offset_ns: int = 0
) -> list[tuple[int, int, dict]]:
    """JointState messages for joints `a` and `b`, stamped `offset_ns` before logging.

    Parameters
    ----------
    n : int
        How many messages.
    period_ns : int
        The time between two messages.
    positions : Callable[[float], tuple[float, float]]
        Each joint's position at a time in seconds from the first message.
    offset_ns : int
        `log_time - header.stamp` of every message.

    Returns
    -------
    list of (int, int, dict)
        Each message's log time, publish time and message.
    """

    out = []
    for i in range(n):
        log_time = 2_000_000_000 + i * period_ns
        message = {
            "header": {"stamp": _stamp(log_time - offset_ns), "frame_id": ""},
            "name": ["a", "b"],
            "position": list(positions(i * period_ns / 1e9)),
            "velocity": [0.0, 0.0],
            "effort": [0.0, 0.0],
        }
        out.append((log_time, log_time, message))
    return out


def _clock_domain(path, topic: str) -> str | None:
    """Read a bag and return one topic's clock domain."""

    [episode] = list(McapAdapter().episodes(UPath(path)))
    [stream] = [s for s in episode.streams if s.source_field == topic]
    assert stream.clock_info is not None
    return stream.clock_info.domain


def _tracking(report: Report, topic: str) -> dict:
    """Map each per-episode tracking result of one command topic by its channel name."""

    assert report.diagnostics is not None
    return {
        d.subject["name"]: d
        for d in report.diagnostics.results
        if d.kind == "tracking"
        and d.episode_id is not None
        and d.subject["feature"] == topic
    }


def _transform(parent: str, child: str, stamp_ns: int, x: float = 0.0) -> dict:
    """Build one `geometry_msgs/TransformStamped` from `parent` to `child`."""

    return {
        "header": {"stamp": _stamp(stamp_ns), "frame_id": parent},
        "child_frame_id": child,
        "transform": {
            "translation": {"x": x, "y": 0.0, "z": 0.0},
            "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        },
    }


def _tf_messages(
    pairs: list[list[tuple[str, str]]], offset_ns: int = 5_000_000
) -> list[tuple[int, int, dict]]:
    """TFMessages holding the given frame pairs, stamped `offset_ns` before logging.

    Parameters
    ----------
    pairs : list of list of (str, str)
        Each message's transforms, as parent and child frames.
    offset_ns : int
        `log_time - header.stamp` of every transform.

    Returns
    -------
    list of (int, int, dict)
        Each message's log time, publish time and message, 10 ms apart.
    """

    out = []
    for i, message_pairs in enumerate(pairs):
        log_time = 2_000_000_000 + i * 10_000_000
        transforms = [
            _transform(parent, child, log_time - offset_ns, x=float(i))
            for parent, child in message_pairs
        ]
        out.append((log_time, log_time, {"transforms": transforms}))
    return out


def _with_joint_states(topics: list[tuple]) -> list[tuple]:
    """Add a `/joint_states` topic, so a file is read when its others give nothing."""

    return [
        *topics,
        (
            "/joint_states",
            *_JOINT_STATES[1:3],
            _joint_state_messages(3, 10_000_000, lambda t: (t, t)),
        ),
    ]


def _tf_bag(tmp_path, pairs: list[list[tuple[str, str]]], name: str = "tf"):
    """Write a bag with one `/tf` topic of the given frame pairs; return its path."""

    path = tmp_path / f"{name}.mcap"
    _write_timed_bag(path, [("/tf", _TF, _TF_MSGDEF, _tf_messages(pairs))])
    return path


def _streams_of(path, caplog) -> tuple[dict[str, Stream], list[str]]:
    """Read a bag's streams by `source_field`, and the warnings logged on the way."""

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        [episode] = list(McapAdapter().episodes(UPath(path)))
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    return {s.source_field: s for s in episode.streams}, warnings


def _frame_transforms_schema() -> tuple[bytes, type]:
    """Build a protobuf `test.FrameTransforms`, shaped as Foxglove's.

    Returns
    -------
    tuple[bytes, type]
        The serialized descriptors MCAP stores as the schema, and the message class.
    """

    file = descriptor_pb2.FileDescriptorProto(
        name="frames.proto",
        package="test",
        syntax="proto3",
        dependency=["google/protobuf/timestamp.proto"],
    )
    vector = file.message_type.add(name="Vector3")
    for number, axis in enumerate("xyz", start=1):
        vector.field.add(name=axis, number=number, type=_FIELD.TYPE_DOUBLE, label=1)
    transform = file.message_type.add(name="FrameTransform")
    for number, (name, field_type, type_name) in enumerate(
        [
            ("timestamp", _FIELD.TYPE_MESSAGE, ".google.protobuf.Timestamp"),
            ("parent_frame_id", _FIELD.TYPE_STRING, None),
            ("child_frame_id", _FIELD.TYPE_STRING, None),
            ("translation", _FIELD.TYPE_MESSAGE, ".test.Vector3"),
        ],
        start=1,
    ):
        transform.field.add(
            name=name, number=number, type=field_type, type_name=type_name, label=1
        )
    transforms = file.message_type.add(name="FrameTransforms")
    transforms.field.add(
        name="transforms",
        number=1,
        type=_FIELD.TYPE_MESSAGE,
        type_name=".test.FrameTransform",
        label=3,
    )

    files = descriptor_pb2.FileDescriptorSet()
    timestamp_pb2.DESCRIPTOR.CopyToProto(files.file.add())
    files.file.append(file)
    pool = DescriptorPool()
    for each in files.file:
        pool.Add(each)
    message_class = message_factory.GetMessageClass(
        pool.FindMessageTypeByName("test.FrameTransforms")
    )
    return files.SerializeToString(), message_class


def _grade_joint_states(tmp_path, velocities) -> Report:
    """Grade a one-topic JointState bag of sine positions.

    Parameters
    ----------
    tmp_path : Path
        Where to write the bag.
    velocities : Callable[[int], list[float]]
        Each joint's velocity in the message at an index.

    Returns
    -------
    Report
        The bag's report.
    """

    (tmp_path / "bag").mkdir()
    messages = _joint_state_messages(
        200, 10_000_000, lambda t: (math.sin(t), math.cos(t))
    )
    for i, (_, _, message) in enumerate(messages):
        message["velocity"] = velocities(i)
    _write_timed_bag(
        tmp_path / "bag" / "ep.mcap",
        [
            (
                "/joint_states",
                "sensor_msgs/msg/JointState",
                _JOINT_STATE_MSGDEF,
                messages,
            )
        ],
    )
    return grade(tmp_path / "bag")


def _typed_metrics(report: Report, taxonomy_type: str) -> dict:
    """Return the metrics of the one episode's stream of a taxonomy type."""

    [episode] = report.episodes
    [stream] = [s for s in episode.streams if s.taxonomy_type == taxonomy_type]
    return stream.metrics


def _joint_topic(topic: str, messages: list[tuple[int, int, dict]]) -> tuple:
    """A JointState topic for `_write_timed_bag`."""

    return (topic, "sensor_msgs/msg/JointState", _JOINT_STATE_MSGDEF, messages)


def _twist_topic(topic: str, times_ns: list[int]) -> tuple:
    """A topic without a header for `_write_timed_bag`, so timed by its log time."""

    messages = [
        (
            ns,
            ns,
            {
                "linear": {"x": math.sin(ns / 1e9), "y": 0.0, "z": 0.0},
                "angular": {"x": 0.0, "y": 0.0, "z": 0.0},
            },
        )
        for ns in times_ns
    ]
    return (topic, "geometry_msgs/msg/Twist", _TWIST_MSGDEF, messages)


def _swing(t: float) -> tuple[float, float]:
    """Smooth motion for joints `a` and `b`."""

    return math.sin(t), math.cos(t)


def _graded_topics(tmp_path, topics: list[tuple]) -> tuple[Report, dict]:
    """Grade a bag of `topics`; return the report and its streams by topic."""

    _write_timed_bag(tmp_path / "bag" / "ep.mcap", topics)
    report = grade(tmp_path / "bag")
    [episode] = report.episodes
    return report, {stream.source_field: stream for stream in episode.streams}


def _verdict(report: Report) -> str:
    """The eligibility status of a report's one episode."""

    [episode] = report.episodes
    assert episode.eligibility is not None
    return episode.eligibility.status.value


def _gap_findings(report: Report) -> list:
    """The report's missing-samples findings."""

    return [f for f in report.findings if f.metric_id == "timing.sample_gaps"]


def _object(**properties: object) -> dict:
    """Write the JSON schema of an object."""

    return {"type": "object", "properties": properties}


def _array(items: object) -> dict:
    """Write the JSON schema of an array."""

    return {"type": "array", "items": items}


def _json_streams(path, caplog, messages, schema) -> tuple[dict[str, Stream], list]:
    """Read one JSON topic `/json` as its streams and warnings."""

    _write_encoded(path, [_json_topic(messages, schema=schema)])
    return _streams_of(path, caplog)


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


def test_contract(tmp_path):
    """Verify the adapter holds every property `check_adapter` requires."""

    decoy_path = tmp_path / "not_mcap.bin"
    decoy_path.write_bytes(b"not an mcap file")

    check_adapter(McapAdapter(), MCAP_FIXTURE, [CSV_FIXTURE, decoy_path])


def test_each_topic_becomes_one_stream():
    """Verify the fixture's three topics each become their own stream."""

    streams = _episode_streams()

    assert sorted(streams) == ["/camera/wrist/image_raw", "/cmd_vel", "/joint_states"]


def test_the_message_type_resolves_the_taxonomy_type():
    """Verify `/joint_states` resolves through its message type, not its topic."""

    streams = _episode_streams()

    assert streams["/joint_states"].taxonomy_type == "proprio.joint_position"


def test_a_topic_name_resolves_when_the_message_type_does_not():
    """Verify `/cmd_vel` resolves through its topic name's own dictionary alias."""

    streams = _episode_streams()

    assert streams["/cmd_vel"].taxonomy_type == "action.base_velocity_command"


def test_a_joint_state_with_stable_names_is_on_capture_time():
    """Verify a JointState's header stamp certifies capture when its names hold."""

    streams = _episode_streams()

    assert streams["/joint_states"].clock is Clock.CAPTURE
    clock_info = streams["/joint_states"].clock_info
    assert clock_info is not None
    assert clock_info.certifies_acquisition
    assert clock_info.source_field == "header.stamp"
    assert streams["/cmd_vel"].clock is Clock.LOG


def test_a_header_stamped_type_without_a_capture_definition_stays_unknown(tmp_path):
    """Verify a populated header stamp alone does not certify capture timing."""

    path = tmp_path / "imu.mcap"
    message = {"header": {"stamp": _STAMP, "frame_id": "imu"}, "value": 1.0}
    _write_bag(path, [("/imu", "sensor_msgs/msg/Imu", _STAMPED_MSGDEF, message)])

    [episode] = list(McapAdapter().episodes(UPath(path)))
    [stream] = episode.streams

    assert stream.clock_info is not None
    assert stream.clock_info.source_field == "header.stamp"
    assert stream.clock_info.origin is ClockOrigin.UNKNOWN
    assert not stream.clock_info.certifies_acquisition


@pytest.mark.parametrize("folder", ["msg/", ""])
@pytest.mark.parametrize(
    ("name", "msgdef", "fields"),
    [
        ("Image", IMAGE_MSGDEF, raw_image(_moving_frames(1)[0], "rgb8")),
        ("CompressedImage", COMPRESSED_IMAGE_MSGDEF, _jpeg(_moving_frames(1)[0])),
        ("PointCloud2", _POINT_CLOUD_MSGDEF, _POINT_CLOUD),
    ],
    ids=["image", "compressed", "point_cloud"],
)
def test_a_capture_stamped_type_certifies_acquisition(
    tmp_path, folder, name, msgdef, fields
):
    """Verify a type whose definition stamps acquisition time is on capture time."""

    path = tmp_path / "sensor.mcap"
    message = {"header": {"stamp": _STAMP, "frame_id": "sensor"}, **fields}
    _write_bag(path, [("/sensor", f"sensor_msgs/{folder}{name}", msgdef, message)])

    [episode] = list(McapAdapter().episodes(UPath(path)))
    [stream] = episode.streams

    assert stream.clock_info is not None
    assert stream.clock_info.origin is ClockOrigin.CAPTURE
    assert stream.clock_info.origin_evidence is OriginEvidence.PRODUCER


@pytest.mark.parametrize(
    "names",
    [[["a", "b"], ["a", "c"]], [["a", "a"]], [["a", ""]], [[]]],
    ids=["changed", "repeated", "blank", "empty"],
)
def test_a_joint_state_without_one_usable_name_list_stays_unknown(tmp_path, names):
    """Verify a JointState's stamp is not capture time unless one name list holds.

    Several publishers on one topic would interleave their stamps,
    and a changing or unusable name list is the sign a bag can show.
    """

    _, schema_name, msgdef, message = _JOINT_STATES
    path = tmp_path / "arm.mcap"
    with path.open("wb") as handle:
        writer = Ros2Writer(handle, compression=CompressionType.NONE)
        schema = writer.register_msgdef(schema_name, msgdef)
        for i, joint_names in enumerate(names):
            log_time = 2_000_000_000 + i * 10_000_000
            writer.write_message(
                topic="/foo",
                schema=schema,
                message={**message, "name": joint_names},
                log_time=log_time,
                publish_time=log_time,
            )
        writer.finish()

    [episode] = list(McapAdapter().episodes(UPath(path)))
    [stream] = episode.streams

    assert stream.clock_info is not None
    assert stream.clock_info.source_field == "header.stamp"
    assert stream.clock_info.origin is ClockOrigin.UNKNOWN


def test_a_stamped_joint_trajectory_is_not_capture_time(tmp_path):
    """Verify a JointTrajectory with stable joint names is not on capture time."""

    path = tmp_path / "cmd.mcap"
    message = {
        **_trajectory([_point()]),
        "header": {"stamp": _STAMP, "frame_id": ""},
    }
    _write_trajectory_bag(
        path, [(2_000_000_000 + i * 10_000_000, message) for i in range(3)]
    )

    stream = _trajectory_stream(path)

    assert stream.clock_info is not None
    assert stream.clock_info.source_field == "header.stamp"
    assert stream.clock_info.origin is not ClockOrigin.CAPTURE


def test_a_camera_bag_reports_its_frame_rate(tmp_path):
    """Verify a camera's header stamps give it a frame rate and a drop rate."""

    _write_camera_bag(tmp_path, [_jpeg(frame) for frame in _moving_frames(60)])

    [episode] = _grade_bag(tmp_path).episodes
    camera = next(s for s in episode.streams if s.source_field == _WRIST)

    assert camera.metrics["effective_hz"].value == pytest.approx(30.0, rel=1e-3)
    assert camera.metrics["drop_rate"].value == pytest.approx(0.0, abs=1e-9)


def test_the_capture_and_log_clocks_are_not_collapsed():
    """Verify `/joint_states`' timestamps come from `header.stamp`, not `log_time`.

    A future edit that resampled every topic onto a shared axis would collapse
    this gap back to zero.
    """

    streams = _episode_streams()
    capture_ts = streams["/joint_states"].timestamps[0]

    with MCAP_FIXTURE.open("rb") as handle:
        reader = make_reader(handle)
        summary = reader.get_summary()
        assert summary is not None and summary.statistics is not None
        origin_ns = summary.statistics.message_start_time
        _, _, first_message = next(
            entry
            for entry in reader.iter_messages()
            if entry[1].topic == "/joint_states"
        )
    log_derived_ts = (first_message.log_time - origin_ns) / 1_000_000_000

    assert log_derived_ts - capture_ts == pytest.approx(0.0005)


def test_a_partially_stamped_topic_falls_back_to_the_log_clock_entirely(tmp_path):
    """Verify one unstamped message pulls the whole topic onto `Clock.LOG`.

    A stream is on one clock or the other, never a mix: leaving the rest of
    the topic on `header.stamp` just because an earlier message happened to
    carry one would put unrelated clocks on the same axis.
    """

    path = tmp_path / "partial.mcap"
    with path.open("wb") as handle:
        writer = Ros2Writer(handle, compression=CompressionType.NONE)
        schema = writer.register_msgdef("test_msgs/msg/Stamped", _STAMPED_MSGDEF)
        stamps = [
            {"sec": 5, "nanosec": 0},
            {"sec": 0, "nanosec": 0},
            {"sec": 7, "nanosec": 0},
        ]
        for i, stamp in enumerate(stamps):
            log_time = 2_000_000_000 + i * 10_000_000
            writer.write_message(
                topic="/stamped",
                schema=schema,
                message={
                    "header": {"stamp": stamp, "frame_id": "x"},
                    "value": float(i),
                },
                log_time=log_time,
                publish_time=log_time,
            )
        writer.finish()

    [episode] = list(McapAdapter().episodes(UPath(path)))
    [stream] = episode.streams

    assert stream.clock is Clock.LOG
    assert stream.timestamps.to_list() == pytest.approx([0.0, 0.01, 0.02])


def test_an_image_topic_carries_a_lazy_frame_payload():
    """Verify the image topic is a Stream with timestamps, frames and no channels.

    Its taxonomy type is `unmapped.*`, since no message-type or topic-name
    alias claims it — proving the fallback lands it in the report rather
    than dropping it.
    """

    stream = _episode_streams()["/camera/wrist/image_raw"]
    with MCAP_FIXTURE.open("rb") as handle:
        schema, channel, message = next(
            make_reader(handle).iter_messages(topics=["/camera/wrist/image_raw"])
        )
        decode = DecoderFactory().decoder_for(channel.message_encoding, schema)
        assert decode is not None
        first = decode(message.data)

    assert stream.kind is Kind.IMAGE
    assert isinstance(stream.payload, SampledFrames)
    assert len(stream.payload) == 2
    assert stream.channels == []
    assert len(stream.timestamps) == 2
    assert stream.taxonomy_type.startswith("unmapped.")
    assert stream.payload.rgb_frame(0).shape == (first.height, first.width, 3)


def test_a_joint_state_topic_keeps_velocity_and_effort():
    """Verify all three JointState quantities become channels, named by joint."""

    channels = [c.name for c in _episode_streams()["/joint_states"].channels]

    assert channels == [
        "position.shoulder",
        "position.elbow",
        "velocity.shoulder",
        "velocity.elbow",
        "effort.shoulder",
        "effort.elbow",
    ]


def test_a_joint_state_topic_with_no_names_keeps_index_names(tmp_path, caplog):
    """Verify an empty `name` array keeps typed index names and logs no warning."""

    _, schema_name, msgdef, message = _JOINT_STATES
    path = tmp_path / "arm.mcap"
    _write_bag(path, [("/foo", schema_name, msgdef, {**message, "name": []})])

    with caplog.at_level(logging.WARNING):
        views = _joint_state_views(path)

    assert views == {
        "proprio.joint_position": ["position_0", "position_1"],
        "proprio.joint_velocity": ["velocity_0", "velocity_1"],
        "proprio.joint_torque": ["effort_0", "effort_1"],
    }
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


@pytest.mark.parametrize(
    ("names", "reason"),
    [
        ([["a", "b"], ["b", "a"]], "changes its joint names"),
        ([["a", "b"], ["a", "c"]], "changes its joint names"),
        ([["a", "a"]], "repeats a joint name"),
        ([["a", ""]], "repeats a joint name"),
    ],
    ids=["reordered", "renamed", "repeated", "blank"],
)
def test_joint_names_that_change_or_repeat_keep_index_names(
    tmp_path, caplog, names, reason
):
    """Verify unusable joint names keep the whole topic on index names, warning once."""

    _, schema_name, msgdef, message = _JOINT_STATES
    path = tmp_path / "arm.mcap"
    # `_write_bag` repeats one message; these names vary between messages.
    with path.open("wb") as handle:
        writer = Ros2Writer(handle, compression=CompressionType.NONE)
        schema = writer.register_msgdef(schema_name, msgdef)
        for i, joint_names in enumerate(names):
            log_time = 2_000_000_000 + i * 10_000_000
            writer.write_message(
                topic="/foo",
                schema=schema,
                message={**message, "name": joint_names},
                log_time=log_time,
                publish_time=log_time,
            )
        writer.finish()

    with caplog.at_level(logging.WARNING):
        views = _joint_state_views(path)

    assert views == {
        "proprio.joint_position": ["position_0", "position_1"],
        "proprio.joint_velocity": ["velocity_0", "velocity_1"],
        "proprio.joint_torque": ["effort_0", "effort_1"],
    }
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "/foo" in warnings[0].getMessage()
    assert reason in warnings[0].getMessage()


def test_a_field_whose_width_differs_from_the_names_keeps_index_names(tmp_path):
    """Verify only a field with one value per joint name is renamed."""

    _, schema_name, msgdef, message = _JOINT_STATES
    path = tmp_path / "arm.mcap"
    message = {
        **message,
        "name": ["a", "b"],
        "position": [1.0, 2.0],
        "velocity": [],
        "effort": [1.0, 2.0, 3.0],
    }
    _write_bag(path, [("/foo", schema_name, msgdef, message)])

    assert _joint_state_views(path) == {
        "proprio.joint_position": ["position.a", "position.b"],
        "proprio.joint_torque": ["effort_0", "effort_1", "effort_2"],
    }


@pytest.mark.parametrize(
    "schema_name", ["sensor_msgs/msg/JointState", "sensor_msgs/JointState"]
)
def test_joint_state_channels_are_typed_by_their_message_field(tmp_path, schema_name):
    """Verify each field gets its own type, in both spellings and on any topic name."""

    _, _, msgdef, message = _JOINT_STATES
    path = tmp_path / "arm.mcap"
    _write_bag(path, [("/foo", schema_name, msgdef, message)])

    [episode] = list(McapAdapter().episodes(UPath(path)))
    [stream] = episode.streams
    views = typed_views(resolve_stream(stream, dictionary=load_default_dictionary()))

    assert {v.taxonomy_type: [c.name for c in v.channels] for v in views} == {
        "proprio.joint_position": ["position.shoulder", "position.elbow"],
        "proprio.joint_velocity": ["velocity.shoulder", "velocity.elbow"],
        "proprio.joint_torque": ["effort.shoulder", "effort.elbow"],
    }


@pytest.mark.parametrize("alias", [True, False])
def test_a_map_on_a_joint_state_topic_retypes_its_position_only(tmp_path, alias):
    """Verify `--map` reaches position whether or not the dictionary types the topic."""

    raw = load_default_dictionary().model_dump()
    if not alias:
        aliases = raw["entries"]["proprio.joint_position"]["aliases"]
        aliases.remove("sensor_msgs/msg/JointState")
    dictionary = Dictionary.model_validate(raw)
    _, _, msgdef, message = _JOINT_STATES
    path = tmp_path / "arm.mcap"
    _write_bag(path, [("/foo", "sensor_msgs/msg/JointState", msgdef, message)])
    override = MappingOverride(
        feature="/foo",
        taxonomy_type="action.joint_position_command",
        origin=OverrideOrigin.ARGUMENT,
    )

    [episode] = list(McapAdapter(dictionary=dictionary).episodes(UPath(path)))
    [stream] = episode.streams
    views = typed_views(
        resolve_stream(stream, dictionary=dictionary, override=override)
    )

    assert {v.taxonomy_type: [c.name for c in v.channels] for v in views} == {
        "action.joint_position_command": ["position.shoulder", "position.elbow"],
        "proprio.joint_velocity": ["velocity.shoulder", "velocity.elbow"],
        "proprio.joint_torque": ["effort.shoulder", "effort.elbow"],
    }


@pytest.mark.parametrize(
    "schema_name",
    ["trajectory_msgs/msg/JointTrajectory", "trajectory_msgs/JointTrajectory"],
)
def test_a_joint_trajectory_topic_is_named_and_typed_by_joint(tmp_path, schema_name):
    """Verify each point field becomes channels named by joint and typed by field."""

    path = tmp_path / "cmd.mcap"
    point = _point(
        positions=(1.0, 2.0),
        velocities=(0.1, 0.2),
        accelerations=(0.01, 0.02),
        effort=(5.0, 6.0),
    )
    messages = [
        (2_000_000_000 + i * 10_000_000, _trajectory([point])) for i in range(3)
    ]
    _write_trajectory_bag(path, messages, schema_name=schema_name)

    views = _joint_state_views(path)

    assert views == {
        "action.joint_position_command": ["position.a", "position.b"],
        "action.joint_velocity_command": ["velocity.a", "velocity.b"],
        "action.joint_acceleration_command": ["acceleration.a", "acceleration.b"],
        "action.joint_torque_command": ["effort.a", "effort.b"],
    }
    channels = {c.name: c for c in _trajectory_stream(path).channels}
    assert channels["position.a"].source_dtype == "float64"


def test_a_joint_trajectory_with_only_positions_has_only_position_channels(tmp_path):
    """Verify empty velocity, acceleration and effort arrays add no channel."""

    path = tmp_path / "cmd.mcap"
    messages = [
        (2_000_000_000 + i * 10_000_000, _trajectory([_point()])) for i in range(3)
    ]
    _write_trajectory_bag(path, messages)

    assert _joint_state_views(path) == {
        "action.joint_position_command": ["position.a", "position.b"],
    }


def test_a_trajectory_message_with_no_points_adds_no_sample(tmp_path):
    """Verify a message with no points adds no sample and ends the plan before it.

    Message 1's point at 0.015 s falls after the empty message's start: it is dropped.
    """

    path = tmp_path / "cmd.mcap"
    messages = [
        (2_000_000_000, _trajectory([_point(), _point(offset_ns=15_000_000)])),
        (2_010_000_000, _trajectory([])),
        (2_020_000_000, _trajectory([_point()])),
    ]
    _write_trajectory_bag(path, messages)

    stream = _trajectory_stream(path)

    assert stream.timestamps.to_list() == pytest.approx([0.0, 0.02])
    assert stream.native_timestamps is not None
    assert stream.native_timestamps.to_list() == [2_000_000_000, 2_020_000_000]


def test_a_topic_of_empty_trajectories_is_skipped_with_a_warning(tmp_path, caplog):
    """Verify a topic whose messages hold no point is skipped, warning once."""

    path = tmp_path / "cmd.mcap"
    messages = [(2_000_000_000 + i * 10_000_000, _trajectory([])) for i in range(3)]
    _write_trajectory_bag(path, messages, extra=(_JOINT_STATES,))

    with caplog.at_level(logging.WARNING):
        [episode] = list(McapAdapter().episodes(UPath(path)))

    assert [s.source_field for s in episode.streams] == ["/joint_states"]
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "'/cmd'" in warnings[0]
    assert "holds no trajectory point" in warnings[0]


def test_trajectory_points_are_timed_and_replaced(tmp_path):
    """Verify each point lands at start plus offset, until the next message starts.

    Message 1's point at 0.2 s falls exactly on message 2's start, so it is dropped.
    """

    path = tmp_path / "cmd.mcap"
    first = [_point(offset_ns=k * 100_000_000, positions=(k, k)) for k in range(4)]
    second = [
        _point(offset_ns=k * 100_000_000, positions=(10 + k, 10 + k)) for k in range(2)
    ]
    messages = [
        (2_000_000_000, _trajectory(first)),
        (2_200_000_000, _trajectory(second)),
    ]
    _write_trajectory_bag(path, messages)

    stream = _trajectory_stream(path)

    assert stream.timestamps.to_list() == pytest.approx([0.0, 0.1, 0.2, 0.3])
    assert stream.native_timestamps is not None
    assert stream.native_timestamps.to_list() == [
        2_000_000_000,
        2_100_000_000,
        2_200_000_000,
        2_300_000_000,
    ]
    assert _first_joint_positions(stream) == [0.0, 1.0, 10.0, 11.0]
    assert stream.clock_info is not None
    assert stream.clock_info.transforms[:2] == [
        "add each point's time_from_start",
        "drop points a later message replaces",
    ]


def test_a_trajectory_that_starts_earlier_replaces_all_of_the_previous_one(tmp_path):
    """Verify a message starting before the previous one drops all of its points."""

    path = tmp_path / "cmd.mcap"
    first = [_point(offset_ns=k * 100_000_000, positions=(k, k)) for k in range(2)]
    second = [
        _point(offset_ns=k * 100_000_000, positions=(10 + k, 10 + k)) for k in range(2)
    ]
    messages = [
        (2_100_000_000, _trajectory(first)),
        (2_000_000_000, _trajectory(second)),
    ]
    _write_trajectory_bag(path, messages)

    stream = _trajectory_stream(path)

    assert stream.timestamps.to_list() == pytest.approx([0.0, 0.1])
    assert _first_joint_positions(stream) == [10.0, 11.0]


@pytest.mark.parametrize(
    "offsets_ns",
    [[-100_000_000], [100_000_000, 100_000_000], [200_000_000, 100_000_000]],
    ids=["negative", "repeated", "decreasing"],
)
def test_a_trajectory_with_bad_offsets_is_skipped(tmp_path, caplog, offsets_ns):
    """Verify a topic with an offset ROS forbids is skipped, warning once."""

    path = tmp_path / "cmd.mcap"
    bad = _trajectory([_point(offset_ns=offset) for offset in offsets_ns])
    messages = [(2_000_000_000, _trajectory([_point()])), (2_010_000_000, bad)]
    _write_trajectory_bag(path, messages, extra=(_JOINT_STATES,))

    with caplog.at_level(logging.WARNING):
        [episode] = list(McapAdapter().episodes(UPath(path)))

    assert [s.source_field for s in episode.streams] == ["/joint_states"]
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "'/cmd'" in warnings[0]
    assert "time_from_start" in warnings[0]


def test_trajectory_joint_names_that_change_keep_index_names(tmp_path, caplog):
    """Verify trajectory joint names that change keep index names, warning once."""

    path = tmp_path / "cmd.mcap"
    messages = [
        (2_000_000_000, _trajectory([_point()], joint_names=("a", "b"))),
        (2_010_000_000, _trajectory([_point()], joint_names=("b", "a"))),
    ]
    _write_trajectory_bag(path, messages)

    with caplog.at_level(logging.WARNING):
        views = _joint_state_views(path)

    assert views == {"action.joint_position_command": ["position_0", "position_1"]}
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "changes its joint names" in warnings[0]


@pytest.mark.parametrize("alias", [True, False])
def test_a_map_on_a_joint_trajectory_topic_retypes_its_positions_only(tmp_path, alias):
    """Verify `--map` reaches positions whether or not the dictionary types it."""

    raw = load_default_dictionary().model_dump()
    if not alias:
        aliases = raw["entries"]["action.joint_position_command"]["aliases"]
        aliases.remove("trajectory_msgs/msg/JointTrajectory")
    dictionary = Dictionary.model_validate(raw)
    path = tmp_path / "cmd.mcap"
    point = _point(
        positions=(1.0, 2.0),
        velocities=(0.1, 0.2),
        accelerations=(0.01, 0.02),
        effort=(5.0, 6.0),
    )
    messages = [
        (2_000_000_000 + i * 10_000_000, _trajectory([point])) for i in range(3)
    ]
    _write_trajectory_bag(path, messages)
    override = MappingOverride(
        feature="/cmd",
        taxonomy_type="proprio.joint_position",
        origin=OverrideOrigin.ARGUMENT,
    )

    [episode] = list(McapAdapter(dictionary=dictionary).episodes(UPath(path)))
    [stream] = episode.streams
    views = typed_views(
        resolve_stream(stream, dictionary=dictionary, override=override)
    )

    assert {v.taxonomy_type: [c.name for c in v.channels] for v in views} == {
        "proprio.joint_position": ["position.a", "position.b"],
        "action.joint_velocity_command": ["velocity.a", "velocity.b"],
        "action.joint_acceleration_command": ["acceleration.a", "acceleration.b"],
        "action.joint_torque_command": ["effort.a", "effort.b"],
    }


def test_a_log_time_topic_is_on_the_recorder_clock(tmp_path):
    """Verify a topic timed by the recorder states the bag's recorder clock."""

    path = tmp_path / "cmd.mcap"
    _write_bag(path, [("/cmd_vel", "geometry_msgs/msg/Twist", _TWIST_MSGDEF, {})])

    assert _clock_domain(path, "/cmd_vel") == f"{UPath(path)}#recorder"


def test_a_header_topic_near_log_time_joins_the_recorder_clock(tmp_path):
    """Verify header stamps that match the log time join the recorder clock."""

    path = tmp_path / "s.mcap"
    messages = _joint_state_messages(10, 10_000_000, lambda t: (t, t))
    _write_timed_bag(
        path,
        [
            (
                "/joint_states",
                "sensor_msgs/msg/JointState",
                _JOINT_STATE_MSGDEF,
                messages,
            )
        ],
    )

    assert _clock_domain(path, "/joint_states") == f"{UPath(path)}#recorder"


@pytest.mark.parametrize(
    ("n", "offset_ns"),
    [(10, 5_000_000_000), (10, -5_000_000), (1, 0)],
    ids=["five-seconds-behind", "ahead", "one-message"],
)
def test_a_header_topic_off_log_time_has_no_clock_domain(tmp_path, n, offset_ns):
    """Verify a header clock that the log time can't vouch for states no domain."""

    path = tmp_path / "s.mcap"
    messages = _joint_state_messages(n, 10_000_000, lambda t: (t, t), offset_ns)
    _write_timed_bag(
        path,
        [
            (
                "/joint_states",
                "sensor_msgs/msg/JointState",
                _JOINT_STATE_MSGDEF,
                messages,
            )
        ],
    )

    assert _clock_domain(path, "/joint_states") is None


@pytest.mark.parametrize(
    ("offset_ns", "domain"),
    [(1_000_000, True), (1_000_000_000, False)],
    ids=["one-millisecond-before-log", "one-second-before-log"],
)
def test_a_publish_time_topic_joins_the_recorder_clock_only_near_log_time(
    tmp_path, offset_ns, domain
):
    """Verify a sender's publish time joins the recorder clock only near log time."""

    path = tmp_path / "cmd.mcap"
    messages = [
        (2_000_000_000 + i * 10_000_000, 2_000_000_000 + i * 10_000_000 - offset_ns, {})
        for i in range(3)
    ]
    _write_timed_bag(
        path, [("/cmd_vel", "geometry_msgs/msg/Twist", _TWIST_MSGDEF, messages)]
    )
    [episode] = list(McapAdapter().episodes(UPath(path)))
    [stream] = episode.streams

    assert stream.clock_info is not None
    assert stream.clock_info.source_field == "publish_time"
    assert _clock_domain(path, "/cmd_vel") == (
        f"{UPath(path)}#recorder" if domain else None
    )


def test_a_joint_state_topic_raises_one_order_finding_for_its_views(tmp_path):
    """Verify position, velocity and effort of one topic share one backwards stamp."""

    (tmp_path / "bag").mkdir()
    messages = _joint_state_messages(20, 10_000_000, lambda t: (t, -t))
    # Message 10 is stamped before message 9, on every view of the topic.
    log_time, publish_time, message = messages[10]
    message["header"]["stamp"] = _stamp(log_time - 15_000_000)
    _write_timed_bag(
        tmp_path / "bag" / "ep.mcap",
        [
            (
                "/joint_states",
                "sensor_msgs/msg/JointState",
                _JOINT_STATE_MSGDEF,
                messages,
            )
        ],
    )

    report = grade(tmp_path / "bag")
    order = [
        f for f in report.findings if f.metric_id.endswith(".monotonic_violations")
    ]

    assert len(order) == 1
    assert {entry["stream"] for entry in order[0].evidence["shared_by"]} == {
        "proprio.joint_velocity",
        "proprio.joint_torque",
    }


def _state_ramp(t: float) -> tuple[float, float]:
    """The positions `/joint_states` reads at `t` seconds: `a` rises, `b` falls."""

    return (t, -t)


def test_a_command_topic_is_tracked_against_joint_states(tmp_path):
    """Verify a 50 Hz trajectory command meets 100 Hz joint state, joint by joint."""

    (tmp_path / "bag").mkdir()
    states = _joint_state_messages(100, 10_000_000, _state_ramp)
    commands = []
    for i in range(50):
        log_time = 2_000_000_000 + i * 20_000_000
        a, b = _state_ramp(i * 0.02)
        point = _point(positions=(a + 0.1, b + 0.1), velocities=(1.0, -1.0))
        commands.append((log_time, log_time, _trajectory([point])))
    _write_timed_bag(
        tmp_path / "bag" / "ep.mcap",
        [
            (
                "/joint_states",
                "sensor_msgs/msg/JointState",
                _JOINT_STATE_MSGDEF,
                states,
            ),
            (
                "/cmd",
                "trajectory_msgs/msg/JointTrajectory",
                _JOINT_TRAJECTORY_MSGDEF,
                commands,
            ),
        ],
    )

    tracked = _tracking(grade(tmp_path / "bag"), "/cmd")

    for name in ("position.a", "position.b"):
        result = tracked[name]
        assert result.availability == Availability.COMPUTED, result.reason
        assert result.subject["state_feature"] == "/joint_states"
        assert result.measurements["mean_abs_error"] == pytest.approx(0.1)
        assert result.measurements["matched_samples"] == 50
        assert result.evidence["alignment"] == "nearest_time"
    # A velocity command has no position reading of its name to compare with.
    for name in ("velocity.a", "velocity.b"):
        assert tracked[name].availability == Availability.SKIPPED
        assert tracked[name].reason == (
            f"no position state channel named '{name}' in the same table"
        )


def test_jerk_and_chatter_compute_on_a_joint_state_topic(tmp_path):
    """Verify a JointState bag gets all three metrics with no binding evidence."""

    report = _grade_joint_states(
        tmp_path, lambda i: [math.cos(i / 100), -math.sin(i / 100)]
    )

    position = _typed_metrics(report, "proprio.joint_position")
    velocity = _typed_metrics(report, "proprio.joint_velocity")
    for result in (
        position["mean_jerk_norm"],
        position["max_abs_jerk"],
        velocity["action_chatter"],
    ):
        assert result.value is not None, result.evidence
        assert result.status is MetricStatus.REPORT_ONLY
        assert result.evidence["n_channels"] == 2


def test_chatter_is_not_applicable_on_a_still_joint_state_topic(tmp_path):
    """Verify an all-zero velocity says there is no spread to normalise by."""

    report = _grade_joint_states(tmp_path, lambda i: [0.0, 0.0])

    chatter = _typed_metrics(report, "proprio.joint_velocity")["action_chatter"]
    assert chatter.status is MetricStatus.NOT_APPLICABLE
    assert chatter.evidence["reason"] == (
        "no channel has non-zero standard deviation to normalise by"
    )


def test_a_nan_velocity_joint_does_not_make_the_episode_unknown(tmp_path):
    """Verify one joint's NaN is left out of chatter and raises no analysis error."""

    report = _grade_joint_states(
        tmp_path, lambda i: [math.cos(i / 100), math.nan if i == 50 else i / 100]
    )

    chatter = _typed_metrics(report, "proprio.joint_velocity")["action_chatter"]
    assert chatter.value is not None, chatter.evidence
    assert chatter.evidence["skipped_non_finite_channels"] == ["velocity.b"]
    [episode] = report.episodes
    assert episode.eligibility is not None
    assert "analysis_error" not in {r.id for r in episode.eligibility.reasons}


def test_a_mapped_joint_state_command_topic_is_tracked(tmp_path):
    """Verify a JointState topic mapped as a command is compared with joint state."""

    (tmp_path / "bag").mkdir()
    states = _joint_state_messages(100, 10_000_000, _state_ramp)
    commands = _joint_state_messages(
        50, 20_000_000, lambda t: tuple(v + 0.1 for v in _state_ramp(t))
    )
    _write_timed_bag(
        tmp_path / "bag" / "ep.mcap",
        [
            (
                "/joint_states",
                "sensor_msgs/msg/JointState",
                _JOINT_STATE_MSGDEF,
                states,
            ),
            ("/joint_cmd", "sensor_msgs/msg/JointState", _JOINT_STATE_MSGDEF, commands),
        ],
    )

    report = grade(
        tmp_path / "bag", mapping={"/joint_cmd": "action.joint_position_command"}
    )
    tracked = _tracking(report, "/joint_cmd")

    for name in ("position.a", "position.b"):
        result = tracked[name]
        assert result.availability == Availability.COMPUTED, result.reason
        assert result.subject["state_feature"] == "/joint_states"
        assert result.measurements["mean_abs_error"] == pytest.approx(0.1)


@pytest.mark.parametrize("folder", ["msg/", ""])
@pytest.mark.parametrize(
    ("package", "name", "taxonomy_type"),
    [
        ("sensor_msgs", "JointState", "proprio.joint_position"),
        ("sensor_msgs", "Imu", "extero.imu"),
        ("sensor_msgs", "BatteryState", "proprio.battery_power"),
        ("nav_msgs", "Odometry", "derived.odometry"),
        ("geometry_msgs", "WrenchStamped", "proprio.ee_wrench"),
    ],
)
def test_a_message_type_resolves_in_both_spellings(
    tmp_path, folder, package, name, taxonomy_type
):
    """Verify a type named without `msg/` is typed like its full spelling."""

    path = tmp_path / "sensor.mcap"
    message = {"header": {"stamp": _STAMP, "frame_id": ""}, "value": 1.0}
    _write_bag(path, [("/foo", f"{package}/{folder}{name}", _STAMPED_MSGDEF, message)])

    [episode] = list(McapAdapter().episodes(UPath(path)))

    assert [s.taxonomy_type for s in episode.streams] == [taxonomy_type]


def test_a_custom_alias_in_the_short_spelling_still_types_a_topic(tmp_path):
    """Verify a dictionary alias written `pkg/Name` matches a topic of that type."""

    raw = load_default_dictionary().model_dump()
    raw["entries"]["proprio.ee_wrench"]["aliases"].append("my_pkg/Force")
    dictionary = Dictionary.model_validate(raw)
    path = tmp_path / "force.mcap"
    message = {"header": {"stamp": _STAMP, "frame_id": ""}, "value": 1.0}
    _write_bag(path, [("/foo", "my_pkg/Force", _STAMPED_MSGDEF, message)])

    [episode] = list(McapAdapter(dictionary=dictionary).episodes(UPath(path)))

    assert [s.taxonomy_type for s in episode.streams] == ["proprio.ee_wrench"]


@pytest.mark.parametrize(
    ("type_name", "expected"),
    [
        ("sensor_msgs/Imu", "sensor_msgs/msg/Imu"),
        ("sensor_msgs/msg/Imu", "sensor_msgs/msg/Imu"),
        ("std_srvs/srv/Trigger", "std_srvs/srv/Trigger"),
        ("Imu", "Imu"),
    ],
)
def test_only_a_two_part_type_name_gains_the_msg_folder(type_name, expected):
    """Verify a service type and a name without a package are left as they are."""

    assert _long_type_name(type_name) == expected


def test_a_nested_message_flattens_to_axis_channels():
    """Verify Twist's nested Vector3 fields flatten to six dotted axis channels."""

    channels = _episode_streams()["/cmd_vel"].channels

    assert [c.name for c in channels] == [
        "linear.x",
        "linear.y",
        "linear.z",
        "angular.x",
        "angular.y",
        "angular.z",
    ]
    assert next(c for c in channels if c.name == "linear.x").axis == "x"


def test_a_channel_in_another_encoding_is_skipped_and_named(tmp_path, caplog):
    """Verify a skipped topic is named in one warning, and only when it has messages."""

    path = tmp_path / "mixed.mcap"
    with path.open("wb") as handle:
        writer = Ros2Writer(handle, compression=CompressionType.NONE)
        schema = writer.register_msgdef("geometry_msgs/msg/Twist", _TWIST_MSGDEF)
        writer.write_message(
            topic="/cmd_vel",
            schema=schema,
            message={
                "linear": {"x": 1.0, "y": 0.0, "z": 0.0},
                "angular": {"x": 0.0, "y": 0.0, "z": 0.0},
            },
            log_time=1_000_000_000,
            publish_time=1_000_000_000,
        )
        raw_schema_id = writer._writer.register_schema(
            "std_msgs/Bool", "ros1msg", b"bool data"
        )
        writer._writer.register_channel(
            topic="/idle", message_encoding="ros1", schema_id=raw_schema_id
        )
        raw_channel_id = writer._writer.register_channel(
            topic="/diagnostics", message_encoding="ros1", schema_id=raw_schema_id
        )
        writer._writer.add_message(
            channel_id=raw_channel_id,
            log_time=1_000_000_000,
            publish_time=1_000_000_000,
            sequence=0,
            data=b"\x01",
        )
        writer.finish()

    with caplog.at_level(logging.WARNING):
        [episode] = list(McapAdapter().episodes(UPath(path)))

    assert [s.source_field for s in episode.streams] == ["/cmd_vel"]
    [warning] = _warnings(caplog)
    assert warning.endswith(
        "skipping topics in encodings this adapter does not decode: "
        "/diagnostics (ros1 with ros1msg schema)"
    )


@pytest.mark.parametrize("read", ["describe", "episodes"])
def test_a_file_with_no_readable_channel_is_refused(tmp_path, read):
    """Verify the refusal names each encoding found, once."""

    path = tmp_path / "undecodable.mcap"
    with path.open("wb") as handle:
        writer = McapWriter(handle, compression=CompressionType.NONE)
        writer.start()
        schema_id = writer.register_schema("std_msgs/Bool", "ros1msg", b"bool data")
        for topic, encoding, schema in [
            ("/a", "ros1", schema_id),
            ("/b", "ros1", schema_id),
            ("/c", "json", 0),
        ]:
            channel_id = writer.register_channel(
                topic=topic, message_encoding=encoding, schema_id=schema
            )
            writer.add_message(
                channel_id=channel_id, log_time=1, publish_time=1, data=b"{}"
            )
        writer.finish()

    adapter = McapAdapter()
    with pytest.raises(AdapterRefusal) as refusal:
        if read == "describe":
            adapter.describe(UPath(path))
        else:
            list(adapter.episodes(UPath(path)))

    assert refusal.value.reason == (
        "no channel this adapter can decode; encodings found: "
        "json without a schema, ros1 with ros1msg schema"
    )


def _write_undecodable_bag(
    path, bad_topics: list[tuple[str, str]], with_good_topic: bool = True
) -> None:
    """Write a bag holding topics whose schemas fail to decode, beside a good one.

    Parameters
    ----------
    path : Path
        Where to write the bag.
    bad_topics : list of (str, str)
        Each undecodable topic as its name and its ros2msg schema text.
        The topic gets one message of placeholder bytes.
    with_good_topic : bool
        Whether to add a decodable `/cmd_vel` Twist topic.
    """

    with path.open("wb") as handle:
        writer = Ros2Writer(handle, compression=CompressionType.NONE)
        if with_good_topic:
            schema = writer.register_msgdef("geometry_msgs/msg/Twist", _TWIST_MSGDEF)
            for i in range(3):
                writer.write_message(
                    topic="/cmd_vel",
                    schema=schema,
                    message={
                        "linear": {"x": float(i), "y": 0.0, "z": 0.0},
                        "angular": {"x": 0.0, "y": 0.0, "z": 0.0},
                    },
                    log_time=1_000_000_000 + i * 10_000_000,
                    publish_time=1_000_000_000 + i * 10_000_000,
                )
        for n, (topic, msgdef) in enumerate(bad_topics):
            schema_id = writer._writer.register_schema(
                f"my_msgs/msg/Bad{n}", "ros2msg", msgdef.encode()
            )
            channel_id = writer._writer.register_channel(
                topic=topic, message_encoding="cdr", schema_id=schema_id
            )
            writer._writer.add_message(
                channel_id=channel_id,
                log_time=1_000_000_000,
                publish_time=1_000_000_000,
                sequence=0,
                data=b"\x00\x01\x00\x00" + b"\x00" * 8,
            )
        writer.finish()


def _write_partly_decodable_bag(path) -> None:
    """Write a bag whose `/reading` topic decodes twice, then holds truncated bytes.

    `/reading` carries a constant string field, so it would give a label if kept.
    A decodable `/cmd_vel` Twist topic sits beside it.
    """

    msgdef = "float64 data\nstring note\n"
    with path.open("wb") as handle:
        writer = Ros2Writer(handle, compression=CompressionType.NONE)
        twist = writer.register_msgdef("geometry_msgs/msg/Twist", _TWIST_MSGDEF)
        reading = writer.register_msgdef("my_msgs/msg/Reading", msgdef)
        for i in range(3):
            log_time = 1_000_000_000 + i * 10_000_000
            writer.write_message(
                topic="/cmd_vel",
                schema=twist,
                message={
                    "linear": {"x": float(i), "y": 0.0, "z": 0.0},
                    "angular": {"x": 0.0, "y": 0.0, "z": 0.0},
                },
                log_time=log_time,
                publish_time=log_time,
            )
        for i in range(2):
            log_time = 1_000_000_000 + i * 10_000_000
            writer.write_message(
                topic="/reading",
                schema=reading,
                message={"data": float(i), "note": "steady"},
                log_time=log_time,
                publish_time=log_time,
            )
        writer._writer.add_message(
            channel_id=writer._channel_ids["/reading"],
            log_time=1_020_000_000,
            publish_time=1_020_000_000,
            sequence=2,
            data=b"\x00\x01\x00\x00\x00",
        )
        writer.finish()


def _warnings(caplog) -> list[str]:
    """Return the messages of the records logged at WARNING or above.

    Parameters
    ----------
    caplog : pytest.LogCaptureFixture
        The captured log records.

    Returns
    -------
    list of str
        Each warning's formatted message.
    """

    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_topic_whose_schema_fails_to_parse_is_skipped(tmp_path, caplog):
    """Verify a schema the parser rejects skips its topic and the rest is graded."""

    path = tmp_path / "bad_schema.mcap"
    _write_undecodable_bag(path, [("/occupancy", "int32 val_occ=1\nint32 x\n")])

    with caplog.at_level(logging.WARNING):
        [episode] = list(McapAdapter().episodes(UPath(path)))

    assert [s.source_field for s in episode.streams] == ["/cmd_vel"]
    [warning] = [w for w in _warnings(caplog) if "/occupancy" in w]
    assert "could not be decoded (NameError:" in warning


def test_a_topic_whose_first_message_fails_to_decode_is_skipped(tmp_path, caplog):
    """Verify a ROS 1 `time` field, which parses but can't decode, skips its topic."""

    path = tmp_path / "ros1_time.mcap"
    _write_undecodable_bag(path, [("/camera_info", "time stamp\n")])

    with caplog.at_level(logging.WARNING):
        [episode] = list(McapAdapter().episodes(UPath(path)))

    assert [s.source_field for s in episode.streams] == ["/cmd_vel"]
    [warning] = [w for w in _warnings(caplog) if "/camera_info" in w]
    assert (
        "could not be decoded (NotImplementedError: "
        "Parsing for type time is not implemented)" in warning
    )


def test_a_topic_whose_byte_array_is_cut_short_is_skipped(tmp_path, caplog):
    """Verify a `uint8[16]` in a message holding 8 bytes skips its topic."""

    path = tmp_path / "short_bytes.mcap"
    _write_undecodable_bag(path, [("/ids", "uint8[16] uuid\n")])

    with caplog.at_level(logging.WARNING):
        [episode] = list(McapAdapter().episodes(UPath(path)))

    assert [s.source_field for s in episode.streams] == ["/cmd_vel"]
    [warning] = [w for w in _warnings(caplog) if "/ids" in w]
    assert "could not be decoded (error: uint8_array requires a buffer" in warning


def test_a_topic_that_fails_to_decode_partway_is_dropped_whole(tmp_path, caplog):
    """Verify a topic whose third message is truncated leaves no stream or label."""

    path = tmp_path / "partway.mcap"
    _write_partly_decodable_bag(path)

    with caplog.at_level(logging.WARNING):
        [episode] = list(McapAdapter().episodes(UPath(path)))

    assert [s.source_field for s in episode.streams] == ["/cmd_vel"]
    assert not [key for key in episode.labels if key.startswith("/reading.")]
    [warning] = [w for w in _warnings(caplog) if "/reading" in w]
    assert "could not be decoded (error:" in warning


def test_a_bag_where_every_topic_fails_to_decode_names_the_errors(tmp_path):
    """Verify a bag with no decodable topic is refused with each decoder error."""

    path = tmp_path / "all_bad.mcap"
    _write_undecodable_bag(
        path,
        [("/occupancy", "int32 val_occ=1\n"), ("/camera_info", "time stamp\n")],
        with_good_topic=False,
    )

    with pytest.raises(AdapterRefusal) as refusal:
        list(McapAdapter().episodes(UPath(path)))

    assert refusal.value.reason == (
        "no topic could be decoded: "
        "/camera_info: NotImplementedError: Parsing for type time is not implemented; "
        "/occupancy: NameError: 'val_occ' is an invalid constant name. "
        "It should have the pattern '^[A-Z]([A-Z0-9_]?[A-Z0-9]+)*$'"
    )


def test_a_bag_whose_messages_fail_to_read_is_still_refused(tmp_path, monkeypatch):
    """Verify an error reading the messages refuses the bag, after some decoded fine."""

    path = tmp_path / "bag.mcap"
    twist = {
        "linear": {"x": 1.0, "y": 0.0, "z": 0.0},
        "angular": {"x": 0.0, "y": 0.0, "z": 0.0},
    }
    _write_bag(path, [("/cmd_vel", "geometry_msgs/msg/Twist", _TWIST_MSGDEF, twist)])
    read_messages = SeekingReader.iter_messages

    # The summary stays readable, so the error comes from the message loop itself.
    def corrupt_after_first(self, *args, **kwargs):
        """Yield the bag's first message, then fail as a corrupt chunk does.

        Parameters
        ----------
        self : SeekingReader
            The reader the adapter opened.
        *args, **kwargs
            Passed through to the real `iter_messages`.

        Yields
        ------
        tuple
            The first schema, channel and message of the bag.

        Raises
        ------
        McapError
            After the first message.
        """

        yield next(iter(read_messages(self, *args, **kwargs)))
        raise McapError("corrupt chunk")

    monkeypatch.setattr(SeekingReader, "iter_messages", corrupt_after_first)

    with pytest.raises(AdapterRefusal) as refusal:
        list(McapAdapter().episodes(UPath(path)))

    assert refusal.value.reason == f"could not read {UPath(path)}: corrupt chunk"


def test_describe_does_not_decode_a_message(monkeypatch):
    """Verify describe() never decodes a message, only reads the summary tables."""

    # `iter_decoded_messages` reads through `iter_messages`, so this covers both.
    monkeypatch.setattr(
        SeekingReader,
        "iter_messages",
        lambda self, *args, **kwargs: pytest.fail(
            "iter_messages was called by describe()"
        ),
    )

    info = McapAdapter().describe(MCAP_FIXTURE)

    assert info.episode_count == 1


def test_channels_carry_the_message_field_types():
    """Verify each channel carries the ROS type of the field it was flattened from."""

    streams = _episode_streams()

    assert {c.source_dtype for c in streams["/cmd_vel"].channels} == {"float64"}
    by_name = {c.name: c for c in streams["/joint_states"].channels}
    assert by_name["position.shoulder"].source_dtype == "float64"
    assert by_name["velocity.shoulder"].source_dtype == "float64"


def test_field_dtypes_follow_the_flattened_column_names():
    """Verify nested, array, constant and header fields map as `_flatten` names them."""

    schema = "\n".join(
        [
            "# a comment",
            "std_msgs/Header header",
            "int32 MODE_IDLE=0",
            "uint8 mode",
            "float32[3] gains  # trailing comment",
            "Pose pose",
            "string label",
            "================================================================",
            "MSG: demo_msgs/Pose",
            "float64 x",
            "geometry_msgs/msg/Vector3 offset",
            "================================================================",
            "MSG: geometry_msgs/Vector3",
            "int16 z",
            "================================================================",
            "MSG: std_msgs/Header",
            "builtin_interfaces/Time stamp",
            "string frame_id",
            "================================================================",
            "MSG: builtin_interfaces/Time",
            "int32 sec",
            "uint32 nanosec",
        ]
    )

    assert _field_dtypes("demo_msgs/msg/Sample", schema) == {
        "mode": "uint8",
        "gains": "float32",
        "pose.x": "float64",
        "pose.offset.z": "int16",
    }


def test_a_constant_string_field_is_a_label_and_a_changing_one_is_not(tmp_path):
    """Verify a string field with one value on every message becomes a label."""

    path = tmp_path / "labelled.mcap"
    with path.open("wb") as handle:
        writer = Ros2Writer(handle, compression=CompressionType.NONE)
        schema = writer.register_msgdef(
            "test_msgs/msg/Labelled", "float64 value\nstring target\nstring phase\n"
        )
        for i, phase in enumerate(("reach", "grasp", "lift")):
            log_time = 2_000_000_000 + i * 10_000_000
            writer.write_message(
                topic="/command",
                schema=schema,
                message={"value": float(i), "target": "blue", "phase": phase},
                log_time=log_time,
                publish_time=log_time,
            )
        writer.finish()

    [episode] = list(McapAdapter().episodes(UPath(path)))

    assert episode.labels == {"/command.target": "blue"}


def test_a_topic_with_one_message_gives_no_label(tmp_path):
    """Verify a one-message topic, such as a logged description, gives no label."""

    path = tmp_path / "described.mcap"
    with path.open("wb") as handle:
        writer = Ros2Writer(handle, compression=CompressionType.NONE)
        schema = writer.register_msgdef(
            "test_msgs/msg/Labelled", "float64 value\nstring target\n"
        )
        for topic, count in (("/command", 3), ("/description", 1)):
            for i in range(count):
                log_time = 2_000_000_000 + i * 10_000_000
                writer.write_message(
                    topic=topic,
                    schema=schema,
                    message={"value": float(i), "target": "blue"},
                    log_time=log_time,
                    publish_time=log_time,
                )
        writer.finish()

    [episode] = list(McapAdapter().episodes(UPath(path)))

    assert episode.labels == {"/command.target": "blue"}


@pytest.mark.parametrize(
    ("schema_name", "topic", "system"),
    [
        ("rcl_interfaces/msg/Log", "/robot/log_out", _LOG),
        ("rcl_interfaces/msg/ParameterEvent", "/my_params", _PARAMETER_EVENT),
        ("rosgraph_msgs/msg/Clock", "/sim_time", _CLOCK),
        ("rosgraph_msgs/Clock", "/clock", _CLOCK),
    ],
)
def test_a_system_topic_builds_no_stream_whatever_its_name(
    tmp_path, schema_name, topic, system
):
    """Verify a ROS 2 system topic is matched by message type, whatever its name."""

    _, msgdef, message = system
    path = tmp_path / "system.mcap"
    _write_bag(path, [(topic, schema_name, msgdef, message), _JOINT_STATES])

    [episode] = list(McapAdapter().episodes(UPath(path)))

    assert [s.source_field for s in episode.streams] == ["/joint_states"]


def test_system_topics_next_to_joint_states_leave_one_stream(tmp_path):
    """Verify `/rosout`, `/parameter_events` and `/clock` leave only the data topic."""

    path = tmp_path / "talker.mcap"
    _write_bag(
        path,
        [
            ("/rosout", *_LOG),
            ("/parameter_events", *_PARAMETER_EVENT),
            ("/clock", *_CLOCK),
            _JOINT_STATES,
        ],
    )

    [episode] = list(McapAdapter().episodes(UPath(path)))

    assert [s.source_field for s in episode.streams] == ["/joint_states"]
    assert not [
        key
        for key in episode.labels
        if key.startswith(("/rosout", "/parameter_events", "/clock"))
    ]


def test_a_bag_with_only_system_topics_is_refused_by_name(tmp_path):
    """Verify the refusal names the system topics that held messages, and only those."""

    path = tmp_path / "system_only.mcap"
    _system_only_bag(path)

    with pytest.raises(AdapterRefusal) as refusal:
        list(McapAdapter().episodes(UPath(path)))

    assert refusal.value.reason == _SYSTEM_ONLY_REASON


def test_the_card_shows_why_a_system_only_bag_was_not_analysed(tmp_path):
    """Verify the card's "Not analysed" section carries the system-topic reason."""

    (tmp_path / "bag").mkdir()
    _system_only_bag(tmp_path / "bag" / "system_only.mcap")

    report = grade(tmp_path / "bag")
    card = render_terminal(report, width=200, color=False)

    assert any(
        "system_only.mcap" in line
        and "no schema: no topic yielded a stream apart from ROS 2 system topics"
        in line
        for line in card.splitlines()
    )


def test_a_bag_with_only_an_image_topic_is_still_read(tmp_path):
    """Verify a bag holding one image topic still yields its image stream."""

    path = tmp_path / "camera.mcap"
    _write_bag(
        path,
        [
            (
                "/camera/image/compressed",
                "sensor_msgs/msg/CompressedImage",
                COMPRESSED_IMAGE_MSGDEF,
                {
                    "header": {"stamp": _STAMP, "frame_id": "camera"},
                    "format": "jpeg",
                    "data": b"\xff\xd8",
                },
            )
        ],
    )

    [episode] = list(McapAdapter().episodes(UPath(path)))
    [stream] = episode.streams

    assert stream.kind is Kind.IMAGE


@pytest.mark.parametrize(
    ("schema_name", "lay_out"),
    [
        ("sensor_msgs/Image", lambda frame: raw_image(frame, "rgb8")),
        ("sensor_msgs/CompressedImage", _jpeg),
    ],
)
def test_a_camera_type_without_the_msg_folder_is_graded(tmp_path, schema_name, lay_out):
    """Verify a camera topic typed without `msg/` has its frames examined."""

    frames = [lay_out(frame) for frame in _moving_frames(60)]
    _write_camera_bag(tmp_path, frames, schema_name=schema_name)

    report = _grade_bag(tmp_path)
    [episode] = report.episodes
    camera = next(s for s in episode.streams if s.source_field == _WRIST)

    assert [c.source_field for c in report.cameras] == [_WRIST]
    assert camera.metrics["frames_readable"].value == 1.0
    assert camera.metrics["exposure_shift_pct"].evidence["n_frames"] == 60


@pytest.mark.parametrize(
    "schema_name", ["sensor_msgs/msg/PointCloud2", "sensor_msgs/PointCloud2"]
)
def test_a_point_cloud_carries_no_channels(tmp_path, schema_name):
    """Verify a point cloud's layout fields are not read as signals."""

    path = tmp_path / "lidar.mcap"
    message = {"header": {"stamp": _STAMP, "frame_id": "lidar"}, **_POINT_CLOUD}
    _write_bag(path, [("/points", schema_name, _POINT_CLOUD_MSGDEF, message)])

    [episode] = list(McapAdapter().episodes(UPath(path)))
    [stream] = episode.streams

    assert stream.kind is Kind.POINTS
    assert stream.channels == []
    assert stream.payload is None


def test_a_bag_where_nothing_yields_a_stream_keeps_the_plain_reason(tmp_path):
    """Verify a bag with no system topic keeps the plain refusal reason."""

    path = tmp_path / "strings.mcap"
    _write_bag(
        path, [("/topic", "std_msgs/msg/String", "string data\n", {"data": "hi"})]
    )

    with pytest.raises(AdapterRefusal) as refusal:
        list(McapAdapter().episodes(UPath(path)))

    assert refusal.value.reason == "no topic yielded a stream"


@pytest.mark.parametrize(
    ("schema_name", "fields"),
    [
        (
            "sensor_msgs/msg/Image",
            raw_image(numpy.zeros((4, 4, 2), dtype=numpy.uint8), "16UC1"),
        ),
        (
            "sensor_msgs/msg/Image",
            raw_image(numpy.zeros((4, 4, 4), dtype=numpy.uint8), "32FC1"),
        ),
        (
            "sensor_msgs/msg/CompressedImage",
            {"format": "16UC1; compressedDepth png", "data": b"\x89PNG"},
        ),
        (
            "sensor_msgs/Image",
            raw_image(numpy.zeros((4, 4, 2), dtype=numpy.uint8), "16UC1"),
        ),
        (
            "sensor_msgs/CompressedImage",
            {"format": "16UC1; compressedDepth png", "data": b"\x89PNG"},
        ),
        (_COMPRESSED, {"format": "16UC1; jpeg compressed mono8", "data": b""}),
        (_COMPRESSED, {"format": "32FC1; tiff compressed ", "data": b"II*\x00"}),
        (_COMPRESSED, {"format": "16UC1", "data": b""}),
    ],
)
def test_a_depth_topic_is_not_camera_footage(tmp_path, schema_name, fields):
    """Verify a depth encoding types the topic as depth, whatever its name says."""

    path = tmp_path / "depth.mcap"
    write_image_bag(path, schema_name, [fields] * 3, topic="/camera/color/image_raw")

    [episode] = list(McapAdapter().episodes(UPath(path)))
    [stream] = episode.streams

    assert stream.taxonomy_type == "extero.depth"
    assert not is_camera_footage(stream.kind.value, stream.taxonomy_type)


def test_a_broken_depth_frame_blocks_nothing(tmp_path):
    """Verify a depth topic stays out of frames_readable, even with a short frame."""

    depth = [raw_image(numpy.zeros((4, 4, 2), dtype=numpy.uint8), "16UC1")] * 60
    depth[30] = {**depth[30], "data": bytes(8)}
    _write_camera_bag(
        tmp_path,
        depth,
        schema_name="sensor_msgs/msg/Image",
        topic="/camera/depth/image_raw",
    )

    report = _grade_bag(tmp_path)
    [episode] = report.episodes
    depth_stream = next(s for s in episode.streams if s.kind == "image")

    assert _readable_findings(report) == []
    assert depth_stream.metrics["frames_readable"].status == (
        MetricStatus.NOT_APPLICABLE
    )


def test_a_compressed_depth_topic_with_empty_frames_blocks_nothing(tmp_path):
    """Verify a compressed depth topic of empty frames gives no finding or warning."""

    topic = "/camera/depth/image_rect_raw/compressed"
    empty = {"format": "16UC1; jpeg compressed mono8", "data": b""}
    _write_camera_bag(tmp_path, [empty] * 60, topic=topic)

    report = _grade_bag(tmp_path)

    assert _stream_of(report, topic).taxonomy_type == "extero.depth"
    assert _readable_findings(report) == []
    assert not [w for w in report.dataset_warnings if w.code == "camera_not_checked"]


def test_the_metadata_tier_decodes_no_image(tmp_path, monkeypatch):
    """Verify the metadata tier decodes no frame, and the default tier does."""

    decoded = []
    decode_rgb = mcap_images.decode_rgb

    def counting(schema_name, message):
        decoded.append(schema_name)
        return decode_rgb(schema_name, message)

    monkeypatch.setattr(mcap_images, "decode_rgb", counting)
    (tmp_path / "bag").mkdir()
    jpeg = cv2.imencode(".jpg", numpy.full((32, 32, 3), 128, dtype=numpy.uint8))[1]
    write_image_bag(
        tmp_path / "bag" / "camera.mcap",
        "sensor_msgs/msg/CompressedImage",
        [{"format": "jpeg", "data": jpeg.tobytes()}] * 10,
    )

    grade(tmp_path / "bag", tier=ExecutionTier.METADATA)
    assert decoded == []

    grade(tmp_path / "bag")
    assert decoded

    _write_camera_bag(tmp_path / "corrupt", _corrupt_jpegs(60, 30))
    assert _readable_findings(_grade_bag(tmp_path / "corrupt", "metadata")) == []


def test_a_frozen_camera_bag_passes_the_vision_profile(tmp_path):
    """Verify a bag whose camera freezes at frame 100 grades every frame and passes.

    Each frame is a colour gradient with a moving disc, so a working decoder reads clean
    footage; a broken one would read garbage, which the corrupt-frame check flags.
    """

    n_frames = 300
    frames = _moving_frames(n_frames)
    frames[100:] = [frames[100]] * (n_frames - 100)
    _write_camera_bag(
        tmp_path, [_jpeg(frame) for frame in frames], name="frozen_camera.mcap"
    )

    report = _grade_bag(tmp_path, exit_code=0)
    [episode] = report.episodes
    assert episode.coverage is not None and episode.eligibility is not None
    camera = next(s for s in episode.streams if s.kind == "image")
    evidence = camera.metrics["exposure_shift_pct"].evidence
    [video_quality] = [
        row for row in episode.coverage.capabilities if row.key == "video_quality"
    ]

    [not_checked] = [
        w.message for w in report.dataset_warnings if w.code == "camera_not_checked"
    ]

    assert evidence["n_sampled"] == evidence["n_frames"] == n_frames
    assert video_quality.computed == 1
    assert episode.eligibility.status == "pass"
    assert camera.metrics["frames_readable"].value == 1.0
    assert "/camera/wrist/image_raw/compressed" in not_checked
    assert "freezes" in not_checked and "no action stream" in not_checked


def test_only_the_frozen_and_the_blurred_camera_are_flagged(tmp_path):
    """Verify a freeze and a blur are each flagged on their own camera topic only.

    The wrist camera repeats frame 100 over frames 101 to 130, and the front camera
    is blurred throughout, so each topic must carry exactly its own finding,
    with the freeze located at its frames and seconds.
    """

    wrist_topic, front_topic = _WRIST, "/camera/front/image_raw/compressed"
    frames = _moving_frames(300)
    frozen = list(frames)
    frozen[101:131] = [frames[100]] * 30
    _write_cameras_bag(
        tmp_path,
        {
            wrist_topic: [_jpeg(frame) for frame in frozen],
            front_topic: [_jpeg(cv2.blur(frame, (5, 5))) for frame in frames],
        },
    )

    report = _grade_bag(tmp_path)
    [episode] = report.episodes
    cameras = {s.taxonomy_type: s for s in episode.streams if s.kind == "image"}
    wrist = cameras[f"unmapped.{wrist_topic}"]
    front = cameras[f"unmapped.{front_topic}"]
    [freeze] = [f for f in report.findings if f.metric_id == "vision.frozen_frame_pct"]
    [blur] = [f for f in report.findings if f.metric_id == "vision.sharpness_score"]

    assert freeze.stream == wrist.taxonomy_type
    assert freeze.evidence["runs_s"] == [[3.367, 4.333]]
    assert [(i.start, i.end_exclusive) for i in freeze.support.intervals] == [
        (101, 131)
    ]
    assert blur.stream == front.taxonomy_type
    assert front.metrics["frozen_frame_pct"].evidence["n_runs"] == 0
    assert wrist.metrics["sharpness_score"].status == "good"
    assert freeze.source_path is not None and freeze.source_path.endswith(
        "cameras.mcap"
    )
    assert blur.source_path is not None and blur.source_path.endswith("cameras.mcap")
    assert episode.eligibility is not None
    assert episode.eligibility.status == "review"


@pytest.mark.parametrize(
    ("schema_name", "encode"),
    [
        ("sensor_msgs/msg/Image", lambda frame: raw_image(frame, "rgb8")),
        (_COMPRESSED, _jpeg),
    ],
    ids=["rgb8", "jpeg"],
)
def test_heavier_blur_never_scores_sharper(tmp_path, schema_name, encode):
    """Verify each heavier box blur grades warning or worse and scores no sharper.

    Past a 5x5 blur the disc frames keep almost no detail,
    and the re-blur loss of the pixel noise left reads as high as a sharp frame's.
    """

    frames = _moving_frames(300)
    results = []
    for size in (5, 15, 25):
        folder = tmp_path / str(size)
        _write_camera_bag(
            folder,
            [encode(cv2.blur(frame, (size, size))) for frame in frames],
            schema_name=schema_name,
        )
        [episode] = _grade_bag(folder).episodes
        [camera] = [s for s in episode.streams if s.kind == "image"]
        results.append(camera.metrics["sharpness_score"])

    assert all(r.status in ("warning", "critical") for r in results), results
    values = [r.value for r in results]
    assert all(v is not None for v in values)
    assert values == sorted(values, reverse=True)


def test_a_bag_that_fails_before_any_frame_is_not_applicable(tmp_path):
    """Verify a topic no frame of which decodes skips the pixel checks, naming why."""

    (tmp_path / "bag").mkdir()
    bayer = raw_image(numpy.zeros((6, 8, 1), dtype=numpy.uint8), "bayer_rggb8")
    write_image_bag(
        tmp_path / "bag" / "camera.mcap", "sensor_msgs/msg/Image", [bayer] * 3
    )

    report = grade(tmp_path / "bag")
    [episode] = report.episodes
    [camera] = episode.streams
    sharpness = camera.metrics["sharpness_score"]
    readable = camera.metrics["frames_readable"]

    assert sharpness.status == MetricStatus.NOT_APPLICABLE
    assert "bayer_rggb8" in sharpness.evidence["reason"]
    assert readable.status == MetricStatus.NOT_APPLICABLE
    assert "bayer_rggb8" in readable.evidence["reason"]
    assert _readable_findings(report) == []


def test_a_bag_that_fails_after_frames_is_unavailable(tmp_path):
    """Verify a frame that breaks after others decoded leaves the checks unavailable."""

    rows, columns = numpy.mgrid[0:48, 0:64]
    messages = [
        {
            "format": "jpeg",
            "data": cv2.imencode(
                ".jpg",
                numpy.dstack(
                    [(columns * 2 + i) % 256, rows * 2, numpy.full_like(rows, 128)]
                ).astype(numpy.uint8),
            )[1].tobytes(),
        }
        for i in range(30)
    ]
    messages.append({"format": "jpeg", "data": b"\xff\xd8\xff" + bytes(16)})
    (tmp_path / "bag").mkdir()
    write_image_bag(
        tmp_path / "bag" / "camera.mcap", "sensor_msgs/msg/CompressedImage", messages
    )

    [episode] = grade(tmp_path / "bag", tier=ExecutionTier.FULL).episodes
    [camera] = episode.streams
    exposure = camera.metrics["exposure_shift_pct"]

    assert exposure.availability == Availability.UNAVAILABLE
    assert "frame 30" in exposure.evidence["reason"]


@pytest.mark.parametrize(("tier", "corrupt_at"), [("standard", 0), ("full", 30)])
def test_a_corrupt_bag_frame_blocks_the_episode(tmp_path, tier, corrupt_at):
    """Verify a JPEG frame that fails to decode blocks, naming topic and frame.

    The standard tier reads only sampled frames, so its corrupt frame is the first,
    which every read reaches, though no frame decoded before it.
    """

    _write_camera_bag(tmp_path, _corrupt_jpegs(300, corrupt_at))

    _assert_blocked_by_frame(_grade_bag(tmp_path, tier, exit_code=1), corrupt_at)


def test_an_empty_first_colour_frame_blocks_the_episode(tmp_path):
    """Verify an empty first frame blocks when `format` starts with `rgb8`."""

    colour = {"format": "rgb8; jpeg compressed bgr8"}
    camera = [{**_jpeg(frame), **colour} for frame in _moving_frames(60)]
    camera[0] = {**colour, "data": b""}
    _write_camera_bag(tmp_path, camera)

    _assert_blocked_by_frame(_grade_bag(tmp_path, "standard", exit_code=1), 0)


def test_a_short_raw_bag_frame_blocks(tmp_path):
    """Verify an `rgb8` frame whose data is cut short blocks the episode."""

    topic = "/camera/wrist/image_raw"
    camera = [raw_image(frame, "rgb8") for frame in _moving_frames(60)]
    camera[10] = {**camera[10], "data": camera[10]["data"][:100]}
    _write_camera_bag(
        tmp_path,
        camera,
        schema_name="sensor_msgs/msg/Image",
        topic=topic,
    )

    _assert_blocked_by_frame(_grade_bag(tmp_path, exit_code=1), 10, topic)


def test_an_undeclared_compressed_format_is_not_blocked(tmp_path):
    """Verify a compressed format that declares neither JPEG nor PNG blocks nothing."""

    _write_camera_bag(tmp_path, [{"format": "gif", "data": b"GIF89a" + bytes(64)}] * 60)

    report = _grade_bag(tmp_path)
    [episode] = report.episodes
    camera_stream = next(s for s in episode.streams if s.kind == "image")
    sharpness = camera_stream.metrics["sharpness_score"]
    readable = camera_stream.metrics["frames_readable"]

    assert _readable_findings(report) == []
    assert sharpness.status == MetricStatus.NOT_APPLICABLE
    assert "gif" in sharpness.evidence["reason"]
    assert readable.status == MetricStatus.NOT_APPLICABLE
    assert "gif" in readable.evidence["reason"]


def test_a_bag_that_cannot_be_read_blocks_nothing(tmp_path, monkeypatch):
    """Verify a bag that breaks outside a frame leaves frames_readable unavailable."""

    messages = mcap_images.BagImagePayload._messages

    # Frame 0 decodes, then the bag read itself fails, as a file cut short would.
    def truncated(self, keep, stop):
        for index, decoded in messages(self, keep, stop):
            if index > 0:
                raise DecodeFailed(f"{self.path}: truncated")
            yield index, decoded

    monkeypatch.setattr(mcap_images.BagImagePayload, "_messages", truncated)
    _write_camera_bag(tmp_path, [_jpeg(frame) for frame in _moving_frames(60)])

    report = _grade_bag(tmp_path)
    [episode] = report.episodes
    camera_stream = next(s for s in episode.streams if s.kind == "image")
    readable = camera_stream.metrics["frames_readable"]

    assert _readable_findings(report) == []
    assert readable.availability == Availability.UNAVAILABLE
    assert "truncated" in readable.evidence["reason"]


def test_a_corrupt_frame_without_opencv_blocks_nothing(tmp_path, monkeypatch):
    """Verify a corrupt bag graded without OpenCV skips frames_readable."""

    _write_camera_bag(tmp_path, _corrupt_jpegs(60, 30))
    monkeypatch.setattr(vision, "load_cv2", lambda: None)

    report = _grade_bag(tmp_path)
    [episode] = report.episodes
    camera_stream = next(s for s in episode.streams if s.kind == "image")
    readable = camera_stream.metrics["frames_readable"]

    assert _readable_findings(report) == []
    assert readable.status == MetricStatus.NOT_APPLICABLE
    assert "kalanos[video]" in readable.evidence["reason"]


def _write_messages(
    path, topic: str, schema_name: str, msgdef: str, messages: list[dict]
) -> None:
    """Write an MCAP bag of one topic, its messages 10 ms apart.

    Parameters
    ----------
    path : Path
        Where to write the bag.
    topic, schema_name, msgdef : str
        The topic, its message type and its definition.
    messages : list of dict
        The messages, in order.
    """

    with path.open("wb") as handle:
        writer = Ros2Writer(handle, compression=CompressionType.NONE)
        schema = writer.register_msgdef(schema_name, msgdef)
        for i, message in enumerate(messages):
            log_time = 2_000_000_000 + i * 10_000_000
            writer.write_message(
                topic=topic,
                schema=schema,
                message=message,
                log_time=log_time,
                publish_time=log_time,
            )
        writer.finish()


def _write_scans(path, lengths: list[int]) -> None:
    """Write a bag whose `/scan` messages hold `lengths` ranges each."""

    _write_messages(
        path,
        "/scan",
        _LASER_SCAN,
        _LASER_SCAN_MSGDEF,
        [
            {
                "header": {"stamp": {"sec": 0, "nanosec": 0}, "frame_id": "laser"},
                "angle_min": 0.5 + i,
                "ranges_offset": 1.0,
                "ranges": [float(k % 7) for k in range(length)],
            }
            for i, length in enumerate(lengths)
        ],
    )


def _read_one(path) -> tuple[Stream, list[LongArray]]:
    """Read a one-topic bag as its stream and its long arrays."""

    [episode] = list(McapAdapter().episodes(UPath(path)))
    [stream] = episode.streams
    return stream, episode.long_arrays


def test_an_array_over_the_limit_gives_no_channels(tmp_path):
    """Verify a 257-value array is left out and the topic's scalars are kept.

    `ranges_offset` shares the array's prefix and is a field of its own.
    """

    path = tmp_path / "scan.mcap"
    _write_scans(path, [257] * 3)

    stream, long_arrays = _read_one(path)

    assert [c.name for c in stream.channels] == ["angle_min", "ranges_offset"]
    assert len(stream.timestamps) == 3
    assert long_arrays == [
        LongArray(feature="/scan", field="ranges", length=257, limit=256)
    ]


def test_an_array_at_the_limit_keeps_a_channel_per_value(tmp_path):
    """Verify a 256-value array gives 256 channels typed by its field."""

    path = tmp_path / "scan.mcap"
    _write_scans(path, [256] * 3)

    stream, long_arrays = _read_one(path)

    ranges = [c for c in stream.channels if c.name != "ranges_offset"][1:]
    assert [c.name for c in ranges] == [f"ranges_{i}" for i in range(256)]
    assert {c.source_dtype for c in ranges} == {"float32"}
    assert long_arrays == []


def _joint_state(names: list[str], n_values: int) -> dict:
    """Build one JointState with `n_values` positions and no velocity or effort."""

    return {
        "header": {"stamp": _STAMP, "frame_id": "base"},
        "name": names,
        "position": [float(i) for i in range(n_values)],
        "velocity": [],
        "effort": [],
    }


@pytest.mark.parametrize("kind", ["state", "trajectory"])
def test_named_joints_are_kept_whatever_their_number(tmp_path, kind):
    """Verify 300 named joints give 300 position channels."""

    path = tmp_path / "joints.mcap"
    names = [f"j{i}" for i in range(300)]
    if kind == "state":
        _write_messages(
            path,
            "/joints",
            "sensor_msgs/msg/JointState",
            _JOINT_STATE_MSGDEF,
            [_joint_state(names, 300)] * 3,
        )
    else:
        point = _point(positions=tuple(float(i) for i in range(300)))
        _write_messages(
            path,
            "/joints",
            "trajectory_msgs/msg/JointTrajectory",
            _JOINT_TRAJECTORY_MSGDEF,
            [_trajectory([point], tuple(names))] * 3,
        )

    stream, long_arrays = _read_one(path)

    assert [c.name for c in stream.channels] == [f"position.{name}" for name in names]
    assert long_arrays == []


@pytest.mark.parametrize(
    "names",
    [[], ["j"] * 300, [f"j{i}" for i in range(299)]],
    ids=["no names", "one repeated name", "one name short"],
)
@pytest.mark.parametrize("kind", ["state", "trajectory"])
def test_unnamed_joints_over_the_limit_are_left_out(tmp_path, caplog, kind, names):
    """Verify 300 positions without a joint name each are left out and listed.

    No warning says how the channels are named, since the stream has none.
    """

    path = tmp_path / "joints.mcap"
    if kind == "state":
        _write_messages(
            path,
            "/joints",
            "sensor_msgs/msg/JointState",
            _JOINT_STATE_MSGDEF,
            [_joint_state(names, 300)] * 3,
        )
    else:
        point = _point(positions=tuple(float(i) for i in range(300)))
        _write_messages(
            path,
            "/joints",
            "trajectory_msgs/msg/JointTrajectory",
            _JOINT_TRAJECTORY_MSGDEF,
            [_trajectory([point], tuple(names))] * 3,
        )

    with caplog.at_level(logging.WARNING):
        stream, long_arrays = _read_one(path)

    [warning] = _warnings(caplog)
    assert "leaving them out: position (300)" in warning
    assert stream.channels == []
    assert len(stream.timestamps) == 3
    assert long_arrays == [
        LongArray(feature="/joints", field="position", length=300, limit=256)
    ]


def test_a_joint_state_with_scalar_fields_is_still_read(tmp_path):
    """Verify a custom JointState holding one scalar per field keeps its channels."""

    path = tmp_path / "scalar.mcap"
    _write_messages(
        path,
        "/joint",
        "sensor_msgs/msg/JointState",
        "string[] name\nfloat64 position\nfloat64 velocity",
        [{"name": ["a"], "position": 0.5, "velocity": 0.0}] * 3,
    )

    stream, _ = _read_one(path)

    assert [c.name for c in stream.channels] == ["position", "velocity"]


def test_a_topic_of_only_a_long_array_keeps_its_timestamps(tmp_path):
    """Verify a topic with nothing but a long array is read and graded for timing."""

    path = tmp_path / "tactile.mcap"
    _write_messages(
        path, "/tactile", _FLOAT_ARRAY, "float32[] data", [{"data": [0.5] * 1000}] * 3
    )

    stream, long_arrays = _read_one(path)
    [episode] = grade(path).episodes
    [graded] = episode.streams

    assert (stream.kind, stream.channels, stream.payload) == (Kind.SERIES, [], None)
    assert stream.timestamps.to_list() == pytest.approx([0.0, 0.01, 0.02])
    assert [array.length for array in long_arrays] == [1000]
    assert graded.metrics["monotonic_violations"].value == 0


@pytest.mark.parametrize("lengths", [[10, 300, 10], [300, 10, 10]])
def test_an_array_long_in_one_message_is_left_out_of_all(tmp_path, caplog, lengths):
    """Verify a varying length never leaves the first few values graded."""

    path = tmp_path / "scan.mcap"
    _write_scans(path, lengths)

    with caplog.at_level(logging.WARNING):
        stream, long_arrays = _read_one(path)

    assert [c.name for c in stream.channels] == ["angle_min", "ranges_offset"]
    assert [array.length for array in long_arrays] == [300]
    [warning] = _warnings(caplog)
    assert "leaving them out: ranges (300)" in warning


def test_retained_values_do_not_grow_with_array_length(tmp_path, monkeypatch):
    """Verify what the adapter keeps depends on the message count
    and not on the array length.

    Both the rows held during the read and the final frame are counted.
    """

    held: list[int] = []
    flatten = mcap_adapter._flatten

    def counting(*args, **kwargs):
        """Count the values of each row `_flatten` returns."""

        row = flatten(*args, **kwargs)
        held.append(len(row or ()))
        return row

    monkeypatch.setattr(mcap_adapter, "_flatten", counting)

    def kept(length: int, n_messages: int) -> tuple[int, int]:
        """The values held during the read, and those in the stream's frame."""

        held.clear()
        path = tmp_path / f"{length}x{n_messages}.mcap"
        _write_scans(path, [length] * n_messages)
        stream, _ = _read_one(path)
        assert isinstance(stream.payload, FramePayload)
        frame = stream.payload.frame
        return sum(held), frame.width * frame.height

    base = kept(1000, 10)

    assert min(base) > 0
    assert kept(2000, 10) == base
    assert kept(1000, 20) == tuple(2 * n for n in base)


def test_a_long_array_is_named_in_the_report(tmp_path):
    """Verify one warning covers a topic across bags, with its longest length."""

    _write_scans(tmp_path / "a.mcap", [300] * 3)
    _write_scans(tmp_path / "b.mcap", [1081] * 3)

    warnings = [
        w.message
        for w in grade(tmp_path).dataset_warnings
        if w.code == "long_array_not_graded"
    ]

    assert warnings == [
        "/scan: arrays over 256 values with no joint name per value were not graded, "
        "in 2 of 2 episodes: ranges (up to 1081 values)"
    ]


_FIELD = descriptor_pb2.FieldDescriptorProto


def _sample_schema() -> tuple[bytes, type]:
    """Build the `test.Sample` protobuf type, holding each kind of field.

    Returns
    -------
    tuple[bytes, type]
        The serialized descriptors MCAP stores as the schema, and the message class.
    """

    file = descriptor_pb2.FileDescriptorProto(
        name="sample.proto",
        package="test",
        syntax="proto3",
        dependency=[
            "google/protobuf/duration.proto",
            "google/protobuf/timestamp.proto",
        ],
    )
    mode = file.enum_type.add(name="Mode")
    mode.value.add(name="IDLE", number=0)
    mode.value.add(name="RUN", number=1)
    vector = file.message_type.add(name="Vector")
    vector.field.add(name="x", number=1, type=_FIELD.TYPE_DOUBLE, label=1)
    vector.field.add(name="y", number=2, type=_FIELD.TYPE_DOUBLE, label=1)
    # A type that holds itself, as a tree node does.
    vector.field.add(
        name="parent",
        number=3,
        type=_FIELD.TYPE_MESSAGE,
        type_name=".test.Vector",
        label=1,
    )

    sample = file.message_type.add(name="Sample")
    sample.oneof_decl.add(name="_maybe")
    entry = sample.nested_type.add(name="GainsEntry")
    entry.options.map_entry = True
    entry.field.add(name="key", number=1, type=_FIELD.TYPE_STRING, label=1)
    entry.field.add(name="value", number=2, type=_FIELD.TYPE_DOUBLE, label=1)
    for number, (name, field_type, type_name, label) in enumerate(
        [
            ("timestamp", _FIELD.TYPE_MESSAGE, ".google.protobuf.Timestamp", 1),
            ("velocity", _FIELD.TYPE_MESSAGE, ".test.Vector", 1),
            ("position", _FIELD.TYPE_FLOAT, None, 3),
            ("count", _FIELD.TYPE_UINT64, None, 1),
            ("ok", _FIELD.TYPE_BOOL, None, 1),
            ("robot", _FIELD.TYPE_STRING, None, 1),
            ("mode", _FIELD.TYPE_ENUM, ".test.Mode", 1),
            ("modes", _FIELD.TYPE_ENUM, ".test.Mode", 3),
            ("blob", _FIELD.TYPE_BYTES, None, 1),
            ("points", _FIELD.TYPE_MESSAGE, ".test.Vector", 3),
            ("gains", _FIELD.TYPE_MESSAGE, ".test.Sample.GainsEntry", 3),
            ("sent", _FIELD.TYPE_MESSAGE, ".google.protobuf.Timestamp", 1),
            ("elapsed", _FIELD.TYPE_MESSAGE, ".google.protobuf.Duration", 1),
        ],
        start=1,
    ):
        sample.field.add(
            name=name, number=number, type=field_type, type_name=type_name, label=label
        )
    sample.field.add(
        name="maybe",
        number=20,
        type=_FIELD.TYPE_DOUBLE,
        label=1,
        proto3_optional=True,
        oneof_index=0,
    )

    files = descriptor_pb2.FileDescriptorSet()
    duration_pb2.DESCRIPTOR.CopyToProto(files.file.add())
    timestamp_pb2.DESCRIPTOR.CopyToProto(files.file.add())
    files.file.append(file)
    pool = DescriptorPool()
    for each in files.file:
        pool.Add(each)
    message_class = message_factory.GetMessageClass(
        pool.FindMessageTypeByName("test.Sample")
    )
    return files.SerializeToString(), message_class


def _protobuf_topic(messages: list[dict], topic: str = "/pb") -> tuple:
    """Lay out `test.Sample` messages as a topic for `_write_encoded`."""

    schema, message_class = _sample_schema()
    data = [message_class(**message).SerializeToString() for message in messages]
    return topic, "protobuf", "test.Sample", "protobuf", schema, data


def _json_topic(
    messages: Sequence[object],
    topic: str = "/json",
    schema_name: str = "test.Json",
    schema: object = None,
) -> tuple:
    """Lay out JSON messages as a topic for `_write_encoded`; bytes go in as given.

    The schema says only that a message is an object, unless one is given.
    """

    data = [
        message if isinstance(message, bytes) else json.dumps(message).encode()
        for message in messages
    ]
    text = json.dumps(schema or {"type": "object"}).encode()
    return topic, "json", schema_name, "jsonschema", text, data


def _write_encoded(path, topics: list[tuple]) -> None:
    """Write an MCAP file from raw topics, each topic's messages 10 ms apart.

    Parameters
    ----------
    path : Path
        Where to write the file.
    topics : list of tuple
        Each topic as its name, message encoding, schema name, schema encoding,
        schema bytes and message bytes. The first message is logged at 2 s.
    """

    with path.open("wb") as handle:
        writer = McapWriter(handle, compression=CompressionType.NONE)
        writer.start()
        for topic, encoding, schema_name, schema_encoding, schema, data in topics:
            schema_id = writer.register_schema(schema_name, schema_encoding, schema)
            channel_id = writer.register_channel(
                topic=topic, message_encoding=encoding, schema_id=schema_id
            )
            for i, each in enumerate(data):
                log_time = 2_000_000_000 + i * 10_000_000
                writer.add_message(
                    channel_id=channel_id,
                    log_time=log_time,
                    publish_time=log_time,
                    data=each,
                )
        writer.finish()


def _sample(i: int) -> dict:
    """Build the `i`-th `test.Sample`, with every field but `maybe` set."""

    return {
        "timestamp": {"seconds": 5, "nanos": i * 20_000_000},
        "velocity": {"x": float(i), "y": 0.0},
        "position": [0.5 * i, 1.0],
        "count": i,
        "ok": True,
        "robot": "arm",
        "mode": 1,
        "modes": [1, 0],
        "blob": b"\x01\x02",
        "points": [{"x": 1.0}],
        "gains": {"p": 1.0},
        "sent": {"seconds": 5, "nanos": i},
        "elapsed": {"seconds": 1, "nanos": i},
    }


def _json_sample(i: int) -> dict:
    """Build the `i`-th JSON message, holding each kind of value."""

    return {
        "timestamp": {"sec": 5, "nsec": i * 20_000_000},
        "velocity": {"x": float(i), "y": 0},
        "position": [0.5 * i, None],
        "ok": True,
        "robot": "arm",
        "missing": None,
        "mixed": [1, "a"],
        "nulls": [None, None],
        "nested": [[1, 2], [3, 4]],
        "hands": [{"x": 1}],
        "empty": [],
        "sent": {"sec": 5, "nanosec": i},
    }


def _frame(stream: Stream) -> dict[str, list[float]]:
    """Read a stream's values by channel name."""

    assert isinstance(stream.payload, FramePayload)
    return stream.payload.frame.to_dict(as_series=False)


def test_a_protobuf_file_is_graded(tmp_path):
    """Verify numeric fields become typed channels, zeros included, and only those."""

    path = tmp_path / "pb.mcap"
    _write_encoded(path, [_protobuf_topic([_sample(i) for i in range(3)])])

    check_adapter(McapAdapter(), UPath(path), UPath(CSV_FIXTURE))
    [episode] = list(McapAdapter().episodes(UPath(path)))
    [stream] = episode.streams

    assert {c.name: c.source_dtype for c in stream.channels} == {
        "velocity.x": "float64",
        "velocity.y": "float64",
        "position_0": "float32",
        "position_1": "float32",
        "count": "uint64",
        "ok": "bool",
    }
    assert _frame(stream)["velocity.x"] == [0.0, 1.0, 2.0]
    assert _frame(stream)["velocity.y"] == [0.0, 0.0, 0.0]
    assert episode.labels == {"/pb.robot": "arm"}

    report = grade(path)
    assert report.unresolved == []
    assert [e.streams[0].source_field for e in report.episodes] == ["/pb"]


def test_a_json_file_is_graded(tmp_path):
    """Verify numbers and numeric arrays become channels, with `null` in one as NaN."""

    path = tmp_path / "json.mcap"
    _write_encoded(path, [_json_topic([_json_sample(i) for i in range(3)])])

    check_adapter(McapAdapter(), UPath(path), UPath(CSV_FIXTURE))
    [episode] = list(McapAdapter().episodes(UPath(path)))
    [stream] = episode.streams

    assert {c.name: c.source_dtype for c in stream.channels} == dict.fromkeys(
        ["velocity.x", "velocity.y", "position_0", "position_1", "ok"]
    )
    assert _frame(stream)["position_0"] == [0.0, 0.5, 1.0]
    assert all(math.isnan(value) for value in _frame(stream)["position_1"])
    assert episode.labels == {"/json.robot": "arm"}

    report = grade(path)
    assert report.unresolved == []
    assert [e.streams[0].source_field for e in report.episodes] == ["/json"]


def test_three_encodings_share_one_episode(tmp_path):
    """Verify ROS 2, protobuf and JSON topics in one file each give a stream."""

    path = tmp_path / "mixed.mcap"
    with path.open("wb") as handle:
        writer = Ros2Writer(handle, compression=CompressionType.NONE)
        topic, schema_name, msgdef, message = _JOINT_STATES
        schema = writer.register_msgdef(schema_name, msgdef)
        raw = writer._writer
        others = [
            _protobuf_topic([_sample(i) for i in range(3)]),
            _json_topic([_json_sample(i) for i in range(3)]),
        ]
        channel_ids = [
            raw.register_channel(
                topic=name,
                message_encoding=encoding,
                schema_id=raw.register_schema(type_name, schema_encoding, text),
            )
            for name, encoding, type_name, schema_encoding, text, _ in others
        ]
        for i in range(3):
            log_time = 2_000_000_000 + i * 10_000_000
            writer.write_message(
                topic=topic,
                schema=schema,
                message=message,
                log_time=log_time,
                publish_time=log_time,
            )
            for channel_id, other in zip(channel_ids, others, strict=True):
                raw.add_message(
                    channel_id=channel_id,
                    log_time=log_time,
                    publish_time=log_time,
                    data=other[-1][i],
                )
        writer.finish()

    [episode] = list(McapAdapter().episodes(UPath(path)))

    assert [s.source_field for s in episode.streams] == [
        "/joint_states",
        "/json",
        "/pb",
    ]
    assert all(stream.channels for stream in episode.streams)


@pytest.mark.parametrize(
    ("topic", "field"),
    [
        (_protobuf_topic([_sample(i) for i in range(3)]), "timestamp"),
        (_json_topic([_json_sample(i) for i in range(3)]), "timestamp"),
        (
            _json_topic(
                [
                    {
                        "header": {"stamp": {"sec": 5, "nanosec": i * 20_000_000}},
                        "value": i,
                    }
                    for i in range(3)
                ]
            ),
            "header.stamp",
        ),
    ],
    ids=["protobuf", "json", "json header"],
)
def test_a_message_timestamp_times_the_stream(tmp_path, topic, field):
    """Verify the stream follows the messages' own timestamp, not certified as capture.

    The messages are logged from 2 s, 10 ms apart, and stamped from 5 s, 20 ms apart.
    """

    path = tmp_path / "stamped.mcap"
    _write_encoded(path, [topic])

    stream, _ = _read_one(path)

    assert stream.timestamps.to_list() == pytest.approx([3.0, 3.02, 3.04])
    assert stream.clock_info is not None
    assert stream.clock_info.source_field == field
    assert stream.clock_info.origin is ClockOrigin.UNKNOWN
    assert stream.clock_info.origin_evidence is OriginEvidence.NONE


@pytest.mark.parametrize(
    "odd",
    [
        {"value": 1},
        {"timestamp": {"sec": 0, "nsec": 0}, "value": 1},
        {"header": {"stamp": {"sec": 5, "nsec": 1}}, "value": 1},
        {"timestamp": {"sec": 5.5, "nsec": 1}, "value": 1},
        {"timestamp": {"sec": 10**10, "nsec": 1}, "value": 1},
    ],
    ids=["missing", "zero", "another field", "not an integer", "over 64 bits"],
)
def test_one_message_without_the_timestamp_moves_the_topic_to_log_time(tmp_path, odd):
    """Verify a stream never mixes the messages' own timestamps with the log's."""

    path = tmp_path / "partly_stamped.mcap"
    stamped = {"timestamp": {"sec": 5, "nsec": 1}, "value": 0}
    _write_encoded(path, [_json_topic([stamped, odd, stamped])])

    stream, _ = _read_one(path)

    assert stream.clock_info is not None
    assert stream.clock_info.source_field == "log_time"
    assert stream.timestamps.to_list() == pytest.approx([0.0, 0.01, 0.02])


def test_a_bare_number_named_timestamp_is_a_channel(tmp_path):
    """Verify a timestamp that states no unit does not time the stream."""

    path = tmp_path / "bare.mcap"
    _write_encoded(path, [_json_topic([{"timestamp": 100 + i} for i in range(3)])])

    stream, _ = _read_one(path)

    assert [c.name for c in stream.channels] == ["timestamp"]
    assert stream.clock_info is not None
    assert stream.clock_info.source_field == "log_time"


def test_a_protobuf_field_set_in_every_message_is_kept(tmp_path):
    """Verify an optional field gives a channel only when every message sets it."""

    path = tmp_path / "optional.mcap"
    always = [{"maybe": 0.0, "count": i} for i in range(3)]
    _write_encoded(
        path,
        [
            _protobuf_topic(always, "/always"),
            _protobuf_topic([always[0], {"count": 1}, always[2]], "/sometimes"),
        ],
    )

    [episode] = list(McapAdapter().episodes(UPath(path)))

    assert {
        stream.source_field: [c.name for c in stream.channels]
        for stream in episode.streams
    } == {"/always": ["count", "ok", "maybe"], "/sometimes": ["count", "ok"]}


@pytest.mark.parametrize(
    "bad",
    [
        b"not json",
        b"[1, 2]",
        b'{"value": 1' + b"0" * 400 + b"}",
        b'{"\\ud800": 1}',
    ],
    ids=["invalid", "not an object", "too large for a float", "unencodable name"],
)
def test_an_unreadable_json_message_drops_only_its_topic(tmp_path, caplog, bad):
    """Verify one bad message leaves the file's other topics graded."""

    path = tmp_path / "bad.mcap"
    good = [{"value": i} for i in range(3)]
    _write_encoded(path, [_json_topic([bad, bad], "/bad"), _json_topic(good, "/good")])

    with caplog.at_level(logging.WARNING):
        stream, _ = _read_one(path)

    assert stream.source_field == "/good"
    [warning] = _warnings(caplog)
    assert "topic '/bad' could not be decoded" in warning


@pytest.mark.parametrize("encoding", ["protobuf", "json"])
def test_the_array_limit_holds_in_every_encoding(tmp_path, encoding):
    """Verify 256 values give a channel each, and 257 are left out and listed."""

    path = tmp_path / "arrays.mcap"
    lay_out = _protobuf_topic if encoding == "protobuf" else _json_topic
    _write_encoded(
        path,
        [
            lay_out([{"position": [1.0] * 256, "count": 1}] * 3, "/at"),
            lay_out([{"position": [1.0] * 257, "count": 1}] * 3, "/over"),
        ],
    )

    [episode] = list(McapAdapter().episodes(UPath(path)))
    names = {s.source_field: {c.name for c in s.channels} for s in episode.streams}

    assert {f"position_{i}" for i in range(256)} <= names["/at"]
    assert not any(name.startswith("position") for name in names["/over"])
    assert episode.long_arrays == [
        LongArray(feature="/over", field="position", length=257, limit=256)
    ]


@pytest.mark.parametrize(
    "schema_name",
    [
        "sensor_msgs/msg/Image",
        "sensor_msgs/msg/JointState",
        "trajectory_msgs/msg/JointTrajectory",
    ],
)
def test_a_ros2_type_name_brings_no_ros2_rule_to_json(tmp_path, schema_name):
    """Verify a JSON topic named after a ROS 2 type is read by its own fields."""

    path = tmp_path / "named.mcap"
    message = {
        "header": {"stamp": {"sec": 5, "nanosec": 1}},
        "name": ["a", "b"],
        "position": [1.0, 2.0],
        "height": 4,
    }
    _write_encoded(path, [_json_topic([message] * 3, schema_name=schema_name)])

    stream, _ = _read_one(path)

    assert stream.kind is Kind.SERIES
    assert [c.name for c in stream.channels] == ["position_0", "position_1", "height"]
    assert stream.clock_info is not None
    assert stream.clock_info.origin is ClockOrigin.UNKNOWN


def test_a_topic_mixing_encodings_is_dropped(tmp_path, caplog):
    """Verify two channels of one topic in different encodings drop that topic."""

    path = tmp_path / "shared.mcap"
    _write_encoded(
        path,
        [
            _protobuf_topic([_sample(0)], "/shared"),
            _json_topic([{"value": 1}], "/shared"),
            _json_topic([{"value": 1}], "/good"),
        ],
    )

    with caplog.at_level(logging.WARNING):
        stream, _ = _read_one(path)

    assert stream.source_field == "/good"
    [warning] = _warnings(caplog)
    assert "the topic mixes json and protobuf channels" in warning


def test_an_idle_channel_does_not_decide_how_its_topic_is_read(tmp_path):
    """Verify a topic is read in the encoding of the channel that has messages."""

    path = tmp_path / "idle.mcap"
    _write_encoded(
        path,
        [
            _protobuf_topic([_sample(i) for i in range(3)], "/shared"),
            _json_topic([], "/shared"),
        ],
    )

    stream, _ = _read_one(path)

    assert "velocity.x" in {c.name for c in stream.channels}


def test_each_tf_publisher_becomes_one_stream(tmp_path, caplog):
    """Verify the frame pairs one publisher sends together become one stream."""

    streams, warnings = _streams_of(_tf_bag(tmp_path, _TWO_PUBLISHERS), caplog)

    assert sorted(streams) == ["/tf:transforms.a->b", "/tf:transforms.c->d"]
    assert len(streams["/tf:transforms.a->b"].timestamps) == 4
    stream = streams["/tf:transforms.c->d"]
    assert len(stream.timestamps) == 3
    assert [c.name for c in stream.channels] == [
        f"transforms.{pair}.{leaf}"
        for pair in ("c->d", "e->f")
        for leaf in _TRANSFORM_LEAVES
    ]
    assert {c.source_dtype for c in stream.channels} == {"float64"}
    assert not any("flattened to nothing" in w for w in warnings)
    # Timed by the transforms' own stamps, with no claim of capture time.
    assert stream.native_timestamps is not None
    assert stream.native_timestamps.to_list() == [
        2_000_000_000 + i * 10_000_000 - 5_000_000 for i in (1, 3, 5)
    ]
    assert stream.clock_info is not None
    assert stream.clock_info.source_field == "transforms[].header.stamp"
    assert stream.clock_info.origin is ClockOrigin.UNKNOWN
    assert stream.clock_info.origin_evidence is OriginEvidence.NONE


@pytest.mark.parametrize(
    "stamps",
    [
        [(1_000_000_000 + i, 1_500_000_000 + i) for i in range(3)],
        [(0, 0), (1_000_000_001, 1_000_000_001), (1_000_000_002, 1_000_000_002)],
    ],
    ids=["differing", "zero"],
)
def test_tf_elements_with_differing_or_zero_stamps_fall_back_to_log_time(
    tmp_path, caplog, stamps
):
    """Verify a stream whose elements disagree on their stamp is timed by log_time."""

    messages = []
    for i, (first, second) in enumerate(stamps):
        log_time = 2_000_000_000 + i * 10_000_000
        transforms = [_transform("a", "b", first), _transform("c", "d", second)]
        messages.append((log_time, log_time, {"transforms": transforms}))
    path = tmp_path / "tf.mcap"
    _write_timed_bag(path, [("/tf", _TF, _TF_MSGDEF, messages)])

    streams, _ = _streams_of(path, caplog)

    clock_info = streams["/tf"].clock_info
    assert clock_info is not None
    assert clock_info.source_field == "log_time"


def test_a_pair_in_every_message_joins_the_topic_stream(tmp_path, caplog):
    """Verify one publisher's pairs in every message are the topic's own stream."""

    streams, _ = _streams_of(_tf_bag(tmp_path, [[("a", "b")]] * 6), caplog)

    assert sorted(streams) == ["/tf"]
    assert len(streams["/tf"].timestamps) == 6
    assert [c.name for c in streams["/tf"].channels] == [
        f"transforms.a->b.{leaf}" for leaf in _TRANSFORM_LEAVES
    ]
    clock_info = streams["/tf"].clock_info
    assert clock_info is not None
    assert clock_info.source_field == "transforms[].header.stamp"


def test_a_frequent_subset_is_a_publisher_of_its_own(tmp_path, caplog):
    """Verify a shape missing a pair is no damage when it is not rare.

    `a->b` alone is 1 message against 5 of `a->b` with `c->d`, 20%:
    over the 5% that marks a damaged message, so it is a group of its own,
    too short to give a stream.
    """

    pairs = [[("a", "b"), ("c", "d")]] * 5 + [[("a", "b")]]
    streams, warnings = _streams_of(_tf_bag(tmp_path, pairs), caplog)

    assert sorted(streams) == ["/tf:transforms.a->b"]
    assert len(streams["/tf:transforms.a->b"].timestamps) == 5
    assert len(streams["/tf:transforms.a->b"].channels) == 14
    assert any("1 element group(s) with fewer than 2 samples" in w for w in warnings)
    assert not any("missing an element" in w for w in warnings)


def test_a_dropped_pair_keeps_its_publisher_in_one_stream(tmp_path, caplog):
    """Verify a message missing one of its publisher's pairs is left out, counted."""

    full = [("w", "a"), ("a", "b"), ("b", "c")]
    pairs = [full] * 50 + [full[:2]] + [full] * 49
    path = _tf_bag(tmp_path, pairs)
    streams, warnings = _streams_of(path, caplog)

    assert sorted(streams) == ["/tf:transforms.a->b"]
    stream = streams["/tf:transforms.a->b"]
    assert len(stream.timestamps) == 99
    assert len(stream.channels) == 21
    assert (
        f"{UPath(path)}: topic '/tf' left out 1 message(s) missing an element their "
        "publisher sends in others"
    ) in warnings


def test_group_names_do_not_depend_on_message_order(tmp_path, caplog):
    """Verify a group is named after its smallest pair, whichever comes first."""

    forward = [[("c", "d"), ("a", "b")]] * 3 + [[("x", "y")]] * 3
    backward = [[("x", "y")]] * 3 + [[("a", "b"), ("c", "d")]] * 3

    first, _ = _streams_of(_tf_bag(tmp_path, forward, "forward"), caplog)
    second, _ = _streams_of(_tf_bag(tmp_path, backward, "backward"), caplog)

    assert (
        sorted(first)
        == sorted(second)
        == [
            "/tf:transforms.a->b",
            "/tf:transforms.x->y",
        ]
    )


def test_elements_named_by_a_parallel_array_become_channels(tmp_path, caplog):
    """Verify a DynamicJointState names each value by its joint and interface."""

    messages = []
    for i in range(3):
        log_time = 2_000_000_000 + i * 10_000_000
        message = {
            "header": {"stamp": _stamp(log_time), "frame_id": ""},
            "joint_names": ["j1", "j2"],
            # The writer reads a field by attribute before key, so a dict's
            # `values` method would stand in for the `values` field.
            "interface_values": [
                SimpleNamespace(
                    interface_names=["position", "velocity"], values=[0.1, 0.2]
                ),
                SimpleNamespace(
                    interface_names=["position", "velocity"], values=[0.3, 0.4]
                ),
            ],
        }
        messages.append((log_time, log_time, message))
    path = tmp_path / "dynamic.mcap"
    _write_timed_bag(
        path,
        [
            (
                "/dynamic_joint_states",
                "control_msgs/msg/DynamicJointState",
                _DYNAMIC_JOINT_STATE_MSGDEF,
                messages,
            )
        ],
    )

    streams, _ = _streams_of(path, caplog)

    stream = streams["/dynamic_joint_states"]
    assert [c.name for c in stream.channels] == [
        "interface_values.j1.position",
        "interface_values.j1.velocity",
        "interface_values.j2.position",
        "interface_values.j2.velocity",
    ]
    assert {c.source_dtype for c in stream.channels} == {"float64"}
    assert stream.clock_info is not None
    assert stream.clock_info.source_field == "header.stamp"


def test_numeric_arrays_sharing_one_name_list_keep_index_names(tmp_path, caplog):
    """Verify two arrays named by one string list don't overwrite each other."""

    msgdef = "\n".join(
        [
            "test_msgs/Robot[] robots",
            _SEPARATOR,
            "MSG: test_msgs/Robot",
            "string name",
            "string[] joint_names",
            "float64[] positions",
            "float64[] velocities",
        ]
    )
    robot = {
        "name": "r1",
        "joint_names": ["j1", "j2"],
        "positions": [1.0, 2.0],
        "velocities": [10.0, 20.0],
    }
    times = [2_000_000_000 + i * 10_000_000 for i in range(3)]
    path = tmp_path / "robots.mcap"
    _write_timed_bag(
        path,
        [
            (
                "/robots",
                "test_msgs/msg/Robots",
                msgdef,
                [(t, t, {"robots": [robot]}) for t in times],
            )
        ],
    )

    streams, _ = _streams_of(path, caplog)

    assert [c.name for c in streams["/robots"].channels] == [
        "robots.r1.positions_0",
        "robots.r1.positions_1",
        "robots.r1.velocities_0",
        "robots.r1.velocities_1",
    ]


def test_elements_named_by_their_own_name_field_become_channels(tmp_path, caplog):
    """Verify a rigid body is named by its name field, and blank markers left out."""

    messages = []
    for i in range(3):
        log_time = 2_000_000_000 + i * 10_000_000
        body = {
            "rigid_body_name": "91",
            "markers": [
                {
                    "id_type": 0,
                    "marker_index": index,
                    "marker_name": "",
                    "translation": {"x": 0.0, "y": 0.0, "z": 0.0},
                }
                for index in range(2)
            ],
            "pose": {
                "position": {"x": 1.0, "y": 2.0, "z": 3.0},
                "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
            },
        }
        message = {
            "header": {"stamp": _stamp(log_time), "frame_id": "world"},
            "frame_number": i,
            "rigidbodies": [body],
        }
        messages.append((log_time, log_time, message))
    path = tmp_path / "mocap.mcap"
    _write_timed_bag(
        path,
        [
            (
                "/mocap/rigid_bodies",
                "mocap4r2_msgs/msg/RigidBodies",
                _RIGID_BODIES_MSGDEF,
                messages,
            )
        ],
    )

    streams, warnings = _streams_of(path, caplog)

    channels = {c.name: c for c in streams["/mocap/rigid_bodies"].channels}
    assert list(channels) == [
        "frame_number",
        *(f"rigidbodies.91.pose.position.{axis}" for axis in "xyz"),
        *(f"rigidbodies.91.pose.orientation.{axis}" for axis in "xyzw"),
    ]
    assert channels["rigidbodies.91.pose.position.x"].source_dtype == "float64"
    assert (
        f"{UPath(path)}: topic '/mocap/rigid_bodies' field 'rigidbodies[].markers[]' "
        "repeats an element name or leaves one blank, leaving it out"
    ) in warnings


def test_an_id_or_label_field_does_not_name_elements(tmp_path, caplog):
    """Verify a MultiArray's labelled dimensions give no channels; its data does."""

    message = {
        "layout": {
            "dim": [{"label": "joints", "size": 2, "stride": 2}],
            "data_offset": 0,
        },
        "data": [0.5, 0.25],
    }
    path = tmp_path / "multi.mcap"
    _write_messages(
        path,
        "/cmd",
        "std_msgs/msg/Float64MultiArray",
        _MULTI_ARRAY_MSGDEF,
        [message] * 3,
    )

    streams, warnings = _streams_of(path, caplog)

    assert [c.name for c in streams["/cmd"].channels] == [
        "layout.data_offset",
        "data_0",
        "data_1",
    ]
    assert (
        f"{UPath(path)}: topic '/cmd' field 'layout.dim[]' is an array of messages "
        "without names, leaving it out"
    ) in warnings


def test_transient_element_names_leave_the_field_out(tmp_path, caplog):
    """Verify detections renamed as they come and go give no channels."""

    msgdef = "\n".join(
        [
            "test_msgs/Detection[] detections",
            _SEPARATOR,
            "MSG: test_msgs/Detection",
            "string object_name",
            "float64 score",
        ]
    )
    times = [2_000_000_000 + i * 10_000_000 for i in range(200)]
    messages = [
        (
            t,
            t,
            {
                "detections": [
                    {"object_name": f"obj{i // 3 + k}", "score": 0.5} for k in range(2)
                ]
            },
        )
        for i, t in enumerate(times)
    ]
    path = tmp_path / "detections.mcap"
    _write_timed_bag(
        path,
        _with_joint_states(
            [("/detections", "test_msgs/msg/Detections", msgdef, messages)]
        ),
    )

    streams, warnings = _streams_of(path, caplog)

    assert sorted(streams) == ["/joint_states"]
    assert (
        f"{UPath(path)}: topic '/detections' field 'detections[]' has 68 element "
        "names, present in a median 3% of its messages; leaving it out as transient"
    ) in warnings


def test_a_short_tf_clip_keeps_its_pairs(tmp_path, caplog):
    """Verify pairs that first appear late in a short clip are not called transient.

    Three of five publishers start after the first 6 of 30 messages,
    so their pairs span about 70% of the clip, the median for the topic.
    """

    publishers = [[(f"p{k}", f"c{k}{j}") for j in range(k + 1)] for k in range(5)]
    pairs = [publishers[i % 2] for i in range(6)]
    pairs += [publishers[i % 5] for i in range(24)]

    streams, warnings = _streams_of(_tf_bag(tmp_path, pairs), caplog)

    assert sorted(streams) == [f"/tf:transforms.p{k}->c{k}0" for k in range(5)]
    assert not any("transient" in w for w in warnings)


def test_too_many_groups_leave_the_element_fields_out(tmp_path, caplog):
    """Verify a topic of 17 publishers, over the cap of 16, gives no element stream."""

    pairs = [[(f"p{i % 17}", "c")] for i in range(34)]
    path = tmp_path / "tf.mcap"
    _write_timed_bag(
        path, _with_joint_states([("/tf", _TF, _TF_MSGDEF, _tf_messages(pairs))])
    )

    streams, warnings = _streams_of(path, caplog)

    assert sorted(streams) == ["/joint_states"]
    assert (
        f"{UPath(path)}: topic '/tf' has 17 element groups, over the limit of 16, "
        "leaving its element fields out"
    ) in warnings


def test_an_empty_array_first_does_not_change_the_rule(tmp_path, caplog):
    """Verify a first message with no transforms changes neither naming nor groups."""

    plain, _ = _streams_of(_tf_bag(tmp_path, _TWO_PUBLISHERS, "plain"), caplog)
    empty_first, _ = _streams_of(
        _tf_bag(tmp_path, [[]] + _TWO_PUBLISHERS, "empty"), caplog
    )

    assert sorted(empty_first) == sorted(plain)
    assert [len(s.timestamps) for s in empty_first.values()] == [
        len(s.timestamps) for s in plain.values()
    ]


def test_colliding_element_names_leave_the_field_out(tmp_path, caplog):
    """Verify elements whose names and fields spell one channel give none."""

    msgdef = "\n".join(
        [
            "test_msgs/Item[] entries",
            _SEPARATOR,
            "MSG: test_msgs/Item",
            "string name",
            "Inner b",
            "float64 c",
            _SEPARATOR,
            "MSG: test_msgs/Inner",
            "float64 c",
        ]
    )
    # Entry `a` gives `entries.a.b.c`, and so does entry `a.b`.
    items = [{"name": "a", "b": {"c": 1.0}, "c": 2.0}]
    items.append({"name": "a.b", "b": {"c": 3.0}, "c": 4.0})
    times = [2_000_000_000 + i * 10_000_000 for i in range(3)]
    path = tmp_path / "items.mcap"
    _write_timed_bag(
        path,
        _with_joint_states(
            [
                (
                    "/items",
                    "test_msgs/msg/Items",
                    msgdef,
                    [(t, t, {"entries": items}) for t in times],
                )
            ]
        ),
    )

    streams, warnings = _streams_of(path, caplog)

    assert sorted(streams) == ["/joint_states"]
    assert (
        f"{UPath(path)}: topic '/items' field 'entries[]' gives two elements the same "
        "channel name 'entries.a.b.c', leaving it out"
    ) in warnings


def test_a_topic_that_yields_nothing_warns(tmp_path, caplog):
    """Verify named elements holding no number leave a warning."""

    msgdef = "\n".join(
        [
            "test_msgs/Sensor[] sensors",
            _SEPARATOR,
            "MSG: test_msgs/Sensor",
            "string sensor_name",
            "string state",
        ]
    )
    sensors = [{"sensor_name": f"s{k}", "state": "ok"} for k in range(2)]
    times = [2_000_000_000 + i * 10_000_000 for i in range(3)]
    path = tmp_path / "states.mcap"
    _write_timed_bag(
        path,
        _with_joint_states(
            [
                (
                    "/states",
                    "test_msgs/msg/States",
                    msgdef,
                    [(t, t, {"sensors": sensors}) for t in times],
                )
            ]
        ),
    )

    streams, warnings = _streams_of(path, caplog)

    assert "/states" not in streams
    assert (
        f"{UPath(path)}: topic '/states' flattened to nothing, skipping"
    ) in warnings


@pytest.mark.parametrize("kind", ["uint8", "char"])
def test_named_byte_arrays_are_read_as_numbers(tmp_path, caplog, kind):
    """Verify a named `uint8[]` or `char[]`, read as bytes, gives a channel per value.

    The pressure sensors of a ROBOTIS hand send their readings this way,
    named by a `string[9]` beside them.
    """

    msgdef = "\n".join(
        [
            "test_msgs/Sensor[] sensors",
            _SEPARATOR,
            "MSG: test_msgs/Sensor",
            "string sensor_name",
            "string[3] pressure_names",
            f"{kind}[3] pressure_values",
        ]
    )
    sensors = [
        {
            "sensor_name": f"s{k}",
            "pressure_names": ["p1", "p2", "p3"],
            "pressure_values": bytes([10 * k, 10 * k + 1, 255]),
        }
        for k in range(2)
    ]
    times = [2_000_000_000 + i * 10_000_000 for i in range(3)]
    path = tmp_path / "pressures.mcap"
    _write_timed_bag(
        path,
        [
            (
                "/pressures",
                "test_msgs/msg/Pressures",
                msgdef,
                [(t, t, {"sensors": sensors}) for t in times],
            )
        ],
    )

    streams, _ = _streams_of(path, caplog)

    stream = streams["/pressures"]
    assert [c.name for c in stream.channels] == [
        f"sensors.s{k}.p{j}" for k in range(2) for j in (1, 2, 3)
    ]
    assert {c.source_dtype for c in stream.channels} == {kind}
    assert isinstance(stream.payload, FramePayload)
    assert stream.payload.frame.row(0) == (0.0, 1.0, 255.0, 10.0, 11.0, 255.0)


@pytest.mark.parametrize(
    ("msgdef", "message", "expected"),
    [
        ("int32 count\ngeometry_msgs/Pose[] poses", {"count": 2}, ["count"]),
        ("geometry_msgs/Pose[] poses", {}, None),
    ],
    ids=["beside-a-number", "alone"],
)
def test_an_unnamed_message_array_is_left_out_with_a_warning(
    tmp_path, caplog, msgdef, message, expected
):
    """Verify an array of messages without names is left out, and the rest kept."""

    pose = {
        "position": {"x": 1.0, "y": 0.0, "z": 0.0},
        "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
    }
    full = {**message, "poses": [pose, pose]}
    times = [2_000_000_000 + i * 10_000_000 for i in range(3)]
    messages = [(t, t, full) for t in times]
    path = tmp_path / "poses.mcap"
    _write_timed_bag(
        path,
        _with_joint_states(
            [("/poses", "test_msgs/msg/Poses", "\n".join([msgdef, *_POSE]), messages)]
        ),
    )

    streams, warnings = _streams_of(path, caplog)

    assert (
        f"{UPath(path)}: topic '/poses' field 'poses[]' is an array of messages "
        "without names, leaving it out"
    ) in warnings
    if expected is None:
        assert "/poses" not in streams
        assert any("'/poses' flattened to nothing" in w for w in warnings)
    else:
        assert [c.name for c in streams["/poses"].channels] == expected


@pytest.mark.parametrize("children", [("b", "b"), ("b", "")], ids=["repeated", "blank"])
def test_repeated_or_blank_element_names_leave_the_array_out(
    tmp_path, caplog, children
):
    """Verify one message with unusable names drops the array for the whole topic."""

    pairs = [[("a", "b"), ("a", "c")]] * 3 + [[("a", child) for child in children]]
    path = tmp_path / "tf.mcap"
    _write_timed_bag(
        path, _with_joint_states([("/tf", _TF, _TF_MSGDEF, _tf_messages(pairs))])
    )

    streams, warnings = _streams_of(path, caplog)

    assert sorted(streams) == ["/joint_states"]
    assert any("field 'transforms[]' repeats an element name" in w for w in warnings)


def test_unnamed_arrays_are_not_walked(tmp_path, caplog, monkeypatch):
    """Verify an unnamed array of 2,000 points costs no element reading."""

    read = []
    named = []

    def counting(item, long):
        read.append(item)
        return {}, None

    names = mcap_elements.TopicElements._names

    def counting_names(self, rule, node, items):
        named.append(rule.template)
        return names(self, rule, node, items)

    monkeypatch.setattr(mcap_adapter, "_ros2_leaves", counting)
    monkeypatch.setattr(mcap_elements.TopicElements, "_names", counting_names)
    msgdef = "\n".join(["uint32 count", "geometry_msgs/Point[] points", *_POINT])
    point = {"x": 1.0, "y": 2.0, "z": 3.0}
    times = [2_000_000_000 + i * 10_000_000 for i in range(3)]
    path = tmp_path / "cloud.mcap"
    _write_timed_bag(
        path,
        [
            (
                "/cloud",
                "test_msgs/msg/Cloud",
                msgdef,
                [(t, t, {"count": 2000, "points": [point] * 2000}) for t in times],
            )
        ],
    )

    streams, _ = _streams_of(path, caplog)

    assert [c.name for c in streams["/cloud"].channels] == ["count"]
    assert read == []
    assert named == []


def test_protobuf_frame_transforms_are_named_by_their_frames(tmp_path, caplog):
    """Verify a protobuf transform names itself from its parent and child frames."""

    schema, message_class = _frame_transforms_schema()
    data = [
        message_class(
            transforms=[
                {
                    "timestamp": {"seconds": 3, "nanos": i * 1000},
                    "parent_frame_id": "world",
                    "child_frame_id": child,
                    "translation": {"x": float(i), "y": 0.0, "z": 0.0},
                }
                for child in ("a", "b")
            ]
        ).SerializeToString()
        for i in range(3)
    ]
    path = tmp_path / "frames.mcap"
    _write_encoded(
        path,
        [("/frames", "protobuf", "test.FrameTransforms", "protobuf", schema, data)],
    )

    streams, _ = _streams_of(path, caplog)

    stream = streams["/frames"]
    assert [c.name for c in stream.channels] == [
        f"transforms.world->{child}.translation.{axis}"
        for child in ("a", "b")
        for axis in "xyz"
    ]
    assert {c.source_dtype for c in stream.channels} == {"float64"}
    assert stream.clock_info is not None
    assert stream.clock_info.source_field == "transforms[].timestamp"
    assert stream.native_timestamps is not None
    assert stream.native_timestamps.to_list() == [
        3_000_000_000 + i * 1000 for i in range(3)
    ]


def test_publishers_sharing_a_first_element_leave_the_field_out(tmp_path, caplog):
    """Verify two groups that would share a stream name give no element stream.

    `a->b` with `c->d` and `a->b` alone, 3 messages against 5, are both publishers,
    and both would be named after `a->b`.
    """

    pairs = [[("a", "b"), ("c", "d")], [("a", "b")]] * 3 + [
        [("a", "b"), ("c", "d")]
    ] * 2
    path = tmp_path / "tf.mcap"
    _write_timed_bag(
        path, _with_joint_states([("/tf", _TF, _TF_MSGDEF, _tf_messages(pairs))])
    )

    streams, warnings = _streams_of(path, caplog)

    assert sorted(streams) == ["/joint_states"]
    assert (
        f"{UPath(path)}: topic '/tf' has element groups that share their first "
        "element 'transforms.a->b', leaving its element fields out"
    ) in warnings


def test_static_pairs_sent_once_are_not_called_transient(tmp_path, caplog):
    """Verify one-shot publishers on `/tf_static` are skipped as one-sample groups."""

    pairs = [[("a", "b")], [("c", "d"), ("c", "e")], [("f", "g")]]
    path = tmp_path / "tf_static.mcap"
    _write_timed_bag(
        path,
        _with_joint_states([("/tf_static", _TF, _TF_MSGDEF, _tf_messages(pairs))]),
    )

    streams, warnings = _streams_of(path, caplog)

    assert sorted(streams) == ["/joint_states"]
    assert not any("transient" in w for w in warnings)
    assert (
        f"{UPath(path)}: topic '/tf_static' has 3 element group(s) with fewer than "
        "2 samples, skipping them"
    ) in warnings


@pytest.mark.parametrize(
    ("topic", "static"),
    [
        ("/tf_static", True),
        ("/a200_0812/tf_static", True),
        ("/tf", False),
        ("/tf_static_old", False),
    ],
)
@pytest.mark.parametrize(
    ("pairs", "suffixes"),
    [
        ([[("a", "b")]] * 3, [""]),
        (_TWO_PUBLISHERS, [":transforms.a->b", ":transforms.c->d"]),
    ],
    ids=["whole-topic", "element-groups"],
)
def test_a_static_transform_topic_is_known_by_its_name(
    tmp_path, caplog, topic, static, pairs, suffixes
):
    """Verify every stream of a `tf_static` topic is static, in any namespace."""

    path = tmp_path / "tf.mcap"
    _write_timed_bag(path, [(topic, _TF, _TF_MSGDEF, _tf_messages(pairs))])

    streams, _ = _streams_of(path, caplog)

    assert {name: s.is_static for name, s in streams.items()} == {
        f"{topic}{suffix}": static for suffix in suffixes
    }


def test_static_transforms_are_not_flagged_for_order_or_repeats(tmp_path, caplog):
    """Verify one backwards stamp and fixed values are flagged on `/tf` alone."""

    messages = _tf_messages([[("a", "b")]] * 20)
    # Message 10 is stamped before message 9.
    log_time, _, message = messages[10]
    message["transforms"][0]["header"]["stamp"] = _stamp(log_time - 20_000_000)

    flagged: dict[str, list[str]] = {}
    channels: dict[str, list[str]] = {}
    for topic in ("/tf", "/tf_static"):
        path = tmp_path / f"{topic[1:]}.mcap"
        _write_timed_bag(path, [(topic, _TF, _TF_MSGDEF, messages)])
        flagged[topic] = [
            f.metric_id.rpartition(".")[2]
            for f in grade(path).findings
            if (f.source_field or "").startswith(topic)
        ]
        streams, _ = _streams_of(path, caplog)
        channels[topic] = [c.name for c in streams[topic].channels]

    assert flagged["/tf"].count("monotonic_violations") == 1
    assert "flatline_pct" in flagged["/tf"]
    assert not {"monotonic_violations", "flatline_pct"} & set(flagged["/tf_static"])
    assert channels["/tf_static"] == channels["/tf"]


def test_a_long_array_in_an_element_is_left_out_and_listed(tmp_path, caplog):
    """Verify an element's 300-value array is listed, and its other numbers kept."""

    msgdef = "\n".join(
        [
            "test_msgs/Sensor[] sensors",
            _SEPARATOR,
            "MSG: test_msgs/Sensor",
            "string sensor_name",
            "float64 temperature",
            "float64[] readings",
        ]
    )
    sensors = [
        {"sensor_name": "s1", "temperature": 20.0, "readings": [0.5] * 300},
        {"sensor_name": "s2", "temperature": 21.0, "readings": [0.5] * 300},
    ]
    times = [2_000_000_000 + i * 10_000_000 for i in range(3)]
    path = tmp_path / "sensors.mcap"
    _write_timed_bag(
        path,
        [
            (
                "/sensors",
                "test_msgs/msg/Sensors",
                msgdef,
                [(t, t, {"sensors": sensors}) for t in times],
            )
        ],
    )

    with caplog.at_level(logging.WARNING):
        [episode] = list(McapAdapter().episodes(UPath(path)))

    [stream] = episode.streams
    assert [c.name for c in stream.channels] == [
        "sensors.s1.temperature",
        "sensors.s2.temperature",
    ]
    assert episode.long_arrays == [
        LongArray(feature="/sensors", field="sensors[].readings", length=300, limit=256)
    ]


def test_contract_on_a_tf_bag(tmp_path):
    """Verify the adapter holds every property `check_adapter` requires on a TF bag."""

    check_adapter(McapAdapter(), _tf_bag(tmp_path, _TWO_PUBLISHERS), [CSV_FIXTURE])


@pytest.mark.parametrize("kind", ["uint8", "byte", "char"])
def test_unnamed_byte_arrays_are_left_out(tmp_path, caplog, kind):
    """Verify a byte array with no names beside it, such as an id, gives no channel."""

    msgdef = f"{kind}[16] uuid\nfloat64 x"
    times = [2_000_000_000 + i * 10_000_000 for i in range(3)]
    path = tmp_path / "ids.mcap"
    _write_timed_bag(
        path,
        [
            (
                "/goal",
                "test_msgs/msg/Goal",
                msgdef,
                [(t, t, {"uuid": bytes(range(16)), "x": 1.0}) for t in times],
            )
        ],
    )

    streams, warnings = _streams_of(path, caplog)

    assert [c.name for c in streams["/goal"].channels] == ["x"]
    assert not any("over" in w and "values" in w for w in warnings)


def test_inner_names_never_overwrite_another_column(tmp_path, caplog):
    """Verify a value name that is also another field keeps the array's index names."""

    msgdef = "\n".join(
        [
            "test_msgs/Sensor[] sensors",
            _SEPARATOR,
            "MSG: test_msgs/Sensor",
            "string sensor_name",
            "float64 temperature",
            "string[2] value_names",
            "float64[2] values",
        ]
    )
    sensors = [
        SimpleNamespace(
            sensor_name="s0",
            temperature=20.0,
            value_names=["temperature", "p"],
            values=[1.0, 2.0],
        )
    ]
    times = [2_000_000_000 + i * 10_000_000 for i in range(3)]
    path = tmp_path / "sensors.mcap"
    _write_timed_bag(
        path,
        [
            (
                "/sensors",
                "test_msgs/msg/Sensors",
                msgdef,
                [(t, t, {"sensors": sensors}) for t in times],
            )
        ],
    )

    streams, _ = _streams_of(path, caplog)

    stream = streams["/sensors"]
    assert [c.name for c in stream.channels] == [
        "sensors.s0.temperature",
        "sensors.s0.values_0",
        "sensors.s0.values_1",
    ]
    assert isinstance(stream.payload, FramePayload)
    assert stream.payload.frame.row(0) == (20.0, 1.0, 2.0)


def test_multi_dof_trajectory_points_are_not_named_by_joints(tmp_path, caplog):
    """Verify a MultiDOFJointTrajectory's points stay unnamed, as samples in time."""

    msgdef = "\n".join(
        [
            "string[] joint_names",
            "test_msgs/Point[] points",
            _SEPARATOR,
            "MSG: test_msgs/Point",
            "float64 x",
        ]
    )
    times = [2_000_000_000 + i * 10_000_000 for i in range(3)]
    path = tmp_path / "multi_dof.mcap"
    _write_timed_bag(
        path,
        _with_joint_states(
            [
                (
                    "/setpoint",
                    "trajectory_msgs/msg/MultiDOFJointTrajectory",
                    msgdef,
                    [
                        (t, t, {"joint_names": ["base"], "points": [{"x": 1.0}]})
                        for t in times
                    ],
                )
            ]
        ),
    )

    streams, _ = _streams_of(path, caplog)

    assert not any(name.startswith("/setpoint") for name in streams)


def test_a_name_list_of_another_length_is_reported(tmp_path, caplog):
    """Verify names that don't match their array's length give their own warning."""

    messages = []
    for i in range(3):
        log_time = 2_000_000_000 + i * 10_000_000
        message = {
            "header": {"stamp": _stamp(log_time), "frame_id": ""},
            "joint_names": ["j1", "j2", "j3"],
            "interface_values": [
                SimpleNamespace(interface_names=["position"], values=[0.1]),
                SimpleNamespace(interface_names=["position"], values=[0.3]),
            ],
        }
        messages.append((log_time, log_time, message))
    path = tmp_path / "dynamic.mcap"
    _write_timed_bag(
        path,
        _with_joint_states(
            [
                (
                    "/dynamic_joint_states",
                    "control_msgs/msg/DynamicJointState",
                    _DYNAMIC_JOINT_STATE_MSGDEF,
                    messages,
                )
            ]
        ),
    )

    streams, warnings = _streams_of(path, caplog)

    assert "/dynamic_joint_states" not in streams
    assert (
        f"{UPath(path)}: topic '/dynamic_joint_states' field 'interface_values[]' "
        "has a different number of elements than the names beside it, leaving it out"
    ) in warnings
    assert not any("repeats an element name" in w for w in warnings)


_FRONT = "/camera/front"
_ENCODINGS = ["cdr", "protobuf", "json"]


def _png(pixels: numpy.ndarray) -> dict:
    """Lay out an image as the fields of a PNG compressed image."""

    return {"format": "png", "data": cv2.imencode(".png", pixels)[1].tobytes()}


def _write_foxglove(folder, encoding: str, messages: list[dict]) -> None:
    """Write `folder / "bag"` with a Foxglove image topic `_FRONT` for `_grade_bag`."""

    (folder / "bag").mkdir()
    write_foxglove_bag(folder / "bag" / "camera.mcap", encoding, messages, topic=_FRONT)


def _stream_of(report: Report, topic: str):
    """Return the one episode's stream of a topic."""

    [episode] = report.episodes
    [stream] = [s for s in episode.streams if s.source_field == topic]
    return stream


@pytest.mark.parametrize("encoding", _ENCODINGS)
@pytest.mark.parametrize(
    "lay_out",
    [_jpeg, _png, lambda frame: raw_image(frame, "rgb8")],
    ids=["jpeg", "png", "rgb8"],
)
def test_a_foxglove_camera_is_graded(tmp_path, encoding, lay_out):
    """Verify every frame of a Foxglove camera topic is decoded and checked."""

    _write_foxglove(tmp_path, encoding, [lay_out(f) for f in _moving_frames(60)])

    report = _grade_bag(tmp_path)
    camera = _stream_of(report, _FRONT)

    assert [c.source_field for c in report.cameras] == [_FRONT]
    assert camera.metrics["frames_readable"].value == 1.0
    assert camera.metrics["exposure_shift_pct"].evidence["n_frames"] == 60
    assert camera.metrics["sharpness_score"].value is not None


@pytest.mark.parametrize("encoding", _ENCODINGS)
def test_a_foxglove_image_has_no_channels_or_labels(tmp_path, encoding):
    """Verify an image's layout and format fields reach no channel and no label."""

    path = tmp_path / "camera.mcap"
    frame = raw_image(_moving_frames(1)[0], "rgb8")
    write_foxglove_bag(path, encoding, [frame] * 3, topic=_FRONT)

    [episode] = list(McapAdapter().episodes(UPath(path)))
    camera = next(s for s in episode.streams if s.source_field == _FRONT)

    assert camera.kind is Kind.IMAGE
    assert camera.channels == []
    assert not [label for label in episode.labels if label.startswith(_FRONT)]


@pytest.mark.parametrize("encoding", _ENCODINGS)
@pytest.mark.parametrize(("depth", "width"), [("16UC1", 2), ("32FC1", 4)])
def test_a_foxglove_depth_topic_is_not_camera_footage(tmp_path, encoding, depth, width):
    """Verify a Foxglove raw image in a depth encoding is typed as depth."""

    path = tmp_path / "depth.mcap"
    frame = raw_image(numpy.zeros((4, 4, width), dtype=numpy.uint8), depth)
    write_foxglove_bag(path, encoding, [frame] * 3, topic=_FRONT)

    [episode] = list(McapAdapter().episodes(UPath(path)))
    stream = next(s for s in episode.streams if s.source_field == _FRONT)

    assert stream.taxonomy_type == "extero.depth"
    assert not is_camera_footage(stream.kind.value, stream.taxonomy_type)


@pytest.mark.parametrize("encoding", _ENCODINGS)
def test_a_foxglove_compressed_depth_topic_is_not_camera_footage(tmp_path, encoding):
    """Verify a Foxglove `format` that starts with a depth encoding is depth."""

    path = tmp_path / "depth.mcap"
    empty = {"format": "16UC1; jpeg compressed mono8", "data": b""}
    write_foxglove_bag(path, encoding, [empty] * 3, topic=_FRONT)

    [episode] = list(McapAdapter().episodes(UPath(path)))
    stream = next(s for s in episode.streams if s.source_field == _FRONT)

    assert stream.taxonomy_type == "extero.depth"
    assert not is_camera_footage(stream.kind.value, stream.taxonomy_type)


@pytest.mark.parametrize("encoding", ["sensor_msgs", *_ENCODINGS])
@pytest.mark.parametrize(
    ("shape", "dtype", "is_depth"),
    [
        ((8, 8), numpy.uint16, True),
        ((8, 8), numpy.uint8, False),
        ((8, 8, 3), numpy.uint16, False),
    ],
    ids=["gray16", "gray8", "colour16"],
)
def test_a_16_bit_grayscale_png_is_depth(tmp_path, encoding, shape, dtype, is_depth):
    """Verify a compressed topic is depth when its PNG is 16-bit grayscale."""

    path = tmp_path / "images.mcap"
    frames = [_png(numpy.full(shape, 200, dtype=dtype))] * 3
    if encoding == "sensor_msgs":
        write_image_bag(path, _COMPRESSED, frames, topic=_FRONT)
    else:
        write_foxglove_bag(path, encoding, frames, topic=_FRONT)

    [episode] = list(McapAdapter().episodes(UPath(path)))
    stream = next(s for s in episode.streams if s.source_field == _FRONT)

    assert (stream.taxonomy_type == "extero.depth") is is_depth


@pytest.mark.parametrize("encoding", _ENCODINGS)
@pytest.mark.parametrize(
    ("message", "named"),
    [
        ({"format": "h264", "data": b"\x00\x00\x00\x01" + bytes(64)}, "h264"),
        (
            raw_image(numpy.zeros((8, 8, 1), dtype=numpy.uint8), "bayer_rggb8"),
            "bayer_rggb8",
        ),
    ],
    ids=["compressed", "raw"],
)
def test_an_unsupported_foxglove_image_is_named(tmp_path, encoding, message, named):
    """Verify an image Kalanos can't decode is named and the other topic is graded."""

    _write_foxglove(tmp_path, encoding, [message] * 60)

    report = _grade_bag(tmp_path)
    camera = _stream_of(report, _FRONT)

    assert _readable_findings(report) == []
    for metric in ("frames_readable", "sharpness_score"):
        assert camera.metrics[metric].status == MetricStatus.NOT_APPLICABLE
        assert named in camera.metrics[metric].evidence["reason"]
    assert len(_stream_of(report, "/joint_states").channels) == 3


def test_a_radar_mapping_takes_a_topic_out_of_the_camera_checks(tmp_path):
    """Verify a `mono8` topic is a camera until it is mapped as a radar image."""

    frames = [raw_image(f[..., :1], "mono8") for f in _moving_frames(60)]
    _write_foxglove(tmp_path, "protobuf", frames)

    unmapped = _grade_bag(tmp_path)
    mapped = _grade_bag(tmp_path, options=["--map", f"{_FRONT}=extero.radar"])
    radar = _stream_of(mapped, _FRONT)

    assert [c.source_field for c in unmapped.cameras] == [_FRONT]
    assert _stream_of(unmapped, _FRONT).metrics["frames_readable"].value == 1.0
    assert mapped.cameras == []
    assert radar.taxonomy_type == "extero.radar"
    assert radar.metrics["sharpness_score"].evidence["reason"] == (
        "the stream is a radar image, not camera footage"
    )


@pytest.mark.parametrize("encoding", _ENCODINGS)
def test_a_foxglove_image_is_timed_by_its_own_timestamp(tmp_path, encoding):
    """Verify `timestamp` times the topic, unless one message leaves it unset."""

    frames = [_png(_moving_frames(1)[0])] * 3
    clocks = {}
    for name, stamps in {
        "stamped": [5_000_000_001, 5_100_000_002, 5_200_000_003],
        "one_unset": [5_000_000_001, 0, 5_200_000_003],
    }.items():
        path = tmp_path / f"{name}.mcap"
        write_foxglove_bag(path, encoding, frames, topic=_FRONT, stamps_ns=stamps)
        [episode] = list(McapAdapter().episodes(UPath(path)))
        stream = next(s for s in episode.streams if s.source_field == _FRONT)
        assert stream.clock_info is not None and stream.native_timestamps is not None
        clocks[name] = (
            stream.clock_info.origin,
            stream.clock_info.source_field,
            stream.native_timestamps.to_list(),
        )

    assert clocks == {
        "stamped": (
            ClockOrigin.UNKNOWN,
            "timestamp",
            [5_000_000_001, 5_100_000_002, 5_200_000_003],
        ),
        "one_unset": (
            ClockOrigin.LOG,
            "log_time",
            [1_000_000_000, 1_033_333_333, 1_066_666_666],
        ),
    }


def test_json_base64_wrapped_over_lines_decodes(tmp_path):
    """Verify line breaks inside a JSON frame's base64 don't break the frame."""

    frames = [_jpeg(frame) for frame in _moving_frames(60)]
    wrapped = [
        {**f, "data": base64.encodebytes(f["data"]).decode().replace("\n", "\r\n")}
        for f in frames
    ]
    _write_foxglove(tmp_path, "json", wrapped)

    camera = _stream_of(_grade_bag(tmp_path), _FRONT)

    assert camera.metrics["frames_readable"].value == 1.0


@pytest.mark.parametrize("broken", ["not base64!", 7], ids=["text", "number"])
def test_a_json_frame_without_valid_base64_blocks_the_episode(tmp_path, broken):
    """Verify a declared JPEG whose JSON data can't be read is a broken frame."""

    frames = [_jpeg(frame) for frame in _moving_frames(60)]
    frames[30] = {"format": "jpeg", "data": broken}
    _write_foxglove(tmp_path, "json", frames)

    _assert_blocked_by_frame(_grade_bag(tmp_path), 30, topic=_FRONT)


@pytest.mark.parametrize(
    "schema_name", ["sensor_msgs/msg/CompressedImage", "foxglove_msgs/msg/RawImage"]
)
def test_an_image_type_without_its_fields_drops_its_topic(
    tmp_path, caplog, schema_name
):
    """Verify a custom schema reusing an image type's name costs only its topic."""

    path = tmp_path / "custom.mcap"
    _write_bag(
        path,
        [
            ("/odd", schema_name, "float64 value\n", {"value": 1.0}),
            _JOINT_STATES,
        ],
    )

    [episode] = list(McapAdapter().episodes(UPath(path)))

    assert [s.source_field for s in episode.streams] == ["/joint_states"]
    assert "topic '/odd' could not be decoded" in caplog.text


@pytest.mark.parametrize(
    ("n", "share"), [(100, 0.10), (600, 10 / 600)], ids=["10 s", "60 s"]
)
def test_missing_state_messages_go_to_review_with_their_times(tmp_path, n, share):
    """Verify a gap is located, and the topic that kept recording is named."""

    (tmp_path / "bag").mkdir()
    state = _joint_state_messages(n, 100_000_000, _swing)
    command = _joint_state_messages(n, 100_000_000, _swing)

    report, _ = _graded_topics(
        tmp_path,
        [
            _joint_topic("/joint_states", state[:40] + state[50:]),
            _joint_topic("/joint_commands", command),
        ],
    )

    [finding] = _gap_findings(report)
    evidence = finding.evidence
    assert finding.source_field == "/joint_states"
    assert finding.consequence == "review"
    assert _verdict(report) == "review"
    assert evidence["timestamp_field"] == "header.stamp"
    assert evidence["missing_samples"] == 10
    assert evidence["missing_share"] == pytest.approx(share)
    [gap] = evidence["gaps"]
    assert gap["gap_s"] == pytest.approx(1.1)
    assert gap["missing_from_s"] == pytest.approx(4.0)
    assert gap["missing_to_s"] == pytest.approx(4.9)
    assert evidence["recording_during_longest_gap"] == ["/joint_commands"]


@pytest.mark.parametrize("command_hz", [10, 20])
def test_a_bag_without_missing_messages_raises_no_gap(tmp_path, command_hz):
    (tmp_path / "bag").mkdir()

    report, streams = _graded_topics(
        tmp_path,
        [
            _joint_topic(
                "/joint_states", _joint_state_messages(100, 100_000_000, _swing)
            ),
            _joint_topic(
                "/joint_commands",
                _joint_state_messages(
                    10 * command_hz, 1_000_000_000 // command_hz, _swing
                ),
            ),
        ],
    )

    assert _gap_findings(report) == []
    assert all(s.metrics["sample_gaps"].value == 0 for s in streams.values())


def test_a_bag_declares_no_rate_to_compare_the_recorded_one_with(tmp_path):
    (tmp_path / "bag").mkdir()

    report, streams = _graded_topics(
        tmp_path,
        [
            _joint_topic(
                "/joint_states", _joint_state_messages(100, 100_000_000, _swing)
            )
        ],
    )

    result = streams["/joint_states"].metrics["recorded_hz"]
    assert result.value == pytest.approx(10)
    assert result.status is MetricStatus.REPORT_ONLY
    assert "target" not in result.evidence
    assert [f for f in report.findings if f.metric_id == "timing.recorded_hz"] == []
    assert _verdict(report) == "pass"


def test_a_log_timed_topic_is_checked_for_missing_messages(tmp_path):
    (tmp_path / "bag").mkdir()
    times = [2_000_000_000 + i * 100_000_000 for i in range(100)]

    report, streams = _graded_topics(tmp_path, [_twist_topic("/cmd_vel", times)])

    result = streams["/cmd_vel"].metrics["sample_gaps"]
    assert result.value == 0
    assert result.evidence["timestamp_field"] == "log_time"
    assert _gap_findings(report) == []


def test_the_time_between_two_plans_is_not_missing_samples(tmp_path):
    """Verify planned waypoints are not read as samples, whose pauses would be gaps."""

    (tmp_path / "bag").mkdir()
    plan = [_point(i * 100_000_000, _swing(i / 10)) for i in range(30)]
    _write_trajectory_bag(
        tmp_path / "bag" / "ep.mcap",
        [(start * 1_000_000_000, _trajectory(plan)) for start in (2, 10, 18)],
    )

    report = grade(tmp_path / "bag")

    [episode] = report.episodes
    [stream] = episode.streams
    result = stream.metrics["sample_gaps"]
    assert result.status is MetricStatus.NOT_APPLICABLE
    assert "planned" in result.evidence["reason"]
    assert _gap_findings(report) == []


def test_commands_of_one_point_each_are_checked_for_missing_messages(tmp_path):
    (tmp_path / "bag").mkdir()
    _write_trajectory_bag(
        tmp_path / "bag" / "ep.mcap",
        [
            (2_000_000_000 + i * 100_000_000, _trajectory([_point(0, _swing(i / 10))]))
            for i in range(100)
            if not 40 <= i < 50
        ],
    )

    [finding] = _gap_findings(grade(tmp_path / "bag"))

    assert finding.evidence["missing_samples"] == 10


def test_a_topic_without_a_steady_rate_leaves_the_verdict_alone(tmp_path):
    """Verify an event-driven topic is not applicable, and its episode unaffected."""

    steady = _twist_topic("/cmd_vel", [2_000_000_000 + i * 10**8 for i in range(100)])
    uneven = _twist_topic(
        "/events", [2_000_000_000 + i * i * 1_000_000 for i in range(100)]
    )
    for name in ("with", "without"):
        (tmp_path / name / "bag").mkdir(parents=True)

    mixed, streams = _graded_topics(tmp_path / "with", [steady, uneven])
    alone, _ = _graded_topics(tmp_path / "without", [steady])

    result = streams["/events"].metrics["sample_gaps"]
    assert result.status is MetricStatus.NOT_APPLICABLE
    assert "no steady sampling rate" in result.evidence["reason"]
    assert _verdict(mixed) == _verdict(alone) == "pass"


@pytest.mark.parametrize("steady", [True, False], ids=["steady log", "uneven log"])
def test_a_backwards_header_stamp_says_when_and_if_the_log_kept_time(tmp_path, steady):
    """Verify the step's times are given, with the state of the recorder's log times."""

    (tmp_path / "bag").mkdir()
    messages = _joint_state_messages(100, 100_000_000, _swing)
    log_time, publish_time, message = messages[40]
    stamp = _stamp(log_time - 400_000_000)
    messages[40] = (
        log_time,
        publish_time,
        {**message, "header": {**message["header"], "stamp": stamp}},
    )
    if not steady:
        messages = [
            (2_000_000_000 + i * i * 1_000_000, publish, message)
            for i, (_, publish, message) in enumerate(messages)
        ]

    report, streams = _graded_topics(
        tmp_path, [_joint_topic("/joint_states", messages)]
    )

    # Position, velocity and effort share one finding when the log clock is known.
    finding = next(
        f for f in report.findings if f.metric_id == "timing.monotonic_violations"
    )
    assert finding.source_field == "/joint_states"
    step = finding.evidence["first_backwards"]
    assert step["row"] == 40
    assert step["previous_time_s"] == pytest.approx(3.9)
    assert step["time_s"] == pytest.approx(3.6)
    assert step["step_s"] == pytest.approx(-0.3)
    assert step["recorder_log_regular"] is steady
    assert streams["/joint_states"].clock_info.recorder_regular is steady


def test_a_log_timed_topic_has_no_separate_recorder_clock(tmp_path):
    (tmp_path / "bag").mkdir()
    times = [2_000_000_000 + i * 100_000_000 for i in range(20)]
    times[10] -= 400_000_000

    _, streams = _graded_topics(tmp_path, [_twist_topic("/cmd_vel", times)])

    stream = streams["/cmd_vel"]
    assert stream.clock_info.recorder_regular is None
    step = stream.metrics["monotonic_violations"].evidence["first_backwards"]
    assert step["recorder_log_regular"] is None


def test_a_recorder_log_that_steps_back_is_not_regular():
    logs = [i * 100 for i in range(100)]

    assert mcap_adapter._recorder_regular(False, logs) is True
    assert mcap_adapter._recorder_regular(False, [*logs, 50]) is False
    assert mcap_adapter._recorder_regular(True, logs) is None
    assert mcap_adapter._recorder_regular(False, [0]) is None


def test_json_elements_with_names_become_channels(tmp_path, caplog):
    """Verify a hand's joints give their numbers under each joint's name."""

    def joint(name: str, i: int) -> dict:
        return {
            "name": name,
            "confidence": 0.5 + i,
            "pose": {
                "position": [1.0 * i, 2.0, 3.0],
                "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
            },
        }

    messages = [
        {"seq": i, "joints": [joint("wrist", i), joint("thumb", 10 + i)]}
        for i in range(3)
    ]
    schema = _object(seq={"type": "integer"}, joints=_array(_JSON_JOINT))

    streams, warnings = _json_streams(tmp_path / "h.mcap", caplog, messages, schema)

    fields = [
        "confidence",
        *(f"pose.position_{i}" for i in range(3)),
        *(f"pose.orientation.{axis}" for axis in "xyzw"),
    ]
    frame = _frame(streams["/json"])
    assert set(frame) == {
        "seq",
        *(f"joints.{name}.{field}" for name in ("wrist", "thumb") for field in fields),
    }
    assert frame["joints.wrist.pose.position_0"] == [0.0, 1.0, 2.0]
    assert frame["joints.thumb.confidence"] == [10.5, 11.5, 12.5]
    assert warnings == []

    # A place in space is not a joint angle.
    bound = resolve_stream(streams["/json"], dictionary=load_default_dictionary())
    types = {c.binding.taxonomy_type for c in bound.channels if c.binding is not None}
    assert types == {"unmapped./json"}


def test_each_json_publisher_becomes_one_stream(tmp_path, caplog):
    """Verify status names that alternate split the topic, each on its own stamps."""

    names = ("Sensors", "Steering Angle")
    messages = [
        {
            "header": {"stamp": {"sec": 5, "nsec": i * 1000}},
            "status": [
                {
                    "level": i,
                    "name": names[i % 2],
                    "values": [{"key": "brake", "value": "0.1"}],
                }
            ],
        }
        for i in range(6)
    ]
    schema = _object(
        header=_object(stamp=_JSON_STAMP),
        status=_array(
            _object(
                level={"type": "integer"},
                name=_STRING,
                values=_array(_object(key=_STRING, value=_STRING)),
            )
        ),
    )

    streams, warnings = _json_streams(tmp_path / "d.mcap", caplog, messages, schema)

    assert set(streams) == {f"/json:status.{name}" for name in names}
    steering = streams["/json:status.Steering Angle"]
    assert _frame(steering) == {"status.Steering Angle.level": [1.0, 3.0, 5.0]}
    assert steering.native_timestamps is not None
    assert steering.native_timestamps.to_list() == [
        5_000_000_000 + i * 1000 for i in (1, 3, 5)
    ]
    assert warnings == []


def test_json_elements_without_names_are_left_out_with_a_warning(tmp_path, caplog):
    """Verify only an array that holds numbers is worth a warning."""

    messages = [
        {"seq": i, "poses": [{"x": 1.0}], "notes": [{"text": "a"}]} for i in range(3)
    ]
    schema = _object(
        seq=_NUMBER,
        poses=_array(_object(x=_NUMBER)),
        notes=_array(_object(text=_STRING)),
    )

    streams, warnings = _json_streams(tmp_path / "u.mcap", caplog, messages, schema)

    assert set(_frame(streams["/json"])) == {"seq"}
    [warning] = warnings
    assert "field 'poses[]' is an array of messages without names" in warning


def test_json_elements_are_named_by_frames_or_by_a_list_beside_them(tmp_path, caplog):
    """Verify the frame pair and parallel list rules read JSON messages."""

    transform = {"header": {"frame_id": "odom"}, "child_frame_id": "base", "x": 1.0}
    messages = [
        {
            "transforms": [transform],
            "arm": {"ids": ["a", "b"], "motors": [{"amps": 1.0}, {"amps": 2.0}]},
            "sensors": [{"name": "s", "keys": ["p", "q"], "values": [3.0, 4.0]}],
        }
    ] * 3
    schema = _object(
        transforms=_array(
            _object(header=_object(frame_id=_STRING), child_frame_id=_STRING, x=_NUMBER)
        ),
        arm=_object(ids=_array(_STRING), motors=_array(_object(amps=_NUMBER))),
        sensors=_array(
            _object(name=_STRING, keys=_array(_STRING), values=_array(_NUMBER))
        ),
    )

    streams, warnings = _json_streams(tmp_path / "n.mcap", caplog, messages, schema)

    assert {name: values[0] for name, values in _frame(streams["/json"]).items()} == {
        "transforms.odom->base.x": 1.0,
        "arm.motors.a.amps": 1.0,
        "arm.motors.b.amps": 2.0,
        "sensors.s.p": 3.0,
        "sensors.s.q": 4.0,
    }
    assert warnings == []


@pytest.mark.parametrize(
    ("held", "expected"),
    [
        ({}, None),
        ({"joints": None}, None),
        ({"joints": {"name": "a"}}, None),
        ({"joints": "wrist"}, None),
        ({"joints": ["wrist"]}, "leaves one blank"),
        ({"joints": [{"confidence": 1.0}]}, "leaves one blank"),
        ({"joints": [{"name": 7, "confidence": 1.0}]}, "leaves one blank"),
        ({"joints": [{"name": "\ud800", "confidence": 1.0}]}, "leaves one blank"),
        ({"hand": 3, "joints": []}, None),
    ],
    ids=[
        "missing",
        "null",
        "object",
        "string",
        "bare-item",
        "no-name",
        "numeric-name",
        "half-surrogate",
        "path-through-a-number",
    ],
)
def test_json_that_contradicts_its_schema_keeps_its_other_channels(
    tmp_path, caplog, held, expected
):
    """Verify an array that isn't what the schema says costs only that array."""

    schema = _object(
        seq=_NUMBER,
        joints=_array(_JSON_JOINT),
        hand=_object(joints=_array(_JSON_JOINT)),
    )
    messages = [{"seq": i, **held} for i in range(3)]

    streams, warnings = _json_streams(tmp_path / "c.mcap", caplog, messages, schema)

    assert _frame(streams["/json"])["seq"] == [0.0, 1.0, 2.0]
    assert not any("joints" in name for name in _frame(streams["/json"]))
    if expected is None:
        assert warnings == []
    else:
        assert any(expected in warning for warning in warnings)


@pytest.mark.parametrize(
    "schema",
    [b"not json", b"", b"[]", b"true", b'{"properties": {"hands": {"type": "array"}}}'],
)
def test_a_json_schema_that_describes_no_element_changes_nothing(
    tmp_path, caplog, schema
):
    """Verify a schema that can't name elements leaves the topic's own channels."""

    path = tmp_path / "s.mcap"
    data = [json.dumps(_json_sample(i)).encode() for i in range(3)]
    _write_encoded(path, [("/json", "json", "test.Json", "jsonschema", schema, data)])

    streams, warnings = _streams_of(path, caplog)

    assert set(_frame(streams["/json"])) == {
        "velocity.x",
        "velocity.y",
        "position_0",
        "position_1",
        "ok",
    }
    assert warnings == []


@pytest.mark.parametrize(
    ("node", "expected"),
    [
        ({"$ref": "#/$defs/Joint"}, ("message", False)),
        ({"$ref": "#/$defs/a~1b%20c"}, ("number", False)),
        ({"$ref": "#/$defs/Maybe/anyOf/1"}, ("message", False)),
        ({"$ref": "#/$defs/Maybe/anyOf/2"}, ("other", False)),
        ({"$ref": "#/$defs/Loop"}, ("other", False)),
        ({"$ref": "#/$defs/Missing"}, ("other", False)),
        ({"$ref": "https://example.com/joint.json"}, ("other", False)),
        ({"type": ["number", "null"]}, ("number", False)),
        ({"type": ["number", "string"]}, ("other", False)),
        ({"anyOf": [{"$ref": "#/$defs/Joint"}, {"type": "null"}]}, ("message", False)),
        ({"oneOf": [_NUMBER, _STRING]}, ("other", False)),
        ({"allOf": [{"$ref": "#/$defs/Joint"}]}, ("message", False)),
        (_array({"$ref": "#/$defs/Joint"}), ("message", True)),
        ({"items": _NUMBER}, ("number", True)),
        (_array(_array(_NUMBER)), ("other", True)),
        (_array([_NUMBER, _NUMBER]), ("other", True)),
        ({"type": "array"}, ("other", True)),
        (_JSON_STAMP, ("other", False)),
        ({"type": "object"}, ("other", False)),
        (True, ("other", False)),
    ],
)
def test_a_json_schema_field_is_read_as_one_kind(node, expected):
    """Verify references, nullables and nesting each resolve to one kind of field."""

    schema = {
        **_object(field=node),
        "$defs": {
            "Joint": _JSON_JOINT,
            "a/b c": _NUMBER,
            "Loop": {"$ref": "#/$defs/Loop"},
            "Maybe": {"anyOf": [{"type": "null"}, _JSON_JOINT]},
        },
    }

    root, types = json_schema(json.dumps(schema))

    [field] = types[root]
    assert (field.kind, field.array) == expected


def test_a_json_type_that_holds_itself_is_described_once():
    """Verify a recursive schema ends, whether it names itself or the root."""

    link = _object(
        name=_STRING,
        mass=_NUMBER,
        children=_array({"$ref": "#/$defs/Link"}),
        tree={"$ref": "#"},
    )
    schema = {"$ref": "#/$defs/Link", "$defs": {"Link": link}}

    root, types = json_schema(json.dumps(schema))

    assert root == "#/$defs/Link"
    assert [field.type_key for field in types[root]] == [None, None, root, root]
    assert len(types) == 1
    assert mcap_elements.element_rules(root, types) == []
