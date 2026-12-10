"""Verifies the MCAP adapter: one stream per topic on its own clock, the
message-type-then-topic-name taxonomy lookup, the blob-payload path for an
image topic, that an undecodable channel is skipped rather than fatal,
and that topics ROS 2 writes for itself are left out.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# External
import pytest
from mcap.reader import SeekingReader, make_reader
from mcap.writer import CompressionType
from mcap.writer import Writer as McapWriter
from mcap_ros2.writer import Writer as Ros2Writer
from upath import UPath

# Internal
from kalanos.analysis.adapters.mcap import McapAdapter, _field_dtypes
from kalanos.analysis.models.adapters import AdapterRefusal
from kalanos.analysis.models.domain import Clock, Kind, Stream
from kalanos.analysis.reporting.card import render_terminal
from kalanos.api import grade
from kalanos.testing import check_adapter

# Local
from helpers import CSV_FIXTURE, MCAP_FIXTURE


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
_COMPRESSED_IMAGE_MSGDEF = "\n".join(
    ["std_msgs/Header header", "string format", "uint8[] data", *_HEADER, *_TIME]
)

_STAMP = {"sec": 1, "nanosec": 0}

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


# ░█▀▀░█░░░█▀█░█▀▀░█▀▀░█▀▀░█▀▀
# ░█░░░█░░░█▀█░▀▀█░▀▀█░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░▀▀▀░▀▀▀░▀▀▀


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


def test_a_header_stamped_topic_does_not_imply_capture_origin():
    """A populated header stamp does not certify capture timing."""

    streams = _episode_streams()

    assert streams["/joint_states"].clock is Clock.UNKNOWN
    clock_info = streams["/joint_states"].clock_info
    assert clock_info is not None
    assert not clock_info.certifies_acquisition
    assert streams["/cmd_vel"].clock is Clock.LOG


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


def test_an_image_topic_carries_timestamps_and_no_payload():
    """Verify the image topic is a real Stream with timestamps but no channels.

    Its taxonomy type is `unmapped.*`, since no message-type or topic-name
    alias claims it — proving the fallback lands it in the report rather
    than dropping it.
    """

    stream = _episode_streams()["/camera/wrist/image_raw"]

    assert stream.kind is Kind.IMAGE
    assert stream.payload is None
    assert stream.channels == []
    assert len(stream.timestamps) == 2
    assert stream.taxonomy_type.startswith("unmapped.")


def test_a_joint_state_topic_keeps_velocity_and_effort():
    """Verify all three JointState quantities become channels, and `name` does not."""

    channels = [c.name for c in _episode_streams()["/joint_states"].channels]

    assert channels == [
        "position_0",
        "position_1",
        "velocity_0",
        "velocity_1",
        "effort_0",
        "effort_1",
    ]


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


def test_a_non_ros2_channel_is_skipped_and_the_rest_still_read(tmp_path):
    """Verify a channel no factory can decode is skipped rather than fatal."""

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
            "my/JsonThing", "jsonschema", b'{"type": "object"}'
        )
        raw_channel_id = writer._writer.register_channel(
            topic="/diagnostics", message_encoding="json", schema_id=raw_schema_id
        )
        writer._writer.add_message(
            channel_id=raw_channel_id,
            log_time=1_000_000_000,
            publish_time=1_000_000_000,
            sequence=0,
            data=b'{"ok": true}',
        )
        writer.finish()

    [episode] = list(McapAdapter().episodes(UPath(path)))

    assert [s.source_field for s in episode.streams] == ["/cmd_vel"]


def test_a_file_with_no_readable_channel_is_refused(tmp_path):
    """Verify a file holding only an undecodable channel is refused, not misread."""

    path = tmp_path / "undecodable.mcap"
    with path.open("wb") as handle:
        writer = McapWriter(handle, compression=CompressionType.NONE)
        writer.start()
        schema_id = writer.register_schema(
            "my/JsonThing", "jsonschema", b'{"type": "object"}'
        )
        channel_id = writer.register_channel(
            topic="/diagnostics", message_encoding="json", schema_id=schema_id
        )
        writer.add_message(
            channel_id=channel_id, log_time=0, publish_time=0, sequence=0, data=b"{}"
        )
        writer.finish()

    with pytest.raises(AdapterRefusal):
        list(McapAdapter().episodes(UPath(path)))


def test_describe_does_not_decode_a_message(monkeypatch):
    """Verify describe() never decodes a message, only reads the summary tables."""

    monkeypatch.setattr(
        SeekingReader,
        "iter_decoded_messages",
        lambda self, *args, **kwargs: pytest.fail(
            "iter_decoded_messages was called by describe()"
        ),
    )

    info = McapAdapter().describe(MCAP_FIXTURE)

    assert info.episode_count == 1


def test_channels_carry_the_message_field_types():
    """Verify each channel carries the ROS type of the field it was flattened from."""

    streams = _episode_streams()

    assert {c.source_dtype for c in streams["/cmd_vel"].channels} == {"float64"}
    position = next(
        c for c in streams["/joint_states"].channels if c.name == "position_0"
    )
    assert position.source_dtype == "float64"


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
                _COMPRESSED_IMAGE_MSGDEF,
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


def test_a_bag_where_nothing_yields_a_stream_keeps_the_plain_reason(tmp_path):
    """Verify a bag with no system topic keeps the plain refusal reason."""

    path = tmp_path / "strings.mcap"
    _write_bag(
        path, [("/topic", "std_msgs/msg/String", "string data\n", {"data": "hi"})]
    )

    with pytest.raises(AdapterRefusal) as refusal:
        list(McapAdapter().episodes(UPath(path)))

    assert refusal.value.reason == "no topic yielded a stream"
