"""MCAP: a container for timestamped messages from many topics, in one file.

Specification: https://mcap.dev/spec
Each file is read as one episode, and each topic as one stream.
Messages are read in three encodings: ROS 2 CDR, protobuf, and JSON with a schema.
Topics ROS 2 writes for itself (logs, parameter events, clock, splits) are left out.
ROS 2 and Foxglove image topics carry their frames lazily,
decoded only when a camera check reads them.
An array of messages whose elements the schema names, such as a TFMessage's transforms,
gives channels named after each element;
the elements each publisher sends together form one stream `<topic>:<array>.<element>`.
A numeric array gives one channel per value up to 256 values.
A longer one is left out and listed in `Episode.long_arrays`,
unless the message names a joint for each value.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import itertools
import logging
import re
import statistics
from collections import defaultdict
from collections.abc import Callable, Collection, Iterator, Sequence
from functools import partial
from typing import Any, NamedTuple

# External
import polars as pl
from upath import UPath

# Internal
from kalanos.analysis.adapters.mcap.elements import (
    ElementGroup,
    ElementLeaves,
    SchemaField,
    SchemaTypes,
    TopicElements,
    element_rules,
)
from kalanos.analysis.adapters.mcap.images import (
    CDR,
    COMPRESSED_IMAGE,
    FOXGLOVE_ROS2_TYPES,
    IMAGE,
    IMAGE_TYPES,
    JSON,
    PROTOBUF,
    BagImagePayload,
    is_depth,
    json_image,
)
from kalanos.analysis.adapters.mcap.messages import (
    MessageFields,
    json_fields,
    json_message,
    json_schema,
    protobuf_dtypes,
    protobuf_fields,
    protobuf_schema,
)
from kalanos.analysis.adapters.registry import adapter
from kalanos.analysis.entry_points import MissingDependency
from kalanos.analysis.inference.labels import constant_label
from kalanos.analysis.inference.regularity import entity_split_gaps, regularity
from kalanos.analysis.inference.roles import roles
from kalanos.analysis.models.adapters import AdapterRefusal, DatasetInfo
from kalanos.analysis.models.dictionary import Dictionary
from kalanos.analysis.models.domain import (
    UNMAPPED_TAXONOMY_PREFIX,
    Channel,
    ClockInfo,
    ClockOrigin,
    Episode,
    FramePayload,
    Kind,
    LongArray,
    OriginEvidence,
    Stream,
    TimestampDtype,
)
from kalanos.assets.dictionary import load_default_dictionary


# Dependencies added by the mcap adapter
# Optional better error handling
try:
    from mcap.reader import make_reader
    from mcap.records import Schema
    from mcap.summary import Summary
    from mcap_protobuf.decoder import DecoderFactory as ProtobufDecoderFactory
    from mcap_ros2.decoder import DecoderFactory
except ImportError as exc:
    raise MissingDependency("kalanos", "mcap") from exc


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀▀░█░█░█▀▄░█▀█░▀█▀░▀█▀░█▀█░█▀█
# ░█░░░█░█░█░█░█▀▀░░█░░█░█░█░█░█▀▄░█▀█░░█░░░█░░█░█░█░█
# ░▀▀▀░▀▀▀░▀░▀░▀░░░▀▀▀░▀▀▀░▀▀▀░▀░▀░▀░▀░░▀░░▀▀▀░▀▀▀░▀░▀

logger = logging.getLogger(__name__)


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

# MCAP announces itself with a magic number, high confidence.
_MAGIC = b"\x89MCAP0\r\n"
_CONFIDENCE = 0.9

# Nanoseconds to the canonical second.
_NS_PER_S = 1_000_000_000

# Message types whose payload is a blob rather than a series of numbers.
# Their scalar fields — height, width, step — describe the blob, not a signal,
# so the stream carries timestamps and no channels at all.
_BLOB_KINDS = {
    "sensor_msgs/msg/Image": Kind.IMAGE,
    "sensor_msgs/msg/CompressedImage": Kind.IMAGE,
    "sensor_msgs/msg/PointCloud2": Kind.POINTS,
}

# A JointState holds three quantities, so one type for the whole topic can't name them.
# Position takes the topic's type, so a dictionary alias or `--map` retypes it.
_JOINT_STATE = "sensor_msgs/msg/JointState"
_JOINT_STATE_FIELDS: dict[str, str] = {
    "velocity": "proprio.joint_velocity",
    "effort": "proprio.joint_torque",
}

# Message types whose ROS 2 definition declares `header.stamp` the acquisition time.
# A JointState's stamp is its recording time too, but it counts only on a topic
# with one stable, usable `name` list: several publishers would interleave stamps.
_CAPTURE_STAMPED = frozenset({IMAGE, COMPRESSED_IMAGE, "sensor_msgs/msg/PointCloud2"})

# A JointTrajectory point holds up to four commanded quantities, typed by field.
# Positions take the topic's type, as a JointState's position does.
_JOINT_TRAJECTORY = "trajectory_msgs/msg/JointTrajectory"
# Its points are samples in time, though a `joint_names` list sits beside them.
_MULTI_DOF_TRAJECTORY = "trajectory_msgs/msg/MultiDOFJointTrajectory"
# Each point field's channel prefix, in a JointState's words:
# command tracking pairs a command with the state channel of the same name.
_TRAJECTORY_CHANNELS: dict[str, str] = {
    "positions": "position",
    "velocities": "velocity",
    "accelerations": "acceleration",
    "effort": "effort",
}
_TRAJECTORY_FIELDS: dict[str, str] = {
    "velocity": "action.joint_velocity_command",
    "acceleration": "action.joint_acceleration_command",
    "effort": "action.joint_torque_command",
}
# JointTrajectoryPoint declares all four arrays `float64[]`.
_TRAJECTORY_DTYPE = "float64"

# Each per-joint message type's joint names field, its position field,
# and its other fields' types.
_PER_JOINT_FIELDS: dict[str, tuple[str, str, dict[str, str]]] = {
    _JOINT_STATE: ("name", "position", _JOINT_STATE_FIELDS),
    _JOINT_TRAJECTORY: ("joint_names", "position", _TRAJECTORY_FIELDS),
}

# The most values an array without joint names may hold to give a channel per value.
# Each channel is graded on its own, which suits joints and small sensor pads.
# Laser scans and maps are longer, and grading each beam or cell
# exhausts memory and time.
_ARRAY_LIMIT = 256

# A depth image is recognised by its encoding, whatever the topic is called.
_DEPTH_TAXONOMY = "extero.depth"

# Topics ROS 2 writes for itself, not data from the robot.
# Matched on message type, since topic names can be remapped.
_SYSTEM_TYPES = frozenset(
    {
        "rcl_interfaces/Log",
        "rcl_interfaces/ParameterEvent",
        "rosgraph_msgs/Clock",
        "rosbag2_interfaces/WriteSplitEvent",
    }
)

# The name ROS 2 publishes static transforms under, with or without a namespace.
# The topic's durability isn't used, because many bags don't record it.
_STATIC_TOPIC = "tf_static"

# What a std_msgs/Header looks like once decoded. The stamp is the stream's clock,
# not one of its channels, so a field of this shape is consumed rather than flattened.
_HEADER_SLOTS = ("stamp", "frame_id")

# Each message encoding this adapter decodes, with the schema encoding it needs:
# - CDR is the wire format ROS 2 messages are serialized with,
#   and ros2msg the IDL dialect describing their layout;
# - a protobuf schema is the message's compiled descriptors;
# - a JSON message needs no schema to be parsed, and is read only when it has one.
_SCHEMA_ENCODINGS = {CDR: "ros2msg", PROTOBUF: "protobuf", JSON: "jsonschema"}

# The ros2msg primitive types a decoded message carries as a number or a bool.
_PRIMITIVES = frozenset(
    {"bool", "byte", "char", "float32", "float64"}
    | {f"{sign}int{bits}" for sign in ("", "u") for bits in (8, 16, 32, 64)}
)

# An array suffix on a ros2msg field type: `[]`, `[3]` or `[<=3]`.
_ARRAY_SUFFIX = re.compile(r"\[(<=)?\d*\]$")

# The line that opens each dependency block in a ros2msg schema's text.
_BLOCK_SEPARATOR = re.compile(r"^=+$")


# ░█▀▀░█░░░█▀█░█▀▀░█▀▀░█▀▀░█▀▀
# ░█░░░█░░░█▀█░▀▀█░▀▀█░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░▀▀▀░▀▀▀░▀▀▀


class _ReadableTopic(NamedTuple):
    """How to read one topic.

    Attributes
    ----------
    encoding : str
        The topic's message encoding, a key of `_SCHEMA_ENCODINGS`.
    schema_name : str
        The message type; a ROS 2 type is in its `pkg/msg/Name` spelling,
        whichever one the bag uses.
    schema_text : str
        A ROS 2 type's ros2msg text or a JSON topic's schema; empty for protobuf.
    """

    encoding: str
    schema_name: str
    schema_text: str

    @property
    def ros2_type(self) -> str:
        """The ROS 2 message type, or an empty string for another encoding.

        Rules keyed on a message type assume the fields ROS 2 defines for it,
        which a protobuf or JSON schema of the same name need not have.
        """

        return self.schema_name if self.encoding == CDR else ""

    @property
    def is_image(self) -> bool:
        """Whether each message of the topic is one image."""

        return self.schema_name in IMAGE_TYPES[self.encoding]


@adapter
class McapAdapter:
    """Reads one MCAP file as one episode, one stream per topic on its own clock."""

    name = "mcap"

    def __init__(self, *, dictionary: Dictionary | None = None) -> None:
        self._dictionary = dictionary

    def _resolve_dictionary(self) -> Dictionary:
        """Return the dictionary to resolve topic and message-type names against.

        Loads the packaged default lazily, on first use, so constructing this
        adapter during plugin discovery never reads the packaged YAML.
        """

        if self._dictionary is None:
            self._dictionary = load_default_dictionary()
        return self._dictionary

    def detect(self, path: UPath) -> float:
        """Bid on any file starting with the MCAP magic number.

        Deliberately does not check whether any channel is decodable:
        a ROS 1 MCAP is still an MCAP this adapter should claim
        and then refuse by name, rather than leave unclaimed.

        Returns
        -------
        float
            Confidence in `[0.0, 1.0]` that `path` is an MCAP file.
        """

        try:
            if path.is_dir():
                return 0.0
            with path.open("rb") as handle:
                return _CONFIDENCE if handle.read(len(_MAGIC)) == _MAGIC else 0.0
        except Exception:
            return 0.0

    def describe(self, path: UPath) -> DatasetInfo:
        """Report that the file holds one episode, without decoding a message.

        MCAP declares no nominal rate; anything derived from the message
        statistics would be inference, not a declared fact.

        Returns
        -------
        DatasetInfo
            The file's one episode, with no nominal rate or robot type.

        Raises
        ------
        AdapterRefusal
            If `path` cannot be opened as MCAP, has no summary section,
            or holds no channel this adapter can decode.
        """

        try:
            with path.open("rb") as handle:
                summary = make_reader(handle).get_summary()
                if summary is None:
                    raise AdapterRefusal(path, "no summary section found")
                if not _readable_channels(summary):
                    raise AdapterRefusal(path, _nothing_readable(summary))
                return DatasetInfo(
                    adapter=self.name,
                    path=path,
                    episode_count=1,
                    nominal_rate_hz=None,
                    robot_type=None,
                )
        except AdapterRefusal:
            raise
        except Exception as exc:
            raise AdapterRefusal(path, f"could not read {path}: {exc}") from exc

    def episodes(self, path: UPath, sample: int | None = None) -> Iterator[Episode]:
        """Yield the file's one episode, its streams built from readable data topics.

        ROS 2 system topics (logs, parameter events, clock, splits) are not decoded.
        Topics in an encoding this adapter can't decode are skipped with one warning.
        An array of more than 256 values without a joint name for each,
        in any message, gives no channel for the whole topic.
        The topic keeps its other channels and its timestamps.

        Parameters
        ----------
        path : UPath
            The file to read.
        sample : int or None
            When `0` or less, yields nothing; otherwise this still yields the
            file's one episode, since one MCAP file is always one episode.

        Yields
        ------
        Episode
            The file's one episode.

        Raises
        ------
        AdapterRefusal
            If the file could not be read, held no channel this adapter can decode,
            or no topic yielded a stream. A topic whose schema or messages fail to
            decode is skipped with a warning; when no topic yields a stream, the
            reason names those decoder errors, and any system topics that held
            messages.
        """

        if sample is not None and sample <= 0:
            return

        try:
            with path.open("rb") as handle:
                reader = make_reader(handle)
                factories = {
                    CDR: DecoderFactory(),
                    PROTOBUF: ProtobufDecoderFactory(),
                }
                summary = reader.get_summary()
                if summary is None:
                    raise AdapterRefusal(path, "no summary section found")

                readable = _readable_channels(summary)
                if not readable:
                    raise AdapterRefusal(path, _nothing_readable(summary))
                if summary.statistics is None:
                    raise AdapterRefusal(path, "no statistics section found")

                system = {
                    topic
                    for topic, how in readable.items()
                    if _type_key(how.schema_name) in _SYSTEM_TYPES
                }
                counts = summary.statistics.channel_message_counts
                skipped = sorted(
                    {
                        f"{topic} ({encoding})"
                        for channel_id, (topic, encoding) in _unreadable_encodings(
                            summary, readable
                        ).items()
                        if counts.get(channel_id, 0) > 0
                    }
                )
                if skipped:
                    logger.warning(
                        "%s: skipping topics in encodings this adapter does not "
                        "decode: %s",
                        path,
                        ", ".join(skipped),
                    )
                system_with_messages = sorted(
                    {
                        channel.topic
                        for channel in summary.channels.values()
                        if channel.topic in system and counts.get(channel.id, 0) > 0
                    }
                )

                dictionary = self._resolve_dictionary()
                origin_ns = summary.statistics.message_start_time

                header_ns_by_topic: dict[str, list[int | None]] = defaultdict(list)
                log_time_by_topic: dict[str, list[int]] = defaultdict(list)
                publish_time_by_topic: dict[str, list[int]] = defaultdict(list)
                rows_by_topic: dict[str, list[dict[str, float] | None]] = defaultdict(
                    list
                )
                # Each JointTrajectory topic's points, one list per message.
                trajectories_by_topic: dict[
                    str, list[list[tuple[int | None, dict[str, float]]]]
                ] = defaultdict(list)
                # Each topic's string fields as its first message holds them,
                # set to `None` once a later message differs or lacks the field.
                strings_by_topic: dict[str, dict[str, str | None]] = {}
                # Whether each image topic's first message is a depth map.
                depth_by_topic: dict[str, bool] = {}
                # Each JointState topic's `name` array, or JointTrajectory topic's
                # `joint_names`, as its first message holds it,
                # set to `None` once a later message differs.
                joint_names_by_topic: dict[str, tuple[str, ...] | None] = {}
                # Each topic's arrays left out for their length, to the longest seen.
                long_by_topic: dict[str, dict[str, int]] = defaultdict(dict)
                # The timestamp field of each topic timed by a field of its own
                # other than a ROS 2 header, from its first message.
                stamp_field_by_topic: dict[str, str | None] = {}
                # Each protobuf topic's field types.
                dtypes_by_topic: dict[str, dict[str, str]] = {}
                # Each topic's named elements, when its schema has arrays of messages;
                # `None` when it has none or isn't read for them.
                elements_by_topic: dict[str, TopicElements | None] = {}
                # Each channel's decoder, built from its schema on first use.
                decoders: dict[int, Callable[[bytes], Any]] = {}
                # Each topic whose schema or a message failed to decode, to the error.
                failed: dict[str, str] = {}

                for schema, channel, message in reader.iter_messages(
                    topics=[topic for topic in readable if topic not in system],
                    log_time_order=False,
                ):
                    topic = channel.topic
                    if topic in failed:
                        continue
                    how = readable[topic]
                    fields: MessageFields | None = None
                    row: dict[str, float] | None = None
                    stamp_ns: int | None = None
                    # Only the reading of a message is guarded: an error reading
                    # the file itself must still refuse it through the handler below.
                    try:
                        decoder = decoders.get(channel.id)
                        if decoder is None:
                            decoder = _decoder_for(
                                how.encoding,
                                channel.message_encoding,
                                schema,
                                factories,
                            )
                            decoders[channel.id] = decoder
                        decoded = decoder(message.data)
                        if how.is_image and topic not in depth_by_topic:
                            depth_by_topic[topic] = is_depth(
                                how.schema_name,
                                json_image(message.data)
                                if how.encoding == JSON
                                else decoded,
                            )
                        if topic not in elements_by_topic:
                            elements_by_topic[topic] = _topic_elements(how, decoded)
                        if (elements := elements_by_topic[topic]) is not None:
                            elements.add(decoded)
                        if how.encoding == PROTOBUF:
                            fields = protobuf_fields(decoded)
                            if topic not in dtypes_by_topic:
                                dtypes_by_topic[topic] = protobuf_dtypes(
                                    decoded.DESCRIPTOR
                                )
                        elif how.encoding == JSON:
                            fields = json_fields(decoded)
                        elif how.schema_name in FOXGLOVE_ROS2_TYPES:
                            stamp_ns = _foxglove_stamp_ns(decoded)
                        if fields is not None and not how.is_image:
                            row = _fields_row(fields, long=long_by_topic[topic])
                    except Exception as exc:
                        failed[topic] = _decode_error(exc)
                        continue
                    log_time_by_topic[topic].append(message.log_time)
                    publish_time_by_topic[topic].append(message.publish_time)
                    if fields is not None:
                        stamp_field, stamp_ns = fields.stamp or (None, None)
                        held_field = stamp_field_by_topic.setdefault(topic, stamp_field)
                        # Stamps from two fields would mix two clocks in one stream.
                        header_ns_by_topic[topic].append(
                            stamp_ns if stamp_field == held_field else None
                        )
                        # An image's other fields only describe its layout,
                        # so they give no channel or label.
                        if how.is_image:
                            continue
                        rows_by_topic[topic].append(row)
                        strings_by_topic[topic] = _track_strings(
                            strings_by_topic.get(topic),
                            lambda held=fields.strings: held,
                        )
                        continue
                    schema_name = how.schema_name
                    if schema_name in FOXGLOVE_ROS2_TYPES:
                        header_ns_by_topic[topic].append(stamp_ns)
                        stamp_field_by_topic[topic] = "timestamp"
                        continue
                    header_ns_by_topic[topic].append(_header_stamp_ns(decoded))
                    if (per_joint := _PER_JOINT_FIELDS.get(schema_name)) is not None:
                        # A custom schema may reuse the type without a names field.
                        joint_names = tuple(getattr(decoded, per_joint[0], ()))
                        if topic not in joint_names_by_topic:
                            joint_names_by_topic[topic] = joint_names
                        elif joint_names_by_topic[topic] != joint_names:
                            joint_names_by_topic[topic] = None
                    if schema_name not in _BLOB_KINDS:
                        long = long_by_topic[topic]
                        named = _named_joint_fields(schema_name, decoded)
                        if schema_name == _JOINT_TRAJECTORY:
                            trajectories_by_topic[topic].append(
                                _trajectory_points(decoded, long=long, named=named)
                            )
                        else:
                            rows_by_topic[topic].append(
                                _flatten(decoded, long=long, named=named)
                            )
                        strings_by_topic[topic] = _track_strings(
                            strings_by_topic.get(topic), partial(_strings, decoded)
                        )

                # A topic that failed partway already holds some messages' data;
                # it is dropped whole, so none of it may reach a stream or a label.
                for topic, error in sorted(failed.items()):
                    for held in (
                        header_ns_by_topic,
                        log_time_by_topic,
                        publish_time_by_topic,
                        rows_by_topic,
                        trajectories_by_topic,
                        strings_by_topic,
                        depth_by_topic,
                        joint_names_by_topic,
                        long_by_topic,
                        stamp_field_by_topic,
                        dtypes_by_topic,
                        elements_by_topic,
                    ):
                        held.pop(topic, None)
                    logger.warning(
                        "%s: topic %r could not be decoded (%s), skipping",
                        path,
                        topic,
                        error,
                    )

                streams = []
                long_arrays: list[LongArray] = []
                # The channel types of element groups merged into their topic's stream.
                merged_dtypes: dict[str, dict[str, str]] = {}

                def topic_dtypes(how: _ReadableTopic, topic: str) -> dict[str, str]:
                    """Each column's field type, by the topic's schema."""

                    if how.encoding == CDR:
                        return _field_dtypes(how.schema_name, how.schema_text)
                    return dict(dtypes_by_topic.get(topic) or {})

                for topic in sorted(header_ns_by_topic):
                    how = readable[topic]
                    header_ns_list = header_ns_by_topic[topic]
                    # A stream is on one clock or the other, never a mix:
                    # a single unset header stamp — common while a driver comes up —
                    # must not leave the rest of the topic on the other clock silently.
                    from_header = all(ns is not None for ns in header_ns_list)
                    publishes = publish_time_by_topic[topic]
                    logs = log_time_by_topic[topic]
                    # MCAP writers must copy log_time when publish time is absent.
                    # Identical columns therefore cannot establish a publish clock.
                    from_publish = (
                        not from_header
                        and all(p > 0 for p in publishes)
                        and publishes != logs
                    )
                    raw_stamps = (
                        [ns for ns in header_ns_list if ns is not None]
                        if from_header
                        else publishes
                        if from_publish
                        else logs
                    )
                    rows: list[dict[str, float]]
                    element_long: dict[str, int] = {}
                    stamp_field = stamp_field_by_topic.get(topic) or "header.stamp"

                    if how.is_image or how.ros2_type in _BLOB_KINDS:
                        stamps_ns = raw_stamps
                        rows = []
                    else:
                        raw_rows: list[dict[str, float] | None]
                        if how.ros2_type == _JOINT_TRAJECTORY:
                            expanded = _expand_trajectories(
                                raw_stamps, trajectories_by_topic[topic]
                            )
                            if expanded is None:
                                logger.warning(
                                    "%s: topic %r has a trajectory point with a "
                                    "negative or non-increasing time_from_start, "
                                    "skipping",
                                    path,
                                    topic,
                                )
                                continue
                            stamps_ns, point_rows = expanded
                            if not point_rows:
                                logger.warning(
                                    "%s: topic %r holds no trajectory point, skipping",
                                    path,
                                    topic,
                                )
                                continue
                            raw_rows = list(point_rows)
                        else:
                            stamps_ns = raw_stamps
                            raw_rows = rows_by_topic[topic]

                        element_streams = 0
                        if (elements := elements_by_topic.get(topic)) is not None:
                            taken = {key for row in raw_rows if row for key in row}
                            schema_dtypes = topic_dtypes(how, topic)
                            for group in elements.groups(path, topic, sorted(taken)):
                                if group.full:
                                    # One group in every message is the topic's own.
                                    for index, row in enumerate(raw_rows):
                                        if row is None:
                                            raw_rows[index] = {}
                                    for name, values in group.columns.items():
                                        for index, value in zip(
                                            group.indices, values, strict=True
                                        ):
                                            raw_row = raw_rows[index]
                                            assert raw_row is not None
                                            raw_row[name] = value
                                    merged_dtypes.setdefault(topic, {}).update(
                                        _element_dtypes(group, schema_dtypes)
                                    )
                                    # A message without a stamp of its own
                                    # is timed by its elements' shared one.
                                    if (
                                        not from_header
                                        and group.stamps is not None
                                        and group.stamp_field is not None
                                    ):
                                        from_header, from_publish = True, False
                                        raw_stamps = stamps_ns = group.stamps
                                        stamp_field = group.stamp_field
                                    continue
                                streams.append(
                                    _group_stream(
                                        topic,
                                        how,
                                        group,
                                        header_ns_list,
                                        publishes,
                                        logs,
                                        origin_ns,
                                        dictionary,
                                        path,
                                        stamp_field=stamp_field,
                                        dtypes=_element_dtypes(group, schema_dtypes),
                                    )
                                )
                                element_streams += 1
                            element_long = elements.long_arrays()

                        # An array too long in one message is left out of them all,
                        # so a varying length never leaves part of it graded.
                        long = long_by_topic[topic]
                        first_keys = [
                            key
                            for key in raw_rows[0] or ()
                            if not _is_element_of(key, long)
                        ]
                        # Channels stable across every message, in first-message order:
                        # a message-to-message key mismatch — say, `effort` arriving
                        # empty before a controller warms up — drops just that channel
                        # rather than corrupting the frame with nulls `check_adapter`
                        # cannot see, or the whole topic with it.
                        stable_keys = [
                            key
                            for key in first_keys
                            if all(row is not None and key in row for row in raw_rows)
                        ]
                        if element_long:
                            logger.warning(
                                "%s: topic %r has element arrays over %d values with "
                                "no joint name per value, leaving them out: %s",
                                path,
                                topic,
                                _ARRAY_LIMIT,
                                ", ".join(
                                    f"{field} ({length})"
                                    for field, length in sorted(element_long.items())
                                ),
                            )
                            long_arrays.extend(
                                LongArray(
                                    feature=topic,
                                    field=field,
                                    length=length,
                                    limit=_ARRAY_LIMIT,
                                )
                                for field, length in sorted(element_long.items())
                            )
                        if not stable_keys and not long:
                            # A topic whose numbers all sit in element groups
                            # is graded through those streams.
                            if not element_streams:
                                logger.warning(
                                    "%s: topic %r flattened to nothing, skipping",
                                    path,
                                    topic,
                                )
                            continue
                        if len(stable_keys) != len(first_keys):
                            logger.warning(
                                "%s: topic %r has a channel whose width changed "
                                "across messages; keeping only the channels every "
                                "message carries",
                                path,
                                topic,
                            )
                        if long:
                            logger.warning(
                                "%s: topic %r has arrays over %d values with no joint "
                                "name per value, leaving them out: %s",
                                path,
                                topic,
                                _ARRAY_LIMIT,
                                ", ".join(
                                    f"{field} ({length})"
                                    for field, length in sorted(long.items())
                                ),
                            )
                            long_arrays.extend(
                                LongArray(
                                    feature=topic,
                                    field=field,
                                    length=length,
                                    limit=_ARRAY_LIMIT,
                                )
                                for field, length in sorted(long.items())
                            )
                        rows = (
                            [
                                {key: row[key] for key in stable_keys}
                                for row in raw_rows
                                if row is not None
                            ]
                            if stable_keys
                            else []
                        )

                    joint_names = joint_names_by_topic.get(topic)
                    if not rows:
                        # No channel is left to name.
                        pass
                    elif topic in joint_names_by_topic and joint_names is None:
                        logger.warning(
                            "%s: topic %r changes its joint names across messages; "
                            "naming its channels by index",
                            path,
                            topic,
                        )
                    elif joint_names is not None and not _joint_names_usable(
                        joint_names
                    ):
                        logger.warning(
                            "%s: topic %r repeats a joint name or leaves one blank; "
                            "naming its channels by index",
                            path,
                            topic,
                        )

                    streams.append(
                        _topic_stream(
                            topic,
                            how.schema_name,
                            stamps_ns,
                            from_header,
                            rows,
                            origin_ns,
                            dictionary,
                            path,
                            encoding=how.encoding,
                            stamp_field=stamp_field,
                            from_publish=from_publish,
                            dtypes=topic_dtypes(how, topic)
                            | merged_dtypes.get(topic, {}),
                            depth=depth_by_topic.get(topic, False),
                            joint_names=joint_names,
                            clock_domain=_recorder_domain(
                                path,
                                not (from_header or from_publish),
                                raw_stamps,
                                logs,
                            ),
                            recorder_regular=_recorder_regular(
                                not (from_header or from_publish), logs
                            ),
                            planned=how.ros2_type == _JOINT_TRAJECTORY
                            and any(
                                len(points) > 1
                                for points in trajectories_by_topic[topic]
                            ),
                        )
                    )

                if not streams and failed:
                    reason = "no topic could be decoded: " + "; ".join(
                        f"{topic}: {error}" for topic, error in sorted(failed.items())
                    )
                    if system_with_messages:
                        reason += "; ROS 2 system topics, which are not graded: " + (
                            ", ".join(system_with_messages)
                        )
                    raise AdapterRefusal(path, reason)
                if not streams and system_with_messages:
                    raise AdapterRefusal(
                        path,
                        "no topic yielded a stream apart from ROS 2 system topics, "
                        f"which are not graded: {', '.join(system_with_messages)}",
                    )
                if not streams:
                    raise AdapterRefusal(path, "no topic yielded a stream")
                # A topic published once, such as a robot description or a log line,
                # is constant whatever it holds.
                labels = {
                    f"{topic}.{field}": label
                    for topic, held in strings_by_topic.items()
                    if len(log_time_by_topic[topic]) > 1
                    for field, value in held.items()
                    if (label := constant_label([value])) is not None
                }
                yield Episode(
                    id=path.stem,
                    streams=streams,
                    labels=labels,
                    long_arrays=long_arrays,
                )
        except AdapterRefusal:
            raise
        except Exception as exc:
            raise AdapterRefusal(path, f"could not read {path}: {exc}") from exc


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _readable_channels(summary: Summary) -> dict[str, _ReadableTopic]:
    """Map every topic this adapter can decode to how to read it.

    When channels share a topic, one with messages decides how it is read.
    """

    counts = summary.statistics.channel_message_counts if summary.statistics else {}
    readable: dict[str, _ReadableTopic] = {}
    # A later channel replaces an earlier one, so idle channels come first.
    for channel in sorted(
        summary.channels.values(), key=lambda channel: counts.get(channel.id, 0) > 0
    ):
        schema = summary.schemas.get(channel.schema_id)
        encoding = channel.message_encoding
        if schema is None or schema.encoding != _SCHEMA_ENCODINGS.get(encoding):
            continue
        ros2 = encoding == CDR
        described = encoding in (CDR, JSON)
        readable[channel.topic] = _ReadableTopic(
            encoding,
            _long_type_name(schema.name) if ros2 else schema.name,
            # The text gives only types and element names,
            # so bad bytes must not refuse the file.
            schema.data.decode(errors="replace") if described else "",
        )
    return readable


def _unreadable_encodings(
    summary: Summary, readable: Collection[str]
) -> dict[int, tuple[str, str]]:
    """Describe the encoding of every channel whose topic can't be decoded.

    Parameters
    ----------
    summary : Summary
        The file's summary.
    readable : Collection[str]
        The topics `_readable_channels` found.

    Returns
    -------
    dict[int, tuple[str, str]]
        Each channel's id to its topic and its encoding,
        such as `ros1 with ros1msg schema` or `json without a schema`.
    """

    described: dict[int, tuple[str, str]] = {}
    for channel in summary.channels.values():
        if channel.topic in readable:
            continue
        schema = summary.schemas.get(channel.schema_id)
        # MCAP allows both encodings to be left empty.
        encoding = channel.message_encoding or "unnamed encoding"
        described[channel.id] = (
            channel.topic,
            f"{encoding} without a schema"
            if schema is None
            else f"{encoding} with {schema.encoding or 'unnamed'} schema",
        )
    return described


def _nothing_readable(summary: Summary) -> str:
    """Say why a file with no decodable channel is refused, naming its encodings."""

    found = {encoding for _, encoding in _unreadable_encodings(summary, ()).values()}
    reason = "no channel this adapter can decode"
    if not found:
        return f"{reason}: the file declares none"
    return f"{reason}; encodings found: {', '.join(sorted(found))}"


def _decode_error(exc: Exception) -> str:
    """Describe a decoder failure as its exception class and message.

    Parameters
    ----------
    exc : Exception
        What the decoder raised.

    Returns
    -------
    str
        `<ExceptionClass>: <message>`, e.g.
        `NotImplementedError: Parsing for type time is not implemented`.
    """

    return f"{type(exc).__name__}: {exc}"


def _header_stamp_ns(decoded: Any) -> int | None:
    """Read a decoded message's `header.stamp`, in nanoseconds.

    Returns
    -------
    int or None
        `sec * 1e9 + nanosec`, or `None` when the message carries no
        `std_msgs/Header` as its first field, or that stamp is exactly
        zero — ROS's way of leaving a stamp unset.
    """

    if not decoded.__slots__ or decoded.__slots__[0] != "header":
        return None
    header = decoded.header
    if tuple(getattr(header, "__slots__", ())) != _HEADER_SLOTS:
        return None
    nanoseconds = header.stamp.sec * _NS_PER_S + header.stamp.nanosec
    return nanoseconds or None


def _foxglove_stamp_ns(decoded: Any) -> int | None:
    """Read a decoded `foxglove_msgs` message's `timestamp`, in nanoseconds.

    Returns
    -------
    int or None
        `sec * 1e9 + nanosec`, or `None` when it is zero, which marks it unset.
    """

    stamp = decoded.timestamp
    return stamp.sec * _NS_PER_S + stamp.nanosec or None


def _named_joint_fields(schema_name: str, decoded: Any) -> frozenset[str]:
    """Find a message's fields that hold one value per named joint.

    Parameters
    ----------
    schema_name : str
        The message type.
    decoded : Any
        The decoded message.

    Returns
    -------
    frozenset[str]
        The fields, by channel prefix, whose values each have a joint name of their own.
        A JointTrajectory field counts when every point leaves it empty or fills it.
        Empty for another message type, or when the names are missing,
        blank or repeated.
    """

    per_joint = _PER_JOINT_FIELDS.get(schema_name)
    if per_joint is None:
        return frozenset()
    names_field, position_field, other_fields = per_joint
    # A custom schema may reuse the type without some of its fields,
    # or with a scalar where the standard one holds an array.
    names = tuple(getattr(decoded, names_field, ()))
    if not names or not _joint_names_usable(names):
        return frozenset()
    if schema_name == _JOINT_TRAJECTORY:
        points = getattr(decoded, "points", [])
        return frozenset(
            channel
            for field, channel in _TRAJECTORY_CHANNELS.items()
            if all(len(getattr(p, field, ())) in (0, len(names)) for p in points)
        )
    return frozenset(
        field
        for field in (position_field, *other_fields)
        if isinstance(values := getattr(decoded, field, None), list)
        and len(values) == len(names)
    )


def _array_columns(
    path: str, values: Sequence[Any], named: bool, long: dict[str, int]
) -> dict[str, float]:
    """Name a numeric array's values as columns, unless the array is too long.

    Parameters
    ----------
    path : str
        The array's column prefix.
    values : Sequence[Any]
        The array's values.
    named : bool
        Whether each value has a joint name, which exempts the array from the limit.
    long : dict[str, int]
        The longest length seen of each array left out, by column prefix;
        updated when this one is.

    Returns
    -------
    dict[str, float]
        Each value under `<path>_<index>`; empty when the array is left out.
    """

    if not named and len(values) > _ARRAY_LIMIT:
        long[path] = max(long.get(path, 0), len(values))
        return {}
    return {f"{path}_{index}": float(value) for index, value in enumerate(values)}


def _is_element_of(column: str, arrays: Collection[str]) -> bool:
    """Tell whether a column is one value of an array in `arrays`.

    The index suffix is checked, so a scalar field such as `data_offset`
    does not pass for a value of `data`.
    """

    path, _, index = column.rpartition("_")
    return index.isdigit() and path in arrays


def _flatten(
    decoded: Any,
    prefix: str = "",
    *,
    long: dict[str, int],
    named: Collection[str] = (),
) -> dict[str, float] | None:
    """Flatten a decoded ROS 2 message's numeric fields into named columns.

    Recurses into a nested field, naming each leaf by its dotted path;
    a `header` field is consumed as the stream's clock rather than flattened,
    and a string or non-numeric array field carries nothing to flatten.
    A `uint8[]`, `byte[]` or `char[]` array decodes as `bytes`, which also carries ids,
    encoded media and other payloads; it is read as numbers only when
    `decoded` holds one string array of the same length to name its values.

    Parameters
    ----------
    decoded : Any
        A decoded ROS 2 message, or one of its nested fields.
    prefix : str
        The dotted path from the message root to `decoded`.
    long : dict[str, int]
        The longest length seen of each array left out for its length, by dotted path;
        updated with this message's.
    named : Collection[str]
        The fields of `decoded` exempt from the length limit,
        from `_named_joint_fields`.

    Returns
    -------
    dict[str, float] or None
        Every numeric field found, in declaration order;
        `None` when nothing numeric survived.
    """

    row: dict[str, float] = {}
    for name in decoded.__slots__:
        value = getattr(decoded, name)
        path = f"{prefix}{name}"
        nested_slots = getattr(value, "__slots__", None)

        if name == "header" and tuple(nested_slots or ()) == _HEADER_SLOTS:
            continue
        if isinstance(value, bool | int | float):
            row[path] = float(value)
        # An array holds one type, so its first value tells whether it is numeric.
        elif isinstance(value, list):
            if value and isinstance(value[0], bool | int | float):
                row.update(_array_columns(path, value, path in named, long))
        elif isinstance(value, bytes | bytearray):
            if _string_list_lengths(decoded) == [len(value)]:
                row.update(_array_columns(path, list(value), path in named, long))
        elif nested_slots is not None:
            nested = _flatten(value, prefix=f"{path}.", long=long)
            if nested is not None:
                row.update(nested)

    return row or None


def _string_list_lengths(decoded: Any) -> list[int]:
    """List the length of each non-empty string array in a decoded ROS 2 message."""

    return [
        len(value)
        for name in decoded.__slots__
        if isinstance(value := getattr(decoded, name), list)
        and value
        and isinstance(value[0], str)
    ]


def _strings(decoded: Any, prefix: str = "") -> dict[str, str]:
    """Collect a decoded ROS 2 message's string fields by dotted path.

    Recurses into a nested field as `_flatten` does, and skips a `header` field,
    whose frame id names a sensor.

    Parameters
    ----------
    decoded : Any
        A decoded ROS 2 message, or one of its nested fields.
    prefix : str
        The dotted path from the message root to `decoded`.

    Returns
    -------
    dict[str, str]
        Every string field found, in declaration order.
    """

    found: dict[str, str] = {}
    for name in decoded.__slots__:
        value = getattr(decoded, name)
        path = f"{prefix}{name}"
        nested_slots = getattr(value, "__slots__", None)

        if name == "header" and tuple(nested_slots or ()) == _HEADER_SLOTS:
            continue
        if isinstance(value, str):
            found[path] = value
        elif nested_slots is not None:
            found.update(_strings(value, prefix=f"{path}."))
    return found


def _track_strings(
    held: dict[str, str | None] | None, read: Callable[[], dict[str, str]]
) -> dict[str, str | None]:
    """Keep a topic's string fields that hold one value in every message so far.

    Parameters
    ----------
    held : dict[str, str or None] or None
        What the earlier messages held; `None` for the topic's first message.
    read : Callable[[], dict[str, str]]
        Reads this message's strings; not called once every held field has varied.

    Returns
    -------
    dict[str, str or None]
        The first message's fields,
        each `None` once a later message differs or lacks it.
    """

    if held is None:
        return dict(read())
    if any(value is not None for value in held.values()):
        strings = read()
        for field, value in held.items():
            if value is not None and strings.get(field) != value:
                held[field] = None
    return held


def _fields_row(
    fields: MessageFields, *, long: dict[str, int]
) -> dict[str, float] | None:
    """Name a protobuf or JSON message's numbers as columns, as `_flatten` does.

    Parameters
    ----------
    fields : MessageFields
        The message's fields.
    long : dict[str, int]
        The longest length seen of each array left out for its length, by dotted path;
        updated with this message's.

    Returns
    -------
    dict[str, float] or None
        Every number, an array's values under `<path>_<index>`;
        `None` when the message holds none.
    """

    row: dict[str, float] = {}
    for path, value in fields.numbers.items():
        if isinstance(value, list):
            row.update(_array_columns(path, value, False, long))
        else:
            row[path] = float(value)
    return row or None


def _decoder_for(
    expected: str, encoding: str, schema: Schema | None, factories: dict[str, Any]
) -> Callable[[bytes], Any]:
    """Build the decoder of one channel.

    Parameters
    ----------
    expected : str
        The encoding the channel's topic is read in.
    encoding : str
        The channel's own message encoding.
    schema : Schema or None
        The channel's schema.
    factories : dict[str, Any]
        The decoder factory of each encoding that decodes through a library.

    Returns
    -------
    Callable[[bytes], Any]
        Turns a message's bytes into a decoded message, a `dict` for JSON.

    Raises
    ------
    ValueError
        If the channel can't be decoded, or its encoding differs from its topic's:
        two channels may share a topic, and their rows would not line up.
    """

    if encoding != expected:
        raise ValueError(f"the topic mixes {expected} and {encoding} channels")
    if schema is None or schema.encoding != _SCHEMA_ENCODINGS[expected]:
        raise ValueError(f"no decoder for {encoding}")
    if encoding == JSON:
        return json_message
    decoder = factories[encoding].decoder_for(encoding, schema)
    if decoder is None:
        raise ValueError(f"no decoder for {encoding}")
    return decoder


def _trajectory_points(
    decoded: Any, *, long: dict[str, int], named: Collection[str] = ()
) -> list[tuple[int | None, dict[str, float]]]:
    """Read each point of a decoded JointTrajectory as its offset and its row.

    A custom schema may reuse the type name, so a missing field reads as empty,
    and a missing `time_from_start` as an offset of `None`.

    Parameters
    ----------
    decoded : Any
        A decoded `trajectory_msgs/msg/JointTrajectory`.
    long : dict[str, int]
        The longest length seen of each array left out for its length,
        by channel prefix; updated with this message's.
    named : Collection[str]
        The channel prefixes exempt from the length limit,
        from `_named_joint_fields`.

    Returns
    -------
    list[tuple[int or None, dict[str, float]]]
        One entry per point, in message order: its `time_from_start` in nanoseconds,
        and its `positions`, `velocities`, `accelerations` and `effort` values
        named `<channel>_<index>` after `_TRAJECTORY_CHANNELS`.
        Empty for a message with no points.
    """

    points = []
    for point in getattr(decoded, "points", []):
        offset = getattr(point, "time_from_start", None)
        offset_ns = None if offset is None else offset.sec * _NS_PER_S + offset.nanosec
        row: dict[str, float] = {}
        for field, channel in _TRAJECTORY_CHANNELS.items():
            values = getattr(point, field, ())
            row.update(_array_columns(channel, values, channel in named, long))
        points.append((offset_ns, row))
    return points


def _expand_trajectories(
    starts_ns: list[int],
    plans: list[list[tuple[int | None, dict[str, float]]]],
) -> tuple[list[int], list[dict[str, float]]] | None:
    """Time every trajectory point, dropping the points a later message replaces.

    A ROS trajectory controller replaces the remainder of the active trajectory
    from the new trajectory's start time.
    So point *j* of message *k* is kept when `starts_ns[k] + offset < starts_ns[k+1]`,
    and the last message keeps every point.
    A message with no points still ends the plan before it.

    Parameters
    ----------
    starts_ns : list[int]
        Each message's start time, in source message order.
    plans : list[list[tuple[int or None, dict[str, float]]]]
        Each message's `_trajectory_points`, aligned with `starts_ns`.

    Returns
    -------
    tuple[list[int], list[dict[str, float]]] or None
        Each surviving point's time and row, in source order;
        `None` when an offset is missing or negative,
        or the offsets within a message don't strictly increase,
        both of which ROS forbids.
    """

    times: list[int] = []
    rows: list[dict[str, float]] = []
    for k, (start, points) in enumerate(zip(starts_ns, plans, strict=True)):
        end = starts_ns[k + 1] if k + 1 < len(starts_ns) else None
        previous = -1
        for offset, row in points:
            if offset is None or offset <= previous:
                return None
            previous = offset
            if end is None or start + offset < end:
                times.append(start + offset)
                rows.append(row)
    return times, rows


def _type_key(type_name: str) -> str:
    """Spell a message type `pkg/Name`, whether or not it names the `msg` folder."""

    parts = type_name.split("/")
    return f"{parts[0]}/{parts[-1]}" if len(parts) > 1 else type_name


def _long_type_name(type_name: str) -> str:
    """Spell a message type `pkg/msg/Name` when the recorder left `msg` out.

    Parameters
    ----------
    type_name : str
        The type as the bag spells it.

    Returns
    -------
    str
        `pkg/msg/Name` for a two-part `pkg/Name`; any other name unchanged.
    """

    parts = type_name.split("/")
    return f"{parts[0]}/msg/{parts[1]}" if len(parts) == 2 else type_name


def _ros2_blocks(root: str, schema_text: str) -> dict[str, list[str]]:
    """Split a ros2msg schema's text into each type's field lines.

    The text is the root message's definition,
    then one block per type it depends on, each opened by a line of `=`
    and a `MSG: pkg/Name` line.

    Parameters
    ----------
    root : str
        The root message type, spelled `pkg/Name`.
    schema_text : str
        The schema's ros2msg text.

    Returns
    -------
    dict[str, list[str]]
        Each type, spelled `pkg/Name`, to its stripped lines.
    """

    blocks: dict[str, list[str]] = {root: []}
    current: list[str] | None = blocks[root]
    for line in schema_text.splitlines():
        stripped = line.strip()
        if _BLOCK_SEPARATOR.match(stripped):
            current = None
        elif current is None:
            if stripped.startswith("MSG:"):
                current = blocks.setdefault(_type_key(stripped[4:].strip()), [])
        else:
            current.append(stripped)
    return blocks


def _ros2_fields(
    type_key: str, lines: list[str]
) -> Iterator[tuple[str, str, bool, str]]:
    """Parse one type's ros2msg field lines, skipping comments, blanks and constants.

    Parameters
    ----------
    type_key : str
        The type the lines declare, spelled `pkg/Name`, to resolve a bare type name.
    lines : list[str]
        The type's stripped lines, from `_ros2_blocks`.

    Yields
    ------
    tuple[str, str, bool, str]
        Each field's name, its base type without an array suffix,
        whether it is an array, and the base type spelled `pkg/Name`.
    """

    package = type_key.split("/")[0]
    for line in lines:
        text = line.split("#", 1)[0].strip()
        parts = text.split()
        if len(parts) < 2 or "=" in text:
            continue
        field_type, name = parts[0], parts[1]
        base = _ARRAY_SUFFIX.sub("", field_type)
        nested = _type_key(base) if "/" in base else f"{package}/{base}"
        yield name, base, base != field_type, nested


def _ros2_schema(schema_name: str, schema_text: str) -> tuple[str, SchemaTypes]:
    """Describe a ROS 2 message type and every type below it for the naming rules.

    Parameters
    ----------
    schema_name : str
        The root message type.
    schema_text : str
        The schema's ros2msg text.

    Returns
    -------
    tuple[str, SchemaTypes]
        The root type spelled `pkg/Name`, and each type's fields.
        A `std_msgs/Header` field named `header` is a `header`;
        a type the text doesn't declare is `other`.
    """

    root = _type_key(schema_name)
    blocks = _ros2_blocks(root, schema_text)
    types: SchemaTypes = {}
    for type_key, lines in blocks.items():
        fields: list[SchemaField] = []
        for name, base, array, nested in _ros2_fields(type_key, lines):
            if base in _PRIMITIVES:
                fields.append(SchemaField(name, "number", array))
                continue
            if base.startswith(("string", "wstring")):
                fields.append(SchemaField(name, "string", array))
                continue
            if nested not in blocks:
                fields.append(SchemaField(name, "other", array))
            elif name == "header" and nested == "std_msgs/Header" and not array:
                fields.append(SchemaField(name, "header", array, nested))
            else:
                fields.append(SchemaField(name, "message", array, nested))
        types[type_key] = fields
    return root, types


def _ros2_leaves(item: Any, long: dict[str, int]) -> ElementLeaves:
    """Read one decoded ROS 2 element's numbers and its `header.stamp`."""

    stamp = _header_stamp_ns(item)
    return _flatten(item, long=long) or {}, (
        None if stamp is None else ("header.stamp", stamp)
    )


def _protobuf_leaves(item: Any, long: dict[str, int]) -> ElementLeaves:
    """Read one decoded protobuf element's numbers and its own timestamp."""

    fields = protobuf_fields(item)
    return _fields_row(fields, long=long) or {}, fields.stamp


def _json_leaves(item: Any, long: dict[str, int]) -> ElementLeaves:
    """Read one JSON element's numbers and its own timestamp."""

    if not isinstance(item, dict):
        return {}, None
    fields = json_fields(item)
    return _fields_row(fields, long=long) or {}, fields.stamp


def _element_dtypes(group: ElementGroup, dtypes: dict[str, str]) -> dict[str, str]:
    """Type each channel of an element group from its field in the schema.

    A protobuf type's field types are keyed without the `[]` of its arrays.
    """

    typed: dict[str, str] = {}
    for channel, source in group.dtypes.items():
        dtype = _dtype_of(source, dtypes) or _dtype_of(source.replace("[]", ""), dtypes)
        if dtype is not None:
            typed[channel] = dtype
    return typed


def _field_dtypes(schema_name: str, schema_text: str) -> dict[str, str]:
    """Map each numeric column `_flatten` would name to its ros2msg field type.

    The text is the root message's definition,
    then one block per type it depends on, each opened by a line of `=`
    and a `MSG: pkg/Name` line.
    Comments, blank lines and constants carry no field.
    A nested type is followed into its block, and its fields named by dotted path;
    a `header` of type `std_msgs/Header` is skipped, as `_flatten` skips it.
    An array of messages is followed under `<field>[].`, for its elements' channels;
    an array of strings flattens to nothing, so it is skipped.

    Parameters
    ----------
    schema_name : str
        The root message type, such as `geometry_msgs/msg/Twist`.
    schema_text : str
        The schema's ros2msg text.

    Returns
    -------
    dict[str, str]
        Each column path to its primitive type, such as `"linear.x": "float64"`.
        A primitive array maps under the field's own path, without the index suffix.
        A field whose type cannot be resolved is left out.
    """

    root = _type_key(schema_name)
    blocks = _ros2_blocks(root, schema_text)

    dtypes: dict[str, str] = {}

    def walk(type_key: str, prefix: str, seen: frozenset[str]) -> None:
        """Record every primitive field of `type_key` under `prefix`."""

        for name, base, array, nested in _ros2_fields(type_key, blocks[type_key]):
            if base in _PRIMITIVES:
                dtypes[f"{prefix}{name}"] = base
                continue
            if nested in seen or nested not in blocks:
                continue
            if array:
                walk(nested, f"{prefix}{name}[].", seen | {nested})
                continue
            if name == "header" and (nested == "std_msgs/Header" or base == "Header"):
                continue
            walk(nested, f"{prefix}{name}.", seen | {nested})

    walk(root, "", frozenset({root}))
    return dtypes


def _channels_for(
    names: list[str],
    dictionary: Dictionary,
    dtypes: dict[str, str],
    field_types: dict[str, str],
) -> list[Channel]:
    """Resolve one topic's flattened row keys into channels, indexed by column.

    Parameters
    ----------
    names : list[str]
        The topic's flattened column names.
    dictionary : Dictionary
        The taxonomy to resolve each channel's axis against.
    dtypes : dict[str, str]
        `_field_dtypes` for the topic's message type.
    field_types : dict[str, str]
        The taxonomy type of each channel whose message field gives one,
        by channel name;
        empty when the message type gives its fields no type of their own.

    Returns
    -------
    list[Channel]
        One Channel per name, carrying its field's dtype when `dtypes` has it
        and its taxonomy type when `field_types` has it.
    """

    axis_by_name = {role.column: role.axis for role in roles(names, dictionary)}
    return [
        Channel(
            name=name,
            axis=axis_by_name[name],
            source_dtype=_dtype_of(name, dtypes),
            taxonomy_type=field_types.get(name),
        )
        for name in names
    ]


def _dtype_of(name: str, dtypes: dict[str, str]) -> str | None:
    """Look up a column's field type, as itself first and then as an array element.

    The exact name wins, so a scalar field that itself ends in `_1`
    is not read as element 1 of another field.
    """

    if name in dtypes:
        return dtypes[name]
    stem, _, index = name.rpartition("_")
    return dtypes.get(stem) if stem and index.isdigit() else None


def _joint_names_usable(joint_names: tuple[str, ...]) -> bool:
    """Whether a joint name array can name channels: no name repeated or blank.

    An empty array is usable and names nothing.
    """

    return "" not in joint_names and len(set(joint_names)) == len(joint_names)


def _joint_channel_names(
    names: list[str], joint_names: tuple[str, ...], fields: Collection[str]
) -> dict[str, str]:
    """Map a per-joint topic's index columns to `<field>.<joint>` names.

    Only the columns of `fields` are renamed,
    so a custom schema's other fields keep their names.
    A field is renamed only when it has one column per joint name,
    so a field cut short by the stable-column rule keeps its index names.

    Parameters
    ----------
    names : list[str]
        The topic's flattened column names, `<field>_<index>`.
    joint_names : tuple[str, ...]
        The topic's joint names, already checked by `_joint_names_usable`.
    fields : Collection[str]
        The message fields that hold one value per joint.

    Returns
    -------
    dict[str, str]
        Each renamed column, mapped to its new name; empty when `joint_names` is.
    """

    if not joint_names:
        return {}
    columns_by_field: dict[str, list[str]] = defaultdict(list)
    for name in names:
        field = name.rpartition("_")[0]
        if field in fields:
            columns_by_field[field].append(name)
    return {
        column: f"{field}.{joint}"
        for field, columns in columns_by_field.items()
        if len(columns) == len(joint_names)
        for column, joint in zip(columns, joint_names, strict=True)
    }


def _taxonomy_type(schema_name: str, topic: str, dictionary: Dictionary) -> str:
    """Resolve a topic's type from its message type, falling back to its topic name.

    The message type is tried in both spellings,
    since a custom dictionary may list an alias as `pkg/Name`.
    """

    names = [schema_name, _type_key(schema_name), topic]
    matches = (role.taxonomy_type for role in roles(names, dictionary))
    return next(filter(None, matches), f"{UNMAPPED_TAXONOMY_PREFIX}.{topic}")


# `log_time` is the recorder's clock for every topic in a bag.
# A header stamp or a `publish_time` comes from the sender's clock,
# which on another host or on sim time sits at some offset from it
# that nearest-time pairing can't see, so such a topic gets no domain.
def _recorder_domain(
    path: UPath, from_log: bool, stamps_ns: Sequence[int], log_ns: Sequence[int]
) -> str | None:
    """The clock domain of one topic: the bag's recorder clock, when it is on it.

    Parameters
    ----------
    path : UPath
        The bag the topic was read from, which names the domain.
    from_log : bool
        Whether the topic is timed by `log_time`.
    stamps_ns : Sequence[int]
        Each message's timestamp on the topic's clock, in nanoseconds,
        in source message order: its header stamp or its `publish_time`.
        Read only when `from_log` is unset.
    log_ns : Sequence[int]
        Each message's `log_time`, aligned with `stamps_ns`.

    Returns
    -------
    str or None
        `<path>#recorder` for a `log_time` topic,
        and for a topic of at least two messages
        whose median `log_time` minus its own timestamp
        lies in `[0, one median interval of its own timestamps)`;
        `None` otherwise.
    """

    domain = f"{path}#recorder"
    if from_log:
        return domain
    if len(stamps_ns) < 2:
        return None
    offset = statistics.median(
        log - stamp for log, stamp in zip(log_ns, stamps_ns, strict=True)
    )
    steps = [b - a for a, b in itertools.pairwise(stamps_ns) if b > a]
    if not steps:
        return None
    return domain if 0 <= offset < statistics.median(steps) else None


def _recorder_regular(from_log: bool, log_ns: Sequence[int]) -> bool | None:
    """Whether a topic's `log_time` kept a steady pace, for a topic on another clock.

    Parameters
    ----------
    from_log : bool
        Whether the topic is timed by `log_time`.
    log_ns : Sequence[int]
        Each message's `log_time`, in file order.

    Returns
    -------
    bool or None
        `True` when no `log_time` is below the one before it
        and their intervals are regular;
        `None` for a `log_time` topic or one with fewer than two messages.
    """

    if from_log or len(log_ns) < 2:
        return None
    steps = [float(b - a) for a, b in itertools.pairwise(log_ns)]
    return min(steps) >= 0 and regularity(steps).is_regular


def _topic_stream(
    topic: str,
    schema_name: str,
    stamps_ns: list[int],
    from_header: bool,
    rows: list[dict[str, float]],
    origin_ns: int,
    dictionary: Dictionary,
    source_path: UPath,
    *,
    encoding: str = CDR,
    stamp_field: str = "header.stamp",
    from_publish: bool = False,
    dtypes: dict[str, str] | None = None,
    depth: bool = False,
    joint_names: tuple[str, ...] | None = None,
    clock_domain: str | None = None,
    recorder_regular: bool | None = None,
    planned: bool = False,
    source_field: str | None = None,
) -> Stream:
    """Build one topic's Stream, on its own clock rather than a shared axis.

    Parameters
    ----------
    topic : str
        The topic this stream was read from.
    schema_name : str
        The topic's message type.
    stamps_ns : list[int]
        Each message's chosen timestamp, in nanoseconds, in source message order.
    from_header : bool
        Whether `stamps_ns` came from the messages' own timestamp, `stamp_field`,
        rather than `log_time`.
        A header stamp is read as capture time for the types in `_CAPTURE_STAMPED`,
        and for a JointState with a stable, usable `name` array.
    rows : list[dict[str, float]]
        Each message's flattened row, aligned index-for-index with
        `stamps_ns`; empty for a blob-payload topic
        and for one whose only numbers are arrays left out for their length,
        which carry timestamps but no channels.
    origin_ns : int
        The file's earliest message time, subtracted so the timestamps stay
        within float64 precision while every topic keeps a common zero.
    dictionary : Dictionary
        The taxonomy to resolve `schema_name` and `topic` against.
    source_path : UPath
        The file this stream was read from.
    encoding : str
        The topic's message encoding, a key of `_SCHEMA_ENCODINGS`.
        The rules of a ROS 2 type apply to CDR alone.
    stamp_field : str
        The message field a `from_header` stamp was read from.
    from_publish : bool
        Whether `stamps_ns` came from `publish_time` rather than `log_time`.
    dtypes : dict[str, str] or None
        Each column's field type, from `_field_dtypes`; `None` states none.
    depth : bool
        Whether an image topic holds depth maps.
        It types the stream as depth, whatever the topic is called.
    joint_names : tuple[str, ...] or None
        A JointState topic's `name` array or a JointTrajectory topic's `joint_names`,
        the same in every message;
        `None` for a topic of another type,
        or whose joint names changed between messages.
    clock_domain : str or None
        The clock domain the episodes loop measured for this topic,
        from `_recorder_domain`.
    recorder_regular : bool or None
        Whether the topic's `log_time` kept a steady pace, from `_recorder_regular`.
    planned : bool
        Whether a message of the topic holds several trajectory points,
        so `stamps_ns` are the times they are due.
    source_field : str or None
        The stream's name when it holds one group of a topic's named elements,
        `<topic>:<array>.<element>`; `None` names it after the topic.

    Returns
    -------
    Stream
        One stream, its `kind` a blob kind when `schema_name` names one.
        An image topic carries a `BagImagePayload`; a point cloud carries no payload,
        and neither does a topic with no `rows`.
        A JointState topic's channels are named `<field>.<joint>`
        when its `name` array holds one distinct name per value,
        the same in every message.
        A JointTrajectory topic has one sample per surviving point,
        its channels named `<field>.<joint>` and typed by field.
    """

    ros2_type = schema_name if encoding == CDR else ""
    timestamps = pl.Series(
        [(ns - origin_ns) / _NS_PER_S for ns in stamps_ns], dtype=pl.Float64
    )
    is_regular = regularity(entity_split_gaps([timestamps.to_list()])).is_regular
    captured = from_header and (
        ros2_type in _CAPTURE_STAMPED
        or (
            ros2_type == _JOINT_STATE
            and bool(joint_names)
            and _joint_names_usable(joint_names)
        )
    )
    origin = (
        ClockOrigin.CAPTURE
        if captured
        else ClockOrigin.UNKNOWN
        if from_header
        else ClockOrigin.PUBLISH
        if from_publish
        else ClockOrigin.LOG
    )
    field = (
        stamp_field if from_header else "publish_time" if from_publish else "log_time"
    )
    clock_info = ClockInfo(
        origin=origin,
        origin_evidence=(
            OriginEvidence.PRODUCER
            if captured or not from_header
            else OriginEvidence.NONE
        ),
        source_field=field,
        native_unit="ns",
        native_dtype="int64" if from_header else "uint64",
        domain=clock_domain,
        recorder_regular=recorder_regular,
        # Cross-topic alignment is stated by `domain`, which is measured;
        # MCAP permits arbitrary producer epochs, including boot time.
        epoch=None,
        transforms=[
            *(
                [
                    "add each point's time_from_start",
                    "drop points a later message replaces",
                ]
                if ros2_type == _JOINT_TRAJECTORY
                else []
            ),
            f"subtract log origin {origin_ns} ns",
            "ns->s",
        ],
    )

    taxonomy_type = _taxonomy_type(schema_name, topic, dictionary)
    blob_kind = _BLOB_KINDS.get(ros2_type)
    if schema_name in IMAGE_TYPES[encoding]:
        kind, channels = Kind.IMAGE, []
        payload = BagImagePayload(
            path=source_path,
            topic=topic,
            schema_name=schema_name,
            frame_count=len(stamps_ns),
        )
        if depth:
            taxonomy_type = _DEPTH_TAXONOMY
    elif blob_kind is not None:
        kind, payload, channels = blob_kind, None, []
    elif not rows:
        kind, payload, channels = Kind.SERIES, None, []
    else:
        index_names = list(rows[0].keys())
        dtypes = dict(dtypes or {})
        field_types: dict[str, str] = {}
        mapping: dict[str, str] = {}
        if (per_joint := _PER_JOINT_FIELDS.get(ros2_type)) is not None:
            _, position_field, other_fields = per_joint
            if ros2_type == _JOINT_TRAJECTORY:
                dtypes |= dict.fromkeys(
                    (position_field, *other_fields), _TRAJECTORY_DTYPE
                )
            if joint_names is not None and _joint_names_usable(joint_names):
                mapping = _joint_channel_names(
                    index_names, joint_names, (position_field, *other_fields)
                )
            types = {position_field: taxonomy_type, **other_fields}
            field_types = {
                mapping.get(old, old): field_type
                for old in index_names
                if (field_type := types.get(old.rpartition("_")[0])) is not None
            }
            dtypes |= {
                new: dtypes[field]
                for old, new in mapping.items()
                if (field := old.rpartition("_")[0]) in dtypes
            }
        frame = pl.DataFrame(rows).cast(pl.Float64).rename(mapping)
        names = frame.columns
        payload = FramePayload(frame=frame)
        channels = _channels_for(names, dictionary, dtypes, field_types)
        kind = Kind.SERIES

    return Stream(
        taxonomy_type=taxonomy_type,
        kind=kind,
        timestamps=timestamps,
        payload=payload,
        source_path=source_path,
        source_field=source_field or topic,
        clock=clock_info.origin.compatibility_clock,
        clock_info=clock_info,
        native_timestamps=pl.Series(
            stamps_ns, dtype=pl.Int64 if from_header else pl.UInt64
        ),
        timestamp_dtype=TimestampDtype.FLOAT64,
        is_regular=is_regular,
        is_static=topic.rpartition("/")[2] == _STATIC_TOPIC,
        is_planned=planned,
        channels=channels,
    )


def _topic_elements(how: _ReadableTopic, decoded: Any) -> TopicElements | None:
    """Set up the reading of a topic's named elements from its first message.

    A trajectory's points keep their own reading.

    Parameters
    ----------
    how : _ReadableTopic
        How the topic is read.
    decoded : Any
        The topic's first decoded message.

    Returns
    -------
    TopicElements or None
        `None` for an image topic,
        or when the topic's schema holds no array of messages to read.
    """

    if how.is_image:
        return None
    if how.encoding == CDR:
        if how.ros2_type in _BLOB_KINDS or how.ros2_type in (
            _JOINT_TRAJECTORY,
            _MULTI_DOF_TRAJECTORY,
        ):
            return None
        root, types = _ros2_schema(how.schema_name, how.schema_text)
        leaves = _ros2_leaves
    elif how.encoding == PROTOBUF:
        root, types = protobuf_schema(decoded.DESCRIPTOR)
        leaves = _protobuf_leaves
    else:
        root, types = json_schema(how.schema_text)
        leaves = _json_leaves
    rules = element_rules(root, types)
    return TopicElements(rules, leaves) if rules else None


def _group_stream(
    topic: str,
    how: _ReadableTopic,
    group: ElementGroup,
    header_ns: Sequence[int | None],
    publishes: Sequence[int],
    logs: Sequence[int],
    origin_ns: int,
    dictionary: Dictionary,
    path: UPath,
    *,
    stamp_field: str,
    dtypes: dict[str, str],
) -> Stream:
    """Build the stream of one element group, on the best clock its messages share.

    The message's own timestamp comes first, then the elements' shared stamp,
    then `publish_time`, then `log_time`.

    Parameters
    ----------
    topic : str
        The topic the group was read from.
    how : _ReadableTopic
        How the topic is read.
    group : ElementGroup
        The group, from `TopicElements.groups`.
    header_ns : Sequence[int or None]
        Each topic message's own timestamp.
    publishes : Sequence[int]
        Each topic message's `publish_time`.
    logs : Sequence[int]
        Each topic message's `log_time`.
    origin_ns : int
        The file's earliest message time.
    dictionary : Dictionary
        The taxonomy to resolve the topic against.
    path : UPath
        The file the group was read from.
    stamp_field : str
        The field the messages' own timestamps come from.
    dtypes : dict[str, str]
        Each channel's field type, from `_element_dtypes`.

    Returns
    -------
    Stream
        The group's stream, named `<topic>:<group name>`.
    """

    own = [header_ns[index] for index in group.indices]
    group_publishes = [publishes[index] for index in group.indices]
    group_logs = [logs[index] for index in group.indices]
    from_publish = False
    stamps: list[int]
    if all(ns is not None for ns in own):
        stamps, from_header = [ns for ns in own if ns is not None], True
    elif group.stamps is not None and group.stamp_field is not None:
        stamps, from_header, stamp_field = group.stamps, True, group.stamp_field
    else:
        from_header = False
        from_publish = (
            all(p > 0 for p in group_publishes) and group_publishes != group_logs
        )
        stamps = group_publishes if from_publish else group_logs
    rows = [
        dict(zip(group.columns, values, strict=True))
        for values in zip(*group.columns.values(), strict=True)
    ]
    return _topic_stream(
        topic,
        how.schema_name,
        stamps,
        from_header,
        rows,
        origin_ns,
        dictionary,
        path,
        encoding=how.encoding,
        stamp_field=stamp_field,
        from_publish=from_publish,
        dtypes=dtypes,
        clock_domain=_recorder_domain(
            path, not (from_header or from_publish), stamps, group_logs
        ),
        recorder_regular=_recorder_regular(
            not (from_header or from_publish), group_logs
        ),
        source_field=f"{topic}:{group.name}",
    )
