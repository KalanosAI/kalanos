"""Reads one protobuf or JSON message from an MCAP file into plain fields.

Both encodings give the same result: numbers and strings by dotted path,
and the message's own timestamp when it holds one whose unit is known.
Maps, enums and binary data are left out,
and so are arrays of messages, which `elements` reads by name.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import json
import math
from typing import Any, NamedTuple

# Internal
from kalanos.analysis.adapters.mcap.elements import SchemaField, SchemaTypes
from kalanos.analysis.entry_points import MissingDependency


# Dependencies added by the mcap adapter
try:
    from google.protobuf.descriptor import FieldDescriptor
    from google.protobuf.message import Message
except ImportError as exc:
    raise MissingDependency("kalanos", "mcap") from exc


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

_NS_PER_S = 1_000_000_000

# Stream timestamps are held as signed 64-bit nanoseconds.
_MAX_STAMP_NS = 2**63 - 1

# Where a message's own timestamp is looked for, in order.
_STAMP_PATHS = ("timestamp", "header.timestamp", "header.stamp")

_PROTOBUF_TIMESTAMP = "google.protobuf.Timestamp"
_PROTOBUF_DURATION = "google.protobuf.Duration"

# The nanoseconds key of a JSON time, beside `sec`:
# Foxglove's schemas write `nsec` and ROS 2 writes `nanosec`.
_JSON_NANOSECONDS = ("nsec", "nanosec")

_PROTOBUF_DTYPES: dict[int, str] = {
    FieldDescriptor.TYPE_DOUBLE: "float64",
    FieldDescriptor.TYPE_FLOAT: "float32",
    FieldDescriptor.TYPE_INT32: "int32",
    FieldDescriptor.TYPE_SINT32: "int32",
    FieldDescriptor.TYPE_SFIXED32: "int32",
    FieldDescriptor.TYPE_INT64: "int64",
    FieldDescriptor.TYPE_SINT64: "int64",
    FieldDescriptor.TYPE_SFIXED64: "int64",
    FieldDescriptor.TYPE_UINT32: "uint32",
    FieldDescriptor.TYPE_FIXED32: "uint32",
    FieldDescriptor.TYPE_UINT64: "uint64",
    FieldDescriptor.TYPE_FIXED64: "uint64",
    FieldDescriptor.TYPE_BOOL: "bool",
}


# ░█▀▀░█░░░█▀█░█▀▀░█▀▀░█▀▀░█▀▀
# ░█░░░█░░░█▀█░▀▀█░▀▀█░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░▀▀▀░▀▀▀░▀▀▀


class MessageFields(NamedTuple):
    """One message's fields, by dotted path from its root.

    Attributes
    ----------
    numbers : dict[str, float or list[float]]
        Every number, and every non-empty array of numbers, in the message's order.
        Booleans count as numbers.
    strings : dict[str, str]
        Every string.
    stamp : tuple[str, int] or None
        The path of the message's own timestamp and its value in nanoseconds;
        `None` when it has none, it is zero, which marks a timestamp left unset,
        or it is too large for 64 bits.
    """

    numbers: dict[str, float | list[float]]
    strings: dict[str, str]
    stamp: tuple[str, int] | None


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _stamp_of(times: dict[str, int]) -> tuple[str, int] | None:
    """Pick the message's own timestamp among the times it holds.

    Parameters
    ----------
    times : dict[str, int]
        Every time in the message, in nanoseconds, by dotted path.

    Returns
    -------
    tuple[str, int] or None
        The first of `_STAMP_PATHS` that is set and fits 64 bits, with its value.
    """

    for path in _STAMP_PATHS:
        stamp = times.get(path, 0)
        if stamp != 0 and abs(stamp) <= _MAX_STAMP_NS:
            return path, stamp
    return None


def protobuf_fields(message: Any) -> MessageFields:
    """Read a decoded protobuf message's fields.

    Every declared field is visited, because a zero is absent from the encoded bytes.
    A field that records whether it was set is left out when it was not,
    so no zero is made up for it.

    Parameters
    ----------
    message : Any
        A decoded protobuf message.

    Returns
    -------
    MessageFields
        The message's fields, in declaration order.
    """

    numbers: dict[str, float | list[float]] = {}
    strings: dict[str, str] = {}
    times: dict[str, int] = {}

    def walk(node: Any, prefix: str) -> None:
        """Collect every field of `node` under `prefix`."""

        for field in node.DESCRIPTOR.fields:
            # An enum's number names a category, so it measures nothing.
            if field.enum_type is not None:
                continue
            if field.has_presence and not node.HasField(field.name):
                continue
            path = f"{prefix}{field.name}"
            value = getattr(node, field.name)
            if isinstance(value, Message):
                type_name = value.DESCRIPTOR.full_name
                if type_name == _PROTOBUF_TIMESTAMP:
                    stamp: Any = value
                    times[path] = stamp.seconds * _NS_PER_S + stamp.nanos
                elif type_name != _PROTOBUF_DURATION:
                    walk(value, f"{path}.")
            # What is left with a message type is a map or an array of messages.
            elif field.message_type is not None or isinstance(value, bytes):
                continue
            elif isinstance(value, str):
                strings[path] = value
            elif isinstance(value, bool | int | float):
                numbers[path] = value
            elif len(value) and isinstance(value[0], bool | int | float):
                numbers[path] = list(value)

    walk(message, "")
    return MessageFields(numbers, strings, _stamp_of(times))


def protobuf_dtypes(descriptor: Any) -> dict[str, str]:
    """Map each numeric field of a protobuf message type to its scalar type.

    Parameters
    ----------
    descriptor : Any
        The message type's descriptor.

    Returns
    -------
    dict[str, str]
        Each field's dotted path to a type such as `float64`.
        An array maps under its own path, without an index.
    """

    dtypes: dict[str, str] = {}

    def walk(node: Any, prefix: str, seen: frozenset[str]) -> None:
        """Record every numeric field of `node` under `prefix`."""

        for field in node.fields:
            path = f"{prefix}{field.name}"
            nested = field.message_type
            if nested is None:
                if (dtype := _PROTOBUF_DTYPES.get(field.type)) is not None:
                    dtypes[path] = dtype
            # A type may hold itself, so each branch enters a type once.
            elif nested.full_name not in seen:
                walk(nested, f"{path}.", seen | {nested.full_name})

    walk(descriptor, "", frozenset({descriptor.full_name}))
    return dtypes


def _repeated(field: Any) -> bool:
    """Whether a protobuf field holds a sequence.

    protobuf 6.31 added `is_repeated` and later releases dropped `label`,
    so each version reads the one it has.
    """

    is_repeated = getattr(field, "is_repeated", None)
    if is_repeated is not None:
        return bool(is_repeated)
    return field.label == FieldDescriptor.LABEL_REPEATED


def protobuf_schema(descriptor: Any) -> tuple[str, SchemaTypes]:
    """Describe a protobuf message type and every type below it for the naming rules.

    Parameters
    ----------
    descriptor : Any
        The message type's descriptor.

    Returns
    -------
    tuple[str, SchemaTypes]
        The type's full name, and each type's fields by full name.
        A timestamp, a duration, a map, an enum and binary data are `other`.
    """

    types: SchemaTypes = {}

    def walk(node: Any) -> None:
        """Describe `node` and the types it holds, each once."""

        fields: list[SchemaField] = []
        types[node.full_name] = fields
        for field in node.fields:
            nested = field.message_type
            if field.enum_type is not None:
                kind, type_key = "other", None
            elif nested is not None:
                plain = (
                    nested.full_name
                    not in (
                        _PROTOBUF_TIMESTAMP,
                        _PROTOBUF_DURATION,
                    )
                    and not nested.GetOptions().map_entry
                )
                kind, type_key = (
                    ("message", nested.full_name) if plain else ("other", None)
                )
                if plain and nested.full_name not in types:
                    walk(nested)
            elif field.type == FieldDescriptor.TYPE_STRING:
                kind, type_key = "string", None
            elif field.type in _PROTOBUF_DTYPES:
                kind, type_key = "number", None
            else:
                kind, type_key = "other", None
            fields.append(SchemaField(field.name, kind, _repeated(field), type_key))

    walk(descriptor)
    return descriptor.full_name, types


def _json_time(value: dict[str, Any]) -> int | None:
    """Read a JSON object as a time in nanoseconds, when it is one.

    Parameters
    ----------
    value : dict[str, Any]
        A JSON object.

    Returns
    -------
    int or None
        The time, when the object holds exactly `sec` and `nsec` or `nanosec`,
        both integers; `None` otherwise.
    """

    if len(value) != 2 or "sec" not in value:
        return None
    parts = [value["sec"], *(value[key] for key in _JSON_NANOSECONDS if key in value)]
    # `bool` is an `int` in Python, so the exact type is compared.
    if len(parts) != 2 or any(type(part) is not int for part in parts):
        return None
    return parts[0] * _NS_PER_S + parts[1]


def _json_numbers(values: list[Any]) -> list[float] | None:
    """Read a JSON array as numbers, when it holds nothing else.

    Parameters
    ----------
    values : list[Any]
        A JSON array.

    Returns
    -------
    list[float] or None
        The numbers, with `null` as NaN, since JavaScript writes NaN that way;
        `None` when an item is of another type or no item is a number.
    """

    if not all(
        value is None or isinstance(value, bool | int | float) for value in values
    ):
        return None
    if all(value is None for value in values):
        return None
    return [math.nan if value is None else value for value in values]


def json_fields(data: bytes) -> MessageFields:
    """Parse a JSON message and read its fields.

    Parameters
    ----------
    data : bytes
        The message's bytes.

    Returns
    -------
    MessageFields
        The message's fields, in the order the message holds them.
        A `null` field is left out.

    Raises
    ------
    ValueError
        If the bytes are not valid JSON, hold something other than an object,
        or name a field with text that UTF-8 can't encode.
    """

    message = json.loads(data)
    if not isinstance(message, dict):
        raise ValueError("message is not a JSON object")

    numbers: dict[str, float | list[float]] = {}
    strings: dict[str, str] = {}
    times: dict[str, int] = {}

    def walk(node: dict[str, Any], prefix: str) -> None:
        """Collect every field of `node` under `prefix`."""

        for name, value in node.items():
            path = f"{prefix}{name}"
            # JSON can escape half of a surrogate pair, which no column name can hold.
            path.encode()
            if isinstance(value, str):
                strings[path] = value
            elif isinstance(value, bool | int | float):
                numbers[path] = value
            elif isinstance(value, list):
                if (array := _json_numbers(value)) is not None:
                    numbers[path] = array
            elif isinstance(value, dict):
                if (time := _json_time(value)) is not None:
                    times[path] = time
                else:
                    walk(value, f"{path}.")

    walk(message, "")
    return MessageFields(numbers, strings, _stamp_of(times))
