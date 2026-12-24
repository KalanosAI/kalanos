"""Reads the arrays of messages in an MCAP topic as named elements.

A `tf2_msgs/TFMessage` holds an array of transforms, a `control_msgs/DynamicJointState`
an array of interface values: each element is one frame pair, joint or body,
and its numbers mean something only under its name.
Whether and how an array's elements are named is read once from the message schema,
so it holds for any message type, in ROS 2, protobuf or JSON:

1. a frame pair, `<parent frame>-><child frame>`, from a `header.frame_id`
   or a `parent_frame_id`, and a `child_frame_id`;
2. the element's one string field named `name` or ending in `_name`;
3. the one other string array beside the array in its parent, read index by index.

An array matching none of them is left out.
Each publisher on a topic sends the same elements in every message,
so the elements a message carries, its shape, group into one stream per publisher.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import dataclasses
import functools
import logging
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀▀░█░█░█▀▄░█▀█░▀█▀░▀█▀░█▀█░█▀█
# ░█░░░█░█░█░█░█▀▀░░█░░█░█░█░█░█▀▄░█▀█░░█░░░█░░█░█░█░█
# ░▀▀▀░▀▀▀░▀░▀░▀░░░▀▀▀░▀▀▀░▀▀▀░▀░▀░▀░▀░░▀░░▀▀▀░▀▀▀░▀░▀

logger = logging.getLogger(__name__)


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

# A name present in less than this share of a topic's messages, at the median,
# names a transient thing, such as a tracked detection.
# Measured on census bags: streaming topics sit at 0.99 or above,
# detections whose ids rotate every few messages at 0.4 or below.
_PERSISTENCE = 0.5

# The most publishers, as distinct element shapes, one topic may hold.
# The most measured on a census topic is 7 (`/diagnostics`);
# tracked detections reach dozens.
_GROUP_CAP = 16

# A shape missing elements its publisher sends in others is a damaged message
# when it is this rare against that publisher's full shape.
_RARE_SHARE = 0.05

# The suffix that marks an array of messages in a field template.
_ARRAY = "[]"

# What a JSON message holds besides objects, none of which has fields.
_JSON_VALUES = (str, int, float, list)


# ░█▀▀░█░░░█▀█░█▀▀░█▀▀░█▀▀░█▀▀
# ░█░░░█░░░█▀█░▀▀█░▀▀█░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░▀▀▀░▀▀▀░▀▀▀


class SchemaField(NamedTuple):
    """One field of a message type, as the naming rules need to see it.

    Attributes
    ----------
    name : str
        The field's name.
    kind : str
        `number`, `string`, `message`, `header` for a `std_msgs/Header`
        or a JSON `header` object with a `frame_id`,
        or `other` for anything carrying no value to name or grade.
    array : bool
        Whether the field holds a sequence.
    type_key : str or None
        A `message` field's type, a key of the schema's types; `None` otherwise.
    """

    name: str
    kind: str
    array: bool
    type_key: str | None = None


# Each message type a schema declares, to its fields in declaration order.
SchemaTypes = dict[str, list[SchemaField]]


@dataclasses.dataclass(frozen=True)
class ElementRule:
    """How one array of messages in a topic is named.

    Attributes
    ----------
    template : str
        The array's path with each array of messages marked,
        such as `transforms[]` or `rigidbodies[].markers[]`.
    parent : str or None
        The template of the array the field sits in; `None` at the message root.
    path : tuple[str, ...]
        The attributes leading from the parent element, or the root, to the array.
    kind : str
        `frame_pair`, `name_field`, `parallel` or `unnamed`.
    name_path : tuple[str, ...]
        For `name_field`, the element's name field.
        For `parallel`, the path from the parent to its string array.
        For `frame_pair`, `("parent_frame_id",)` when the element names its parent
        frame in that field; empty when it does so in its `header`.
    inner : tuple[str, str] or None
        The element's one numeric array and the one string array that names its values.
    """

    template: str
    parent: str | None
    path: tuple[str, ...]
    kind: str
    name_path: tuple[str, ...] = ()
    inner: tuple[str, str] | None = None


# What reading one element gives: its numbers by dotted path,
# its own timestamp in nanoseconds with the field it came from, or `None`.
ElementLeaves = tuple[dict[str, float], tuple[str, int] | None]


@dataclasses.dataclass
class _Series:
    """The values one named element took, by column, in the messages carrying it."""

    template: str
    indices: list[int]
    stamps: list[tuple[str, int] | None]
    columns: dict[str, list[float]]
    # Each column's field in the element, for its type: an inner value names its array.
    sources: dict[str, str]


@dataclasses.dataclass(frozen=True)
class ElementGroup:
    """The elements one publisher sends together, read as one stream.

    Attributes
    ----------
    name : str
        `<array path>.<element>`, after the group's first element key in sorted order.
    indices : list[int]
        The topic's message indices carrying exactly this group.
    columns : dict[str, list[float]]
        Each channel's values, aligned with `indices`.
    stamps : list[int] or None
        Each message's element timestamp, when every element of the group
        comes from one array and carries one identical non-zero stamp in every message.
    stamp_field : str or None
        The template field `stamps` came from, such as `transforms[].header.stamp`.
    dtypes : dict[str, str]
        Each channel's field path in the schema, for its type.
    full : bool
        Whether the group is in every message of the topic.
    """

    name: str
    indices: list[int]
    columns: dict[str, list[float]]
    stamps: list[int] | None
    stamp_field: str | None
    dtypes: dict[str, str]
    full: bool


class TopicElements:
    """Collects one topic's named elements, message by message, into columns.

    Parameters
    ----------
    rules : list[ElementRule]
        The topic's rules, from `element_rules`.
    leaves : Callable[[Any, dict[str, int]], ElementLeaves]
        Reads one element's numbers and timestamp; it records each array
        left out for its length in the dict it is given.
    """

    def __init__(
        self,
        rules: list[ElementRule],
        leaves: Callable[[Any, dict[str, int]], ElementLeaves],
    ) -> None:
        self._leaves = leaves
        self._children: dict[str | None, list[ElementRule]] = defaultdict(list)
        for rule in rules:
            self._children[rule.parent].append(rule)
        self.count = 0
        self.series: dict[str, _Series] = {}
        # Each message's element keys, interned: most messages repeat a shape.
        self._shapes: dict[tuple[str, ...], tuple[str, ...]] = {}
        self.shapes: list[tuple[str, ...]] = []
        self.unnamed: set[str] = set()
        self.unusable: set[str] = set()
        # Parallel lists whose names don't match their array's length.
        self.mismatched: set[str] = set()
        # Fields with an element that lost a column partway through the topic.
        self.narrowed: set[str] = set()
        # Fields `groups` left out; every field when it gave no group.
        self.dropped: set[str] = set()
        # Each element array left out for its length, by `<template>.<field>`.
        self.long: dict[str, dict[str, int]] = defaultdict(dict)

    def add(self, decoded: Any) -> None:
        """Read one message's elements, in message order."""

        keys: list[str] = []
        self._visit(decoded, None, "", keys)
        shape = tuple(keys)
        self.shapes.append(self._shapes.setdefault(shape, shape))
        self.count += 1

    def _names(self, rule: ElementRule, node: Any, items: Any) -> list[str] | None:
        """Name each element of one array; `None` when the names can't be read."""

        if rule.kind == "frame_pair":
            return [_frame_pair(item, rule) for item in items]
        if rule.kind == "name_field":
            return [_text(_attribute(item, rule.name_path)) for item in items]
        names = [_text(name) for name in _items(node, rule.name_path)]
        return names if len(names) == len(items) else None

    def _visit(
        self, node: Any, parent: str | None, prefix: str, keys: list[str]
    ) -> None:
        """Read the arrays under `node`, an element of `parent` or the root."""

        for rule in self._children.get(parent, ()):
            if rule.template in self.unusable or rule.template in self.mismatched:
                continue
            items = _items(node, rule.path)
            if not items:
                continue
            if rule.kind == "unnamed":
                self.unnamed.add(rule.template)
                continue
            names = self._names(rule, node, items)
            if names is None:
                self.mismatched.add(rule.template)
                continue
            if "" in names or len(set(names)) != len(names):
                self.unusable.add(rule.template)
                continue
            for item, name in zip(items, names, strict=True):
                key = f"{prefix}{'.'.join(rule.path)}.{name}"
                long = self.long[rule.template]
                row, stamp = self._leaves(item, long)
                sources = {column: column for column in row}
                if rule.inner is not None:
                    row, sources = _name_inner(item, rule.inner, row)
                if row:
                    self._record(key, rule.template, row, stamp, sources)
                    keys.append(key)
                self._visit(item, rule.template, f"{key}.", keys)

    def _record(
        self,
        key: str,
        template: str,
        row: dict[str, float],
        stamp: tuple[str, int] | None,
        sources: dict[str, str],
    ) -> None:
        """Append one element's values to its columns."""

        series = self.series.get(key)
        if series is None:
            series = _Series(template, [], [], {column: [] for column in row}, sources)
            self.series[key] = series
        elif row.keys() != series.columns.keys():
            # A column missing from one message is dropped from them all,
            # so every column stays aligned with `indices`.
            for column in [c for c in series.columns if c not in row]:
                del series.columns[column]
                self.narrowed.add(template)
        series.indices.append(self.count)
        series.stamps.append(stamp)
        for column, values in series.columns.items():
            values.append(row[column])

    def groups(self, path: Any, topic: str, taken: Sequence[str]) -> list[ElementGroup]:
        """Group the topic's elements by publisher, leaving out what can't be named.

        Logs one warning per field left out, and per topic for damaged messages,
        a topic over the group cap, and groups with fewer than 2 samples.

        Parameters
        ----------
        path : Any
            The file, for the warnings.
        topic : str
            The topic, for the warnings.
        taken : Sequence[str]
            The channel names the topic's own message fields already use.

        Returns
        -------
        list[ElementGroup]
            One group per publisher with at least 2 samples, in name order.
        """

        for template in sorted(self.unnamed):
            logger.warning(
                "%s: topic %r field %r is an array of messages without names, "
                "leaving it out",
                path,
                topic,
                template,
            )
        for template in sorted(self.narrowed):
            logger.warning(
                "%s: topic %r field %r has an element whose channels changed across "
                "messages; keeping only the channels every message carries",
                path,
                topic,
                template,
            )
        dropped = self.dropped = self.unusable | self.mismatched
        for template in sorted(self.mismatched):
            logger.warning(
                "%s: topic %r field %r has a different number of elements than "
                "the names beside it, leaving it out",
                path,
                topic,
                template,
            )
        for template in sorted(self.unusable):
            logger.warning(
                "%s: topic %r field %r repeats an element name or leaves one blank, "
                "leaving it out",
                path,
                topic,
                template,
            )

        # A column left out of one message is gone from the element altogether.
        keys_by_template: dict[str, list[str]] = defaultdict(list)
        for key, series in self.series.items():
            if series.columns:
                keys_by_template[series.template].append(key)

        for template, keys in sorted(keys_by_template.items()):
            if template in dropped:
                continue
            # A name sent once, as a static transform is, says nothing of churn;
            # its group is left out for being too short.
            spans = [
                (series.indices[-1] - series.indices[0] + 1) / self.count
                for key in keys
                if len((series := self.series[key]).indices) > 1
            ]
            if not spans:
                continue
            median = statistics.median(spans)
            if median < _PERSISTENCE:
                dropped.add(template)
                logger.warning(
                    "%s: topic %r field %r has %d element names, present in a "
                    "median %.0f%% of its messages; leaving it out as transient",
                    path,
                    topic,
                    template,
                    len(keys),
                    median * 100,
                )

        # Element names are free text, so two may spell one channel name.
        dropped |= self._collisions(path, topic, taken, keys_by_template, dropped)

        alive = {
            key
            for keys in keys_by_template.values()
            for key in keys
            if not self._is_dropped(self.series[key].template)
        }
        # Each message's shape, from the elements kept.
        by_shape: dict[frozenset[str], list[int]] = defaultdict(list)
        cache: dict[tuple[str, ...], frozenset[str]] = {}
        for index, keys in enumerate(self.shapes):
            shape = cache.get(keys)
            if shape is None:
                shape = cache[keys] = frozenset(key for key in keys if key in alive)
            # A message carrying no element adds nothing to group.
            if shape:
                by_shape[shape].append(index)

        # A rare shape inside one publisher's shape is a damaged message.
        counts = Counter({shape: len(indices) for shape, indices in by_shape.items()})
        damaged = 0
        for shape, count in list(counts.items()):
            parents = [
                other
                for other, other_count in counts.items()
                if shape < other and count <= _RARE_SHARE * other_count
            ]
            if len(parents) == 1:
                damaged += count
                del by_shape[shape]
        if damaged:
            logger.warning(
                "%s: topic %r left out %d message(s) missing an element their "
                "publisher sends in others",
                path,
                topic,
                damaged,
            )

        # Too many publishers means the shapes are not publishers.
        if len(by_shape) > _GROUP_CAP:
            self.dropped |= keys_by_template.keys()
            logger.warning(
                "%s: topic %r has %d element groups, over the limit of %d, "
                "leaving its element fields out",
                path,
                topic,
                len(by_shape),
                _GROUP_CAP,
            )
            return []

        groups = []
        short = 0
        for shape, indices in by_shape.items():
            if len(indices) < 2:
                short += 1
                continue
            groups.append(self._group(sorted(shape), indices))
        if short:
            logger.warning(
                "%s: topic %r has %d element group(s) with fewer than 2 samples, "
                "skipping them",
                path,
                topic,
                short,
            )
        # A publisher whose elements include another's smallest one
        # would give its stream the same name.
        names = Counter(group.name for group in groups)
        if shared := sorted(name for name, count in names.items() if count > 1):
            self.dropped |= keys_by_template.keys()
            logger.warning(
                "%s: topic %r has element groups that share their first element %r, "
                "leaving its element fields out",
                path,
                topic,
                shared[0],
            )
            return []
        return sorted(groups, key=lambda group: group.name)

    def long_arrays(self) -> dict[str, int]:
        """The element arrays left out for their length, in the fields `groups` kept.

        Returns
        -------
        dict[str, int]
            Each array's longest length, by `<template>.<field>`.
        """

        return {
            f"{template}.{field}": length
            for template, arrays in self.long.items()
            if not self._is_dropped(template)
            for field, length in arrays.items()
        }

    def _is_dropped(self, template: str) -> bool:
        """Whether `template` was left out, itself or with an array it sits under."""

        return any(
            template == gone or template.startswith(f"{gone}.") for gone in self.dropped
        )

    def _collisions(
        self,
        path: Any,
        topic: str,
        taken: Sequence[str],
        keys_by_template: dict[str, list[str]],
        dropped: set[str],
    ) -> set[str]:
        """Find the fields whose elements would spell a channel name twice."""

        owner: dict[str, str | None] = dict.fromkeys(taken)
        colliding: dict[str, str] = {}
        for template, keys in sorted(keys_by_template.items()):
            if template in dropped:
                continue
            for key in keys:
                for column in self.series[key].columns:
                    channel = f"{key}.{column}"
                    if channel in owner:
                        colliding.setdefault(template, channel)
                        if (other := owner[channel]) is not None:
                            colliding.setdefault(other, channel)
                    else:
                        owner[channel] = template
        for template, channel in sorted(colliding.items()):
            logger.warning(
                "%s: topic %r field %r gives two elements the same channel name %r, "
                "leaving it out",
                path,
                topic,
                template,
                channel,
            )
        return set(colliding)

    def _group(self, keys: list[str], indices: list[int]) -> ElementGroup:
        """Gather one group's columns and clock over the messages carrying it."""

        columns: dict[str, list[float]] = {}
        dtypes: dict[str, str] = {}
        stamps_by_key: list[list[tuple[str, int] | None]] = []
        for key in keys:
            series = self.series[key]
            # Both lists are in message order, so one pass aligns them.
            positions = []
            position = 0
            for index in indices:
                while series.indices[position] != index:
                    position += 1
                positions.append(position)
            for column, values in series.columns.items():
                columns[f"{key}.{column}"] = [values[p] for p in positions]
                dtypes[f"{key}.{column}"] = (
                    f"{series.template}.{series.sources[column]}"
                )
            stamps_by_key.append([series.stamps[p] for p in positions])

        templates = {self.series[key].template for key in keys}
        stamps: list[int] | None = None
        stamp_field: str | None = None
        if len(templates) == 1:
            first = stamps_by_key[0]
            fields = {stamp[0] for stamp in first if stamp is not None}
            if (
                len(fields) == 1
                and all(stamp is not None for stamp in first)
                and all(other == first for other in stamps_by_key[1:])
            ):
                stamps = [stamp[1] for stamp in first if stamp is not None]
                stamp_field = f"{templates.pop()}.{fields.pop()}"
        return ElementGroup(
            name=keys[0],
            indices=indices,
            columns=columns,
            stamps=stamps,
            stamp_field=stamp_field,
            dtypes=dtypes,
            full=len(indices) == self.count,
        )


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _has_numbers(type_key: str, types: SchemaTypes, seen: frozenset[str]) -> bool:
    """Whether a message type holds a number anywhere below it."""

    for field in types.get(type_key, ()):
        if field.kind == "number":
            return True
        if (
            field.kind == "message"
            and field.type_key is not None
            and field.type_key not in seen
            and _has_numbers(field.type_key, types, seen | {field.type_key})
        ):
            return True
    return False


def _naming(
    fields: list[SchemaField], siblings: list[SchemaField], array: str
) -> tuple[str, tuple[str, ...]]:
    """Pick the rule naming an array's elements, from their type and their parent's.

    Returns
    -------
    tuple[str, tuple[str, ...]]
        The rule's kind and its `name_path` relative to the element or the parent.
    """

    strings = {f.name for f in fields if f.kind == "string" and not f.array}
    has_header = any(f.kind == "header" for f in fields)
    if "child_frame_id" in strings and "parent_frame_id" in strings:
        return "frame_pair", ("parent_frame_id",)
    if "child_frame_id" in strings and has_header:
        return "frame_pair", ()
    # `id` and `label` are left out: detections rename their ids as they come
    # and go, and a MultiArrayDimension's label describes a layout.
    named = [name for name in strings if name == "name" or name.endswith("_name")]
    if len(named) == 1:
        return "name_field", (named[0],)
    lists = [
        f.name for f in siblings if f.kind == "string" and f.array and f.name != array
    ]
    if len(lists) == 1:
        return "parallel", (lists[0],)
    return "unnamed", ()


def _inner_names(fields: list[SchemaField]) -> tuple[str, str] | None:
    """Find an element's one numeric array and the one string array naming it."""

    numbers = [f.name for f in fields if f.kind == "number" and f.array]
    strings = [f.name for f in fields if f.kind == "string" and f.array]
    if len(numbers) == 1 and len(strings) == 1:
        return numbers[0], strings[0]
    return None


def element_rules(root: str, types: SchemaTypes) -> list[ElementRule]:
    """Read from a schema how each array of messages in it is named.

    An unnamed array whose elements hold no number is left out silently,
    as it has nothing to grade.

    Parameters
    ----------
    root : str
        The message type, a key of `types`.
    types : SchemaTypes
        Every type the schema declares.

    Returns
    -------
    list[ElementRule]
        One rule per array of messages, a parent's before its children's.
        Arrays inside an unnamed array get none.
    """

    rules: list[ElementRule] = []

    def walk(
        type_key: str, path: tuple[str, ...], parent: str | None, seen: frozenset[str]
    ) -> None:
        """Find the arrays of messages in `type_key`, reached by `path`."""

        siblings = types.get(type_key, [])
        for field in siblings:
            nested = field.type_key
            if field.kind != "message" or nested is None or nested not in types:
                continue
            # A type may hold itself, so each branch enters a type once.
            if nested in seen:
                continue
            at = (*path, field.name)
            if not field.array:
                walk(nested, at, parent, seen | {nested})
                continue
            template = ".".join(filter(None, (parent, *at))) + _ARRAY
            fields = types[nested]
            kind, name_path = _naming(fields, siblings, field.name)
            if kind == "unnamed":
                if _has_numbers(nested, types, frozenset({nested})):
                    rules.append(ElementRule(template, parent, at, kind))
                continue
            if kind == "parallel":
                name_path = (*path, *name_path)
            rules.append(
                ElementRule(template, parent, at, kind, name_path, _inner_names(fields))
            )
            walk(nested, (), template, seen | {nested})

    walk(root, (), None, frozenset({root}))
    return rules


def _attribute(node: Any, path: Sequence[str]) -> Any:
    """Follow a path of fields from `node`; `None` where a JSON message lacks one."""

    for name in path:
        if isinstance(node, dict):
            node = node.get(name)
        elif node is None or isinstance(node, _JSON_VALUES):
            return None
        else:
            node = getattr(node, name)
    return node


def _items(node: Any, path: Sequence[str]) -> Any:
    """Read the array at `path`; empty where a JSON message holds no array there."""

    value = _attribute(node, path)
    if value is None or (isinstance(node, dict) and not isinstance(value, list)):
        return ()
    return value


def _text(value: Any) -> str:
    """Read an element's name; blank when it can't be a channel's.

    A JSON message may hold another type where its schema declares a string,
    or half of a surrogate pair, which no column name can hold.
    """

    if not isinstance(value, str):
        return ""
    try:
        value.encode()
    except UnicodeEncodeError:
        return ""
    return value


def _frame_pair(item: Any, rule: ElementRule) -> str:
    """Name a transform `<parent>-><child>`; blank when either frame is."""

    parent = _text(_attribute(item, rule.name_path or ("header", "frame_id")))
    child = _text(_attribute(item, ("child_frame_id",)))
    return f"{parent}->{child}" if parent and child else ""


def _name_inner(
    item: Any, inner: tuple[str, str], row: dict[str, float]
) -> tuple[dict[str, float], dict[str, str]]:
    """Rename an element's numeric array by the string array beside it.

    Parameters
    ----------
    item : Any
        The decoded element.
    inner : tuple[str, str]
        The numeric array's field and its names' field.
    row : dict[str, float]
        The element's numbers, the array's under `<field>_<index>`.

    Returns
    -------
    tuple[dict[str, float], dict[str, str]]
        The row with each value of the array under its name,
        when the names are as many as the values, distinct and not blank;
        and each column's field, for its type.
    """

    field, names_field = inner
    columns, sources = _inner_columns(
        field, tuple(_text(name) for name in _items(item, (names_field,))), tuple(row)
    )
    return dict(zip(columns, row.values(), strict=True)), sources


# Elements repeat their names and columns from message to message.
@functools.lru_cache(maxsize=4096)
def _inner_columns(
    field: str, names: tuple[str, ...], columns: tuple[str, ...]
) -> tuple[tuple[str, ...], dict[str, str]]:
    """Name an element's columns for `_name_inner`, and give each column's field."""

    values = [
        column
        for column in columns
        if (parts := column.rpartition("_"))[0] == field and parts[2].isdigit()
    ]
    if (
        not names
        or len(values) != len(names)
        or "" in names
        or len(set(names)) != len(names)
        # A name that is also another column would overwrite that column's value.
        or not set(names).isdisjoint(set(columns) - set(values))
    ):
        return columns, {column: column for column in columns}
    renamed = dict(zip(values, names, strict=True))
    return (
        tuple(renamed.get(column, column) for column in columns),
        {
            renamed.get(column, column): field if column in renamed else column
            for column in columns
        },
    )
