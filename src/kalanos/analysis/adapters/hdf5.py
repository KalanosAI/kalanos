"""HDF5 has no episode convention, so boundaries are inferred from group structure.

Treating `shape[0]` as the time axis is this adapter's assumption, not a format
guarantee.

An episode is timed from its own time dataset when it records one — a 1-D
`timestamps`, `time`, `t` (or similar) dataset, as robomimic and
Isaac Lab demos often carry. It is read in seconds (its unit inferred from its step
size), judged regular or not from its own gaps, and not graded as a channel. An
episode without one falls back to a timebase synthesised from the declared rate,
whose regular grid does not certify capture timing. The declared rate is read from
the episodes' parent group, else the file root: a numeric attribute such as `fps` or
`control_freq`, else `env_kwargs.control_freq` inside robomimic's JSON `env_args`
attribute.

`next_obs` groups are not read: robomimic-style files store there the same
observations as `obs`, one step later. A dataset whose name repeats within an
episode, such as `left/joint_pos` and `right/joint_pos`, is named by its path in
the episode group; a dataset with a unique name keeps its name.

Sibling groups named after a recording's streams (`action`, `state`, `obs`,
`observation` and their plurals) are never episodes, and neither is a group
holding only scalars or strings, such as `additional_info/frequency`.
A group with fewer than two episode candidates and a stream group among its
children is one recording, read as the whole file.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import json
import logging
import math
import posixpath
from collections import Counter, deque
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from typing import Any, NamedTuple

# External
import polars as pl
from upath import UPath

# Internal
from kalanos.analysis.adapters.registry import adapter
from kalanos.analysis.entry_points import MissingDependency
from kalanos.analysis.inference.labels import constant_label
from kalanos.analysis.inference.regularity import regularity
from kalanos.analysis.inference.roles import roles
from kalanos.analysis.inference.tasks import (
    as_task_list,
    dataset_tasks,
    non_text_tasks,
)
from kalanos.analysis.inference.timestamp import infer_unit
from kalanos.analysis.models.adapters import AdapterRefusal, DatasetInfo
from kalanos.analysis.models.dictionary import Dictionary
from kalanos.analysis.models.domain import (
    UNMAPPED_TAXONOMY_PREFIX,
    Channel,
    Clock,
    ClockInfo,
    ClockOrigin,
    Episode,
    FramePayload,
    Kind,
    OriginEvidence,
    Stream,
    TimestampDtype,
)
from kalanos.assets.dictionary import load_default_dictionary


# Dependencies added by the hdf5 adapter
# Optional better error handling
try:
    import h5py
except ImportError as exc:
    raise MissingDependency("kalanos", "hdf5") from exc


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀▀░█░█░█▀▄░█▀█░▀█▀░▀█▀░█▀█░█▀█
# ░█░░░█░█░█░█░█▀▀░░█░░█░█░█░█░█▀▄░█▀█░░█░░░█░░█░█░█░█
# ░▀▀▀░▀▀▀░▀░▀░▀░░░▀▀▀░▀▀▀░▀▀▀░▀░▀░▀░▀░░▀░░▀▀▀░▀▀▀░▀░▀

logger = logging.getLogger(__name__)


class _Layout(NamedTuple):
    """Where a file's episode boundaries are, and how deep to read inside one.

    Attributes
    ----------
    container : h5py.Group
        The group holding the episodes, checked for a declared rate.
    episodes : list[h5py.Group]
        One group per episode, name-sorted.
    whole_file : bool
        Whether the file is read as a single recording,
        which is read to any depth rather than one level.
    """

    container: h5py.Group
    episodes: list[h5py.Group]
    whole_file: bool


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀


# A structural guess other HDF5-based formats could coincidentally satisfy,
# so this must never outrank a format-specific reader.
# docs/ADAPTERS.md puts that band at 0.3.
_CONFIDENCE = 0.3

# A group needs at least this many dataset-bearing sibling groups
# before its children are read as episodes, rather than as one more level to search.
_MIN_SIBLING_GROUPS = 2

_RATE_ATTRS = ("fps", "control_freq", "rate_hz", "frequency_hz")

# robomimic keeps its rate in a JSON string attribute, not a numeric one.
_ENV_ARGS_ATTR = "env_args"
_ENV_ARGS_RATE_PATH = ("env_kwargs", "control_freq")

# Assumed when no rate is declared, so every stream still gets a timebase.
# This is the timebase itself, not a fact learned from the file.
_FALLBACK_RATE_HZ = 1.0

# Dataset dtypes read as a channel: float, signed and unsigned int, bool.
# Excludes strings and opaque objects, such as a stashed simulator model.
_NUMERIC_KINDS = frozenset("fiub")

# Beyond its leading (assumed-time) axis, a dataset ranked above this is
# image-shaped rather than a scalar or vector channel.
_MAX_CHANNEL_RANK = 2

# An episode's own time dataset, when it records one (robomimic and Isaac Lab
# demos often do): matched on the dataset's last path segment. It becomes the
# episode's recorded timebase; the name alone establishes no capture origin.
_TIME_DATASET_NAMES = frozenset({"t", "ts", "time", "times", "timestamp", "timestamps"})

# robomimic-style `next_obs` is `obs` shifted one step: reading it would grade every
# observation twice.
_SKIPPED_GROUPS = frozenset({"next_obs"})

# Groups that hold one recording's streams, never an episode each.
# Matched case-insensitively.
_STREAM_GROUP_NAMES = frozenset(
    {"action", "actions", "state", "states", "obs", "observation", "observations"}
)

# Episode-group attributes that hold the instruction the episode was recorded under,
# tried in order; the first present wins.
_TASK_ATTRS = ("task", "language_instruction", "instruction", "lang", "language")

# Seconds per unit, for a time dataset whose unit is read from its step size.
_SECONDS_PER_UNIT = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


@contextmanager
def _open_store(path: UPath) -> Generator[h5py.File, None, None]:
    """Open `path` as an HDF5 store, from a UPath-generic binary handle.

    Yields
    ------
    h5py.File
        The open store, closed along with the underlying handle on exit.
    """

    with path.open("rb") as handle, h5py.File(handle, "r") as store:
        yield store


def _direct_datasets(group: h5py.Group) -> list[tuple[str, h5py.Dataset]]:
    """List the datasets directly inside `group`, as `(name, dataset)`."""

    return [
        (name, item) for name, item in group.items() if isinstance(item, h5py.Dataset)
    ]


def _shallow_datasets(group: h5py.Group) -> list[tuple[str, h5py.Dataset]]:
    """List `group`'s own datasets, plus those directly under its child groups.

    Keyed by leaf name, like `_deep_datasets`: two datasets sharing a leaf name
    under different subgroups arrive as two entries with the same key, and
    `_episode_streams` names those by their path in the group instead.
    Child groups named in `_SKIPPED_GROUPS` are not read.
    """

    found = list(_direct_datasets(group))
    for name, item in group.items():
        if not isinstance(item, h5py.Group):
            continue
        if name in _SKIPPED_GROUPS:
            logger.debug("%s: skipping %r", group.name, name)
            continue
        found.extend(_direct_datasets(item))
    return found


def _deep_datasets(group: h5py.Group) -> list[tuple[str, h5py.Dataset]]:
    """List every dataset reachable from `group`, at any depth.

    Breadth-first and cycle-guarded: the HDF5 group hierarchy is a directed graph
    that may contain a hard link back to an ancestor,
    so an unguarded walk would not terminate.
    Groups named in `_SKIPPED_GROUPS` are not entered.
    """

    found: list[tuple[str, h5py.Dataset]] = []
    queue: deque[h5py.Group] = deque([group])
    visited = {group.id}
    while queue:
        current = queue.popleft()
        for name, item in current.items():
            if isinstance(item, h5py.Dataset):
                found.append((name, item))
            elif name in _SKIPPED_GROUPS:
                logger.debug("%s: skipping %r", current.name, name)
            elif item.id not in visited:
                visited.add(item.id)
                queue.append(item)
    return found


def _is_stream_group(name: str) -> bool:
    """Say whether a group's name marks it as one of a recording's streams."""

    return name.lower() in _STREAM_GROUP_NAMES


def _is_metadata_dataset(dataset: h5py.Dataset) -> bool:
    """Say whether a dataset is metadata: no dataspace, rank 0, or strings.

    Reads the dataset's shape and dtype only, never its values,
    so `describe()` stays a structural read.
    """

    if dataset.shape is None or dataset.ndim == 0:
        return True
    return (
        dataset.dtype.kind in "SU" or h5py.check_string_dtype(dataset.dtype) is not None
    )


def _is_metadata_only(datasets: list[tuple[str, h5py.Dataset]]) -> bool:
    """Say whether `datasets` is non-empty and every one of them is metadata."""

    return bool(datasets) and all(
        _is_metadata_dataset(dataset) for _, dataset in datasets
    )


def _find_episodes(root: h5py.Group) -> _Layout | None:
    """Find where in `root`'s tree the episode boundaries are.

    Breadth-first from `root`. A child group is an episode candidate when it
    holds a dataset at any depth, those datasets are not all metadata
    (scalars or strings), and its name is not a stream group's.
    The shallowest group with at least `_MIN_SIBLING_GROUPS` candidates
    becomes the episode container, and those candidates are the episodes.
    Failing that, a group with a dataset-bearing stream group among its
    children makes the file one recording.
    The split is checked first, so a group with enough candidates is split
    even when it also holds a stream group.
    When neither is found anywhere, the file is one episode if it holds a
    dataset at any depth, and unreadable if it holds none.
    Groups named in `_SKIPPED_GROUPS` are neither episodes nor searched.

    Returns
    -------
    _Layout or None
        The layout found, or `None` when there is nothing to read.
    """

    queue: deque[h5py.Group] = deque([root])
    visited = {root.id}
    while queue:
        group = queue.popleft()
        children = [
            (name, item)
            for name, item in group.items()
            if isinstance(item, h5py.Group) and name not in _SKIPPED_GROUPS
        ]
        candidates = []
        holds_stream_group = False
        for name, child in children:
            found = _deep_datasets(child)
            if not found:
                continue
            if _is_stream_group(name):
                holds_stream_group = True
            elif not _is_metadata_only(found):
                candidates.append(child)
        if len(candidates) >= _MIN_SIBLING_GROUPS:
            candidates.sort(key=lambda candidate: str(candidate.name))
            return _Layout(group, candidates, whole_file=False)
        if holds_stream_group:
            return _Layout(root, [root], whole_file=True)
        for _, child in children:
            if child.id not in visited:
                visited.add(child.id)
                queue.append(child)

    if not _deep_datasets(root):
        return None
    return _Layout(root, [root], whole_file=True)


def _env_args_rate(group: h5py.Group) -> float | None:
    """Read the rate robomimic nests in `group`'s JSON `env_args` attribute.

    Parameters
    ----------
    group : h5py.Group
        The group whose attributes are checked.

    Returns
    -------
    float | None
        `env_kwargs.control_freq` from `env_args`,
        or None when the attribute is missing, isn't JSON, lacks that key,
        or holds no finite positive number.
    """

    raw = group.attrs.get(_ENV_ARGS_ATTR)
    if not isinstance(raw, (str, bytes)):
        return None
    try:
        # Bad UTF-8 raises UnicodeDecodeError, a ValueError.
        value = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
    except (ValueError, RecursionError) as exc:
        logger.debug("%s: unreadable %r, ignoring: %s", group.name, _ENV_ARGS_ATTR, exc)
        return None

    for key in _ENV_ARGS_RATE_PATH:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    if isinstance(value, bool):
        return None
    try:
        rate = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(rate) or rate <= 0:
        return None
    return rate


def _declared_rate(container: h5py.Group, root: h5py.Group) -> float | None:
    """Read the rate declared on `container`, else on `root`.

    On each group, the flat attributes in `_RATE_ATTRS` are tried in order,
    then robomimic's `env_args` at `env_kwargs.control_freq`.

    Parameters
    ----------
    container : h5py.Group
        The group holding the episodes.
    root : h5py.Group
        The file's root group.

    Returns
    -------
    float | None
        The first finite positive rate found, or None when neither group declares one.
    """

    for group in (container, root):
        for attr_name in _RATE_ATTRS:
            value = group.attrs.get(attr_name)
            if value is None:
                continue
            rate = float(value)
            if math.isfinite(rate) and rate > 0:
                return rate
        rate = _env_args_rate(group)
        if rate is not None:
            return rate
    return None


def _is_channel_shaped(dataset: h5py.Dataset) -> bool:
    """Say whether a dataset is a numeric series this adapter reads as channels."""

    return (
        dataset.dtype.kind in _NUMERIC_KINDS and 1 <= dataset.ndim <= _MAX_CHANNEL_RANK
    )


def _channels_for(
    key: str, width: int, dictionary: Dictionary, source_dtype: str | None
) -> list[Channel]:
    """Resolve one dataset's channels, named after the key and indexed by column."""

    names = [key] if width == 1 else [f"{key}_{index}" for index in range(width)]
    axis_by_name = {role.column: role.axis for role in roles(names, dictionary)}
    return [
        Channel(name=name, axis=axis_by_name[name], source_dtype=source_dtype)
        for name in names
    ]


def _taxonomy_type(key: str, dictionary: Dictionary) -> str:
    """Resolve one dataset key's taxonomy type, or type it `unmapped.<key>`."""

    [role] = roles([key], dictionary)
    return role.taxonomy_type or f"{UNMAPPED_TAXONOMY_PREFIX}.{key}"


def _series_stream(
    key: str,
    dataset: h5py.Dataset,
    timestamps: pl.Series,
    dictionary: Dictionary,
    source_path: UPath,
    *,
    source_field: str,
    clock: Clock,
    timestamp_dtype: TimestampDtype,
    is_regular: bool = False,
) -> Stream:
    """Build one series Stream for `key`, one column per channel of `dataset`.

    Parameters
    ----------
    key : str
        The dataset's own name, which names the channels and the taxonomy type.
    dataset : h5py.Dataset
        The dataset to read, eagerly.
    timestamps : pl.Series
        The episode's own timestamps, shared across every one of its streams.
    dictionary : Dictionary
        The taxonomy to resolve `key` and its channel names against.
    source_path : UPath
        The file this stream was read from.
    source_field : str
        The stream's name in the episode: `key`, or the dataset's path in the
        episode group when `key` repeats there.
    clock : Clock
        The clock the episode's timestamps are on.
    timestamp_dtype : TimestampDtype
        The float format the episode's timestamps are stored in.
    is_regular : bool
        Whether the episode's own recorded timestamps are regular.
        Always `False` for a timebase synthesised from a rate.

    Returns
    -------
    Stream
        One series stream, its columns cast to `pl.Float64`.
    """

    values = dataset[()]
    width = 1 if values.ndim == 1 else values.shape[1]
    channels = _channels_for(key, width, dictionary, str(dataset.dtype))

    if values.ndim == 1:
        payload_frame = pl.DataFrame({channels[0].name: values}).cast(pl.Float64)
    else:
        payload_frame = pl.DataFrame(
            {channel.name: values[:, index] for index, channel in enumerate(channels)}
        ).cast(pl.Float64)

    return Stream(
        taxonomy_type=_taxonomy_type(key, dictionary),
        kind=Kind.SERIES,
        timestamps=timestamps,
        payload=FramePayload(frame=payload_frame),
        source_path=source_path,
        source_field=source_field,
        clock=clock,
        timestamp_dtype=timestamp_dtype,
        # Only an episode's own recorded timestamps can say whether capture was
        # regular; a timebase synthesised from a rate would just restate the rate.
        is_regular=is_regular,
        channels=channels,
    )


def _timestamp_dtype(dataset: h5py.Dataset) -> TimestampDtype:
    """Name the float format a time dataset is stored in."""

    if dataset.dtype.kind == "f" and dataset.dtype.itemsize == 2:
        return TimestampDtype.FLOAT16
    if dataset.dtype.kind == "f" and dataset.dtype.itemsize == 4:
        return TimestampDtype.FLOAT32
    return TimestampDtype.FLOAT64


def _recorded_timebase(
    entries: list[tuple[str, h5py.Dataset]], length: int, source_path: UPath
) -> tuple[str, pl.Series, bool, TimestampDtype, pl.Series, ClockInfo] | None:
    """Find the episode's own time dataset and read it as a timebase in seconds.

    Parameters
    ----------
    entries : list of (str, h5py.Dataset)
        The episode's channel-shaped datasets, keyed by their path in the group.
    length : int
        The episode's step count; a time dataset must match it.
    source_path : UPath
        The file being read, for log messages.

    Returns
    -------
    tuple of (str, pl.Series, bool, TimestampDtype) or None
        The time dataset's key, its values in seconds, whether its gaps
        are regular, and the float format it is stored in — or `None` when no
        dataset qualifies, so the caller falls back to a timebase synthesised
        from the declared rate.
    """

    for key, dataset in entries:
        leaf = key.rsplit("/", 1)[-1].lower()
        if leaf not in _TIME_DATASET_NAMES:
            continue
        if dataset.shape[0] != length or not (
            dataset.ndim == 1 or (dataset.ndim == 2 and dataset.shape[1] == 1)
        ):
            continue
        native = pl.Series(dataset[()].reshape(-1))
        values = native.to_list()
        steps = [
            (a, b)
            for a, b in zip(values, values[1:], strict=False)
            if a is not None and b is not None and math.isfinite(a) and math.isfinite(b)
        ]
        positive_gaps = sorted(b - a for a, b in steps if b > a)
        unit = (
            infer_unit(positive_gaps[len(positive_gaps) // 2])
            if positive_gaps
            else "unknown"
        )
        factor = _SECONDS_PER_UNIT.get(unit, 1.0)
        seconds = native.cast(pl.Float64) * factor
        is_regular = (
            len(steps) == len(values) - 1
            and all(b >= a for a, b in steps)
            and regularity([(b - a) * factor for a, b in steps]).is_regular
        )
        info = ClockInfo(
            source_field=dataset.name,
            native_unit=unit,
            native_dtype=str(dataset.dtype),
            transforms=[]
            if unit == "unknown"
            else [f"inferred {unit}->s (factor {factor})"],
        )
        # A damaged named clock remains evidence. Never replace it with a clean
        # synthetic axis because its rows run backwards or contain invalid ticks.
        return key, seconds, is_regular, _timestamp_dtype(dataset), native, info
    return None


def _episode_labels(group: h5py.Group, *, deep: bool) -> dict[str, str]:
    """Read the episode's labels from the string datasets in its group.

    Attributes are left out, since they hold configuration
    such as a simulator model's XML.

    Parameters
    ----------
    group : h5py.Group
        The episode's group.
    deep : bool
        Whether to walk every depth, as `_episode_streams` does for a whole file.

    Returns
    -------
    dict[str, str]
        Each string dataset holding one non-blank value throughout,
        by its key in the group.
    """

    reachable = _deep_datasets(group) if deep else _shallow_datasets(group)
    labels = {}
    for key, dataset in reachable:
        # A dataset with no dataspace has no value to read.
        if dataset.shape is None or (
            dataset.dtype.kind not in "SU"
            and h5py.check_string_dtype(dataset.dtype) is None
        ):
            continue
        # A label is optional: an unreadable one never refuses the episode.
        try:
            raw = dataset.asstr()[()]
        except (UnicodeDecodeError, OSError) as exc:
            logger.debug("%s: label %r unreadable, skipping: %s", group.name, key, exc)
            continue
        # A scalar dataset reads as one string, any other as an array of them.
        label = constant_label([raw] if isinstance(raw, str) else raw.ravel().tolist())
        if label is not None:
            labels[key] = label
    return labels


def _episode_streams(
    group: h5py.Group,
    dictionary: Dictionary,
    source_path: UPath,
    rate_hz: float,
    *,
    deep: bool,
) -> list[Stream]:
    """Build every Stream in one episode group.

    Timed from the episode's own time dataset when it records one (see
    `_recorded_timebase`); otherwise from a timebase synthesised from `rate_hz`.

    Raises
    ------
    ValueError
        If the group holds no channel-shaped dataset at all.
    """

    reachable = _deep_datasets(group) if deep else _shallow_datasets(group)
    entries = []
    for key, dataset in reachable:
        if _is_channel_shaped(dataset):
            entries.append((key, dataset))
        else:
            logger.debug("%s: %r is not channel-shaped, skipping", source_path, key)
    if not entries:
        raise ValueError("no channel-shaped dataset found")

    # The modal length, not the alphabetically-first entry's: a non-per-step
    # array (a calibration matrix, a joint-limit vector) can sort before the
    # real per-step datasets and must not hijack the episode's timebase.
    [(length, _)] = Counter(dataset.shape[0] for _, dataset in entries).most_common(1)
    recorded = _recorded_timebase(entries, length, source_path)
    if recorded is not None:
        time_key, timestamps, is_regular, timestamp_dtype, native, clock_info = recorded
        clock = Clock.UNKNOWN
    else:
        time_key, is_regular = None, length >= 2
        clock, timestamp_dtype = Clock.RECONSTRUCTED, TimestampDtype.FLOAT64
        timestamps = pl.Series(
            [index / rate_hz for index in range(length)], dtype=pl.Float64
        )
        native = pl.Series(range(length), dtype=pl.Int64)
        clock_info = ClockInfo(
            origin=ClockOrigin.GENERATED,
            origin_evidence=OriginEvidence.ADAPTER,
            native_unit="frame",
            native_dtype="int64",
            tick_period_s=1.0 / rate_hz,
            epoch="episode-relative",
            transforms=[f"sample_index / {rate_hz} -> s"],
        )
    clock_info.domain = f"{source_path}#{group.name}"

    # Same-name datasets in two subgroups would otherwise share one stream
    # address, and with it their finding ids.
    repeated = {
        key for key, count in Counter(key for key, _ in entries).items() if count > 1
    }

    streams = []
    for key, dataset in entries:
        if key == time_key:
            continue  # the timebase itself, not a channel to grade
        if dataset.shape[0] != length:
            logger.warning(
                "%s: %r has %d rows, expected %d, skipping",
                source_path,
                key,
                dataset.shape[0],
                length,
            )
            continue
        streams.append(
            _series_stream(
                key,
                dataset,
                timestamps,
                dictionary,
                source_path,
                source_field=posixpath.relpath(dataset.name, group.name)
                if key in repeated
                else key,
                clock=clock,
                timestamp_dtype=timestamp_dtype,
                is_regular=is_regular,
            ).model_copy(
                update={
                    "clock_info": clock_info.model_copy(deep=True),
                    "native_timestamps": native,
                    "is_unit_guessed": recorded is not None
                    and clock_info.native_unit != "unknown",
                }
            )
        )
    return streams


def _task_attr(group: h5py.Group) -> Any:
    """Read an episode group's first task attribute set, or `None` when none is."""

    for name in _TASK_ATTRS:
        if name in group.attrs:
            return group.attrs[name]
    return None


def _episode_id(group: h5py.Group) -> str:
    """Name an episode after its own HDF5 path, with the root group called `root`."""

    stripped = str(group.name).strip("/")
    return stripped.replace("/", "_") if stripped else "root"


# ░█▀▀░█░░░█▀█░█▀▀░█▀▀░█▀▀░█▀▀
# ░█░░░█░░░█▀█░▀▀█░▀▀█░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░▀▀▀░▀▀▀░▀▀▀


@adapter
class Hdf5Adapter:
    """Reads any HDF5 file, discovering episode boundaries from its group structure."""

    name = "hdf5"

    def __init__(self, *, dictionary: Dictionary | None = None) -> None:
        self._dictionary = dictionary

    def _resolve_dictionary(self) -> Dictionary:
        """Return the dictionary to resolve dataset names against.

        Loads the packaged default lazily, on first use, so constructing this
        adapter during plugin discovery never reads the packaged YAML.
        """

        if self._dictionary is None:
            self._dictionary = load_default_dictionary()
        return self._dictionary

    def detect(self, path: UPath) -> float:
        """Bid low on any file whose group structure yields an episode layout.

        Never raises and never hangs: anything that fails to open as HDF5, or
        holds no readable structure, bids zero, and the walk behind
        `_find_episodes` is cycle-guarded.

        Returns
        -------
        float
            `_CONFIDENCE`, or zero.
        """

        try:
            if path.is_dir():
                return 0.0
            with _open_store(path) as store:
                return _CONFIDENCE if _find_episodes(store) is not None else 0.0
        except Exception:
            return 0.0

    def describe(self, path: UPath) -> DatasetInfo:
        """Report the episode count and declared rate, without reading any episode.

        Raises
        ------
        AdapterRefusal
            If `path` cannot be opened as HDF5, or holds no episode structure.
        """

        try:
            with _open_store(path) as store:
                layout = _find_episodes(store)
                if layout is None:
                    raise AdapterRefusal(path, "no episode-shaped group found")
                return DatasetInfo(
                    adapter=self.name,
                    path=path,
                    episode_count=len(layout.episodes),
                    nominal_rate_hz=_declared_rate(layout.container, store),
                    robot_type=None,
                )
        except AdapterRefusal:
            raise
        except Exception as exc:
            raise AdapterRefusal(path, f"could not read {path}: {exc}") from exc

    def episodes(self, path: UPath, sample: int | None = None) -> Iterator[Episode]:
        """Yield one Episode per discovered episode group, lazily.

        Parameters
        ----------
        path : UPath
            The file to read.
        sample : int or None
            When given, stop after this many episodes.

        Yields
        ------
        Episode
            One recording, its streams drawn from that group's own datasets.

        Raises
        ------
        AdapterRefusal
            If the file could not be read,
            or an episode group holds no channel-shaped dataset.
        """

        if sample is not None and sample <= 0:
            return

        try:
            with _open_store(path) as store:
                layout = _find_episodes(store)
                if layout is None:
                    raise AdapterRefusal(path, "no episode-shaped group found")
                dictionary = self._resolve_dictionary()
                rate_hz = _declared_rate(layout.container, store) or _FALLBACK_RATE_HZ
                groups = layout.episodes if sample is None else layout.episodes[:sample]
                # Read from every episode group, sampled or not: whether the file
                # carries instructions at all is a fact about the whole dataset.
                task_map = dataset_tasks(
                    {
                        group.name: as_task_list(_task_attr(group))
                        for group in layout.episodes
                    }
                )

                for group in groups:
                    try:
                        streams = _episode_streams(
                            group,
                            dictionary,
                            path,
                            rate_hz,
                            deep=layout.whole_file,
                        )
                        labels = _episode_labels(group, deep=layout.whole_file)
                    except Exception as exc:
                        raise AdapterRefusal(path, f"{group.name}: {exc}") from exc
                    yield Episode(
                        id=_episode_id(group),
                        streams=streams,
                        tasks=None
                        if task_map is None
                        else task_map.get(group.name, []),
                        non_text_tasks=non_text_tasks(_task_attr(group)),
                        labels=labels,
                    )
        except AdapterRefusal:
            raise
        except Exception as exc:
            raise AdapterRefusal(path, f"could not read {path}: {exc}") from exc
