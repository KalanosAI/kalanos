"""What every LeRobot generation shares, whichever layout is on disk."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import json
import logging
import math
import string
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import islice
from typing import Any, Literal

# External
import polars as pl
from polars.datatypes import DataTypeClass
from upath import UPath

# Internal
from kalanos.analysis.adapters.video import DeclaredFormat
from kalanos.analysis.inference.labels import frame_labels
from kalanos.analysis.inference.regularity import regularity
from kalanos.analysis.inference.roles import roles
from kalanos.analysis.models.adapters import AdapterRefusal, DatasetInfo
from kalanos.analysis.models.dictionary import Dictionary
from kalanos.analysis.models.domain import (
    UNMAPPED_TAXONOMY_PREFIX,
    Channel,
    Clock,
    ClockInfo,
    ClockOrigin,
    DoneFlagCheck,
    ElementCountCheck,
    ElementCountMismatch,
    FramePayload,
    Kind,
    MappingSource,
    OriginEvidence,
    SchemaCheck,
    SchemaMismatch,
    SchemaProblem,
    StatsCheck,
    StatsMismatch,
    Stream,
    TimestampDtype,
)
from kalanos.assets.dictionary import load_default_dictionary
from kalanos.assets.yaml_strict import YAMLError, safe_load_strict


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀▀░█░█░█▀▄░█▀█░▀█▀░▀█▀░█▀█░█▀█
# ░█░░░█░█░█░█░█▀▀░░█░░█░█░█░█░█▀▄░█▀█░░█░░░█░░█░█░█░█
# ░▀▀▀░▀▀▀░▀░▀░▀░░░▀▀▀░▀▀▀░▀▀▀░▀░▀░▀░▀░░▀░░▀▀▀░▀▀▀░▀░▀

logger = logging.getLogger(__name__)

# The format announces itself unambiguously through meta/info.json.
CONFIDENCE = 0.95

TIME_COLUMN = "timestamp"

# LeRobot marks the frame that ends an episode with this flag.
DONE_COLUMN = "next.done"

# A dataset card tag names a simulator when it starts with one of these,
# lower-cased, so `Isaac-Sim` and `isaaclab` match `isaac`.
SIMULATOR_TAGS = ("robosuite", "mujoco", "isaac")

# A card's front matter is a short block of metadata; a file that has not
# closed it by then is not read further.
_CARD_FRONT_MATTER_LINES = 500

# These index the dataset rather than measure anything captured in it.
INDEX_COLUMNS = frozenset(
    {"timestamp", "episode_index", "frame_index", "index", "task_index"}
)

VIDEO_DTYPE = "video"
IMAGE_DTYPE = "image"

# The per-feature statistics LeRobot stores that `check_stats` recomputes.
# Newer LeRobot also stores quantiles, which are left uncompared.
_STATS: tuple[Literal["min", "max", "mean", "std", "count"], ...] = (
    "min",
    "max",
    "mean",
    "std",
    "count",
)

# A stored statistic matches its recomputation when
# `abs(found - stored) <= _STATS_ATOL + _STATS_RTOL * abs(stored)`, element-wise.
# LeRobot writes stats in float32, which on `lerobot/pusht` drifts from a float64
# recomputation by a relative error under 1e-6, far inside this tolerance.
_STATS_RTOL = 1e-3
_STATS_ATOL = 1e-6

# Each declared dtype LeRobot writes, mapped to a test on the innermost stored type.
# Width is not compared: a declared float64 stored as Float32 matches.
_FAMILIES: dict[str, Callable[[pl.DataType | DataTypeClass], bool]] = {
    **dict.fromkeys(("float16", "float32", "float64"), lambda t: t.is_float()),
    **dict.fromkeys(
        ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"),
        lambda t: t.is_integer(),
    ),
    "bool": lambda t: t == pl.Boolean,
    "string": lambda t: t == pl.String,
    # A dataset with no annotations stores empty lists, whose innermost type is Null.
    "language": lambda t: isinstance(t, pl.Struct) or t in (pl.String, pl.Null),
}


# ░█▀▀░█░░░█▀█░█▀▀░█▀▀░█▀▀░█▀▀
# ░█░░░█░░░█▀█░▀▀█░▀▀█░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░▀▀▀░▀▀▀░▀▀▀


class LeRobotAdapter:
    """Everything the v2 and v3 readers share: how the dictionary is resolved."""

    def __init__(self, *, dictionary: Dictionary | None = None) -> None:
        self._dictionary = dictionary

    def _resolve_dictionary(self) -> Dictionary:
        """Return the dictionary to resolve feature names against.

        Loads the packaged default lazily, on first use, so constructing
        this adapter during plugin discovery never reads the packaged YAML.

        Returns
        -------
        Dictionary
            The dictionary passed to `__init__`, or the loaded default.
        """

        if self._dictionary is None:
            self._dictionary = load_default_dictionary()
        return self._dictionary


@dataclass(frozen=True)
class FeaturePlan:
    """What `episodes()` needs to build every stream, resolved once per dataset.

    Attributes
    ----------
    series : dict[str, tuple[str, MappingSource | None, list[Channel]]]
        Each series feature key, mapped to its taxonomy type, how that was decided,
        and its channels.
    video : dict[str, tuple[str, MappingSource | None]]
        Each video feature key, mapped to its taxonomy type and how that was decided.
    unsized : list[str]
        The series feature keys whose shape declares no fixed width and that
        declare no channel names, in declaration order. They are left out of `series`,
        since their channel count is unknown.
    """

    series: dict[str, tuple[str, MappingSource | None, list[Channel]]]
    video: dict[str, tuple[str, MappingSource | None]]
    unsized: list[str] = field(default_factory=list)


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def parquet_files(root: UPath) -> list[UPath]:
    """List every parquet under `root`, at any depth, sorted, leaving hidden ones out.

    A file or directory below `root` whose name starts with `.` is left out,
    such as the `._*` AppleDouble sidecars macOS writes beside each file it copies.

    Parameters
    ----------
    root : UPath
        The directory to search.

    Returns
    -------
    list[UPath]
        Every `*.parquet` under `root` with no dot-named part below `root`, sorted.
    """

    return sorted(
        candidate
        for candidate in root.rglob("*.parquet")
        if not any(part.startswith(".") for part in candidate.relative_to(root).parts)
    )


def parquet_read_reason(exc: Exception) -> str:
    """Shorten the error raised while reading a parquet to a reason for the report.

    Parameters
    ----------
    exc : Exception
        The error polars raised.

    Returns
    -------
    str
        `invalid Parquet footer` when the file does not end with the parquet magic
        bytes, or is too short to hold them, as a truncated or non-parquet file is;
        otherwise the first line of the error's message.
    """

    message = str(exc)
    # polars says "must end with PAR1" in 1.x and "must end with PAR1 or PARE" in 2.x.
    # A file under 12 bytes fails earlier, before the magic bytes are compared.
    if (
        "must end with PAR1" in message
        or "must contain a header and footer with at least 12 bytes" in message
    ):
        return "invalid Parquet footer"
    return message.split("\n", 1)[0]


def unreadable_parquets(paths: Iterable[UPath]) -> list[AdapterRefusal]:
    """Refuse each parquet in `paths` whose schema can't be read.

    Parameters
    ----------
    paths : Iterable[UPath]
        The parquet files to check.

    Returns
    -------
    list[AdapterRefusal]
        One refusal per file whose footer or schema fails to read, naming that file,
        in the order of `paths`.
    """

    refusals = []
    for parquet_path in paths:
        try:
            with parquet_path.open("rb") as handle:
                pl.read_parquet_schema(handle)
        except Exception as exc:
            refusals.append(AdapterRefusal(parquet_path, parquet_read_reason(exc)))
    return refusals


def refuse_together(refusals: Sequence[AdapterRefusal]) -> AdapterRefusal:
    """Combine the refusals of several files of one source into one refusal.

    Parameters
    ----------
    refusals : Sequence[AdapterRefusal]
        The files' refusals; must not be empty.

    Returns
    -------
    AdapterRefusal
        The first refusal's path and reason, with the rest in `also`.
    """

    first, *rest = refusals
    return AdapterRefusal(first.path, first.reason, also=rest)


def read_info(path: UPath) -> dict[str, Any]:
    """Read and parse `path/meta/info.json`.

    Parameters
    ----------
    path : UPath
        The dataset root.

    Returns
    -------
    dict
        The parsed `info.json`.

    Raises
    ------
    AdapterRefusal
        If the file is missing, unreadable, or not valid JSON.
    """

    info_path = path / "meta" / "info.json"
    try:
        with info_path.open("r") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise AdapterRefusal(path, f"could not read {info_path}: {exc}") from exc


def check_path_template(
    path: UPath, info: dict[str, Any], key: str, fields: frozenset[str]
) -> None:
    """Refuse a path template that names a field the reader never fills.

    A template that is absent or null passes,
    since a dataset without cameras declares no `video_path`.

    Parameters
    ----------
    path : UPath
        The dataset root.
    info : dict
        The parsed `info.json`.
    key : str
        The template's key in `info.json`, such as `data_path`.
    fields : frozenset[str]
        The fields this reader fills into that template.

    Raises
    ------
    AdapterRefusal
        If the template names a field outside `fields`.
    """

    template = info.get(key)
    if not isinstance(template, str):
        return
    version = info.get("codebase_version", "?")
    filled = ", ".join(sorted(fields))
    for _, name, _, _ in string.Formatter().parse(template):
        if name is not None and name not in fields:
            raise AdapterRefusal(
                path,
                f"info.json {key} {template!r} uses {{{name}}}, which this LeRobot "
                f"{version} reader does not fill (it fills {filled})",
            )


def video_keys(info: dict[str, Any]) -> list[str]:
    """List every feature key whose declared dtype is video, in features order.

    Parameters
    ----------
    info : dict
        The parsed `info.json`.

    Returns
    -------
    list[str]
        The video feature keys.
    """

    return [
        key
        for key, spec in info.get("features", {}).items()
        if spec.get("dtype") == VIDEO_DTYPE
    ]


def _coerced(value: Any, kind: type) -> Any:
    """Return `value` as `kind`, or `None` when it is absent or does not convert.

    Parameters
    ----------
    value : Any
        The value the dataset's metadata holds, `None` when it holds none.
    kind : type
        The type to convert it to, such as `int` or `float`.

    Returns
    -------
    Any
        `kind(value)`, or `None` when `value` is `None` or the conversion fails.
    """

    if value is None:
        return None
    try:
        return kind(value)
    except (TypeError, ValueError):
        return None


def split_of(info: dict[str, Any], episode_index: int) -> str | None:
    """Name the split `info.json` assigns an episode.

    `splits` maps each name to a `"start:end"` range of episode indices,
    end exclusive. A range in any other form is skipped rather than guessed at.

    Parameters
    ----------
    info : dict
        The parsed `info.json`.
    episode_index : int
        The episode's index in the dataset.

    Returns
    -------
    str or None
        The one split whose range holds `episode_index`,
        `None` when none does or more than one does.
    """

    splits = info.get("splits")
    if not isinstance(splits, dict):
        return None
    found: list[str] = []
    for name, bounds in splits.items():
        if not isinstance(bounds, str):
            continue
        try:
            start, end = (int(part) for part in bounds.split(":"))
        except ValueError:
            continue
        if start <= episode_index < end:
            found.append(str(name))
    return found[0] if len(found) == 1 else None


def declared_format(spec: dict[str, Any]) -> DeclaredFormat | None:
    """Read the video format one video feature declares.

    The rate, pixel format, codec and channel count come from the feature's `info`,
    which LeRobot v3.0 datasets spell `video_info`,
    as `video.fps`, `video.pix_fmt`, `video.codec` and `video.channels`,
    along with the `video.is_depth_map` and `has_audio` flags.
    The frame size comes from there as `video.height`/`video.width` when present,
    and otherwise from `shape`, only when `names` labels its `height` and `width`.
    A value that does not convert to its field's type counts as undeclared,
    and so does a flag that is not a JSON boolean.

    Parameters
    ----------
    spec : dict
        One video feature's own entry under `info.json`'s `"features"`.

    Returns
    -------
    DeclaredFormat or None
        The declared fields, or `None` when the feature declares none of them.
    """

    info = spec.get("info")
    if not isinstance(info, dict):
        info = spec.get("video_info")
    if not isinstance(info, dict):
        info = {}
    height = info.get("video.height")
    width = info.get("video.width")
    shape, names = spec.get("shape"), spec.get("names")
    if (
        isinstance(shape, list)
        and isinstance(names, list)
        and "height" in names
        and "width" in names
    ):
        if height is None and names.index("height") < len(shape):
            height = shape[names.index("height")]
        if width is None and names.index("width") < len(shape):
            width = shape[names.index("width")]
    channels = info.get("video.channels")
    is_depth_map = info.get("video.is_depth_map")
    has_audio = info.get("has_audio")
    declared = DeclaredFormat(
        width=_coerced(width, int),
        height=_coerced(height, int),
        fps=_coerced(info.get("video.fps"), float),
        pix_fmt=_coerced(info.get("video.pix_fmt"), str),
        codec=_coerced(info.get("video.codec"), str),
        # bool is an int subclass, and bool("false") is True: neither may pass.
        channels=None if isinstance(channels, bool) else _coerced(channels, int),
        is_depth_map=is_depth_map if isinstance(is_depth_map, bool) else None,
        has_audio=has_audio if isinstance(has_audio, bool) else None,
    )
    return None if declared == DeclaredFormat() else declared


def resolve_taxonomy(
    feature: str, spec: dict[str, Any], dictionary: Dictionary
) -> tuple[str, MappingSource | None]:
    """Resolve one feature's taxonomy type: its key first, then its declared `names`.

    Tries the feature key itself first.
    When that yields nothing, falls back to the feature's own declared `names`.
    A feature matching neither stays `unmapped.<feature>`.

    Parameters
    ----------
    feature : str
        The feature key as `info.json` spells it.
    spec : dict
        That feature's own entry under `info.json`'s `"features"`.
    dictionary : Dictionary
        The taxonomy to resolve names against.

    Returns
    -------
    tuple[str, MappingSource or None]
        The stream's taxonomy type, and `DICTIONARY` when the key matched,
        `DECLARED_NAMES` when the names did, or `None` when it stayed unmapped.
    """

    [key_role] = roles([feature], dictionary)
    if key_role.taxonomy_type is not None:
        return key_role.taxonomy_type, MappingSource.DICTIONARY

    names: list[str] = declared_names(spec)
    if names:
        name_roles = roles(names, dictionary)
        resolved = {role.taxonomy_type for role in name_roles if role.taxonomy_type}
        if len(resolved) == 1 and all(r.taxonomy_type for r in name_roles):
            [taxonomy_type] = resolved
            return taxonomy_type, MappingSource.DECLARED_NAMES

    return f"{UNMAPPED_TAXONOMY_PREFIX}.{feature}", None


def declared_names(spec: dict[str, Any]) -> list[str]:
    """A feature's declared channel names, as one flat list.

    LeRobot spells them as a list (`"names": ["x", "y"]`), nested under a
    label, as ALOHA's `"names": {"motors": ["left_waist", ...]}`, or as a list
    holding lists, as Unitree's `"names": [["kLeftShoulderPitch", ...]]`.
    The nested lists are joined in order. Anything else declares no names.

    Parameters
    ----------
    spec : dict
        One feature's entry under `info.json`'s `"features"`.

    Returns
    -------
    list[str]
        The names, or an empty list when none are declared.
    """

    names = spec.get("names")
    if isinstance(names, list):
        if any(isinstance(item, list) for item in names):
            if not all(isinstance(item, list) for item in names):
                return []
            flat_inner: list[str] = []
            for inner in names:
                if not all(isinstance(name, str) for name in inner):
                    return []
                flat_inner.extend(inner)
            return flat_inner
        return [str(name) for name in names if isinstance(name, str)]
    if isinstance(names, dict):
        flat: list[str] = []
        for value in names.values():
            if not isinstance(value, list):
                return []
            flat.extend(str(name) for name in value if isinstance(name, str))
        return flat
    return []


def channels_for(
    feature: str, spec: dict[str, Any], dictionary: Dictionary
) -> list[Channel]:
    """Resolve one series feature's channels.

    Only meaningful for a series feature: a video feature's `shape` names
    its frame dimensions, not a channel count, so this is never called for one.

    Parameters
    ----------
    feature : str
        The feature key as `info.json` spells it.
    spec : dict
        That feature's own entry under `info.json`'s `"features"`.
    dictionary : Dictionary
        The taxonomy to resolve each channel's axis against.

    Returns
    -------
    list[Channel]
        One Channel per value of the declared shape, in row-major order, so a
        `[1, 3]` feature yields three. Named from `names` when its length matches
        that count, indexed by flat position otherwise. A name that `names` repeats
        is indexed as `feature[i]` on each member that carries it, and kept
        as that member's declared name. A scalar feature yields
        exactly one channel, named after the feature itself.
        Each carries the feature's declared `dtype`, `None` when it declares none.
        A shape whose values multiply to zero or less, such as `[-1]`, takes
        its width from `names`, and yields no channels when it declares none.
    """

    names: list[str] = declared_names(spec)
    shape = _declared_shape(spec)
    width = math.prod(shape) if shape else 1
    if width <= 0:
        width = len(names)

    if width == 1:
        channel_names = [feature]
    elif len(names) == width:
        channel_names = [
            f"{feature}[{i}]" if names.count(name) > 1 else name
            for i, name in enumerate(names)
        ]
    else:
        channel_names = [f"{feature}_{i}" for i in range(width)]

    dtype = spec.get("dtype")
    axis_by_name = {role.column: role.axis for role in roles(channel_names, dictionary)}
    return [
        Channel(
            name=name,
            axis=axis_by_name[name],
            source_index=i,
            declared_name=names[i] if len(names) == width else None,
            source_dtype=dtype if isinstance(dtype, str) else None,
        )
        for i, name in enumerate(channel_names)
    ]


def taxonomy_and_channels(
    feature: str, spec: dict[str, Any], dictionary: Dictionary
) -> tuple[str, MappingSource | None, list[Channel]]:
    """Resolve one series feature's taxonomy type and its channels together.

    Parameters
    ----------
    feature : str
        The feature key as `info.json` spells it.
    spec : dict
        That feature's own entry under `info.json`'s `"features"`.
    dictionary : Dictionary
        The taxonomy to resolve names against.

    Returns
    -------
    tuple[str, MappingSource or None, list[Channel]]
        `resolve_taxonomy`'s and `channels_for`'s results, together.
    """

    taxonomy_type, mapping_source = resolve_taxonomy(feature, spec, dictionary)
    return taxonomy_type, mapping_source, channels_for(feature, spec, dictionary)


def feature_plan(info: dict[str, Any], dictionary: Dictionary) -> FeaturePlan:
    """Resolve every declared feature's taxonomy once, ahead of any episode read.

    Parameters
    ----------
    info : dict
        The parsed `info.json`.
    dictionary : Dictionary
        The taxonomy to resolve feature names against.

    Returns
    -------
    FeaturePlan
        The series and video feature plans, and the series features set aside
        because they yield no channels.
    """

    features = info.get("features", {})
    videos = video_keys(info)
    series: dict[str, tuple[str, MappingSource | None, list[Channel]]] = {}
    unsized: list[str] = []
    for key in features:
        if key in INDEX_COLUMNS or key in videos:
            continue
        resolved = taxonomy_and_channels(key, features[key], dictionary)
        if resolved[2]:
            series[key] = resolved
        else:
            unsized.append(key)
    return FeaturePlan(
        series=series,
        video={key: resolve_taxonomy(key, features[key], dictionary) for key in videos},
        unsized=unsized,
    )


def describe_from_info(name: str, path: UPath, info: dict[str, Any]) -> DatasetInfo:
    """Report `info.json`'s own facts, without reading any episode.

    Parameters
    ----------
    name : str
        The adapter's own name, carried onto `DatasetInfo.adapter`.
    path : UPath
        The dataset root.
    info : dict
        The parsed `info.json`.

    Returns
    -------
    DatasetInfo
        `episode_count`, `nominal_rate_hz` and `robot_type`, as declared,
        and the `simulator` the dataset card's tags name.
    """

    return DatasetInfo(
        adapter=name,
        path=path,
        episode_count=info.get("total_episodes"),
        nominal_rate_hz=_declared_rate(info.get("fps")),
        robot_type=info.get("robot_type"),
        simulator=card_simulator(path),
    )


def card_simulator(path: UPath) -> str | None:
    """Read the simulator a dataset card's tags name, when it names one.

    The card is `README.md` at the dataset root, whose YAML front matter
    carries a `tags` list. A card is optional metadata, so any problem reading
    it gives `None` rather than costing the dataset its other declared facts.

    Parameters
    ----------
    path : UPath
        The dataset root.

    Returns
    -------
    str or None
        The first tag that starts with a name in `SIMULATOR_TAGS`, lower-cased,
        or `None` when the card is missing, unreadable or malformed,
        or its tags name no simulator.
    """

    try:
        with (path / "README.md").open("r", encoding="utf-8") as handle:
            lines = [
                line.rstrip("\r\n") for line in islice(handle, _CARD_FRONT_MATTER_LINES)
            ]
    except (OSError, UnicodeDecodeError):
        return None
    if not lines or lines[0].strip() != "---":
        return None
    try:
        end = next(i for i, line in enumerate(lines[1:], 1) if line.strip() == "---")
    except StopIteration:
        return None
    try:
        front = safe_load_strict("\n".join(lines[1:end]))
    except YAMLError:
        return None
    tags = front.get("tags") if isinstance(front, dict) else None
    if not isinstance(tags, list):
        return None
    for tag in tags:
        if isinstance(tag, str) and tag.lower().startswith(SIMULATOR_TAGS):
            return tag.lower()
    return None


def _declared_rate(value: Any) -> float | None:
    """Read a declared rate, or `None` when it is not a usable rate.

    Parameters
    ----------
    value : Any
        The `fps` value `info.json` holds, `None` when it holds none.

    Returns
    -------
    float or None
        The rate in Hz, or `None` when it is absent, unparseable,
        non-finite, or not positive.
    """

    # bool is an int subclass, so float(True) would declare a 1 Hz rate.
    if isinstance(value, bool):
        return None
    rate = _coerced(value, float)
    if rate is None or not math.isfinite(rate) or rate <= 0:
        return None
    return rate


def sampling_is_regular(timestamps: pl.Series) -> bool:
    """Classify an episode's own timestamps as regular or not.

    The declared fps is never trusted to assert regularity from:
    these timestamps are frame_index / fps, so that would be circular.
    A dropped row still shows up as a doubled gap.

    Parameters
    ----------
    timestamps : pl.Series
        The episode's own timestamps, in source row order.

    Returns
    -------
    bool
        Whether the gaps between consecutive timestamps classify as regular.
    """

    ts_values = timestamps.to_list()
    if any(value is None or not math.isfinite(value) for value in ts_values):
        return False
    gaps = [b - a for a, b in zip(ts_values, ts_values[1:], strict=False)]
    return regularity(gaps).is_regular


def timestamp_dtype_of(column: pl.Series) -> TimestampDtype:
    """Name the float format an episode's timestamp column was stored in."""

    return (
        TimestampDtype.FLOAT32 if column.dtype == pl.Float32 else TimestampDtype.FLOAT64
    )


def episode_clock(
    episode_frame: pl.DataFrame, fps: float | None, timestamp_dtype: TimestampDtype
) -> Clock:
    """Label an episode's clock `RECONSTRUCTED` when its stamps are `frame_index / fps`.

    Every timestamp has to match to within the rounding its source format allows,
    including when rows are missing, repeated or out of order. Those defects
    remain visible to structural timing checks.

    Parameters
    ----------
    episode_frame : pl.DataFrame
        The episode's own rows, in source row order.
    fps : float or None
        The declared frame rate, or `None` when `info.json` declares none.
    timestamp_dtype : TimestampDtype
        The format the timestamp column was stored in.

    Returns
    -------
    Clock
        `RECONSTRUCTED` when every condition holds, `UNKNOWN` otherwise.
    """

    if (
        fps is None
        or not math.isfinite(fps)
        or fps <= 0
        or "frame_index" not in episode_frame.columns
    ):
        return Clock.UNKNOWN
    frame_index = episode_frame["frame_index"]
    has_nulls = frame_index.null_count() or episode_frame[TIME_COLUMN].null_count()
    if episode_frame.height == 0 or has_nulls:
        return Clock.UNKNOWN
    if (
        not frame_index.is_finite().all()
        or not episode_frame[TIME_COLUMN].is_finite().all()
    ):
        return Clock.UNKNOWN

    timestamp = pl.col(TIME_COLUMN).cast(pl.Float64)
    deviation, largest = episode_frame.select(
        (timestamp - pl.col("frame_index") / fps).abs().max().alias("deviation"),
        timestamp.abs().max().alias("largest"),
    ).row(0)
    within = (
        deviation is not None
        and largest is not None
        and math.isfinite(deviation)
        and math.isfinite(largest)
        and deviation <= timestamp_dtype.epsilon * max(largest, 1.0)
    )
    return Clock.RECONSTRUCTED if within else Clock.UNKNOWN


def storage_columns(frame: pl.DataFrame) -> pl.DataFrame:
    """Replace every extension-typed column with its storage.

    Parameters
    ----------
    frame : pl.DataFrame
        A data parquet as `pl.read_parquet` loaded it.

    Returns
    -------
    pl.DataFrame
        `frame` with each `pl.Extension` column cast to its storage type,
        or `frame` itself when it holds none.
    """

    # polars 2 loads Hugging Face `datasets` Array2D/3D columns as extension types,
    # where polars 1 loads them as their storage, which every reader here expects.
    extension_columns = [
        name for name, dtype in frame.schema.items() if isinstance(dtype, pl.Extension)
    ]
    if not extension_columns:
        return frame
    return frame.with_columns(pl.col(name).ext.storage() for name in extension_columns)


def holds_numbers(dtype: pl.DataType) -> bool:
    """Whether a column of `dtype` holds values grading can read as channels.

    Parameters
    ----------
    dtype : pl.DataType
        A data parquet column's type, as stored or as `storage_columns` left it.

    Returns
    -------
    bool
        True when the innermost type, past any extension, List and Array
        wrappers, is numeric or Boolean.
    """

    innermost = _innermost(dtype)
    # polars counts Boolean as non-numeric, yet Booleans grade as channels.
    return innermost.is_numeric() or innermost == pl.Boolean


def _innermost(dtype: pl.DataType | DataTypeClass) -> pl.DataType | DataTypeClass:
    """Unwrap every extension, List and Array layer around a column's value type.

    Parameters
    ----------
    dtype : pl.DataType | DataTypeClass
        A data parquet column's type.

    Returns
    -------
    pl.DataType | DataTypeClass
        The type of the values the column ultimately holds.
    """

    innermost = dtype
    while True:
        if isinstance(innermost, pl.Extension):
            innermost = innermost.ext_storage()
        elif isinstance(innermost, (pl.List, pl.Array)):
            innermost = innermost.inner
        else:
            return innermost


def _declared_shape(spec: Mapping[str, Any]) -> list[int] | None:
    """Read a feature's declared shape, or `None` when it is not a list of ints.

    Parameters
    ----------
    spec : Mapping[str, Any]
        One `info.json` feature entry.

    Returns
    -------
    list[int] or None
        The declared shape.
    """

    shape = spec.get("shape")
    if isinstance(shape, list) and all(
        isinstance(n, int) and not isinstance(n, bool) for n in shape
    ):
        return shape
    return None


def check_schema(
    info: dict[str, Any], schema: Mapping[str, pl.DataType], source_path: UPath
) -> SchemaCheck:
    """Compare a data parquet's schema with every feature `info.json` declares.

    Video and image features live outside the data parquet and are not
    compared. A feature whose declared dtype this reader does not know is
    checked for presence only, so an unfamiliar vocabulary never counts as a
    mismatch.

    Parameters
    ----------
    info : dict
        The parsed `info.json`.
    schema : Mapping[str, pl.DataType]
        The data parquet's schema, as `pl.read_parquet_schema` reads it.
    source_path : UPath
        The data parquet `schema` was read from.

    Returns
    -------
    SchemaCheck
        The features compared and, for each that disagrees, how.
    """

    checked = []
    mismatches = []
    for key, spec in info.get("features", {}).items():
        dtype = spec.get("dtype") if isinstance(spec, dict) else None
        if dtype in (VIDEO_DTYPE, IMAGE_DTYPE):
            continue
        checked.append(key)
        declared_shape = _declared_shape(spec) if isinstance(spec, dict) else None
        family = _FAMILIES.get(dtype) if isinstance(dtype, str) else None
        found = schema.get(key)
        problem = None
        if found is None:
            problem = SchemaProblem.MISSING
        elif family is not None and not family(_innermost(found)):
            problem = SchemaProblem.DTYPE
        elif family is not None and declared_shape:
            outer = found.ext_storage() if isinstance(found, pl.Extension) else found
            if isinstance(outer, pl.Array) and list(outer.shape) != declared_shape:
                problem = SchemaProblem.SHAPE
        if problem is not None:
            mismatches.append(
                SchemaMismatch(
                    column=key,
                    problem=problem,
                    declared_dtype=str(dtype),
                    declared_shape=declared_shape,
                    found_dtype=None if found is None else str(found),
                )
            )
    return SchemaCheck(source_path=source_path, checked=checked, mismatches=mismatches)


def _flatten_numbers(value: Any) -> list[float] | None:
    """Flatten a stored statistic, a number or nested lists of them, to floats.

    Parameters
    ----------
    value : Any
        The statistic as the stats file holds it.

    Returns
    -------
    list[float] or None
        The numbers in row-major order, `None` when `value` holds anything else.
    """

    if isinstance(value, (int, float)):
        try:
            return [float(value)]
        except OverflowError:
            return None
    if isinstance(value, (list, tuple)):
        flat: list[float] = []
        for item in value:
            inner = _flatten_numbers(item)
            if inner is None:
                return None
            flat.extend(inner)
        return flat
    return None


def _element_stats(column: pl.Series) -> dict[str, list[float]] | None:
    """Compute min, max, mean and population std of each element of a column.

    Parameters
    ----------
    column : pl.Series
        A numeric or Boolean column, scalar or nested in List and Array layers.

    Returns
    -------
    dict[str, list[float]] or None
        Each statistic per element, in row-major element order,
        with a null result as NaN.
        `None` when the rows hold different numbers of elements.
    """

    flat = column.rename("value").to_frame().with_row_index("row")
    while isinstance(flat.schema["value"], (pl.List, pl.Array)):
        flat = flat.explode("value")
    if flat.group_by("row").len()["len"].n_unique() != 1:
        return None
    # polars min and max skip NaN where numpy, which LeRobot computes with,
    # returns NaN, so a NaN in the data is carried through explicitly.
    has_nan = pl.col("value").is_nan().any()
    stats = (
        flat.with_columns(
            pl.int_range(pl.len()).over("row").alias("element"),
            pl.col("value").cast(pl.Float64),
        )
        .group_by("element")
        .agg(
            pl.when(has_nan)
            .then(math.nan)
            .otherwise(pl.col("value").min())
            .alias("min"),
            pl.when(has_nan)
            .then(math.nan)
            .otherwise(pl.col("value").max())
            .alias("max"),
            pl.col("value").mean().alias("mean"),
            pl.col("value").std(ddof=0).alias("std"),
        )
        .sort("element")
    )
    return {
        stat: [math.nan if v is None else float(v) for v in stats[stat].to_list()]
        for stat in ("min", "max", "mean", "std")
    }


def _stat_matches(stat: str, found: list[float], stored: list[float]) -> bool:
    """Whether a stored statistic agrees with its recomputation.

    Parameters
    ----------
    stat : str
        The statistic's name; `count` must match exactly.
    found : list[float]
        The recomputed value, flattened.
    stored : list[float]
        The stored value, flattened.

    Returns
    -------
    bool
        True when both have the same length and every element agrees.
    """

    if len(found) != len(stored):
        return False
    if stat == "count":
        return found == stored
    return all(
        (math.isnan(f) and math.isnan(s))
        or f == s
        or (math.isfinite(s) and abs(f - s) <= _STATS_ATOL + _STATS_RTOL * abs(s))
        for f, s in zip(found, stored, strict=True)
    )


def check_stats(
    info: dict[str, Any],
    stored: Mapping[str, Any],
    frame: pl.DataFrame,
    source_path: UPath,
) -> StatsCheck:
    """Compare an episode's stored per-feature statistics with its data.

    Video and image features are not compared, since LeRobot computes their
    statistics from sampled frames. Neither are features missing from `frame`,
    non-numeric columns, or columns whose rows hold different numbers of elements.
    Nothing here raises on stored content: a statistic that is not numeric,
    or has another length than its recomputation, is reported as a mismatch.

    Parameters
    ----------
    info : dict
        The parsed `info.json`.
    stored : Mapping[str, Any]
        Each feature key mapped to its `{stat: value}` object,
        as the stats file holds it.
        Statistics other than min, max, mean, std and count are ignored.
    frame : pl.DataFrame
        The episode's rows, with numeric payloads read.
    source_path : UPath
        The file `stored` was read from.

    Returns
    -------
    StatsCheck
        The features compared and each statistic that disagrees with the data.
    """

    if frame.height == 0:
        return StatsCheck(source_path=source_path)
    features = info.get("features")
    if not isinstance(features, Mapping):
        features = {}
    checked = []
    mismatches = []
    for key, stats in stored.items():
        if not isinstance(stats, Mapping) or key not in frame.columns:
            continue
        spec = features.get(key)
        dtype = spec.get("dtype") if isinstance(spec, Mapping) else None
        if dtype in (VIDEO_DTYPE, IMAGE_DTYPE) or not holds_numbers(frame.schema[key]):
            continue
        recomputed = _element_stats(frame[key])
        if recomputed is None:
            continue
        recomputed["count"] = [float(frame.height)]
        checked.append(key)
        for stat in _STATS:
            if stats.get(stat) is None:
                continue
            stored_value = _flatten_numbers(stats[stat])
            if stored_value is None or not _stat_matches(
                stat, recomputed[stat], stored_value
            ):
                mismatches.append(
                    StatsMismatch(
                        feature=key,
                        stat=stat,
                        stored=stored_value or [],
                        found=recomputed[stat],
                    )
                )
    return StatsCheck(source_path=source_path, checked=checked, mismatches=mismatches)


def _flat_values(feature: str, dtype: pl.List | pl.Array) -> pl.Expr:
    """Express each row of a List or Array column as one flat list, row-major.

    Parameters
    ----------
    feature : str
        The column name.
    dtype : pl.List or pl.Array
        The column's type, past `storage_columns`.

    Returns
    -------
    pl.Expr
        A `pl.List` of the innermost values per row. A null row stays null.
    """

    expr = pl.col(feature)
    if isinstance(dtype, pl.Array):
        expr = expr.arr.to_list()
    inner = dtype.inner
    while isinstance(inner, (pl.List, pl.Array)):
        element = (
            pl.element().arr.to_list() if isinstance(inner, pl.Array) else pl.element()
        )
        expr = expr.list.eval(element.explode())
        inner = inner.inner
    return expr


def check_element_counts(
    plan: FeaturePlan, frame: pl.DataFrame, source_path: UPath
) -> ElementCountCheck:
    """Find the frames whose feature holds another number of values than declared.

    Only List and Array columns holding numbers are compared, each against the
    channel count its declared shape gives. A null row is a missing value,
    left to the metrics that count those, and is not compared.

    Parameters
    ----------
    plan : FeaturePlan
        The dataset's resolved feature plan.
    frame : pl.DataFrame
        The episode's rows, with numeric payloads read.
    source_path : UPath
        The data file the rows were read from.

    Returns
    -------
    ElementCountCheck
        The features compared and one mismatch per malformed frame and feature.
        A frame is named by its `frame_index`, or by its row position when the
        data has no such column.
    """

    frames = (
        frame["frame_index"]
        if "frame_index" in frame.columns
        else pl.Series(range(frame.height))
    )
    checked = []
    mismatches = []
    for feature, (_, _, channels) in plan.series.items():
        if feature not in frame.columns:
            continue
        dtype = frame.schema[feature]
        if not isinstance(dtype, (pl.List, pl.Array)) or not holds_numbers(dtype):
            continue
        checked.append(feature)
        expected = len(channels)
        counts = frame.select(_flat_values(feature, dtype).list.len())[feature]
        for frame_number, found in zip(frames, counts, strict=True):
            if found is not None and found != expected:
                mismatches.append(
                    ElementCountMismatch(
                        field=feature,
                        expected=expected,
                        found=found,
                        frame=frame_number,
                    )
                )
    return ElementCountCheck(
        source_path=source_path, checked=checked, mismatches=mismatches
    )


def check_done_flag(frame: pl.DataFrame, source_path: UPath) -> DoneFlagCheck | None:
    """Read the flag the episode's last row carries to mark the end of the episode.

    Only a Boolean column is read: what 0/1 integers or strings mean is not guessed.

    Parameters
    ----------
    frame : pl.DataFrame
        The episode's rows, in source order.
    source_path : UPath
        The data file the rows were read from.

    Returns
    -------
    DoneFlagCheck or None
        The last row's flag and its `frame_index`, or its row position when the
        data has no such column. `None` when the episode has no rows, or no
        Boolean `next.done` column.
    """

    if (
        DONE_COLUMN not in frame.columns
        or frame.height == 0
        or frame.schema[DONE_COLUMN] != pl.Boolean
    ):
        return None
    last_frame = (
        frame["frame_index"][-1] if "frame_index" in frame.columns else frame.height - 1
    )
    return DoneFlagCheck(
        source_path=source_path,
        field=DONE_COLUMN,
        last_done=frame[DONE_COLUMN][-1],
        last_frame=int(last_frame),
    )


def check_scalar_index(path: UPath, schema: Mapping[str, pl.DataType]) -> None:
    """Refuse a data parquet whose index columns hold lists instead of scalars.

    Parameters
    ----------
    path : UPath
        The dataset root.
    schema : Mapping[str, pl.DataType]
        The data parquet's schema, as `pl.read_parquet_schema` reads it.

    Raises
    ------
    AdapterRefusal
        If `episode_index`, `frame_index` or the timestamp column is a List or Array.
    """

    for name in ("episode_index", "frame_index", TIME_COLUMN):
        dtype = schema.get(name)
        if isinstance(dtype, (pl.List, pl.Array)):
            raise AdapterRefusal(
                path,
                f"column {name!r} is stored as {dtype}; "
                "LeRobot stores one scalar per frame",
            )


def series_stream(
    frame: pl.DataFrame,
    feature: str,
    channels: list[Channel],
    taxonomy_type: str,
    timestamps: pl.Series,
    source_path: UPath,
    *,
    mapping_source: MappingSource | None,
    clock: Clock,
    timestamp_dtype: TimestampDtype,
    is_regular: bool,
) -> Stream:
    """Build one series Stream for `feature`, one column per channel.

    Parameters
    ----------
    frame : pl.DataFrame
        The episode's own rows, in source row order.
    feature : str
        The feature key as `info.json` spells it.
    channels : list[Channel]
        The channels `taxonomy_and_channels` resolved for this feature.
    taxonomy_type : str
        The taxonomy type `taxonomy_and_channels` resolved for this feature.
    timestamps : pl.Series
        The episode's own timestamps, shared across every one of its streams.
    source_path : UPath
        The data parquet this stream's rows were read from.
    mapping_source : MappingSource or None
        How `taxonomy_type` was decided.
    is_regular : bool
        Whether the episode's own sampling classified as regular.

    Returns
    -------
    Stream
        One series stream, its List or Array column flattened row-major into one
        channel per value, or its single scalar column carried through unchanged.
        A frame whose row holds another number of values than `channels` is null
        in every channel.
    """

    dtype = frame.schema[feature]
    if isinstance(dtype, (pl.List, pl.Array)):
        values = _flat_values(feature, dtype)
        # A row with another number of values than declared can't be split into
        # channels, so every channel of the feature is null on that frame.
        ok = values.list.len() == len(channels)
        payload_frame = frame.select(
            [
                pl.when(ok).then(values.list.get(i, null_on_oob=True)).alias(c.name)
                for i, c in enumerate(channels)
            ]
        )
    else:
        [channel] = channels
        payload_frame = frame.select(pl.col(feature).alias(channel.name))

    return Stream(
        taxonomy_type=taxonomy_type,
        kind=Kind.SERIES,
        timestamps=timestamps,
        payload=FramePayload(frame=payload_frame),
        source_path=source_path,
        source_field=feature,
        mapping_source=mapping_source,
        clock=clock,
        timestamp_dtype=timestamp_dtype,
        is_regular=is_regular,
        channels=channels,
    )


def declared_series_streams(
    plan: FeaturePlan,
    schema: Mapping[str, pl.DataType],
    timestamps: pl.Series,
    source_path: UPath,
    *,
    clock: Clock,
    timestamp_dtype: TimestampDtype,
    is_regular: bool,
) -> list[Stream]:
    """Series streams with their channels declared but no payload read.

    What a metadata-tier run yields: the stream exists, its channels are
    known from the manifest and the parquet schema says the column is
    there, but no numeric value has been materialised. Grading records such
    a stream as `skipped`, never as computed.

    Parameters
    ----------
    plan : FeaturePlan
        The dataset's resolved feature plan.
    schema : Mapping[str, pl.DataType]
        The data parquet's schema, as `pl.read_parquet_schema` reads it, so a
        missing column is still noticed and a column holding no numbers is skipped.
    """

    streams = []
    for feature, (taxonomy_type, mapping_source, channels) in plan.series.items():
        if feature not in schema:
            continue
        if not holds_numbers(schema[feature]):
            logger.debug(
                "%s: feature %r is stored as %s, not numbers; not graded",
                source_path,
                feature,
                schema[feature],
            )
            continue
        streams.append(
            Stream(
                taxonomy_type=taxonomy_type,
                kind=Kind.SERIES,
                timestamps=timestamps,
                payload=None,
                source_path=source_path,
                source_field=feature,
                mapping_source=mapping_source,
                clock=clock,
                timestamp_dtype=timestamp_dtype,
                is_regular=is_regular,
                channels=channels,
            )
        )
    return streams


def series_streams(
    episode_frame: pl.DataFrame,
    plan: FeaturePlan,
    timestamps: pl.Series,
    source_path: UPath,
    *,
    path: UPath,
    episode_label: object,
    clock: Clock,
    timestamp_dtype: TimestampDtype,
    is_regular: bool,
) -> list[Stream]:
    """Build one series Stream per `plan.series` feature present in `episode_frame`.

    A feature `plan.series` declares but `episode_frame` does not carry is
    skipped with a debug log rather than raised. A feature whose column holds
    no numbers is skipped the same way.

    Parameters
    ----------
    episode_frame : pl.DataFrame
        The episode's own rows, in source row order.
    plan : FeaturePlan
        The dataset's resolved feature plan.
    timestamps : pl.Series
        The episode's own timestamps, shared across every one of its streams.
    source_path : UPath
        The data parquet these rows were read from.
    path : UPath
        The dataset root, named in the debug log.
    episode_label : object
        The episode's own index, named in the debug log.
    is_regular : bool
        Whether the episode's own sampling classified as regular.

    Returns
    -------
    list[Stream]
        One stream per `plan.series` feature found in `episode_frame`'s columns.
    """

    streams = []
    for feature, (taxonomy_type, mapping_source, channels) in plan.series.items():
        if feature not in episode_frame.columns:
            logger.debug(
                "%s: episode %s: declared feature %r has no column",
                path,
                episode_label,
                feature,
            )
            continue
        if not holds_numbers(episode_frame.schema[feature]):
            logger.debug(
                "%s: episode %s: feature %r is stored as %s, not numbers; not graded",
                path,
                episode_label,
                feature,
                episode_frame.schema[feature],
            )
            continue
        streams.append(
            series_stream(
                episode_frame,
                feature,
                channels,
                taxonomy_type,
                timestamps,
                source_path,
                mapping_source=mapping_source,
                clock=clock,
                timestamp_dtype=timestamp_dtype,
                is_regular=is_regular,
            )
        )
    return streams


def episode_labels(episode_frame: pl.DataFrame, plan: FeaturePlan) -> dict[str, str]:
    """Read the episode's labels from its series features that hold text.

    Parameters
    ----------
    episode_frame : pl.DataFrame
        The episode's own rows, every column read.
    plan : FeaturePlan
        The dataset's resolved feature plan.

    Returns
    -------
    dict[str, str]
        Each `plan.series` feature holding one non-blank string on every row,
        by feature key.
    """

    return frame_labels(episode_frame, plan.series)


def with_episode_clock(
    streams: list[Stream], frame: pl.DataFrame, *, clock: Clock, domain: str
) -> list[Stream]:
    """Attach the actual recorded time column, without claiming decoded video PTS."""
    native = frame[TIME_COLUMN]
    info = ClockInfo(
        origin=ClockOrigin.GENERATED
        if clock == Clock.RECONSTRUCTED
        else ClockOrigin.UNKNOWN,
        origin_evidence=OriginEvidence.INFERRED
        if clock == Clock.RECONSTRUCTED
        else OriginEvidence.NONE,
        source_field=TIME_COLUMN,
        native_unit="s",
        native_dtype=str(native.dtype),
        epoch="episode-relative",
        domain=domain,
        transforms=[f"{native.dtype}->Float64 seconds"],
    )
    return [
        s.model_copy(
            update={
                "clock_info": info.model_copy(deep=True),
                "clock": info.origin.compatibility_clock,
                "native_timestamps": native,
            }
        )
        for s in streams
    ]
