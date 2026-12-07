"""LeRobot v2.0/v2.1: one parquet and one mp4 per episode, no per-episode pointers.

v2.0 and v2.1 share one on-disk layout:
one parquet per episode under `data/chunk-{episode_chunk:03d}/`,
one mp4 per episode per camera under `videos/chunk-{episode_chunk:03d}/{video_key}/`,
and boundaries carried by the filenames themselves.
Episodes are read from the list in `meta/episodes.jsonl`
and from the data files matching `data_path`.
The two versions differ only in which stats file `meta/` holds
(`meta/stats.json` for v2.0, `meta/episodes_stats.jsonl` for v2.1).
v2.1's per-episode stats are compared with each episode's data
when numeric payloads are read; v2.0's dataset-wide `meta/stats.json` is not read.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import json
import re
import string
from collections.abc import Iterator
from pathlib import PurePosixPath
from typing import Any

# External
import polars as pl
from upath import UPath

from kalanos.analysis.adapters.lerobot.common import (
    CONFIDENCE,
    TIME_COLUMN,
    LeRobotAdapter,
    check_done_flag,
    check_element_counts,
    check_path_template,
    check_scalar_index,
    check_schema,
    check_stats,
    declared_format,
    declared_series_streams,
    describe_from_info,
    episode_clock,
    episode_labels,
    feature_plan,
    parquet_files,
    parquet_read_reason,
    read_info,
    refuse_together,
    sampling_is_regular,
    series_streams,
    split_of,
    storage_columns,
    timestamp_dtype_of,
    with_episode_clock,
)
from kalanos.analysis.adapters.prefetch import prefetching
from kalanos.analysis.adapters.registry import adapter
from kalanos.analysis.adapters.video import (
    VideoPayload,
    close_video_files,
    current_remote_reads,
    decoder_available,
)

# Internal
from kalanos.analysis.execution import reads_numeric_payloads
from kalanos.analysis.hosts import LOCAL_PROTOCOLS
from kalanos.analysis.inference.tasks import (
    as_task_list,
    dataset_tasks,
    non_text_tasks,
)
from kalanos.analysis.models.adapters import AdapterRefusal, DatasetInfo
from kalanos.analysis.models.domain import (
    CameraIndexCheck,
    Clock,
    Episode,
    Kind,
    LayoutCheck,
    MappingSource,
    Stream,
    TimestampDtype,
)
from kalanos.analysis.models.selection import EpisodeSelection


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀▀░█░█░█▀▄░█▀█░▀█▀░▀█▀░█▀█░█▀█
# ░█░░░█░█░█░█░█▀▀░░█░░█░█░█░█░█▀▄░█▀█░░█░░░█░░█░█░█░█
# ░▀▀▀░▀▀▀░▀░▀░▀░░░▀▀▀░▀▀▀░▀▀▀░▀░▀░▀░▀░░▀░░▀▀▀░▀▀▀░▀░▀

_SUPPORTED_CODEBASE_VERSIONS = frozenset({"v2.0", "v2.1"})

# LeRobot's own default when info.json omits it.
_DEFAULT_CHUNKS_SIZE = 1000


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _video_path(
    info: dict[str, Any],
    dataset_root: UPath,
    video_key: str,
    episode_index: int,
    episode_chunk: int,
) -> UPath:
    """Return the mp4 `info["video_path"]` names for one camera of one episode.

    Parameters
    ----------
    info : dict
        The parsed `info.json`.
    dataset_root : UPath
        The dataset root, `video_path` is resolved relative to it.
    video_key : str
        The video feature key.
    episode_index : int
        The episode's own index.
    episode_chunk : int
        The chunk `episode_index` falls into.

    Returns
    -------
    UPath
        The video file.
    """

    return dataset_root / info["video_path"].format(
        video_key=video_key,
        episode_chunk=episode_chunk,
        episode_index=episode_index,
    )


def _video_stream(
    info: dict[str, Any],
    video_key: str,
    taxonomy_type: str,
    timestamps: pl.Series,
    dataset_root: UPath,
    *,
    mapping_source: MappingSource | None,
    episode_index: int,
    episode_chunk: int,
    fps: float,
    clock: Clock,
    timestamp_dtype: TimestampDtype,
    is_regular: bool,
) -> Stream:
    """Build one video Stream for `video_key`, its payload lazy and undecoded.

    One mp4 holds exactly one episode in this layout, so the payload spans
    the whole file rather than a from/to slice of a shared one,
    and its packet count reads to the file's end, past the timestamps.

    Parameters
    ----------
    info : dict
        The parsed `info.json`,
        for `video_path`'s template and the feature's declared format.
    video_key : str
        The video feature key.
    taxonomy_type : str
        The taxonomy type `feature_plan` resolved for this key.
    timestamps : pl.Series
        The episode's own timestamps, shared across every one of its streams.
    dataset_root : UPath
        The dataset root, `video_path` is resolved relative to it.
    mapping_source : MappingSource or None
        How `taxonomy_type` was decided.
    episode_index : int
        This episode's own index.
    episode_chunk : int
        The chunk `episode_index` falls into.
    fps : float
        The declared frame rate, for the payload's `end_s`.
    is_regular : bool
        Whether the episode's own sampling classified as regular.

    Returns
    -------
    Stream
        One channel-less video stream; `VideoPayload.fetch` decodes nothing
        until a metric actually calls it.
    """

    video_path = _video_path(
        info, dataset_root, video_key, episode_index, episode_chunk
    )
    return Stream(
        taxonomy_type=taxonomy_type,
        kind=Kind.VIDEO,
        timestamps=timestamps,
        payload=VideoPayload(
            path=video_path,
            frame_count=len(timestamps),
            start_s=0.0,
            end_s=len(timestamps) / fps,
            whole_file=True,
            declared=declared_format(info["features"][video_key]),
        ),
        source_path=video_path,
        source_field=video_key,
        mapping_source=mapping_source,
        clock=clock,
        timestamp_dtype=timestamp_dtype,
        is_regular=is_regular,
        channels=[],
    )


def _template_pattern(template: str) -> re.Pattern[str]:
    """Turn a v2 path template into a pattern that matches the paths it names.

    `check_path_template` has already refused any field other than
    `episode_chunk`, `episode_index` and `video_key`.

    Parameters
    ----------
    template : str
        An `info.json` path template, such as `data_path`.

    Returns
    -------
    re.Pattern[str]
        A pattern for `fullmatch` against a POSIX path relative to the dataset root,
        capturing each field the template names as a group of that name.
    """

    parts = []
    for literal, name, _, _ in string.Formatter().parse(template):
        parts.append(re.escape(literal))
        if name == "video_key":
            parts.append(f"(?P<{name}>[^/]+)")
        elif name is not None:
            parts.append(rf"(?P<{name}>\d+)")
    return re.compile("".join(parts))


def _template_root(path: UPath, template: str) -> UPath:
    """Return the folder every path a template names sits under.

    Parameters
    ----------
    path : UPath
        The dataset root.
    template : str
        An `info.json` path template.

    Returns
    -------
    UPath
        The template's first segment under `path`, such as `data/`,
        or `path` itself when that segment holds a field.
    """

    first = PurePosixPath(template).parts[0]
    return path if "{" in first else path / first


def _relative(path: UPath, file: UPath) -> str:
    """Return `file`'s path below the dataset root, as a POSIX string.

    Parameters
    ----------
    path : UPath
        The dataset root.
    file : UPath
        A file below it.

    Returns
    -------
    str
        The relative path, its parts joined by `/`.
    """

    return "/".join(file.relative_to(path).parts)


def _episode_files(path: UPath, info: dict[str, Any]) -> dict[int, list[UPath]]:
    """Find the data files that match `data_path`, keyed by episode index.

    Parameters
    ----------
    path : UPath
        The dataset root.
    info : dict
        The parsed `info.json`.

    Returns
    -------
    dict[int, list[UPath]]
        The matching parquet files keyed by the `episode_index` their path names,
        each list sorted. Empty when the data folder does not exist.
    """

    template = info["data_path"]
    root = _template_root(path, template)
    if not root.is_dir():
        return {}
    pattern = _template_pattern(template)
    found: dict[int, list[UPath]] = {}
    for file in parquet_files(root):
        match = pattern.fullmatch(_relative(path, file))
        if match is not None:
            found.setdefault(int(match["episode_index"]), []).append(file)
    return {index: sorted(files, key=str) for index, files in found.items()}


def _camera_folders(path: UPath, info: dict[str, Any]) -> set[str] | None:
    """Find the cameras the mp4 files `video_path` names are filed under.

    Parameters
    ----------
    path : UPath
        The dataset root.
    info : dict
        The parsed `info.json`.

    Returns
    -------
    set[str] or None
        The `video_key` of every non-hidden mp4 whose path matches `video_path`.
        `None` when `info.json` names no `video_path`, when its folder does not exist,
        when the template's first segment is a field, so it names no video folder,
        or when the template has no `video_key`, so no folder names a camera.
    """

    template = info.get("video_path")
    if not isinstance(template, str):
        return None
    root = _template_root(path, template)
    if root == path or not root.is_dir():
        return None
    pattern = _template_pattern(template)
    if "video_key" not in pattern.groupindex:
        return None
    folders = set()
    for file in root.rglob("*.mp4"):
        if any(part.startswith(".") for part in file.relative_to(root).parts):
            continue
        match = pattern.fullmatch(_relative(path, file))
        if match is not None:
            folders.add(match["video_key"])
    return folders


# ░█▀▀░█░░░█▀█░█▀▀░█▀▀░█▀▀░█▀▀
# ░█░░░█░░░█▀█░▀▀█░▀▀█░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░▀▀▀░▀▀▀░▀▀▀


def _read_episode_index(
    path: UPath,
) -> tuple[frozenset[int], dict[int, list[str]] | None, dict[int, list[str]]]:
    """Read the episodes `meta/episodes.jsonl` lists, and their task instructions.

    Parameters
    ----------
    path : UPath
        The dataset root.

    Returns
    -------
    frozenset[int]
        Every `episode_index` the file lists; empty when the file is absent.
    dict[int, list[str]] or None
        Each episode's instructions keyed by `episode_index`; `None` when the file
        is absent, names no `tasks` at all, or holds no non-blank instruction for
        any episode — a dataset that carries none is not missing any.
    dict[int, list[str]]
        The task values that are not text, keyed by `episode_index`, for each
        episode that stores any.
    """

    episodes_path = path / "meta" / "episodes.jsonl"
    if not episodes_path.exists():
        return frozenset(), None, {}
    indexed: set[int] = set()
    per_episode: dict[int, list[str]] = {}
    non_text: dict[int, list[str]] = {}
    with episodes_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            episode_index = int(record["episode_index"])
            indexed.add(episode_index)
            if "tasks" in record:
                per_episode[episode_index] = as_task_list(record["tasks"])
                if dropped := non_text_tasks(record["tasks"]):
                    non_text[episode_index] = dropped
    return frozenset(indexed), dataset_tasks(per_episode), non_text


def _read_episode_stats(path: UPath) -> dict[int, dict[str, Any]] | None:
    """Read each episode's per-feature statistics from `meta/episodes_stats.jsonl`.

    Parameters
    ----------
    path : UPath
        The dataset root.

    Returns
    -------
    dict[int, dict[str, Any]] or None
        Each episode's `stats` object keyed by `episode_index`;
        `None` when the file is absent, as in a v2.0 dataset.

    Raises
    ------
    AdapterRefusal
        If a line is not a JSON object with an `episode_index` and a `stats` object.
    """

    stats_path = path / "meta" / "episodes_stats.jsonl"
    if not stats_path.exists():
        return None
    per_episode: dict[int, dict[str, Any]] = {}
    with stats_path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            stats = record.get("stats") if isinstance(record, dict) else None
            if not isinstance(stats, dict) or "episode_index" not in record:
                raise AdapterRefusal(
                    path,
                    f"{stats_path} line {number} is not an object "
                    "with an episode_index and a stats object",
                )
            per_episode[int(record["episode_index"])] = stats
    return per_episode


@adapter
class LeRobotV2Adapter(LeRobotAdapter):
    """Reads a LeRobot v2.0/v2.1 dataset directory: one parquet and mp4 per episode."""

    name = "lerobot_v2"

    def detect(self, path: UPath) -> float:
        """Bid on a directory whose `meta/info.json` declares codebase_version v2.x.

        Never raises: a v3.0 tree, or anything else that fails to parse,
        bids zero and is reported unclaimed rather than misread.

        Parameters
        ----------
        path : UPath
            The path to consider.

        Returns
        -------
        float
            `CONFIDENCE`, or `0.0`.
        """

        try:
            if not path.is_dir():
                return 0.0
            info = read_info(path)
            if info.get("codebase_version") not in _SUPPORTED_CODEBASE_VERSIONS:
                return 0.0
            return CONFIDENCE
        except Exception:
            return 0.0

    def describe(self, path: UPath) -> DatasetInfo:
        """Report `meta/info.json`'s own facts, without reading any episode.

        Parameters
        ----------
        path : UPath
            The dataset root.

        Returns
        -------
        DatasetInfo
            `episode_count`, `nominal_rate_hz` and `robot_type`, as declared,
            and the `simulator` the dataset card's tags name.

        Raises
        ------
        AdapterRefusal
            If `meta/info.json` cannot be read.
        """

        return describe_from_info(self.name, path, read_info(path))

    def episodes(
        self,
        path: UPath,
        sample: int | None = None,
        select: EpisodeSelection | None = None,
    ) -> Iterator[Episode]:
        """Yield one Episode per episode `meta/episodes.jsonl` lists or the data holds.

        The episodes read are the union of the `episode_index` values listed in
        `meta/episodes.jsonl` and those named by the data files matching
        `data_path`, in index order. `total_episodes` is not read here.

        Parameters
        ----------
        path : UPath
            The dataset root.
        sample : int or None
            When given, stop after this many episodes.
        select : EpisodeSelection or None
            When given, only the episodes whose index it holds are read,
            before `sample` applies; no other episode's files are opened.

        Yields
        ------
        Episode
            One recording, its streams drawn from its own data parquet
            and, for each declared camera with a video folder, its own mp4.
            Every episode carries a `layout_check`:
            a listed episode with a data file has `pointed_path` set to the file
            `data_path` names for it;
            a listed episode with no data file has no streams, and a `layout_check`
            with `pointed_exists` `False` and no `holding_paths`;
            an episode found in the data alone is read in full, with `tasks` `None`
            and a `layout_check` whose `pointed_path` is `None` and whose
            `found_rows` counts its rows.
            When the `video_path` folder exists, every listed episode carries a
            `camera_index_check` comparing the declared cameras with its folders;
            a declared camera it lists as `unindexed` has no video stream.

        Raises
        ------
        AdapterRefusal
            If anything about the input could not be read.
            An episode parquet whose schema can't be read is skipped. The refusal
            raised after every readable episode has been yielded names each such
            file, the first in `path` and the rest in `also`. A refusal raised earlier
            for another reason carries the files skipped so far in its `also`.
        """

        if sample is not None and sample <= 0:
            return

        try:
            info = read_info(path)
            check_path_template(
                path, info, "data_path", frozenset({"episode_chunk", "episode_index"})
            )
            check_path_template(
                path,
                info,
                "video_path",
                frozenset({"video_key", "episode_chunk", "episode_index"}),
            )
            plan = feature_plan(info, self._resolve_dictionary())
            fps = float(info["fps"])
            chunks_size = int(info.get("chunks_size", _DEFAULT_CHUNKS_SIZE))
            indexed, task_map, non_text = _read_episode_index(path)
            found = _episode_files(path, info)
            folders = _camera_folders(path, info)
            stats_map = _read_episode_stats(path) if reads_numeric_payloads() else None
        except AdapterRefusal:
            raise
        except Exception as exc:
            raise AdapterRefusal(path, f"could not read {path}: {exc}") from exc

        camera_check = (
            None
            if folders is None
            else CameraIndexCheck(
                unindexed=sorted(plan.video.keys() - folders),
                undeclared=sorted(folders - plan.video.keys()),
                source="video_folders",
            )
        )
        video_keys = {
            key: value
            for key, value in plan.video.items()
            if camera_check is None or key not in camera_check.unindexed
        }

        order = sorted(indexed | found.keys())
        # Before `video_paths` is built from `order`, so no unselected mp4 is fetched.
        if select is not None:
            order = [index for index in order if index in select]
        if sample is not None:
            order = order[:sample]

        # Each episode's video files, fetched whole ahead of the reader when remote.
        # A metadata tier, or a run without the decoder, opens no video,
        # so prefetching there would only download bytes nobody reads.
        cap = (
            current_remote_reads().prefetch_bytes
            if path.protocol not in LOCAL_PROTOCOLS
            and video_keys
            and reads_numeric_payloads()
            and decoder_available()
            else 0
        )
        # Listed by position in `order`, since episode indices may skip numbers.
        # An episode with no data file reads no video, so nothing is fetched for it.
        video_paths = (
            [
                [
                    _video_path(info, path, video_key, index, index // chunks_size)
                    for video_key in video_keys
                ]
                if index in found
                else []
                for index in order
            ]
            if cap
            else []
        )

        # Episode parquets whose schema can't be read, refused together once every
        # readable episode has been yielded.
        unreadable: list[AdapterRefusal] = []
        with prefetching(video_paths, cap) as prefetcher:
            for position, episode_index in enumerate(order):
                episode_chunk = episode_index // chunks_size
                pointed = (
                    path
                    / info["data_path"].format(
                        episode_chunk=episode_chunk, episode_index=episode_index
                    )
                    if episode_index in indexed
                    else None
                )
                holding = found.get(episode_index, [])
                tasks = (
                    None
                    if pointed is None or task_map is None
                    else task_map.get(episode_index, [])
                )

                if not holding:
                    # Listed with no data file: nothing to read, and the layout
                    # finding blocks the episode anyway.
                    yield Episode(
                        id=f"episode_{episode_index:06d}",
                        streams=[],
                        tasks=tasks,
                        non_text_tasks=non_text.get(episode_index, []),
                        split=split_of(info, episode_index),
                        layout_check=LayoutCheck(
                            pointed_path=pointed,
                            pointed_exists=False,
                            holding_paths=[],
                        ),
                        camera_index_check=camera_check,
                        unsized_features=plan.unsized,
                    )
                    if prefetcher is not None:
                        prefetcher.release(video_paths[position])
                    continue

                data_path = (
                    pointed
                    if pointed is not None and pointed in holding
                    else holding[0]
                )
                try:
                    with data_path.open("rb") as handle:
                        parquet_schema = pl.read_parquet_schema(handle)
                except Exception as exc:
                    unreadable.append(
                        AdapterRefusal(data_path, parquet_read_reason(exc))
                    )
                    if prefetcher is not None:
                        prefetcher.release(video_paths[position])
                    continue
                try:
                    # One parquet holds exactly one episode, unlike v3's shared chunks:
                    # no episode_index filter and no chunk cache are needed here.
                    materialise = reads_numeric_payloads()
                    check_scalar_index(path, parquet_schema)
                    schema_check = check_schema(info, parquet_schema, data_path)
                    with data_path.open("rb") as handle:
                        # Metadata tier: index and clock columns only; the
                        # numeric feature vectors never leave the file.
                        frame = storage_columns(
                            pl.read_parquet(
                                handle,
                                columns=None
                                if materialise
                                else [
                                    c
                                    for c in (
                                        "episode_index",
                                        TIME_COLUMN,
                                        "frame_index",
                                    )
                                    if c in parquet_schema
                                ],
                            )
                        )

                    episode_frame = frame
                    stored_stats = (
                        stats_map.get(episode_index) if stats_map is not None else None
                    )
                    stats_check = (
                        check_stats(
                            info,
                            stored_stats,
                            episode_frame,
                            path / "meta" / "episodes_stats.jsonl",
                        )
                        if materialise and stored_stats is not None
                        else None
                    )
                    element_count_check = (
                        check_element_counts(plan, episode_frame, data_path)
                        if materialise
                        else None
                    )
                    done_flag_check = (
                        check_done_flag(episode_frame, data_path)
                        if materialise
                        else None
                    )
                    labels = episode_labels(episode_frame, plan) if materialise else {}
                    timestamp_dtype = timestamp_dtype_of(episode_frame[TIME_COLUMN])
                    clock = episode_clock(episode_frame, fps, timestamp_dtype)
                    timestamps = episode_frame[TIME_COLUMN].cast(pl.Float64)
                    is_regular = sampling_is_regular(timestamps)

                    streams = (
                        series_streams(
                            episode_frame,
                            plan,
                            timestamps,
                            data_path,
                            path=path,
                            episode_label=episode_index,
                            clock=clock,
                            timestamp_dtype=timestamp_dtype,
                            is_regular=is_regular,
                        )
                        if materialise
                        else declared_series_streams(
                            plan,
                            parquet_schema,
                            timestamps,
                            data_path,
                            clock=clock,
                            timestamp_dtype=timestamp_dtype,
                            is_regular=is_regular,
                        )
                    )
                    streams.extend(
                        _video_stream(
                            info,
                            video_key,
                            taxonomy_type,
                            timestamps,
                            path,
                            mapping_source=mapping_source,
                            episode_index=episode_index,
                            episode_chunk=episode_chunk,
                            fps=fps,
                            clock=clock,
                            timestamp_dtype=timestamp_dtype,
                            is_regular=is_regular,
                        )
                        for video_key, (
                            taxonomy_type,
                            mapping_source,
                        ) in video_keys.items()
                    )
                # The files skipped so far are named whatever ends the read.
                except AdapterRefusal as exc:
                    exc.also = (*exc.also, *unreadable)
                    raise
                except Exception as exc:
                    raise AdapterRefusal(
                        path, f"episode {episode_index}: {exc}", also=unreadable
                    ) from exc

                streams = with_episode_clock(
                    streams,
                    episode_frame,
                    clock=clock,
                    domain=f"{path}#episode:{episode_index}",
                )
                yield Episode(
                    id=f"episode_{episode_index:06d}",
                    streams=streams,
                    tasks=tasks,
                    non_text_tasks=non_text.get(episode_index, []),
                    labels=labels,
                    split=split_of(info, episode_index),
                    schema_check=schema_check,
                    stats_check=stats_check,
                    element_count_check=element_count_check,
                    done_flag_check=done_flag_check,
                    layout_check=LayoutCheck(
                        pointed_path=pointed,
                        pointed_exists=pointed is None or pointed in holding,
                        holding_paths=holding,
                        found_rows=frame.height if pointed is None else None,
                    ),
                    # An episode found only in the data has no index row to compare.
                    camera_index_check=None if pointed is None else camera_check,
                    unsized_features=plan.unsized,
                )
                if prefetcher is not None:
                    # The pipeline grades an episode before asking for the next,
                    # so its files are done with. Pooled containers are closed first,
                    # since one left idle would keep the released bytes alive.
                    close_video_files(video_paths[position])
                    prefetcher.release(video_paths[position])
        if unreadable:
            raise refuse_together(unreadable)
