"""Drive selection over one path and hand back the graded Report.

`discovery` and `reporting` are the pipeline stages this spans, with
`adapters` as the library in between: every discovered adapter bids on each
candidate, the highest bid reads it, and nothing may see a stage after its own.
This module sits beside the stages rather than inside any one, so it can import
several — a `test_boundaries.py` check pins it as the only module that does.
It never writes a file; its caller, such as the CLI, does that with
`reporting.write_report`.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import inspect
import logging
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import datetime, timezone
from fractions import Fraction
from time import perf_counter
from typing import Literal, cast, overload

# External
from upath import UPath

# Internal
from kalanos.analysis.adapters.discover import discover_adapters
from kalanos.analysis.adapters.select import select_adapter
from kalanos.analysis.bindings import (
    binding_records,
    check_matched,
    identity_from_records,
    resolve_episodes,
)
from kalanos.analysis.discovery.walk import walk_folder
from kalanos.analysis.execution import use_tier
from kalanos.analysis.models.adapters import (
    Adapter,
    AdapterRefusal,
    DatasetInfo,
    SelectingAdapter,
    SourceSelection,
)
from kalanos.analysis.models.diagnostics import VisionSpec
from kalanos.analysis.models.discovery import (
    SkippedSource,
    SkipReason,
    SourceCandidate,
    SourceInfo,
)
from kalanos.analysis.models.domain import CameraIndexCheck, Episode
from kalanos.analysis.models.errors import (
    FilterSplitsDataset,
    MappingOverrideError,
    SelectionUnsupported,
)
from kalanos.analysis.models.file_filter import FileFilter
from kalanos.analysis.models.mapping import MappingOverride
from kalanos.analysis.models.metrics import DEFAULT_VISION_SAMPLES
from kalanos.analysis.models.policy import Policy
from kalanos.analysis.models.provenance import (
    INDEX_DATA_DISAGREE_NOTE,
    ExecutionTier,
    FailedEpisode,
    FileSelection,
    Inventory,
    Producer,
    RunCompletion,
    RunInfo,
)
from kalanos.analysis.models.report import AnalysedEpisode, DatasetWarning, Report
from kalanos.analysis.models.schema import RefusalCode, UnresolvedSource
from kalanos.analysis.models.selection import EpisodeSelection
from kalanos.analysis.reporting.assemble import ReportBuilder
from kalanos.analysis.reporting.stream import StreamedReport
from kalanos.assets.bundle import RunConfiguration
from kalanos.assets.dictionary import load_default_dictionary


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀▀░█░█░█▀▄░█▀█░▀█▀░▀█▀░█▀█░█▀█
# ░█░░░█░█░█░█░█▀▀░░█░░█░█░█░█░█▀▄░█▀█░░█░░░█░░█░█░█░█
# ░▀▀▀░▀▀▀░▀░▀░▀░░░▀▀▀░▀▀▀░▀▀▀░▀░▀░▀░▀░░▀░░▀▀▀░▀▀▀░▀░▀

logger = logging.getLogger(__name__)


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

# How many seen source fields an unmatched-override error lists before it stops.
_SEEN_FIELDS_SHOWN = 20


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _source_id(path: UPath, base: UPath) -> str:
    """Name one source file by its place under the walked root."""

    try:
        relative = path.relative_to(base).as_posix()
    except ValueError:
        return str(path)
    return path.name if relative == "." else relative


def _qualify_ids(episodes: list[Episode], *, path: UPath, base: UPath) -> list[Episode]:
    """Re-mint each episode's id so it stays unique across the whole walk.

    An adapter names an episode with whatever the file it read calls it.
    Two files in different folders can share that name, and their place under the
    walked root tells them apart, so it prefixes the id: `source::episode`.

    A single-recording file keeps the short form, `source` alone. Which files
    those are is the adapter's statement, not a count: an adapter that names
    its episode after the file itself (its stem or name) is saying the file
    *is* the recording. A container that names episodes by their own keys
    (LeRobot's `episode_000000`, an HDF5 group) always gets the qualified
    form, so a recording keeps the same id whether one or all of its
    siblings loaded.

    Parameters
    ----------
    episodes : list[Episode]
        Episodes one adapter read from `path`, as few as one at a time.
    path : UPath
        The candidate the adapter was invoked on.
    base : UPath
        The folder ids are relative to.

    Returns
    -------
    list[Episode]
        The same episodes, in the same order, each with a re-minted id.
    """

    source = _source_id(path, base)
    whole_file = {path.name, path.stem}
    return [
        episode.model_copy(
            update={
                "id": source if episode.id in whole_file else f"{source}::{episode.id}"
            }
        )
        for episode in episodes
    ]


def _unmatched_override_error(
    unmatched: Sequence[MappingOverride], seen: set[str]
) -> MappingOverrideError:
    """Build the error for overrides that matched no stream.

    Parameters
    ----------
    unmatched : Sequence[MappingOverride]
        The overrides no stream's `source_field` equalled.
    seen : set[str]
        Every source field the run read.

    Returns
    -------
    MappingOverrideError
        Naming each unmatched feature with its origin, and the fields that were seen.
    """

    missing = ", ".join(f"{o.feature!r} (from {o.origin.value})" for o in unmatched)
    fields = sorted(seen)
    listed = ", ".join(fields[:_SEEN_FIELDS_SHOWN])
    if len(fields) > _SEEN_FIELDS_SHOWN:
        listed += f", and {len(fields) - _SEEN_FIELDS_SHOWN} more"
    return MappingOverrideError(
        f"mapping override matched no stream: {missing}; "
        f"source fields seen: {listed or 'none'}"
    )


def with_declared_limits(policy: Policy, info: DatasetInfo) -> Policy:
    """Fill in every limit a metric's own policy entry asks `describe()` for.

    Each metric's `target_source`, declared in the policy file, names the
    `DatasetInfo` attribute to read its `target` from.
    That vocabulary lives entirely in the policy, so this function stays generic:
    it never has to know any particular metric or adapter by name.

    Parameters
    ----------
    policy : Policy
        The policy to fill limits into.
    info : DatasetInfo
        What the winning adapter's `describe()` declared about this candidate.

    Returns
    -------
    Policy
        `policy`, with every declared, not-already-set limit filled in.
    """

    filled = policy
    for metric_policy in policy.metrics.values():
        if metric_policy.target is None or metric_policy.target_source is None:
            continue
        value = getattr(info, metric_policy.target_source, None)
        if isinstance(value, int | float) and not isinstance(value, bool):
            filled = filled.with_limit(metric_policy.target, value)
    return filled


def _simulated(vision: VisionSpec | None, info: DatasetInfo) -> bool:
    """Resolve whether a dataset's camera footage is rendered by a simulator.

    Parameters
    ----------
    vision : VisionSpec or None
        The run's vision spec; `None` reads as the default, `auto`.
    info : DatasetInfo
        What the winning adapter's `describe()` declared about this candidate.

    Returns
    -------
    bool
        `True` when `vision.footage` says `simulated`,
        or says `auto` and the dataset card names a simulator.
    """

    footage = (vision or VisionSpec()).footage
    if footage == "auto":
        return info.simulator is not None
    return footage == "simulated"


def _repeated_channel_labels(
    episode: Episode,
) -> list[tuple[str, str, tuple[int, ...]]]:
    """Find the declared names a feature repeats across its members.

    Parameters
    ----------
    episode : Episode
        An episode as its adapter read it, before its bindings are resolved.

    Returns
    -------
    list[tuple[str, str, tuple[int, ...]]]
        For each feature and each name it declares for more than one member,
        the feature, the name and its members' source indices in ascending order.
    """

    repeated: list[tuple[str, str, tuple[int, ...]]] = []
    for stream in episode.streams:
        if stream.source_field is None:
            continue
        indices: dict[str, list[int]] = {}
        for channel in stream.channels:
            if channel.declared_name is not None and channel.source_index is not None:
                indices.setdefault(channel.declared_name, []).append(
                    channel.source_index
                )
        for label, found in indices.items():
            if len(found) > 1:
                repeated.append((stream.source_field, label, tuple(sorted(found))))
    return repeated


def _duplicate_label_message(feature: str, label: str, indices: Sequence[int]) -> str:
    """State a `duplicate_channel_label` warning for a reader.

    Parameters
    ----------
    feature : str
        The feature that repeats the name.
    label : str
        The repeated name.
    indices : Sequence[int]
        The source indices of the members that carry it, at least two.

    Returns
    -------
    str
        For example: `observation.state uses "gripper" at indices 6 and 7.
        Both were checked separately; their meanings were not inferred.`
    """

    listed = ", ".join(str(i) for i in indices[:-1]) + f" and {indices[-1]}"
    every = "Both" if len(indices) == 2 else "All"
    return (
        f'{feature} uses "{label}" at indices {listed}. '
        f"{every} were checked separately; their meanings were not inferred."
    )


def _unsized_feature_message(path: UPath, feature: str) -> str:
    """State a `channel_count_undeclared` warning for a reader.

    Parameters
    ----------
    path : UPath
        The source that declares the feature.
    feature : str
        The feature, declared with no fixed width and no channel names.

    Returns
    -------
    str
        For example: `<path>: states declares no fixed width and no channel names;
        it was not graded.`
    """

    return (
        f"{path}: {feature} declares no fixed width and no channel names; "
        "it was not graded."
    )


def _long_array_message(
    feature: str, fields: Mapping[str, int], limit: int, n_episodes: int, n_total: int
) -> str:
    """State a `long_array_not_graded` warning for a reader.

    Parameters
    ----------
    feature : str
        The feature that holds the arrays.
    fields : Mapping[str, int]
        Each array left out, by its path in the feature, to its longest length.
    limit : int
        The most values an array may hold to be read as channels.
    n_episodes : int
        How many episodes hold such an array in this feature.
    n_total : int
        How many episodes were graded.

    Returns
    -------
    str
        For example: `/scan: arrays over 256 values with no joint name per value were
        not graded, in 1 of 1 episodes: ranges (up to 1081 values)`
    """

    listed = ", ".join(
        f"{field} (up to {length} values)" for field, length in sorted(fields.items())
    )
    return (
        f"{feature}: arrays over {limit} values with no joint name per value were "
        f"not graded, in {n_episodes} of {n_total} episodes: {listed}"
    )


def _width_mismatch_message(
    path: UPath,
    feature: str,
    declared: int,
    stored: Iterable[int],
    n_episodes: int,
) -> str:
    """State a `channel_width_mismatch` warning for a reader.

    Parameters
    ----------
    path : UPath
        The source that declares the feature.
    feature : str
        The feature whose frames hold another number of values than its shape.
    declared : int
        The number of values per frame its shape declares.
    stored : Iterable[int]
        The other numbers of values its frames hold.
    n_episodes : int
        How many episodes hold such a frame.

    Returns
    -------
    str
        For example: `<path>: action declares 7 values per frame and stores 12
        in 4 episodes; its channels were not graded.`
    """

    widths = " or ".join(str(width) for width in sorted(stored))
    episodes = f"{n_episodes} episode" + ("" if n_episodes == 1 else "s")
    return (
        f"{path}: {feature} declares {declared} values per frame and stores "
        f"{widths} in {episodes}; its channels were not graded."
    )


def _non_text_task_message(path: UPath, n_episodes: int, example: str) -> str:
    """State a `task_not_text` warning for a reader.

    Parameters
    ----------
    path : UPath
        The source whose episodes store the values.
    n_episodes : int
        How many episodes store a task value that is not text.
    example : str
        One such value, written as text.

    Returns
    -------
    str
        For example: `<path>: 4 episodes store a task as a non-text value, such as 0;
        it was not read as an instruction.`
    """

    episodes = "1 episode stores" if n_episodes == 1 else f"{n_episodes} episodes store"
    return (
        f"{path}: {episodes} a task as a non-text value, such as {example}; "
        "it was not read as an instruction."
    )


def _camera_mismatch_message(path: UPath, check: CameraIndexCheck) -> str:
    """State a `camera_name_mismatch` warning for a reader.

    Parameters
    ----------
    path : UPath
        The source the cameras belong to.
    check : CameraIndexCheck
        Its declared cameras compared with its episode index or video folders,
        `unindexed` non-empty.

    Returns
    -------
    str
        For example:
        `<path>: info.json declares cameras the episode index has no columns for:
        observation.images.top; the episode index names cameras info.json does not
        declare: observation.images.camera1. Neither set was graded as video,
        and no camera was matched to another.`
        For video folders, the clauses read `info.json declares cameras videos/
        has no folder for: …` and `videos/ has folders for cameras info.json
        does not declare: …`.
        When no undeclared camera is named, the first clause
        is followed by `They were not graded as video.`
    """

    if check.source == "video_folders":
        missing = "info.json declares cameras videos/ has no folder for"
        extra = "videos/ has folders for cameras info.json does not declare"
    else:
        missing = "info.json declares cameras the episode index has no columns for"
        extra = "the episode index names cameras info.json does not declare"
    unindexed = f"{path}: {missing}: " + ", ".join(check.unindexed)
    if not check.undeclared:
        return f"{unindexed}. They were not graded as video."
    return (
        f"{unindexed}; {extra}: "
        f"{', '.join(check.undeclared)}. Neither set was graded as video, "
        "and no camera was matched to another."
    )


def _check_selectable(path: UPath, name: str, adapter: Adapter) -> SelectingAdapter:
    """Refuse `--episodes` on a source whose adapter can't select episodes.

    Parameters
    ----------
    path : UPath
        The source.
    name : str
        The adapter's name.
    adapter : Adapter
        The adapter chosen for `path`.

    Returns
    -------
    SelectingAdapter
        `adapter`, now known to take `select`.

    Raises
    ------
    SelectionUnsupported
        If the adapter's `episodes` takes no `select` keyword.
    """

    if "select" not in inspect.signature(adapter.episodes).parameters:
        raise SelectionUnsupported(
            f"{path}: the {name} adapter can't select episodes; "
            "--episodes reads LeRobot v2 and v3 datasets"
        )
    return cast(SelectingAdapter, adapter)


def _episode_number(episode_id: str) -> int | None:
    """Read the episode number off the end of an episode id.

    Parameters
    ----------
    episode_id : str
        The episode's id, such as `data/episode_000001`.

    Returns
    -------
    int or None
        The id's trailing digits as a number, `None` when it has none.
    """

    match = re.search(r"(\d+)$", episode_id)
    return int(match.group(1)) if match else None


def _inventory_mismatch_message(
    path: UPath,
    declared: int | None,
    indexed: int,
    found: int,
    data_only: Sequence[tuple[str, int | None]],
) -> str:
    """State an `episode_count_mismatch` warning for a reader.

    Parameters
    ----------
    path : UPath
        The source whose counts disagree.
    declared : int or None
        The episode count the source declares, `None` when it declares none.
    indexed : int
        The episodes its episode index lists.
    found : int
        The episodes found in its frame data.
    data_only : Sequence[tuple[str, int | None]]
        Each episode found in the data with no index entry: its id and its rows,
        `None` when the rows were not counted.

    Returns
    -------
    str
        For example:
        `<path>: Inventory mismatch: 0 declared, 1 indexed, 2 found in frame data.
        Episode 1 has 823 rows but no index entry.`
        The data-only episodes go by number, ids without one last and shown whole.
        At most 3 are named, then `+K more`.
    """

    stated = "no count" if declared is None else str(declared)
    message = (
        f"{path}: Inventory mismatch: {stated} declared, {indexed} indexed, "
        f"{found} found in frame data."
    )
    if not data_only:
        return message

    numbered = [(_episode_number(i), i, rows) for i, rows in data_only]
    numbered.sort(key=lambda e: (e[0] is None, e[0] or 0, e[1]))
    names = [str(i if n is None else n) for n, i, _ in numbered]
    counts = [
        None if rows is None else f"{rows} row" + ("" if rows == 1 else "s")
        for _, _, rows in numbered
    ]
    if len(numbered) == 1:
        held = "has" if counts[0] is None else f"has {counts[0]} but"
        return f"{message} Episode {names[0]} {held} no index entry."
    shown = [
        name if count is None else f"{name} ({count})"
        for name, count in zip(names[:3], counts[:3], strict=True)
    ]
    if len(numbered) > 3:
        listed = ", ".join(shown) + f" +{len(numbered) - 3} more"
    else:
        listed = ", ".join(shown[:-1]) + f" and {shown[-1]}"
    return f"{message} Episodes {listed} have no index entry."


def _json_beside_bags(
    untimed_json: list[UPath], graded_adapters: set[str]
) -> list[UPath]:
    """Pick the untimed JSON files that are not a gap in the inventory.

    A folder of bags often holds small JSON files that describe the recordings.
    Once a bag is graded, a JSON file with no time axis is taken for one of those.
    A graded JSON file switches this off: the folder then keeps recordings in JSON,
    so an untimed one may be a recording too.

    Parameters
    ----------
    untimed_json : list[UPath]
        `.json` files the `json` adapter refused for want of a time axis.
    graded_adapters : set[str]
        Names of the adapters that graded at least one episode, over the whole run.

    Returns
    -------
    list[UPath]
        The files to report as skipped, or none when the rule does not hold.
    """

    if "mcap" not in graded_adapters or "json" in graded_adapters:
        return []
    return untimed_json


def _lies_under(path: UPath, claimed_root: UPath) -> bool:
    """Check whether `path` sits inside `claimed_root`, itself excluded."""

    if path == claimed_root:
        return False
    try:
        path.relative_to(claimed_root)
    except ValueError:
        return False
    return True


@overload
def run(
    root: UPath,
    *,
    policy: Policy,
    source: SourceInfo | None = None,
    vision_samples: int = DEFAULT_VISION_SAMPLES,
    full_frame_scan: bool = False,
    vision: VisionSpec | None = None,
    overrides: Sequence[MappingOverride] = (),
    config: RunConfiguration | None = None,
    producer: Producer | None = None,
    run_info: RunInfo | None = None,
    select: EpisodeSelection | None = None,
    files: FileSelection | None = None,
    keep_episodes: Literal[True] = True,
) -> Report: ...


@overload
def run(
    root: UPath,
    *,
    policy: Policy,
    source: SourceInfo | None = None,
    vision_samples: int = DEFAULT_VISION_SAMPLES,
    full_frame_scan: bool = False,
    vision: VisionSpec | None = None,
    overrides: Sequence[MappingOverride] = (),
    config: RunConfiguration | None = None,
    producer: Producer | None = None,
    run_info: RunInfo | None = None,
    select: EpisodeSelection | None = None,
    files: FileSelection | None = None,
    keep_episodes: bool,
) -> Report | StreamedReport: ...


def run(
    root: UPath,
    *,
    policy: Policy,
    source: SourceInfo | None = None,
    vision_samples: int = DEFAULT_VISION_SAMPLES,
    full_frame_scan: bool = False,
    vision: VisionSpec | None = None,
    overrides: Sequence[MappingOverride] = (),
    config: RunConfiguration | None = None,
    producer: Producer | None = None,
    run_info: RunInfo | None = None,
    select: EpisodeSelection | None = None,
    files: FileSelection | None = None,
    keep_episodes: bool = True,
) -> Report | StreamedReport:
    """Grade `root` end to end: walk, select an adapter, grade each episode as read.

    Parameters
    ----------
    root : UPath
        A recording to grade, or a folder of them. `discovery.walk_folder`
        treats both identically, so nothing here branches on which it is.
    policy : Policy
        The loaded grading policy to score every metric against.
    source : SourceInfo or None
        What `root` was resolved from, recorded on the Report as given.
    vision_samples : int
        How many frames blur and exposure sample, and windows frozen frames read.
    full_frame_scan : bool
        Whether frame metrics read every frame rather than a sample.
    vision : VisionSpec or None
        Decode caps, previews and exposure levels; the defaults when `None`.
    overrides : Sequence[MappingOverride]
        Per-run mapping overrides, already merged and checked against the dictionary.
        Each retypes every stream whose `source_field` equals its `feature`.
    config : RunConfiguration or None
        The resolved scope, requirements and binding conflicts. `None` grades
        under the built-in `numeric-core` scope.
    producer, run_info : Producer, RunInfo or None
        Provenance to record on the report, when the caller built it.
    select : EpisodeSelection or None
        Grade only the episodes whose `episode_index` it holds.
        Each source's adapter must take a `select` keyword.
        The declared-count gap and `episode_count_mismatch` are not checked,
        since a selection loads fewer episodes than the source declares;
        selected ids no source holds are named and counted as unresolved.
    files : FileSelection or None
        Grade only the files under `root` its patterns keep, and record it
        as `inventory.files`. A folder an adapter claims with some of its files
        left out raises `FilterSplitsDataset`.
    keep_episodes : bool
        Return a `Report` holding every graded episode.
        Unset, a `StreamedReport` holds the graded episodes as compressed JSON.
        Either way, each recording is graded as soon as it is read
        and let go of before the next is read.

    Returns
    -------
    Report or StreamedReport
        Every recording an adapter read, graded and rolled up, alongside
        every file skipped or that never made it through to grading.

    Raises
    ------
    AdapterTie
        If more than one discovered adapter bid the same maximum confidence
        on a candidate.
    MappingOverrideError
        If an override matched no stream anywhere in the run.
    SelectionUnsupported
        If `select` is given and a source's adapter can't select episodes.
    FilterSplitsDataset
        If `files` leaves out some of the files of a folder an adapter claims.
    """

    start = perf_counter()
    base = root.parent if root.is_file() else root

    # Step 1: split what discovery found into candidates to analyse
    # and files it already skipped with a reason.
    file_filter = (
        FileFilter(include=tuple(files.include), exclude=tuple(files.exclude))
        if files is not None
        else None
    )
    found = walk_folder(root, file_filter)
    candidates = [item for item in found if isinstance(item, SourceCandidate)]
    skipped: list[SkippedSource] = [
        item for item in found if isinstance(item, SkippedSource)
    ]
    logger.info(
        "discovery found %d candidate(s) and skipped %d file(s) under %s",
        len(candidates),
        len(skipped),
        root,
    )

    discovery = discover_adapters()
    for failure in discovery.failures:
        logger.warning(
            "%s (%s): failed to load: %s", failure.name, failure.origin, failure.reason
        )
    logger.info("discovered %d adapter(s)", len(discovery.adapters))

    tier = config.scope.tier if config else ExecutionTier.STANDARD
    dictionary = load_default_dictionary()
    builder = ReportBuilder(
        policy=policy,
        requirements=config.requirements if config else None,
        tier=tier,
        vision_samples=vision_samples,
        full_frame_scan=full_frame_scan,
        vision=vision,
        diagnostics_plan=config.bundle.diagnostics if config else None,
        keep_episodes=keep_episodes,
    )
    records: dict[str, dict] = {}
    datasets: list[DatasetInfo] = []
    unresolved: list[UnresolvedSource] = []
    claimed: list[UPath] = []
    by_feature = {override.feature: override for override in overrides}
    matched: set[str] = set()
    seen: set[str] = set()
    channel_assertions = (
        config.bundle.binding.channels if config and config.bundle.binding else []
    )
    matched_channels: set[tuple[str | None, str, int | None]] = set()
    unresolved_episodes = 0
    # Set when an open range like `5:` matched no episode of a source,
    # so how many selected episodes are missing is unknown.
    open_range_unmatched = False
    # Under `select`, each source's graded episodes plus the ids it lacks.
    selected_expected = 0
    refused_sources: list[str] = []
    graded_adapters: set[str] = set()
    # Paths alone: a kept refusal's traceback would hold its file's parsed data.
    untimed_json: list[UPath] = []
    # Set when a source's episode index and its data disagree on its episodes.
    counts_disagree = False
    graded_ids: set[str] = set()
    failed: list[FailedEpisode] = []
    inventory_notes: list[str] = []
    dataset_warnings: list[DatasetWarning] = []
    # One warning per repeat across the run, however many episodes carry it.
    repeated_labels: dict[tuple[str, str, tuple[int, ...]], None] = {}
    # Per feature and limit: each array left out for its length, to the longest seen,
    # and how many graded episodes hold one.
    long_arrays: dict[tuple[str, int], dict[str, int]] = {}
    long_array_episodes: Counter[tuple[str, int]] = Counter()

    for candidate in candidates:
        # Step 2: a candidate a directory adapter already claimed was
        # read as part of that directory; offering it again would double-count it.
        if any(_lies_under(candidate.path, claimed_root) for claimed_root in claimed):
            continue

        # Step 3: every adapter bids on the path; the highest bid reads it.
        # Nothing claiming it is the normal case for most files in a real folder,
        # so it is logged at DEBUG rather than WARNING. An unclaimed folder is
        # not a skipped file: its own contents are still offered individually.
        selection = select_adapter(candidate.path, discovery.adapters)
        if selection is None:
            if candidate.path.is_dir():
                continue
            logger.debug("%s: no adapter bid above zero", candidate.path)
            skipped.append(
                SkippedSource(path=candidate.path, reason=SkipReason.NO_ADAPTER)
            )
            continue

        # Before describe(), which may already read a remote file.
        if candidate.filtered_inside:
            raise FilterSplitsDataset(
                f"{candidate.path}: the {selection.name} adapter reads this folder "
                f"as one dataset, and {file_filter} leaves out some of its files; "
                "match all of its files or none, or select episodes with --episodes"
            )
        selecting = (
            _check_selectable(candidate.path, selection.name, selection.adapter)
            if select is not None
            else None
        )

        # Step 4: describe() before reading, so whatever it declares reaches
        # the policy before any of this candidate's episodes are graded.
        # A broken describe() must not lose an otherwise-readable dataset.
        try:
            info = selection.adapter.describe(candidate.path)
        except Exception as exc:
            logger.warning(
                "%s: %s.describe() raised %s: %s",
                candidate.path,
                selection.name,
                type(exc).__name__,
                exc,
            )
            info = DatasetInfo(adapter=selection.name, path=candidate.path)

        episode_policy = with_declared_limits(policy, info)
        simulated = _simulated(vision, info)

        # Step 5: read the path's episodes one at a time, grading each before
        # the next is read, so only the current recording is held.
        # The tier is set around the adapter's own calls alone. Grading runs
        # outside it: `camera_sync_skew_ms` reads the tier, and grading under a
        # metadata tier would change what it reports.
        # Only a refusal the adapter raised about the input file is caught here,
        # and only from the adapter's own calls — anything else, a ValidationError
        # from our own models or a failure while grading included, is a bug and
        # propagates. The source's declaration is retained either way, so a
        # refusal part-way through is reconciled against it like a clean read.
        refusal: AdapterRefusal | None = None
        loaded = 0
        # The source's episodes by where they were found, for an adapter that
        # locates each episode's rows: listed in its metadata, held in its data.
        located_any = False
        in_metadata = Fraction(0)
        in_data = Fraction(0)
        # Each episode found in the data alone, with the rows the adapter counted.
        data_only: list[tuple[str, int | None]] = []
        # Every episode with an index row carries the same camera check,
        # so the first one found is kept.
        camera_check: CameraIndexCheck | None = None
        # Kept as dict keys, so each feature is named once and in order.
        unsized: dict[str, None] = {}
        # Per feature, first seen first: its declared width and every stored width
        # that differs, and how many graded episodes store one.
        widths: dict[str, tuple[int, set[int]]] = {}
        width_episodes: Counter[str] = Counter()
        non_text_episodes = 0
        non_text_example: str | None = None
        reader: Iterator[Episode] | None = None
        # Under `select`, the `episode_index` of every episode the source yielded.
        found_indices: set[int] = set()
        with use_tier(tier):
            try:
                reader = iter(
                    selecting.episodes(candidate.path, select=select)
                    if selecting is not None
                    else selection.adapter.episodes(candidate.path)
                )
            except AdapterRefusal as exc:
                refusal = exc
        try:
            while reader is not None:
                with use_tier(tier):
                    try:
                        raw = next(reader)
                    except StopIteration:
                        break
                    except AdapterRefusal as exc:
                        refusal = exc
                        break
                loaded += 1
                if select is not None:
                    number = _episode_number(raw.id)
                    if number is not None:
                        found_indices.add(number)

                # Step 6: an adapter's name for a recording is local to the file it
                # read, so re-mint it against the walked root to keep it unique
                # across the run.
                [episode] = _qualify_ids([raw], path=candidate.path, base=base)
                del raw
                # The source did yield it, so it counts toward the layout check
                # whether or not it is graded.
                check = episode.layout_check
                if check is not None:
                    located_any = True
                    # The k rows that repeat one episode index count 1/k each,
                    # so the episode they share is counted once.
                    share = Fraction(1, check.index_rows)
                    in_metadata += share * (check.pointed_path is not None)
                    in_data += share * bool(check.holding_paths)
                    if check.pointed_path is None and check.holding_paths:
                        data_only.append((episode.id, check.found_rows))
                if camera_check is None:
                    camera_check = episode.camera_index_check
                unsized.update(dict.fromkeys(episode.unsized_features))
                # Later stages key on the id, so a second episode with it is
                # dropped and recorded.
                if episode.id in graded_ids:
                    failed.append(
                        FailedEpisode(
                            id=episode.id,
                            reason=(
                                f"yielded by {candidate.path}; its id repeats an "
                                "earlier episode; dropped"
                            ),
                        )
                    )
                    logger.warning(
                        "%s: episode id %r repeats an earlier episode; dropped",
                        candidate.path,
                        episode.id,
                    )
                    del episode, check
                    continue
                graded_ids.add(episode.id)
                # A comprehension, so no loop variable keeps a stream of this episode.
                fields = {
                    s.source_field
                    for s in episode.streams
                    if s.source_field is not None
                }
                seen |= fields
                matched |= fields & by_feature.keys()
                repeated_labels.update(dict.fromkeys(_repeated_channel_labels(episode)))
                for array in episode.long_arrays:
                    lengths = long_arrays.setdefault((array.feature, array.limit), {})
                    lengths[array.field] = max(
                        lengths.get(array.field, 0), array.length
                    )
                long_array_episodes.update(
                    {(array.feature, array.limit) for array in episode.long_arrays}
                )
                if episode.element_count_check is not None:
                    mismatched = episode.element_count_check.mismatched_widths()
                    for feature, (expected, found) in mismatched.items():
                        widths.setdefault(feature, (expected, set()))[1].update(found)
                    width_episodes.update(mismatched.keys())
                if episode.non_text_tasks:
                    non_text_episodes += 1
                    if non_text_example is None:
                        non_text_example = episode.non_text_tasks[0]
                [episode] = resolve_episodes(
                    [episode],
                    dictionary=dictionary,
                    channels=channel_assertions,
                    overrides=overrides,
                    source_identity=str(candidate.path),
                    matched=matched_channels,
                )
                records.update(binding_records([episode]))
                builder.add(
                    AnalysedEpisode(
                        episode=episode,
                        adapter=selection.name,
                        adapter_confidence=selection.confidence,
                        policy=episode_policy,
                        simulated=simulated,
                        nominal_rate_hz=info.nominal_rate_hz,
                    )
                )
                del episode, check
        finally:
            # A failure while grading leaves the adapter's generator suspended,
            # holding whatever it opened, such as its video prefetcher, until it
            # is garbage collected; a kept traceback can delay that indefinitely.
            close = getattr(reader, "close", None)
            if close is not None:
                close()
        if select is not None:
            missing = select.missing(found_indices)
            unresolved_episodes += select.missing_count(found_indices)
            selected_expected += loaded + select.missing_count(found_indices)
            if missing:
                inventory_notes.append(
                    f"{candidate.path}: selected episodes not found: "
                    + ", ".join(missing)
                )
            open_range_unmatched |= any(item.endswith(":") for item in missing)
            info = info.model_copy(
                update={"selection": SourceSelection(graded=loaded, missing=missing)}
            )
        datasets.append(info)
        # A directory an adapter selected belongs to that adapter whatever
        # the read produced — episodes, none, or a refusal. Offering its
        # manifest and data files to other adapters would grade the same
        # source twice.
        if candidate.path.is_dir():
            claimed.append(candidate.path)
        if refusal is not None:
            logger.info(
                "%s: unresolved after %d episode(s): %s",
                refusal.path,
                loaded,
                refusal.reason,
            )
            unresolved.extend(refusal.as_unresolved_all())
            # A refused source is not one failed episode: the episodes it did
            # not yield are a gap of unknown size unless it declared a count.
            refused_sources.append(str(candidate.path))
            # The adapter bids on content, so it can read a `.jsonl` or `.txt` too.
            if (
                selection.name == "json"
                and candidate.path.suffix.lower() == ".json"
                and refusal.code is RefusalCode.NO_TIME_INDEX
            ):
                untimed_json.append(candidate.path)
        # A declared count the adapter did not deliver is an inventory gap:
        # those episodes exist somewhere and have no identities here, so they
        # are counted as unresolved rather than silently dropped from the
        # denominator. More loaded than declared is noted, not a gap.
        # A selection loads fewer than declared by design, so it skips this.
        if select is None and info.episode_count is not None:
            if info.episode_count > loaded:
                unresolved_episodes += info.episode_count - loaded
                inventory_notes.append(
                    f"{candidate.path}: declared {info.episode_count} episodes, "
                    f"loaded {loaded}"
                    + (" before the adapter refused" if refusal else "")
                )
            elif info.episode_count < loaded:
                inventory_notes.append(
                    f"{candidate.path}: declared {info.episode_count} episodes, "
                    f"loaded {loaded} (more than declared)"
                )
        if camera_check is not None and camera_check.unindexed:
            dataset_warnings.append(
                DatasetWarning(
                    code="camera_name_mismatch",
                    message=_camera_mismatch_message(candidate.path, camera_check),
                )
            )
        dataset_warnings.extend(
            DatasetWarning(
                code="channel_count_undeclared",
                message=_unsized_feature_message(candidate.path, feature),
            )
            for feature in unsized
        )
        dataset_warnings.extend(
            DatasetWarning(
                code="channel_width_mismatch",
                message=_width_mismatch_message(
                    candidate.path, feature, expected, found, width_episodes[feature]
                ),
            )
            for feature, (expected, found) in widths.items()
        )
        if non_text_example is not None:
            dataset_warnings.append(
                DatasetWarning(
                    code="task_not_text",
                    message=_non_text_task_message(
                        candidate.path, non_text_episodes, non_text_example
                    ),
                )
            )
        # The counts are only whole after a full read, and only an adapter that
        # locates each episode's rows can tell metadata and data apart.
        # A declared total that disagrees alone is a stale count, worth a warning;
        # an index and data that disagree leave unclear which episodes exist.
        declared = info.episode_count
        index_and_data_disagree = in_metadata != in_data or bool(data_only)
        declared_disagrees = declared is not None and (
            declared != in_metadata or declared != in_data
        )
        # A selection sees only some of the source's episodes.
        if (
            select is None
            and refusal is None
            and located_any
            and (index_and_data_disagree or declared_disagrees)
        ):
            if index_and_data_disagree:
                counts_disagree = True
                inventory_notes.append(f"{candidate.path}: {INDEX_DATA_DISAGREE_NOTE}")
            dataset_warnings.append(
                DatasetWarning(
                    code="episode_count_mismatch",
                    message=_inventory_mismatch_message(
                        candidate.path,
                        declared,
                        int(in_metadata),
                        int(in_data),
                        data_only,
                    ),
                )
            )
        if not loaded:
            continue
        graded_adapters.add(selection.name)
        logger.info("%s: analysed by %s", candidate.path, selection.name)

    unmatched = [o for o in overrides if o.feature not in matched]
    if unmatched:
        raise _unmatched_override_error(unmatched, seen)
    check_matched(channel_assertions, matched_channels)
    dataset_warnings.extend(
        DatasetWarning(
            code="duplicate_channel_label",
            message=_duplicate_label_message(feature, label, indices),
        )
        for feature, label, indices in repeated_labels
    )
    dataset_warnings.extend(
        DatasetWarning(
            code="long_array_not_graded",
            message=_long_array_message(
                feature,
                fields,
                limit,
                long_array_episodes[feature, limit],
                len(graded_ids),
            ),
        )
        for (feature, limit), fields in sorted(long_arrays.items())
    )

    # Files are read in path order and a bag can come after its JSON files,
    # so this waits until every file has been read.
    beside_bags = _json_beside_bags(untimed_json, graded_adapters)
    if beside_bags:
        moved = {str(path) for path in beside_bags}
        unresolved = [item for item in unresolved if str(item.path) not in moved]
        refused_sources = [item for item in refused_sources if item not in moved]
        skipped.extend(
            SkippedSource(path=path, reason=SkipReason.NO_TIME_AXIS)
            for path in beside_bags
        )

    # Step 7: assemble the report from every episode graded.
    logger.info("graded %d episode(s); %d unresolved", len(builder), len(unresolved))
    expected = (
        selected_expected
        if select is not None
        else sum(d.episode_count for d in datasets if d.episode_count is not None)
        if any(d.episode_count is not None for d in datasets)
        else None
    )
    inventory = Inventory(
        expected=expected,
        loaded=len(builder),
        # Episodes a source yielded that were not graded, such as a repeated id.
        failed=failed,
        unresolved=unresolved_episodes,
        refused_sources=refused_sources,
        # Finishing the walk proves nothing about episodes a source declared
        # but never yielded, and a refused source may hold any number of them.
        # An index and data that disagree leave unclear which episodes exist.
        complete=unresolved_episodes == 0
        and not refused_sources
        and not failed
        and not counts_disagree
        and not open_range_unmatched,
        notes=inventory_notes,
        selection=None if select is None else str(select),
        files=files,
    )
    if run_info is not None:
        run_info = run_info.model_copy(
            update={
                "finished_at": datetime.now(timezone.utc),
                "binding": identity_from_records(
                    records, config.binding_id if config else None
                ),
                "completion": (
                    RunCompletion.COMPLETE
                    if inventory.complete
                    else RunCompletion.PARTIAL
                ),
            }
        )
    return builder.finish(
        root=root,
        skipped=skipped,
        unresolved=unresolved,
        duration_s=perf_counter() - start,
        source=source,
        datasets=datasets,
        mapping_overrides=list(overrides),
        scope=(
            config.scope.model_copy(update={"binding_id": run_info.binding.id})
            if config and run_info and run_info.binding
            else config.scope
            if config
            else None
        ),
        producer=producer,
        run=run_info,
        inventory=inventory,
        binding_conflicts=config.conflicts if config else (),
        dataset_warnings=dataset_warnings,
    )
