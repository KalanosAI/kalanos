"""The schema family: metrics that check whether Kalanos understood the file.

They compare what a source declares about its data with what its files store.
The adapter makes that comparison, since the vocabulary belongs to the format.
The metrics report what it found.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
from typing import Any

# Internal
from kalanos.analysis.metrics.registry import metric
from kalanos.analysis.metrics.results import not_applicable
from kalanos.analysis.models.domain import ElementCountMismatch
from kalanos.analysis.models.metrics import (
    EpisodeContext,
    Family,
    Level,
    MetricResult,
    MetricStatus,
)


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

# Frames listed per field in the element count evidence, so an episode whose
# every row is malformed still gives a bounded report.
ELEMENT_COUNT_FRAMES_SHOWN = 10


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


@metric(
    level=Level.EPISODE,
    family=Family.SCHEMA,
    label="columns that disagree with the declared features",
)
def feature_mismatch_count(ctx: EpisodeContext) -> MetricResult:
    """Count the declared features the episode's data file disagrees with.

    Parameters
    ----------
    ctx : EpisodeContext
        The episode to check; only its `schema_check` is read.

    Returns
    -------
    MetricResult
        `not_applicable` when the source declares no column schema
        (`schema_check` is `None`). `report_only` otherwise, with the number of
        mismatched features as the value and each mismatch, with the data file's
        path, as evidence.
    """

    check = ctx.episode.schema_check
    if check is None:
        return not_applicable("the source declares no column schema to compare against")

    return MetricResult(
        value=float(len(check.mismatches)),
        unit="features",
        status=MetricStatus.REPORT_ONLY,
        evidence={
            "path": str(check.source_path),
            "n_checked": len(check.checked),
            "mismatches": [m.model_dump(mode="json") for m in check.mismatches],
        },
    )


@metric(
    level=Level.EPISODE,
    family=Family.SCHEMA,
    label="episode rows missing from the data file its metadata names",
)
def episode_file_mismatch(ctx: EpisodeContext) -> MetricResult:
    """Report whether the data file the episode's metadata names holds its rows.

    Parameters
    ----------
    ctx : EpisodeContext
        The episode to check; only its `layout_check` is read.

    Returns
    -------
    MetricResult
        `not_applicable` when the source names no data file per episode,
        or when the episode has no metadata row naming one.
        `report_only` otherwise, `1.0` when the named file lacks the episode's rows,
        whether another file holds them or none does, and `0.0` when it holds them,
        with the named file and the files holding the rows as evidence,
        plus the adapter's `pointer_effect` on a mismatch when it states one,
        and `pointed_path_exists: False` when the named file does not exist.
    """

    check = ctx.episode.layout_check
    if check is None:
        return not_applicable("the source names no data file per episode")
    if check.pointed_path is None:
        return not_applicable("the episode has no metadata row naming a data file")

    evidence: dict[str, Any] = {
        "pointed_path": str(check.pointed_path),
        "holding_paths": [str(p) for p in check.holding_paths],
    }
    if not check.pointer_matches and check.pointer_effect is not None:
        evidence["effect"] = check.pointer_effect
    if not check.pointed_exists:
        evidence["pointed_path_exists"] = False
    return MetricResult(
        value=0.0 if check.pointer_matches else 1.0,
        unit="episodes",
        status=MetricStatus.REPORT_ONLY,
        evidence=evidence,
    )


@metric(
    level=Level.EPISODE,
    family=Family.SCHEMA,
    label="episodes with rows in the data and no row in the episode metadata",
)
def episode_not_in_metadata(ctx: EpisodeContext) -> MetricResult:
    """Report whether the episode has rows in the data and no episode metadata row.

    Parameters
    ----------
    ctx : EpisodeContext
        The episode to check; only its `layout_check` is read.

    Returns
    -------
    MetricResult
        `not_applicable` when the source names no data file per episode.
        `report_only` otherwise,
        `1.0` when the episode has no metadata row naming a data file,
        with the files holding its rows as evidence, and `0.0` when it has one.
    """

    check = ctx.episode.layout_check
    if check is None:
        return not_applicable("the source names no data file per episode")

    if check.pointed_path is None:
        return MetricResult(
            value=1.0,
            unit="episodes",
            status=MetricStatus.REPORT_ONLY,
            evidence={"holding_paths": [str(p) for p in check.holding_paths]},
        )
    return MetricResult(
        value=0.0, unit="episodes", status=MetricStatus.REPORT_ONLY, evidence={}
    )


@metric(
    level=Level.EPISODE,
    family=Family.SCHEMA,
    label="episodes whose index repeats in the episode metadata",
)
def episode_index_repeated(ctx: EpisodeContext) -> MetricResult:
    """Report whether the episode's index appears in more than one metadata row.

    Parameters
    ----------
    ctx : EpisodeContext
        The episode to check; only its `layout_check` is read.

    Returns
    -------
    MetricResult
        `not_applicable` when the source names no data file per episode,
        or when the episode has no metadata row naming a data file.
        `report_only` otherwise, `1.0` when the episode's index appears in more
        than one metadata row, with the row count and the data file this row names
        as evidence, and `0.0` when it appears in one.
    """

    check = ctx.episode.layout_check
    if check is None:
        return not_applicable("the source names no data file per episode")
    if check.pointed_path is None:
        return not_applicable("the episode has no metadata row naming a data file")

    if check.index_rows > 1:
        return MetricResult(
            value=1.0,
            unit="episodes",
            status=MetricStatus.REPORT_ONLY,
            evidence={
                "index_rows": check.index_rows,
                "pointed_path": str(check.pointed_path),
            },
        )
    return MetricResult(
        value=0.0, unit="episodes", status=MetricStatus.REPORT_ONLY, evidence={}
    )


@metric(
    level=Level.EPISODE,
    family=Family.SCHEMA,
    label="declared cameras the episode index or video folders do not name",
)
def camera_not_indexed_count(ctx: EpisodeContext) -> MetricResult:
    """Count the declared cameras the episode index or video folders do not name.

    Parameters
    ----------
    ctx : EpisodeContext
        The episode to check; only its `camera_index_check` is read.

    Returns
    -------
    MetricResult
        `not_applicable` when the source names no file per camera, neither through
        its episode index nor through per-episode video folders,
        or the episode has no row in its episode index.
        `report_only` otherwise, with the number of such cameras as the value,
        and as evidence those cameras and the ones the index or folders name
        that the source does not declare.
    """

    check = ctx.episode.camera_index_check
    if check is None:
        return not_applicable(
            "the episode has no index row naming a video file per camera, "
            "and the source has no video folder per camera"
        )

    return MetricResult(
        value=float(len(check.unindexed)),
        unit="cameras",
        status=MetricStatus.REPORT_ONLY,
        evidence={"unindexed": check.unindexed, "undeclared": check.undeclared},
    )


@metric(
    level=Level.EPISODE,
    family=Family.SCHEMA,
    label="episode index range fields that disagree with the data",
)
def index_range_mismatch_count(ctx: EpisodeContext) -> MetricResult:
    """Count the episode's index range fields that disagree with the data's `index`.

    Parameters
    ----------
    ctx : EpisodeContext
        The episode to check; only its `layout_check` is read.

    Returns
    -------
    MetricResult
        `not_applicable` when the source names no data file per episode, or when
        the range was not compared. `report_only` otherwise, with the number of
        disagreeing fields as the value and each field's declared and found value,
        with the files holding the rows, as evidence.
    """

    check = ctx.episode.layout_check
    if check is None:
        return not_applicable("the source names no data file per episode")
    if check.range_mismatches is None:
        return not_applicable(
            "the episode index range could not be compared with the data"
        )

    return MetricResult(
        value=float(len(check.range_mismatches)),
        unit="fields",
        status=MetricStatus.REPORT_ONLY,
        evidence={
            "paths": [str(p) for p in check.holding_paths],
            "mismatches": [m.model_dump(mode="json") for m in check.range_mismatches],
        },
    )


@metric(
    level=Level.EPISODE,
    family=Family.SCHEMA,
    label="features whose stored stats disagree with the data",
)
def stats_mismatch_count(ctx: EpisodeContext) -> MetricResult:
    """Count the features whose stored statistics disagree with the episode's data.

    Parameters
    ----------
    ctx : EpisodeContext
        The episode to check; only its `stats_check` is read.

    Returns
    -------
    MetricResult
        `not_applicable` when the source stores no per-episode statistics,
        or the episode's data was not read (`stats_check` is `None`).
        `report_only` otherwise, with the number of distinct features among the
        mismatches as the value and each mismatched statistic, with the path
        the statistics were read from, as evidence.
    """

    check = ctx.episode.stats_check
    if check is None:
        return not_applicable(
            "the source stores no per-episode stats, or its data was not read"
        )

    return MetricResult(
        value=float(len({m.feature for m in check.mismatches})),
        unit="features",
        status=MetricStatus.REPORT_ONLY,
        evidence={
            "path": str(check.source_path),
            "n_checked": len(check.checked),
            "mismatches": [m.model_dump(mode="json") for m in check.mismatches],
        },
    )


@metric(
    level=Level.EPISODE,
    family=Family.SCHEMA,
    label="frames whose feature holds another number of values than declared",
)
def element_count_mismatch_count(ctx: EpisodeContext) -> MetricResult:
    """Count the frames holding another number of values than their shape declares.

    Parameters
    ----------
    ctx : EpisodeContext
        The episode to check; only its `element_count_check` is read.

    Returns
    -------
    MetricResult
        `not_applicable` when the source declares no shape per feature,
        or the episode's data was not read (`element_count_check` is `None`).
        `report_only` otherwise, with the number of malformed frame and feature
        pairs as the value. The evidence holds, per mismatched field, the expected
        count, how many frames disagree and the first of them in frame order.
    """

    check = ctx.episode.element_count_check
    if check is None:
        return not_applicable(
            "the source declares no shape per feature, or its data was not read"
        )

    by_field: dict[str, list[ElementCountMismatch]] = {}
    for mismatch in check.mismatches:
        by_field.setdefault(mismatch.field, []).append(mismatch)
    fields = []
    for field, mismatches in by_field.items():
        in_order = sorted(mismatches, key=lambda m: m.frame)
        fields.append(
            {
                "field": field,
                "expected": in_order[0].expected,
                "n_frames": len(in_order),
                "frames": [
                    {"frame": m.frame, "found": m.found, "message": m.message}
                    for m in in_order[:ELEMENT_COUNT_FRAMES_SHOWN]
                ],
            }
        )

    return MetricResult(
        value=float(len(check.mismatches)),
        unit="frames",
        status=MetricStatus.REPORT_ONLY,
        evidence={
            "path": str(check.source_path),
            "n_checked": len(check.checked),
            "fields": fields,
        },
    )
