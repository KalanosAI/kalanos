"""The library entry point: grade a path as the `kalanos grade` command does."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import logging
import os
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from uuid import uuid4

# External
from upath import UPath

# Internal
from kalanos.analysis import pipeline
from kalanos.analysis.adapters.video import (
    RemoteReads,
    close_video_files,
    use_remote_reads,
)
from kalanos.analysis.compare import compare_reports as compare
from kalanos.analysis.discovery.source import enforce_limits, resolve_source
from kalanos.analysis.models.binding import Bundle
from kalanos.analysis.models.dictionary import Dictionary
from kalanos.analysis.models.discovery import SourceLimits
from kalanos.analysis.models.errors import NothingToGrade, SourceUnavailable
from kalanos.analysis.models.file_filter import FileFilter
from kalanos.analysis.models.legacy import load_any as load_report
from kalanos.analysis.models.policy import Policy
from kalanos.analysis.models.provenance import (
    ExecutionTier,
    HashScope,
    Producer,
    RunInfo,
    SourceEvidence,
)
from kalanos.analysis.models.report import Report
from kalanos.analysis.models.selection import EpisodeSelection
from kalanos.analysis.reporting.stream import StreamedReport
from kalanos.analysis.source_identity import hash_local_source
from kalanos.assets.bundle import prepare_configuration
from kalanos.core.settings import Settings, get_settings


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀▀░█░█░█▀▄░█▀█░▀█▀░▀█▀░█▀█░█▀█
# ░█░░░█░█░█░█░█▀▀░░█░░█░█░█░█░█▀▄░█▀█░░█░░░█░░█░█░█░█
# ░▀▀▀░▀▀▀░▀░▀░▀░░░▀▀▀░▀▀▀░▀▀▀░▀░▀░▀░▀░░▀░░▀▀▀░▀▀▀░▀░▀

__all__ = ["compare", "grade", "load_report"]

logger = logging.getLogger(__name__)


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _package_version() -> str:
    """The installed kalanos version, or `unknown` when run from a bare checkout."""

    try:
        return version("kalanos")
    except PackageNotFoundError:
        return "unknown"


def _build_revision() -> str | None:
    """A build revision, when the environment supplies one; never guessed."""

    return os.environ.get("KALANOS_BUILD_REVISION") or None


def grade(
    path: str | os.PathLike[str] | UPath,
    *,
    policy: Policy | None = None,
    dictionary: Dictionary | None = None,
    limits: SourceLimits | None = None,
    vision_samples: int | None = None,
    full_frame_scan: bool | None = None,
    vision_summary_ratio: float | None = None,
    mapping: Mapping[str, str] | Sequence[tuple[str, str]] | None = None,
    mapping_file: str | os.PathLike[str] | UPath | None = None,
    sidecar: bool = True,
    bundle: str | os.PathLike[str] | UPath | Bundle | None = None,
    tier: ExecutionTier | None = None,
    hash_source: bool = False,
) -> Report:
    """Grade a recording, or every recording under a folder.

    Parameters
    ----------
    path : str, PathLike or UPath
        What to grade. Parsed as a `UPath`, so any protocol upath knows works.
    policy : Policy or None
        The grading policy.
        `None` loads `Settings.policy_path`, or the packaged default.
    dictionary : Dictionary or None
        The signal dictionary.
        `None` loads `Settings.dictionary_path`, or the packaged default.
        It becomes the process-wide active dictionary,
        so two concurrent grades must share one.
    limits : SourceLimits or None
        The largest remote root to stream.
        `None` uses `Settings.remote_max_bytes` and `Settings.remote_max_files`.
    vision_samples : int or None
        How many frames blur and exposure sample, and windows frozen frames read.
        `None` uses `Settings.vision_samples`, then the bundle's `vision` section.
    full_frame_scan : bool or None
        Whether frame metrics read every frame rather than a sample.
        `None` uses `Settings.full_frame_scan`, then the bundle's `vision` section;
        the full tier always reads every frame.
    vision_summary_ratio : float or None
        The share of each episode's frames sharpness, contrast and exposure level
        measure under a full frame scan, besides the sampled frames.
        `None` uses `Settings.vision_summary_ratio`,
        then the bundle's `vision` section.
    mapping : Mapping[str, str], Sequence[tuple[str, str]] or None
        Source fields to type for this run,
        each a `Stream.source_field` mapped to a dictionary key.
        The same as `--map`; pairs keep a repeated field so a contradiction is refused.
    mapping_file : str, PathLike, UPath or None
        A YAML mapping file, the same as `--map-file`.
    sidecar : bool
        Whether to read a `kalanos-map.yaml` in the graded root,
        or beside it when the root is a file.
    bundle : str, PathLike, UPath, Bundle or None
        A configuration bundle file or a built-in profile name (`--profile`):
        binding, requirements, policy and execution sections with separate identities.
        `None` grades under the built-in `numeric-core` scope at the standard tier.
    tier : ExecutionTier or None
        Overrides the bundle's execution tier.
        A tier never changes the requirements:
        skipping a required capability makes episodes unknown.
    hash_source : bool
        Hash all local source bytes before and after analysis,
        and withhold the report if they changed.

    Returns
    -------
    Report
        Every recording graded, plus every file skipped or refused, with its reason.

    Raises
    ------
    SourceUnavailable
        If `path` does not exist,
        a Hugging Face dataset is missing, gated or private,
        or the `hf` extra is not installed;
        or, with `hash_source`, if the root is not local,
        holds a symlink, a non-regular file or no regular file at all,
        a file changes while it is hashed,
        or the bytes changed during analysis.
    SourceTooLarge
        If `path` is remote and over a limit; nothing was read.
    NothingToGrade
        If `path` held nothing to analyse, skip or refuse.
    AdapterTie
        If two adapters bid the same top confidence on one file.
    ValueError
        If `vision_samples` is below 1,
        or `vision_summary_ratio` is not above 0 and at most 1.
    MappingOverrideError
        If a mapping source or the bundle file is missing or malformed,
        names a type the dictionary lacks,
        or names a field no stream has;
        or if the bundle's diagnostic plan does not cover what the policy reviews.
    ConfigurationError
        If the bundle's policy cannot be located or loaded.
    MixedWeights
        If the policy weights some graded metrics of a family, or some scoring families,
        and leaves another without a weight. It is also a `ValueError`.

    Notes
    -----
    The three mapping sources merge per field:
    `mapping` beats `mapping_file`, which beats the sidecar.
    Each applied override is recorded on `Report.mapping_overrides`
    with where it came from.
    """

    report = _grade(
        path,
        policy=policy,
        dictionary=dictionary,
        limits=limits,
        vision_samples=vision_samples,
        full_frame_scan=full_frame_scan,
        vision_summary_ratio=vision_summary_ratio,
        mapping=mapping,
        mapping_file=mapping_file,
        sidecar=sidecar,
        bundle=bundle,
        tier=tier,
        hash_source=hash_source,
        keep_episodes=True,
    )
    # A kept run holds its episodes, so it is always a `Report`.
    assert isinstance(report, Report)
    return report


def _readahead_blocks(settings: Settings, episodes: EpisodeSelection | None) -> int:
    """Choose how many blocks each remote video reads ahead.

    Read-ahead fetches the bytes after each read, which pays off when the next
    episode follows in the same file and is wasted when it is far away.

    Parameters
    ----------
    settings : Settings
        The process settings.
    episodes : EpisodeSelection or None
        The episodes graded, `None` for all.

    Returns
    -------
    int
        `settings.remote_readahead_blocks` for a full run, for a selection of one
        range of two or more episodes, or when `KALANOS_REMOTE_READAHEAD_BLOCKS`
        is set; 0 for any other selection.
    """

    if (
        episodes is None
        or episodes.contiguous
        or "remote_readahead_blocks" in settings.model_fields_set
    ):
        return settings.remote_readahead_blocks
    return 0


def _grade(
    path: str | os.PathLike[str] | UPath,
    *,
    policy: Policy | None = None,
    dictionary: Dictionary | None = None,
    limits: SourceLimits | None = None,
    vision_samples: int | None = None,
    full_frame_scan: bool | None = None,
    vision_summary_ratio: float | None = None,
    mapping: Mapping[str, str] | Sequence[tuple[str, str]] | None = None,
    mapping_file: str | os.PathLike[str] | UPath | None = None,
    sidecar: bool = True,
    bundle: str | os.PathLike[str] | UPath | Bundle | None = None,
    tier: ExecutionTier | None = None,
    hash_source: bool = False,
    episodes: EpisodeSelection | None = None,
    files: FileFilter | None = None,
    keep_episodes: bool,
) -> Report | StreamedReport:
    """Grade a recording or a folder, as `grade` does, choosing how episodes are held.

    Parameters
    ----------
    path, policy, dictionary, limits, vision_samples, full_frame_scan
        As `grade` takes them.
    vision_summary_ratio, mapping
        As `grade` takes them.
    mapping_file, sidecar, bundle, tier, hash_source
        As `grade` takes them.
    episodes : EpisodeSelection or None
        Grade only the episodes whose `episode_index` it holds.
        The remote size limits are then not applied,
        and read-ahead follows `_readahead_blocks`.
    files : FileFilter or None
        Grade only the files under `path` it keeps.
        The remote size limits and `hash_source` then measure those files alone.
    keep_episodes : bool
        Return a `Report` holding every graded episode.
        Unset, a `StreamedReport` holds them as compressed JSON.

    Returns
    -------
    Report or StreamedReport
        Every recording graded, plus every file skipped or refused, with its reason.

    Raises
    ------
    SourceUnavailable, SourceTooLarge, NothingToGrade, AdapterTie
        As `grade` raises them.
    SelectionUnsupported
        If `episodes` is given and a source's adapter can't select episodes.
    NoFilesMatched
        If `files` keeps no file under `path`; nothing was read.
    FilterSplitsDataset
        If `files` leaves out some of the files of a folder an adapter claims.
    ValueError, MappingOverrideError, ConfigurationError, MixedWeights
        As `grade` raises them.
    """

    if vision_samples is not None and vision_samples < 1:
        raise ValueError(f"vision_samples must be at least 1; got {vision_samples}")
    if vision_summary_ratio is not None and not 0 < vision_summary_ratio <= 1:
        raise ValueError(
            "vision_summary_ratio must be above 0 and at most 1; "
            f"got {vision_summary_ratio}"
        )

    # Step 1: resolve what was typed into a root, and refuse an oversized remote one,
    # before the policy and dictionary load.
    root, source, file_selection = resolve_source(path, files)
    settings = get_settings()
    if limits is None:
        limits = SourceLimits(
            max_bytes=settings.remote_max_bytes, max_files=settings.remote_max_files
        )
    # What a LeRobot v3 selection downloads can't be told from its episode index,
    # and the whole dataset's size would refuse the large datasets a selection
    # is for. The limits are skipped for every format, so they mean one thing.
    if episodes is None:
        enforce_limits(source, limits)
    elif source.is_remote:
        logger.info(
            "grading episodes %s: the remote size limits are not applied "
            "to a selection",
            episodes,
        )

    # Grade and benchmark share policy/bundle loading and every mapping input.
    policy, dictionary, config = prepare_configuration(
        root,
        policy=policy,
        dictionary=dictionary,
        bundle=bundle,
        mapping=mapping,
        mapping_file=UPath(mapping_file) if mapping_file is not None else None,
        sidecar=sidecar,
        tier=tier,
        limits=limits,
        vision_samples=vision_samples,
        full_frame_scan=full_frame_scan,
        vision_summary_ratio=vision_summary_ratio,
    )
    if episodes is None:
        enforce_limits(source, config.limits)
    for conflict in config.conflicts:
        logger.info(
            "mapping %s: %s from %s displaced %s",
            conflict.feature,
            conflict.winner.taxonomy_type,
            conflict.winner.origin.value,
            ", ".join(
                f"{d.taxonomy_type} ({d.origin.value})" for d in conflict.displaced
            ),
        )
    logger.info("grading %s under scope %s", root, config.scope.requirements_id)

    producer = Producer(version=_package_version(), revision=_build_revision())
    run_info = RunInfo(
        id=uuid4().hex,
        started_at=datetime.now(timezone.utc),
        tier=config.scope.tier,
        source=SourceEvidence(
            scope=HashScope.METADATA,
            digest=None,
            covered_inputs=0,
            complete=False,
            revision=source.revision,
        ),
        requirements=config.requirements_id,
        policy=config.policy_id,
        binding=config.binding_id,
        dictionary=config.dictionary_id,
        execution=config.execution_id,
        bundle=config.bundle_id,
    )

    source_before = hash_local_source(root, files) if hash_source else None

    # Step 4: run the pipeline. Every file ends up analysed, skipped or unresolved,
    # so an empty report means the path itself held nothing.
    vision = config.vision
    reads = RemoteReads(
        block_bytes=settings.remote_block_bytes,
        readahead_blocks=_readahead_blocks(settings, episodes),
        prefetch_bytes=settings.remote_prefetch_bytes,
    )
    try:
        with use_remote_reads(reads):
            result = pipeline.run(
                root,
                policy=policy,
                source=source,
                overrides=config.overrides,
                config=config,
                producer=producer,
                run_info=run_info,
                vision_samples=vision.sample_frames,
                full_frame_scan=vision.full_frame_scan,
                vision=vision,
                select=episodes,
                files=file_selection,
                keep_episodes=keep_episodes,
            )
    finally:
        # Video files stay open across episodes, local and remote; a later grade
        # must not read a file that changed since through a stale container.
        close_video_files()
    report = result.header if isinstance(result, StreamedReport) else result
    graded = result.blobs if isinstance(result, StreamedReport) else report.episodes
    # A source read under a selection that matched nothing still reports
    # which ids it lacks.
    selected = any(d.selection is not None for d in report.datasets)
    if not (graded or report.skipped or report.unresolved or selected):
        raise NothingToGrade(f"{root} contains nothing to grade")
    if hash_source:
        source_after = hash_local_source(root, files)
        if source_before != source_after:
            raise SourceUnavailable("source changed during analysis; report withheld")
        source_after.revision = source.revision
        # run_info above is never None, and pipeline.run threads it through unchanged
        assert report.run is not None
        report.run.source = source_after
    return result
