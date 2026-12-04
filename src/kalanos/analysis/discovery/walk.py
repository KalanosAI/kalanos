"""Walk a dataset folder and classify each file."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import logging

# External
from upath import UPath

# Internal
from kalanos.analysis.models.discovery import SkippedSource, SkipReason, SourceCandidate
from kalanos.analysis.models.file_filter import FileFilter


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀▀░█░█░█▀▄░█▀█░▀█▀░▀█▀░█▀█░█▀█
# ░█░░░█░█░█░█░█▀▀░░█░░█░█░█░█░█▀▄░█▀█░░█░░░█░░█░█░█░█
# ░▀▀▀░▀▀▀░▀░▀░▀░░░▀▀▀░▀▀▀░▀▀▀░▀░▀░▀░▀░░▀░░▀▀▀░▀▀▀░▀░▀

logger = logging.getLogger(__name__)


# ░█▀▀░█░░░█▀█░█▀▀░█▀▀░█▀▀░█▀▀
# ░█░░░█░░░█▀█░▀▀█░▀▀█░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░▀▀▀░▀▀▀░▀▀▀


def _classify(path: UPath) -> SourceCandidate | SkippedSource:
    """Classify one file as a candidate or a skip.

    Checks:
    1. Readability
    2. Emptiness (a zero-byte file, from the same `stat()` call)

    Parameters
    ----------
    path : UPath
        File to classify.

    Returns
    -------
    SourceCandidate or SkippedSource
        The classification result for this file.
    """

    try:
        size = path.stat().st_size
    except OSError:
        return SkippedSource(path=path, reason=SkipReason.UNREADABLE)

    if size == 0:
        return SkippedSource(path=path, reason=SkipReason.EMPTY)

    return SourceCandidate(path=path)


def _log_classification(item: SourceCandidate | SkippedSource) -> None:
    """Log one file's classification at the level its outcome deserves.

    Parameters
    ----------
    item : SourceCandidate or SkippedSource
        The result `_classify` returned for one file.
    """

    if isinstance(item, SourceCandidate):
        logger.debug("%s: candidate", item.path)
        return

    logger.info("%s: skipped (%s)", item.path, item.reason.value)


def _hidden_depth(path: UPath, root: UPath) -> int | None:
    """Find the first dot-named part of `path` below `root`.

    Parameters
    ----------
    path : UPath
        An entry found under `root`.
    root : UPath
        The walked root, never itself treated as hidden.

    Returns
    -------
    int or None
        The index of that part within `path.relative_to(root).parts`,
        or `None` when no part is hidden.
    """

    parts = path.relative_to(root).parts
    return next((i for i, part in enumerate(parts) if part.startswith(".")), None)


def _filter_tree(
    found: list[UPath], root: UPath, files: FileFilter
) -> tuple[
    set[tuple[str, ...]],
    set[tuple[str, ...]],
    set[tuple[str, ...]],
    set[tuple[str, ...]],
]:
    """Apply `files` to every file under `root`, and mark each folder by what it holds.

    Parameters
    ----------
    found : list[UPath]
        Everything under `root`, hidden entries included.
    root : UPath
        The walked root.
    files : FileFilter
        The patterns, matched against each file's `/`-joined path under `root`.

    Returns
    -------
    tuple[set[tuple[str, ...]], ...]
        By their parts under `root` (the root itself is `()`): the files kept,
        the folders with a kept file below them, the folders with a left-out
        file below them, and the symlinks to a directory outside any hidden entry.
        A hidden file marks no folder above its outermost hidden part, since
        discovery skips it with or without patterns. A kept one marks that
        outermost part, so it is still reported as one hidden skip.
    """

    kept: set[tuple[str, ...]] = set()
    holds_kept: set[tuple[str, ...]] = set()
    holds_dropped: set[tuple[str, ...]] = set()
    linked: set[tuple[str, ...]] = set()
    for path in found:
        try:
            if path.is_dir():
                # `rglob` doesn't enter a linked directory, so no file below it
                # is matched; it is reported as a skip rather than dropped.
                parts = tuple(path.relative_to(root).parts)
                if path.is_symlink() and not any(p.startswith(".") for p in parts):
                    linked.add(parts)
                continue
        except OSError:
            # Matched like any file; if kept, `_classify` reports it as unreadable.
            pass
        parts = tuple(path.relative_to(root).parts)
        keeps = files.keeps("/".join(parts))
        if keeps:
            kept.add(parts)
        # `*` and `**` skip dot-names, so `--exclude "ds/**"` keeps `ds/.gitattributes`;
        # marking `ds` for it would split a dataset the user excluded whole.
        hidden = next((i for i, part in enumerate(parts) if part.startswith(".")), None)
        if hidden is not None:
            if keeps:
                holds_kept.add(parts[: hidden + 1])
            continue
        marks = holds_kept if keeps else holds_dropped
        marks.update(parts[:i] for i in range(len(parts)))
    return kept, holds_kept, holds_dropped, linked


def walk_folder(
    root: UPath, files: FileFilter | None = None
) -> list[SourceCandidate | SkippedSource]:
    """Walk `root` and classify every file and directory found.

    Parameters
    ----------
    root : UPath
        Recording to classify, or a dataset folder to walk recursively.
    files : FileFilter or None
        List only the files it keeps, by their `/`-joined path under `root`
        (the file name when `root` is one file), and only the directories
        with a kept file below them. A left-out file is neither classified
        nor reported as a skip. A symlink to a directory is reported as a
        `SYMLINK_NOT_FILTERED` skip, since its files can't be matched.

    Returns
    -------
    list of SourceCandidate or SkippedSource
        One entry per file or directory found, in sorted path order.
        A hidden entry below the root is one skip, and nothing inside it is listed.
        Under `files`, a directory candidate with a left-out file below it
        has `filtered_inside` set.
    """

    if root.is_file():
        if files is not None and not files.keeps(root.name):
            return []
        item = _classify(root)
        _log_classification(item)
        return [item]

    # Excludes nothing but files and directories: a dangling symlink
    # or a FIFO must still reach `_classify` to be reported as a skip,
    # and `is_file()` alone would silently drop both.
    found = [root]
    found.extend(root.rglob("*"))

    kept, holds_kept, holds_dropped, linked = (
        _filter_tree(found[1:], root, files)
        if files is not None
        else (set(), set(), set(), set())
    )

    results: list[SourceCandidate | SkippedSource] = []
    for path in sorted(found):
        parts = tuple(path.relative_to(root).parts)
        if parts in linked:
            results.append(
                SkippedSource(path=path, reason=SkipReason.SYMLINK_NOT_FILTERED)
            )
            continue
        if files is not None and parts not in kept and parts not in holds_kept:
            continue
        if path != root and (depth := _hidden_depth(path, root)) is not None:
            # Only the outermost hidden entry is reported;
            # whatever lies inside it never reaches an adapter.
            if depth == len(parts) - 1:
                results.append(SkippedSource(path=path, reason=SkipReason.HIDDEN))
            continue
        if files is not None:
            is_dir = parts not in kept
        else:
            try:
                is_dir = path.is_dir()
            except OSError:
                # `_classify` re-stats and reports the same failure as UNREADABLE;
                # treating it as a file here would silently swallow it instead.
                is_dir = False
        # A directory has no size and no readability question of its own;
        # one that cannot be listed surfaces through its missing contents.
        results.append(
            SourceCandidate(path=path, filtered_inside=parts in holds_dropped)
            if is_dir
            else _classify(path)
        )

    for item in results:
        _log_classification(item)
    return results
