"""The errors the public API raises on purpose, under one base a caller can catch."""

# ░█▀▀░█░░░█▀█░█▀▀░█▀▀░█▀▀░█▀▀
# ░█░░░█░░░█▀█░▀▀█░▀▀█░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░▀▀▀░▀▀▀░▀▀▀


class KalanosError(Exception):
    """Base for every error `kalanos.grade` raises about its input rather than a bug."""


class NothingToGrade(KalanosError):
    """The path held nothing at all: no file analysed, skipped or refused."""


class SourceUnavailable(KalanosError):
    """The path could not be opened.

    It is missing, private, or needs an extra that is not installed.
    """


class SourceTooLarge(KalanosError):
    """A remote root is over the size or file-count limit; nothing was read."""


class SelectionUnsupported(KalanosError):
    """`--episodes` names episodes in a source whose adapter can't select them."""


class NoFilesMatched(KalanosError):
    """`--include`/`--exclude` match no file under the input; nothing was read."""


class FilterSplitsDataset(KalanosError):
    """An adapter reads a folder as one dataset, and the patterns leave out some files.

    Only a whole dataset can be filtered: all of its files, or none.
    """


class MappingOverrideError(KalanosError):
    """A per-run mapping override could not be applied.

    It is malformed, names an unknown taxonomy type, or matched no stream.
    """


class ConfigurationError(KalanosError):
    """A bundle, policy or mapping input is malformed, missing, or contradictory.

    Always a user-facing exit 2: the run never started.
    """


class MixedWeights(ConfigurationError, ValueError):
    """The policy weights some graded metrics or families and leaves another unweighted.

    The mix is among one family's graded metrics, or among the scoring families.
    Raised while scoring, once the metrics that grade are known.
    It is also a `ValueError`, so callers catching `ValueError` catch it.
    """
