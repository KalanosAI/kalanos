"""Read an episode's labels: the string fields that hold one value across it.

One rule, shared by every adapter so they can't drift.
A label is a field whose every value is the same non-blank string,
such as the target a scripted episode was recorded for.
A field that varies within the episode, holds a null, or holds anything but text
gives no label.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
from collections.abc import Iterable

# External
import polars as pl


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def constant_label(values: Iterable[object]) -> str | None:
    """The one string every item of `values` holds, if there is one.

    Parameters
    ----------
    values : Iterable[object]
        A field's values across an episode. `bytes` are read as UTF-8.

    Returns
    -------
    str or None
        The shared string, or `None` when `values` is empty, an item is not text,
        a `bytes` item is not valid UTF-8, two items differ, or the string is blank.
    """

    label = None
    for value in values:
        if isinstance(value, bytes):
            try:
                value = value.decode("utf-8")
            except UnicodeDecodeError:
                return None
        if not isinstance(value, str) or (label is not None and value != label):
            return None
        label = value
    if label is None or not label.strip():
        return None
    return label


def frame_labels(frame: pl.DataFrame, columns: Iterable[str]) -> dict[str, str]:
    """The labels among `columns` of an episode's rows.

    Parameters
    ----------
    frame : polars.DataFrame
        The episode's rows.
    columns : Iterable[str]
        The columns that may hold a label. Only a String, Categorical or Enum
        column can, and a name `frame` lacks is skipped.

    Returns
    -------
    dict[str, str]
        Each such column holding one non-blank value on every row, by column name.
    """

    labels = {}
    for name in columns:
        if name not in frame.columns:
            continue
        if not isinstance(frame.schema[name], pl.String | pl.Categorical | pl.Enum):
            continue
        column = frame[name].cast(pl.String)
        if column.null_count() or column.n_unique() != 1:
            continue
        label = constant_label([column[0]])
        if label is not None:
            labels[name] = label
    return labels
