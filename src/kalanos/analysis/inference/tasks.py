"""Normalise the task instructions an adapter found, and apply the dataset rule.

One rule, shared by every adapter so they can't drift: instructions apply to a
dataset only when at least one of its episodes has a non-blank one. A dataset
never annotated with language gets `None` for every episode, so the annotation
metric reads it as not applicable rather than as every episode missing one.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
from collections.abc import Iterable, Iterator, Mapping
from typing import Any, TypeVar


Key = TypeVar("Key")


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _leaves(raw: Any) -> Iterator[Any]:
    """Walk what a source stored as an episode's instructions down to its values.

    Parameters
    ----------
    raw : Any
        A value, a list or array of values, nested to any depth, or `None`.

    Yields
    ------
    Any
        Each string, bytes or other scalar, in stored order. A string or bytes is
        one value, even as a 0-d array.
    """

    if raw is None:
        return
    if hasattr(raw, "tolist") and not isinstance(raw, (str, bytes)):
        raw = raw.tolist()
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Iterable):
        yield raw
        return
    for value in raw:
        yield from _leaves(value)


def as_task_list(raw: Any) -> list[str]:
    """Turn whatever a source stored as an episode's instructions into strings.

    Values that are not text are left out; `non_text_tasks` lists them.

    Parameters
    ----------
    raw : Any
        A string, bytes, a list or array of either, or `None`.

    Returns
    -------
    list[str]
        One string per instruction, blank ones kept so the metric can count them.
        Empty when `raw` holds no text.
    """

    return [
        value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value
        for value in _leaves(raw)
        if isinstance(value, (str, bytes))
    ]


def non_text_tasks(raw: Any) -> list[str]:
    """List the values a source stored as an episode's instructions that are not text.

    Parameters
    ----------
    raw : Any
        What `as_task_list` reads: a string, bytes, a list or array, or `None`.

    Returns
    -------
    list[str]
        Each value that is neither a string nor bytes, written as text,
        so `[0]` gives `["0"]`. Empty when every value is text.
    """

    return [str(value) for value in _leaves(raw) if not isinstance(value, (str, bytes))]


def dataset_tasks(
    per_episode: Mapping[Key, list[str]],
) -> dict[Key, list[str]] | None:
    """Apply the dataset rule: keep the instructions only if any are non-blank.

    Parameters
    ----------
    per_episode : Mapping
        Each episode's instructions, keyed however the adapter identifies it.

    Returns
    -------
    dict or None
        `per_episode` as a dict when at least one episode has a non-blank
        instruction; `None` when none does, so every episode's `tasks` stays `None`.
    """

    if any(task.strip() for tasks in per_episode.values() for task in tasks):
        return dict(per_episode)
    return None
