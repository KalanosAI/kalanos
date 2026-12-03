"""Which episodes a run grades, by `episode_index`, as `--episodes` spells them."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import re
from collections.abc import Collection
from dataclasses import dataclass


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀▀░█░█░█▀▄░█▀█░▀█▀░▀█▀░█▀█░█▀█
# ░█░░░█░█░█░█░█▀▀░░█░░█░█░█░█░█▀▄░█▀█░░█░░░█░░█░█░█░█
# ░▀▀▀░▀▀▀░▀░▀░▀░░░▀▀▀░▀▀▀░▀▀▀░▀░▀░▀░▀░░▀░░▀▀▀░▀▀▀░▀░▀

# ASCII digits only: `str.isdigit` and `\d` also accept other scripts' digits.
_ITEM = re.compile(r"(?P<start>[0-9]+)?(?P<colon>:)?(?P<end>[0-9]+)?")


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _run(start: int, end: int) -> str:
    """Write a run of ids as `--episodes` spells it.

    Parameters
    ----------
    start, end : int
        The run's first and last id, inclusive.

    Returns
    -------
    str
        `N` for a single id, `A:B` otherwise.
    """

    return str(start) if start == end else f"{start}:{end}"


def _holes(start: int, end: int, found: list[int]) -> list[tuple[int, int]]:
    """List the runs of ids between `start` and `end` that `found` lacks.

    Parameters
    ----------
    start, end : int
        The closed range to search, inclusive.
    found : list[int]
        The ids found inside the range, sorted and distinct.

    Returns
    -------
    list[tuple[int, int]]
        Each missing run's first and last id, inclusive, in order.
    """

    holes = []
    previous = start - 1
    for index in found:
        if index > previous + 1:
            holes.append((previous + 1, index - 1))
        previous = index
    if end > previous:
        holes.append((previous + 1, end))
    return holes


# ░█▀▀░█░░░█▀█░█▀▀░█▀▀░█▀▀░█▀▀
# ░█░░░█░░░█▀█░▀▀█░▀▀█░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░▀▀▀░▀▀▀░▀▀▀


@dataclass(frozen=True)
class EpisodeSelection:
    """A set of `episode_index` values, as ids and inclusive ranges.

    Attributes
    ----------
    ranges : tuple[tuple[int, int or None], ...]
        Sorted, merged and inclusive at both ends.
        An end of `None` runs to the dataset's last episode.
    """

    ranges: tuple[tuple[int, int | None], ...]

    @classmethod
    def parse(cls, text: str) -> "EpisodeSelection":
        """Read a selection written as `--episodes` takes it, e.g. `0,5:10,100:`.

        Items are separated by commas, with optional whitespace around each.
        An item is `N`, `A:B` (both ends included), `A:` (to the last episode)
        or `:B` (from episode 0). Overlapping and adjacent items merge.

        Parameters
        ----------
        text : str
            The selection as typed.

        Returns
        -------
        EpisodeSelection
            The selection, merged.

        Raises
        ------
        ValueError
            If an item is empty, a range ends before it starts,
            or an item is anything else, a negative number or `:` alone included.
        """

        ranges: list[tuple[int, int | None]] = []
        for raw in text.split(","):
            item = raw.strip()
            if not item:
                raise ValueError(
                    f"{text!r} has an empty item; separate items with one comma"
                )
            match = _ITEM.fullmatch(item)
            if match is None or (match["start"] is None and match["end"] is None):
                raise ValueError(
                    f"{item!r} is not an episode id or range; "
                    "write N, A:B, A: or :B with ids counted from 0"
                )
            if match["colon"] is None:
                start = end = int(item)
            else:
                start = int(match["start"]) if match["start"] is not None else 0
                end = int(match["end"]) if match["end"] is not None else None
            if end is not None and end < start:
                raise ValueError(f"{item!r} ends before it starts")
            ranges.append((start, end))

        ranges.sort(key=lambda r: r[0])
        merged: list[tuple[int, int | None]] = []
        for start, end in ranges:
            if merged:
                last_start, last_end = merged[-1]
                if last_end is None or start <= last_end + 1:
                    merged[-1] = (
                        last_start,
                        None if last_end is None or end is None else max(last_end, end),
                    )
                    continue
            merged.append((start, end))
        return cls(ranges=tuple(merged))

    def __contains__(self, index: object) -> bool:
        """Whether `index` is a selected `episode_index`.

        Parameters
        ----------
        index : object
            The value to test; anything but an `int` is never selected.

        Returns
        -------
        bool
            `True` when some range holds `index`.
        """

        if not isinstance(index, int) or isinstance(index, bool):
            return False
        return any(
            start <= index and (end is None or index <= end)
            for start, end in self.ranges
        )

    def __str__(self) -> str:
        """Write the selection back, normalised: `:10` reads `0:10`.

        Returns
        -------
        str
            The merged items, comma-joined.
        """

        return ",".join(
            f"{start}:" if end is None else _run(start, end)
            for start, end in self.ranges
        )

    @property
    def contiguous(self) -> bool:
        """Whether the selection is one range of two or more episodes.

        Returns
        -------
        bool
            `True` for one range whose end is open or past its start.
        """

        if len(self.ranges) != 1:
            return False
        start, end = self.ranges[0]
        return end is None or end > start

    def _missing_runs(
        self, found: Collection[int]
    ) -> list[tuple[int, int] | tuple[int, None]]:
        """List the selected runs of ids that `found` lacks.

        Parameters
        ----------
        found : Collection[int]
            The `episode_index` values read.

        Returns
        -------
        list[tuple[int, int] or tuple[int, None]]
            Each missing run's first and last id, inclusive, in order.
            An open range with no found id in it is the range itself, end `None`.
        """

        present = sorted(set(found))
        runs: list[tuple[int, int] | tuple[int, None]] = []
        for start, end in self.ranges:
            inside = [i for i in present if start <= i and (end is None or i <= end)]
            if end is None:
                if not inside:
                    runs.append((start, None))
                    continue
                # The dataset's last episode is unknown here, so an open range
                # is only searched up to the last id found in it.
                end = inside[-1]
            runs.extend(_holes(start, end, inside))
        return runs

    def missing(self, found: Collection[int]) -> list[str]:
        """Name the selected ids that `found` lacks, as `--episodes` spells them.

        Parameters
        ----------
        found : Collection[int]
            The `episode_index` values read.

        Returns
        -------
        list[str]
            Each missing run as `N` or `A:B`. An open range `A:` is searched
            between `A` and the largest id found in it; with none found in it,
            the item itself, `A:`, is listed.
        """

        return [
            f"{start}:" if end is None else _run(start, end)
            for start, end in self._missing_runs(found)
        ]

    def missing_count(self, found: Collection[int]) -> int:
        """Count the selected ids that `found` lacks.

        Parameters
        ----------
        found : Collection[int]
            The `episode_index` values read.

        Returns
        -------
        int
            The ids `missing` names. An open range with no found id in it
            adds 0, since how many episodes it would hold is unknown.
        """

        return sum(
            0 if end is None else end - start + 1
            for start, end in self._missing_runs(found)
        )
