"""Which files under the input a run grades, as `--include` and `--exclude` set."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
from collections.abc import Sequence
from dataclasses import dataclass

# External
from wcmatch import glob


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

# `*` and `?` stay within one folder and `**` spans folders, case-sensitive;
# a pattern without `/` matches the file name at any depth.
_FLAGS = glob.GLOBSTAR | glob.MATCHBASE | glob.CASE


# ░█▀▀░█░░░█▀█░█▀▀░█▀▀░█▀▀░█▀▀
# ░█░░░█░░░█▀█░▀▀█░▀▀█░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░▀▀▀░▀▀▀░▀▀▀


@dataclass(frozen=True)
class FileFilter:
    """Globs over the `/`-joined paths of the files under the input.

    Attributes
    ----------
    include : tuple[str, ...]
        A file is kept only when one of these matches it. Empty keeps every file.
    exclude : tuple[str, ...]
        A file one of these matches is left out, even when an include matches it.
    """

    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()

    @classmethod
    def parse(cls, include: Sequence[str], exclude: Sequence[str]) -> "FileFilter":
        """Read the patterns as `--include` and `--exclude` take them.

        Parameters
        ----------
        include, exclude : Sequence[str]
            The patterns as typed, one per flag.

        Returns
        -------
        FileFilter
            The patterns, in the order given.

        Raises
        ------
        ValueError
            If a pattern is empty, or starts with `/` or `./`: paths are relative
            to the input and carry no `./`, so such a pattern would match nothing.
        """

        for pattern in (*include, *exclude):
            if not pattern:
                raise ValueError("a pattern can't be empty")
            if pattern.startswith("/"):
                raise ValueError(
                    f"{pattern!r} starts with /; patterns match paths under the input"
                )
            if pattern.startswith("./"):
                raise ValueError(
                    f"{pattern!r} starts with ./; write it as {pattern[2:]!r}"
                )
        return cls(include=tuple(include), exclude=tuple(exclude))

    def keeps(self, relative: str) -> bool:
        """Whether the file at `relative` is graded.

        Parameters
        ----------
        relative : str
            The file's path under the input, its parts joined by `/`.

        Returns
        -------
        bool
            `True` when `include` is empty or one of its patterns matches,
            and no `exclude` pattern matches.
        """

        if self.include and not glob.globmatch(relative, self.include, flags=_FLAGS):
            return False
        return not (
            self.exclude and glob.globmatch(relative, self.exclude, flags=_FLAGS)
        )

    def __str__(self) -> str:
        """Write the patterns back as the flags that give them, includes first.

        Returns
        -------
        str
            E.g. `--include *_a.csv --exclude **/calib/*`.
        """

        return " ".join(
            [f"--include {p}" for p in self.include]
            + [f"--exclude {p}" for p in self.exclude]
        )
