"""Verifies how `--include` and `--exclude` globs are read, matched and written back."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# External
import pytest

# Internal
from kalanos.analysis.models.file_filter import FileFilter


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


@pytest.mark.parametrize(
    ("pattern", "path", "matches"),
    [
        ("*_a.csv", "run_a.csv", True),
        ("*_a.csv", "day1/run_a.csv", True),
        ("**/calib/*", "calib/x.csv", True),
        ("**/calib/*", "a/b/calib/x.csv", True),
        ("**/calib/*", "a/calib/sub/x.csv", False),
        ("day1/*", "day1/sub/x.csv", False),
        ("day1/**", "day1/sub/x.csv", True),
        ("*.CSV", "a.csv", False),
    ],
)
def test_an_include_matches_as_the_glob_rules_say(pattern, path, matches):
    """Verify the glob rules.

    `*` stays in one folder, `**` spans folders,
    a bare name matches at any depth, and case counts.
    """

    assert FileFilter(include=(pattern,)).keeps(path) is matches


def test_no_include_keeps_every_file():
    """Verify a filter with only excludes keeps whatever they don't match."""

    files = FileFilter(exclude=("**/calib/*",))

    assert files.keeps("run_a.csv")
    assert not files.keeps("calib/c.csv")


def test_an_exclude_wins_over_a_matching_include():
    """Verify a file both an include and an exclude match is left out."""

    files = FileFilter(include=("*.csv",), exclude=("**/calib/*",))

    assert files.keeps("day1/x.csv")
    assert not files.keeps("calib/x.csv")


def test_any_of_several_includes_keeps_a_file():
    """Verify repeated includes keep a file any one of them matches."""

    files = FileFilter(include=("*_a.csv", "*_b.csv"))

    assert files.keeps("run_a.csv")
    assert files.keeps("run_b.csv")
    assert not files.keeps("run_c.csv")


@pytest.mark.parametrize("pattern", ["", "/abs/*", "./day1/*"])
def test_parse_rejects_an_empty_absolute_or_dot_rooted_pattern(pattern):
    """Verify an empty pattern, or one rooted at `/` or `./`, is refused."""

    with pytest.raises(ValueError, match="empty|starts with /|starts with ./"):
        FileFilter.parse([pattern], [])
    with pytest.raises(ValueError, match="empty|starts with /|starts with ./"):
        FileFilter.parse([], [pattern])


def test_parse_suggests_the_pattern_without_its_leading_dot_slash():
    """Verify the refusal of `./day1/*` names the pattern that would match."""

    with pytest.raises(ValueError, match="write it as 'day1/\\*'"):
        FileFilter.parse(["./day1/*"], [])


def test_str_writes_the_flags_back_includes_first():
    """Verify the patterns read back as the flags that give them."""

    files = FileFilter.parse(["a", "b"], ["c"])

    assert str(files) == "--include a --include b --exclude c"
