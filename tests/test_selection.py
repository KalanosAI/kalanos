"""Verifies how `--episodes` text is read, merged, written back and checked."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# External
import pytest

# Internal
from kalanos.analysis.models.selection import EpisodeSelection


parse = EpisodeSelection.parse


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


def test_closed_range_includes_both_ends():
    """Verify `1:10` holds 1 and 10 and nothing outside them."""

    selection = parse("1:10")
    assert 1 in selection
    assert 10 in selection
    assert 11 not in selection
    assert 0 not in selection


def test_open_ranges():
    """Verify `5:` runs past any id and `:10` starts at 0, written `0:10`."""

    assert 5 in parse("5:")
    assert 10**6 in parse("5:")
    assert 4 not in parse("5:")
    assert 0 in parse(":10")
    assert 10 in parse(":10")
    assert str(parse(":10")) == "0:10"
    assert str(parse("5:")) == "5:"


def test_items_merge_and_normalise():
    """Verify overlapping and adjacent items merge, sorted."""

    assert str(parse("1:5,3,6")) == "1:6"
    assert str(parse(" 10 , 0,5:7 ")) == "0,5:7,10"
    assert str(parse("3:,1:4")) == "1:"
    assert str(parse("4,4")) == "4"


def test_non_integers_are_not_selected():
    """Verify a string or a bool is never a selected id."""

    assert "1" not in parse("1")
    assert True not in parse("1")


@pytest.mark.parametrize(
    "text", ["5:1", "1,,2", "-1", "a", ":", "", "1,", "1:2:3", "٣"]
)
def test_malformed_input_raises(text):
    """Verify empty items, backwards ranges and anything else raise `ValueError`."""

    with pytest.raises(ValueError):
        parse(text)


def test_contiguous():
    """Verify only one range of two or more episodes counts as contiguous."""

    assert parse("0:9").contiguous
    assert parse("5:").contiguous
    assert not parse("3").contiguous
    assert not parse("1,5").contiguous
    assert parse("1:3,4").contiguous


def test_missing_in_closed_ranges():
    """Verify ids a closed range selects and the data lacks are named and counted."""

    selection = parse("1:3,7")
    assert selection.missing([1]) == ["2:3", "7"]
    assert selection.missing_count([1]) == 3
    assert selection.missing([1, 2, 3, 7]) == []
    assert selection.missing_count([1, 2, 3, 7]) == 0


def test_missing_holes_in_open_range():
    """Verify an open range is searched up to the last id found in it."""

    selection = parse("5:")
    assert selection.missing([5, 6, 9]) == ["7:8"]
    assert selection.missing_count([5, 6, 9]) == 2
    assert selection.missing([7]) == ["5:6"]


def test_unmatched_open_range_is_named_and_uncounted():
    """Verify an open range with nothing found is named whole and counts 0."""

    selection = parse("0,5:")
    assert selection.missing([0, 1]) == ["5:"]
    assert selection.missing_count([0, 1]) == 0
