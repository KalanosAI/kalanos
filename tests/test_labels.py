"""Verifies an episode's labels are the string fields holding one value across it."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# External
import polars as pl
import pytest

# Internal
from kalanos.analysis.inference.labels import constant_label, frame_labels


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["blue", "blue", "blue"], "blue"),
        (["blue", "red"], None),
        (["  ", "  "], None),
        (["blue", None], None),
        ([b"blue", "blue"], "blue"),
        ([b"\xff"], None),
        (["blue", 1], None),
        ([], None),
    ],
)
def test_constant_label(values, expected):
    """Verify only one shared, non-blank string is a label."""

    assert constant_label(values) == expected


def test_frame_labels_keeps_only_constant_text_columns():
    """Verify a constant String or Categorical column is kept, and nothing else."""

    frame = pl.DataFrame(
        {
            "target": pl.Series(["blue"] * 3, dtype=pl.String),
            "colour": pl.Series(["red"] * 3, dtype=pl.Categorical),
            "phase": pl.Series(["reach", "grasp", "lift"], dtype=pl.String),
            "gap": pl.Series(["blue", None, "blue"], dtype=pl.String),
            "count": pl.Series([1, 1, 1]),
        }
    )

    assert frame_labels(frame, [*frame.columns, "absent"]) == {
        "target": "blue",
        "colour": "red",
    }
