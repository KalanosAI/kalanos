"""Verifies the terminal report card: its sections, caps, wording and two looks."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
from pathlib import Path, PureWindowsPath
from typing import cast

# External
import polars as pl
import pytest
from rich.cells import cell_len
from upath import UPath

# Internal
from kalanos.analysis.models.coverage import Coverage, CoverageRow
from kalanos.analysis.models.discovery import SkippedSource, SkipReason
from kalanos.analysis.models.eligibility import (
    Consequence,
    EligibilityCounts,
    EligibilityReason,
    EligibilityStatus,
    EpisodeEligibility,
    ReasonKind,
    Sufficiency,
    SufficiencyCheck,
    SufficiencyStatus,
)
from kalanos.analysis.models.file_filter import FileFilter
from kalanos.analysis.models.metrics import Level
from kalanos.analysis.models.provenance import INDEX_DATA_DISAGREE_NOTE, Inventory
from kalanos.analysis.models.report import DatasetWarning, Report
from kalanos.analysis.models.schema import SourceSchema, UnresolvedSource
from kalanos.analysis.models.scoring import Finding, MetricRollup
from kalanos.analysis.models.selection import EpisodeSelection
from kalanos.analysis.reporting.card import render_terminal
from kalanos.analysis.reporting.card.sections import _under_root, card_rows
from kalanos.analysis.reporting.families import (
    format_family_score,
    format_low_episodes,
    format_lowest,
)
from kalanos.api import _grade, grade
from kalanos.assets.policy import load_policy

# Local
from helpers import (
    CSV_FIXTURE,
    FIXTURES_DIR,
    HDF5_FIXTURE,
    LEROBOT_FIXTURE,
    UNREADABLE_V3_PARQUETS,
)


# ░█▀▀░▀█▀░█░█░▀█▀░█░█░█▀▄░█▀▀░█▀▀
# ░█▀▀░░█░░▄▀▄░░█░░█░█░█▀▄░█▀▀░▀▀█
# ░▀░░░▀▀▀░▀░▀░░▀░░▀▀▀░▀░▀░▀▀▀░▀▀▀


@pytest.fixture(scope="module")
def csv_report() -> Report:
    """The CSV fixture graded under the default scope: one episode in review."""

    return grade(CSV_FIXTURE)


@pytest.fixture(scope="module")
def vision_report() -> Report:
    """The LeRobot fixture graded under the vision scope: two episodes in review."""

    return grade(LEROBOT_FIXTURE, bundle=Path("vision-imitation-v1"))


@pytest.fixture(scope="module")
def corpus_report() -> Report:
    """The whole fixture folder, with a skipped and an unresolved file in it."""

    return grade(FIXTURES_DIR)


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _section(text: str, heading: str) -> list[str]:
    """The lines under one section heading, up to the blank line that ends it."""

    lines = text.splitlines()
    start = lines.index(heading) + 1
    end = next((i for i in range(start, len(lines)) if not lines[i]), len(lines))
    return lines[start:end]


def _row(text: str, label: str) -> str:
    """The value beside `label` in a two-column row, whatever the column padding."""

    for line in text.splitlines():
        parts = line.split(maxsplit=1)
        if parts and parts[0] == label:
            return parts[1] if len(parts) > 1 else ""
    raise AssertionError(f"no {label!r} row")


def _with_refused_files(report: Report) -> Report:
    """A copy of `report` with two unreadable parquets and four hidden entries."""

    root = UPath("/datasets/eval_act-trajectory-pickplace_v1_00")
    unresolved = [
        UnresolvedSource(
            path=root / relative,
            schema_so_far=SourceSchema(),
            reason="invalid Parquet footer",
        )
        for relative in UNREADABLE_V3_PARQUETS
    ]
    hidden = [
        SkippedSource(path=root / f".cache-{n}", reason=SkipReason.HIDDEN)
        for n in range(4)
    ]
    return report.model_copy(
        update={"root": root, "unresolved": unresolved, "skipped": hidden}
    )


def _without_tails(report: Report) -> Report:
    """A copy of `report` whose dataset score carries no family tails."""

    score = report.score.model_copy(update={"family_tails": {}})
    return report.model_copy(update={"score": score})


def _with_findings(report: Report, *where: tuple[str, str, Consequence]) -> Report:
    """A copy of `report` with one finding per `(episode, stream, consequence)`."""

    base = report.findings[0]
    findings = [
        base.model_copy(
            update={
                "id": f"f{i}",
                "episode_id": episode,
                "stream": stream,
                "instance": None,
                "channel": None,
                "consequence": consequence,
            }
        )
        for i, (episode, stream, consequence) in enumerate(where)
    ]
    return report.model_copy(update={"findings": findings})


def _flagged(
    report: Report, *episodes: tuple[str, EligibilityStatus, float | None]
) -> Report:
    """A copy of `report` with one low-sharpness episode per `(id, status, score)`."""

    base = report.episodes[0]
    flagged = [
        base.model_copy(
            update={
                "id": episode_id,
                "source_paths": [],
                "score": base.score.model_copy(update={"score": score}),
                "eligibility": EpisodeEligibility.model_construct(
                    status=status,
                    scope_id="s",
                    policy_id="p",
                    reasons=[
                        EligibilityReason(
                            id="cam.sharpness_score",
                            kind=ReasonKind.FINDING,
                            status=status,
                        )
                    ],
                ),
            }
        )
        for episode_id, status, score in episodes
    ]
    return report.model_copy(update={"episodes": flagged})


def _with_reasons(
    report: Report, status: EligibilityStatus, *reasons: EligibilityReason
) -> Report:
    """A copy of `report` whose one flagged episode, `ep`, holds `reasons`."""

    flagged = _flagged(report, ("ep", status, None))
    episode = flagged.episodes[0]
    eligibility = EpisodeEligibility.model_construct(
        status=status, scope_id="s", policy_id="p", reasons=list(reasons)
    )
    episode = episode.model_copy(update={"eligibility": eligibility})
    return flagged.model_copy(update={"episodes": [episode]})


def _review_findings(n: int) -> list[EligibilityReason]:
    return [
        EligibilityReason(
            id=f"cam{i}.sharpness_score",
            kind=ReasonKind.FINDING,
            status=EligibilityStatus.REVIEW,
            consequence=Consequence.REVIEW,
        )
        for i in range(n)
    ]


def _not_checked_rows(text: str) -> list[str]:
    """The Coverage lines of the first `not checked` row,
    its continuation lines included.

    A continuation line has an empty left cell, so it is blank where labels start.
    """

    rows = _section(text, "Coverage")
    start = next(
        i for i, row in enumerate(rows) if row.split()[:2] == ["not", "checked"]
    )
    end = start + 1
    while end < len(rows) and rows[end][:3].isspace():
        end += 1
    return rows[start:end]


def _frozen(
    report: Report,
    episode_id: str,
    first_run_index: int,
    runs_s: list | None = None,
) -> Finding:
    """A repeated-frames finding on `episode_id`,
    whose freeze starts at `first_run_index`,
    with its runs' time ranges when `runs_s` is given."""

    evidence: dict = {"first_run_index": first_run_index}
    if runs_s is not None:
        evidence["runs_s"] = runs_s
    return report.findings[0].model_copy(
        update={
            "id": f"frozen-{episode_id}",
            "metric_id": "vision.frozen_frame_pct",
            "family": "vision",
            "episode_id": episode_id,
            "evidence": evidence,
        }
    )


def _soft(report: Report, episode_id: str, runs_s: list | None = None) -> Finding:
    """A low-sharpness finding on `episode_id`,
    from a full scan's report when `runs_s` is given."""

    return report.findings[0].model_copy(
        update={
            "id": f"soft-{episode_id}",
            "metric_id": "vision.sharpness_score",
            "family": "vision",
            "episode_id": episode_id,
            "evidence": {} if runs_s is None else {"runs_s": runs_s},
        }
    )


def _missing(
    report: Report, episode_id: str, longest: tuple[float, float], stretches: int = 1
) -> Finding:
    """A missing-samples finding on `episode_id`, with its longest gap's range."""

    return report.findings[0].model_copy(
        update={
            "id": f"missing-{episode_id}",
            "metric_id": "timing.sample_gaps",
            "family": "timing",
            "episode_id": episode_id,
            "evidence": {"n_stretches": stretches, "runs_s": [list(longest)]},
        }
    )


def _off_rate(report: Report, episode_id: str, recorded: float) -> Finding:
    """A finding on `episode_id` for a rate off the 30 Hz its dataset declares."""

    return report.findings[0].model_copy(
        update={
            "id": f"rate-{episode_id}",
            "metric_id": "timing.recorded_hz",
            "family": "timing",
            "episode_id": episode_id,
            "value": recorded,
            "evidence": {"target": 30.0},
        }
    )


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


def test_findings_name_the_source_and_condition_without_debug_tails(csv_report):
    text = render_terminal(csv_report)
    rows = _section(text, "Findings")

    armb = next(row for row in rows if "armB:proprio.ee_pose/tcp_pose_z_mm" in row)
    assert "repeated values" in armb
    assert "1 episode " in armb
    assert any("low signal-to-noise" in row for row in rows)
    for tail in ("adapter=", "consequence=", "support="):
        assert tail not in text


def test_findings_count_each_episode_once_and_split_by_consequence(csv_report):
    report = _with_findings(
        csv_report,
        ("ep1", "cam", Consequence.REVIEW),
        ("ep1", "cam", Consequence.REVIEW),
        ("ep2", "cam", Consequence.REVIEW),
        ("ep1", "cam", Consequence.BLOCK),
    )

    rows = _section(render_terminal(report), "Findings")

    assert len(rows) == 2
    assert "1 episode " in rows[0] and rows[0].endswith("block")
    assert "2 episodes" in rows[1] and rows[1].endswith("review")


def test_findings_cap_at_three_sources_and_never_total_them(csv_report):
    report = _with_findings(
        csv_report,
        *((f"ep{i}", f"stream{i}", Consequence.REPORT_ONLY) for i in range(5)),
    )

    rows = _section(render_terminal(report), "Findings")

    assert len(rows) == 4
    assert rows[-1].strip() == "+ 2 more sources in report"
    assert not any("5 episodes" in row for row in rows)


def test_coverage_shows_only_the_capabilities_that_apply(csv_report, vision_report):
    numeric = _section(render_terminal(csv_report), "Coverage")
    vision = _section(render_terminal(vision_report), "Coverage")

    assert any(row.split()[0] == "numeric" for row in numeric)
    assert not any("video" in row for row in numeric)
    video = next(row for row in vision if "video quality" in row)
    assert "frames examined" in video


def test_a_coverage_gap_reads_as_a_gap_and_never_as_zero(csv_report):
    gap = Coverage(
        capabilities=[
            CoverageRow(
                key="video_quality",
                unit="episode",
                computed=1,
                unavailable=1,
                eligible=2,
                reasons={"no decodable frames": 1},
            )
        ]
    )

    rows = _section(
        render_terminal(csv_report.model_copy(update={"coverage": gap})), "Coverage"
    )

    video = next(row for row in rows if "video quality" in row)
    assert "1/2" in video and "unavailable" in video
    assert "no decodable frames" in video
    assert " 0 " not in video


def test_needs_attention_is_absent_when_every_episode_passes(csv_report):
    report = _flagged(csv_report, ("ep", EligibilityStatus.PASS, 90.0))

    assert "Needs attention" not in render_terminal(report)


def test_needs_attention_lists_each_episode_in_review(vision_report):
    rows = _section(render_terminal(vision_report), "Needs attention")

    assert len(rows) == 2
    assert all("review" in row and "low sharpness" in row for row in rows)


def test_needs_attention_caps_at_three_rows(csv_report):
    review = EligibilityStatus.REVIEW
    report = _flagged(csv_report, *((f"ep{i}", review, 80.0) for i in range(5)))

    rows = _section(render_terminal(report), "Needs attention")

    assert len(rows) == 4
    assert rows[-1].strip() == "+ 2 more in report"


def test_needs_attention_orders_by_status_then_score_with_none_last(csv_report):
    report = _flagged(
        csv_report,
        ("review_low", EligibilityStatus.REVIEW, 40.0),
        ("unknown_none", EligibilityStatus.UNKNOWN, None),
        ("blocked", EligibilityStatus.BLOCKED, 90.0),
        ("unknown_low", EligibilityStatus.UNKNOWN, 10.0),
    )

    rows = _section(render_terminal(report), "Needs attention")

    assert [row.split()[0] for row in rows] == [
        "blocked",
        "unknown_low",
        "unknown_none",
        "+",
    ]


def test_needs_attention_counts_review_findings_on_an_unknown_episode(csv_report):
    missing = EligibilityReason(
        id="capability:video_quality",
        kind=ReasonKind.REQUIREMENT,
        status=EligibilityStatus.UNKNOWN,
    )
    unknown = EligibilityStatus.UNKNOWN

    three = _with_reasons(csv_report, unknown, missing, *_review_findings(3))
    [row] = _section(render_terminal(three, width=120), "Needs attention")
    assert row.rstrip().endswith("+3 review findings")

    one = _with_reasons(csv_report, unknown, missing, *_review_findings(1))
    [row] = _section(render_terminal(one, width=120), "Needs attention")
    assert row.rstrip().endswith("+1 review finding")


def test_needs_attention_shows_no_count_on_a_review_row(csv_report):
    report = _with_reasons(csv_report, EligibilityStatus.REVIEW, *_review_findings(2))

    [row] = _section(render_terminal(report, width=120), "Needs attention")

    assert "review finding" not in row


def test_an_episode_inside_a_container_is_named_by_its_id(csv_report):
    episode = csv_report.episodes[0]
    report = _flagged(csv_report, ("export::episode_7", EligibilityStatus.REVIEW, 1.0))
    report.episodes[0].source_paths = episode.source_paths

    rows = _section(render_terminal(report), "Needs attention")

    assert rows[0].split()[0] == "export/episode_7"


@pytest.mark.parametrize(
    ("stream", "instance", "channel", "source"),
    [
        ("proprio.joint_position", "armA", "j1", "armA:proprio.joint_position/j1"),
        ("proprio.joint_position", "armA", None, "armA:proprio.joint_position"),
        ("proprio.joint_position", None, "j1", "proprio.joint_position/j1"),
        (None, None, None, "episode"),
    ],
)
def test_a_finding_is_addressed_by_instance_stream_and_channel(
    csv_report, stream, instance, channel, source
):
    finding = csv_report.findings[0].model_copy(
        update={"stream": stream, "instance": instance, "channel": channel}
    )
    report = csv_report.model_copy(update={"findings": [finding]})

    rows = _section(render_terminal(report), "Findings")

    assert rows[0].split()[0] == source


@pytest.mark.parametrize(
    ("path", "root", "shown"),
    [
        ("data/sub/a.csv", "data", "sub/a.csv"),
        ("elsewhere/a.csv", "data", "elsewhere/a.csv"),
        ("data/a.csv", "data/a.csv", "a.csv"),
    ],
)
def test_a_path_is_shown_under_the_root(path, root, shown):
    assert _under_root(UPath(path), UPath(root)) == shown


def test_under_root_uses_forward_slashes():
    path = cast(UPath, PureWindowsPath("C:/d/meta/episodes/x.parquet"))
    root = cast(UPath, PureWindowsPath("C:/d"))

    assert _under_root(path, root) == "meta/episodes/x.parquet"


@pytest.mark.parametrize(
    ("counts", "errors", "verdict"),
    [
        ((1, 1, 0, 0, 0, True), [{"error": "x"}], "Incomplete - operational errors"),
        (None, [], "Not graded"),
        ((1, 1, 0, 0, 0, False), [], "Incomplete - inventory not fully read"),
        ((3, 0, 1, 1, 1, True), [], "Blocked episodes found"),
        ((2, 0, 0, 1, 1, True), [], "Review required"),
        ((1, 0, 0, 0, 1, True), [], "Evidence missing"),
        ((1, 1, 0, 0, 0, True), [], "Ready"),
    ],
)
def test_the_assessment_is_the_first_verdict_that_holds(
    csv_report, counts, errors, verdict
):
    eligibility_counts = (
        None
        if counts is None
        else EligibilityCounts(
            total=counts[0],
            pass_count=counts[1],
            blocked=counts[2],
            review=counts[3],
            unknown=counts[4],
            inventory_complete=counts[5],
        )
    )
    report = csv_report.model_copy(
        update={"eligibility_counts": eligibility_counts, "operational_errors": errors}
    )

    assert _row(render_terminal(report), "Assessment") == verdict


def test_the_card_never_lists_what_could_not_be_observed(vision_report):
    text = render_terminal(vision_report)

    assert "Not observable" not in text
    assert "needs one of" not in text


def test_sufficiency_shows_only_when_it_is_known(csv_report):
    unknown = Sufficiency(status=SufficiencyStatus.UNKNOWN)
    insufficient = Sufficiency(
        status=SufficiencyStatus.INSUFFICIENT,
        checks=[
            SufficiencyCheck(
                requirement="min_pass_episodes",
                status=SufficiencyStatus.INSUFFICIENT,
                detail="1 pass episode, 10 required",
            )
        ],
    )

    hidden = render_terminal(csv_report.model_copy(update={"sufficiency": unknown}))
    shown = render_terminal(csv_report.model_copy(update={"sufficiency": insufficient}))

    assert "Sufficiency" not in hidden
    assert _row(shown, "Sufficiency") == "insufficient - 1 pass episode, 10 required"


def test_family_scores_show_each_scored_family_under_its_display_name(vision_report):
    text = render_terminal(_without_tails(vision_report), width=300)
    families = vision_report.score.families

    weights = vision_report.family_weights

    header, *rows = _section(text, "Family scores")
    assert header.split() == ["Score", "Weight"]
    assert len(rows) == 2
    for family, label in (("integrity", "Integrity"), ("vision", "Vision")):
        assert _row(text, label).split() == [
            format_family_score(families[family]),
            f"{weights[family]:g}",
        ]
    assert text.index("Family scores") < text.index("Needs attention")


def test_family_scores_without_weights_show_the_score_alone(vision_report):
    text = render_terminal(
        _without_tails(vision_report).model_copy(update={"family_weights": {}}),
        width=300,
    )
    families = vision_report.score.families

    assert len(_section(text, "Family scores")) == 2
    assert "Weight" not in text
    assert _row(text, "Integrity") == format_family_score(families["integrity"])
    assert _row(text, "Vision") == format_family_score(families["vision"])


def test_a_family_the_policy_does_not_weight_shows_no_weight(vision_report):
    weights = {**vision_report.family_weights}
    del weights["vision"]

    text = render_terminal(
        _without_tails(vision_report).model_copy(update={"family_weights": weights}),
        width=300,
    )

    assert _row(text, "Vision") == format_family_score(
        vision_report.score.families["vision"]
    )


def test_family_scores_are_absent_when_no_family_scored(csv_report):
    score = csv_report.score.model_copy(update={"families": {}})

    text = render_terminal(csv_report.model_copy(update={"score": score}))

    assert "Family scores" not in text


def test_a_family_without_a_display_name_shows_its_id(csv_report):
    score = csv_report.score.model_copy(
        update={"families": {"consistency": 80.0}, "family_tails": {}}
    )

    text = render_terminal(
        csv_report.model_copy(update={"score": score, "family_weights": {}})
    )

    assert _section(text, "Family scores") == ["  consistency   80"]


def test_family_scores_show_episodes_below_the_cutoff_and_the_lowest(corpus_report):
    text = render_terminal(corpus_report, width=300)
    tail = corpus_report.score.family_tails["integrity"]

    header, *_ = _section(text, "Family scores")
    assert header.split() == ["Score", "Weight", "Below", "70", "Lowest"]
    assert _row(text, "Integrity").split()[-4:] == [
        *format_low_episodes(tail).split(),
        format_lowest(tail),
    ]


def test_family_tails_without_weights_show_without_a_weight_column(corpus_report):
    text = render_terminal(
        corpus_report.model_copy(update={"family_weights": {}}), width=300
    )

    header, *_ = _section(text, "Family scores")
    assert header.split() == ["Score", "Below", "70", "Lowest"]


def _with_metrics(report: Report, metrics: dict[str, MetricRollup]) -> Report:
    """A copy of `report` whose dataset score carries `metrics`."""

    score = report.score.model_copy(update={"metrics": metrics})
    return report.model_copy(update={"score": score})


def _rollup(level: Level, n_flagged: int, n_graded: int, episodes: int):
    """A dataset-level MetricRollup."""

    return MetricRollup(
        level=level,
        points=None,
        n_graded=n_graded,
        n_flagged=n_flagged,
        n_episodes_flagged=episodes,
    )


def test_flagged_channels_count_each_metric_once_after_family_scores(csv_report):
    report = _with_metrics(
        csv_report,
        {
            "integrity.missing_pct": _rollup(Level.CHANNEL, 1, 2, 1),
            "integrity.flatline_pct": _rollup(Level.CHANNEL, 0, 2, 0),
        },
    )

    text = render_terminal(report, width=300)

    [row] = _section(text, "Flagged channels")
    assert row.split("  ")[-3:] == ["1 of 2 channels", "1 episode", "Integrity"]
    assert text.index("Family scores") < text.index("Flagged channels")


def test_flagged_channels_are_absent_when_nothing_flagged(csv_report):
    report = _with_metrics(
        csv_report,
        {
            "integrity.missing_pct": _rollup(Level.CHANNEL, 0, 2, 0),
            "annotation.task_instruction_missing": _rollup(Level.EPISODE, 1, 1, 1),
        },
    )

    assert "Flagged channels" not in render_terminal(report, width=300)


def test_flagged_channels_cap_at_three_rows_most_episodes_first(csv_report):
    report = _with_metrics(
        csv_report,
        {
            "integrity.missing_pct": _rollup(Level.CHANNEL, 1, 4, 1),
            "integrity.flatline_pct": _rollup(Level.CHANNEL, 2, 4, 5),
            "integrity.spike_pct": _rollup(Level.CHANNEL, 1, 4, 3),
            "vision.sharpness_score": _rollup(Level.STREAM, 1, 1, 2),
            "timing.drop_rate": _rollup(Level.STREAM, 1, 2, 4),
        },
    )

    rows = _section(render_terminal(report, width=300), "Flagged channels")

    assert len(rows) == 4
    assert "5 episodes" in rows[0] and "2 of 4 channels" in rows[0]
    assert "4 episodes" in rows[1] and "1 of 2 streams" in rows[1]
    assert "3 episodes" in rows[2]
    assert rows[3].strip() == "+ 2 more metrics in report"


def test_the_vision_report_flags_its_one_camera_stream(vision_report):
    text = render_terminal(vision_report, width=300)
    rows = _section(text, "Flagged channels")

    assert rows
    assert all("1 of 1 stream  2 episodes  Vision" in row for row in rows)
    assert text.index("Flagged channels") < text.index("Needs attention")


def test_plain_output_is_ascii_and_color_is_styled(corpus_report):
    for text in (
        render_terminal(corpus_report),
        render_terminal(corpus_report, color=False),
    ):
        assert all(ord(c) < 128 for c in text)
        assert "\x1b[" not in text
    assert "\x1b[" in render_terminal(corpus_report, color=True)


@pytest.mark.parametrize("width", [40, 60, 80])
def test_no_line_exceeds_the_width(corpus_report, width):
    text = render_terminal(corpus_report, width=width)

    assert max(cell_len(line) for line in text.splitlines()) <= width


def test_not_analysed_names_skipped_and_unresolved_files(corpus_report):
    rows = _section(render_terminal(corpus_report), "Not analysed")
    # A row's reason sits beside its path, or on the line after it when stacked.
    pairs = [
        row if len(row.split()) > 1 else " ".join(rows[i : i + 2])
        for i, row in enumerate(rows)
    ]

    assert any(p.split()[0] == "README.md" and "no adapter" in p for p in pairs)
    assert any(p.split()[0] == "video_meta.json" and "no schema: " in p for p in pairs)


def test_not_analysed_shows_long_paths_in_full_at_80_columns(csv_report):
    rows = _section(
        render_terminal(_with_refused_files(csv_report), width=80), "Not analysed"
    )

    for relative in UNREADABLE_V3_PARQUETS:
        assert any(
            relative in row and "no schema: invalid Parquet footer" in row
            for row in rows
        )
    assert "hidden" in rows[2]
    assert rows[3].strip() == "+ 3 more in report"


def test_not_analysed_stacks_the_reason_when_a_row_does_not_fit(csv_report):
    rows = _section(
        render_terminal(_with_refused_files(csv_report), width=60), "Not analysed"
    )

    assert [row.strip() for row in rows[:4]] == [
        UNREADABLE_V3_PARQUETS[0],
        "no schema: invalid Parquet footer",
        UNREADABLE_V3_PARQUETS[1],
        "no schema: invalid Parquet footer",
    ]
    assert rows[1].startswith("    no schema")


def test_not_analysed_lists_untimed_json_after_refusals_and_before_other_skips(
    csv_report,
):
    root = UPath("/datasets/bags")
    refused = UnresolvedSource(
        path=root / "cut.mcap", schema_so_far=SourceSchema(), reason="truncated"
    )
    skipped = [
        SkippedSource(path=root / f"{n}/metadata.yaml", reason=SkipReason.NO_ADAPTER)
        for n in range(3)
    ]
    skipped.append(
        SkippedSource(path=root / "episode.json", reason=SkipReason.NO_TIME_AXIS)
    )
    report = csv_report.model_copy(
        update={"root": root, "unresolved": [refused], "skipped": skipped}
    )
    rows = _section(render_terminal(report), "Not analysed")

    assert [row.split() for row in rows[:3]] == [
        ["cut.mcap", "no", "schema:", "truncated"],
        ["episode.json", "no", "time", "axis"],
        ["0/metadata.yaml", "no", "adapter"],
    ]


def test_the_footer_points_at_the_report_only_when_one_was_written(csv_report):
    written = render_terminal(csv_report, report_path="x/report.json").splitlines()
    unwritten = render_terminal(csv_report).splitlines()

    assert any(
        line.startswith("  Report") and "x/report.json" in line for line in written
    )
    assert not any(line.startswith("  Report") for line in unwritten)


def test_unmapped_stream_types_get_a_mapping_row(csv_report, vision_report):
    assert not any(
        row.split()[0] == "mapping"
        for row in _section(render_terminal(csv_report), "Coverage")
    )
    assert _row(render_terminal(vision_report), "mapping").startswith(
        "1 stream type unmapped - type them with --map"
    )


def test_a_missing_instruction_warning_gets_an_instructions_row(csv_report):
    message = "2 of 4 episodes checked carry no task instruction: a, b"
    warned = csv_report.model_copy(
        update={
            "dataset_warnings": [
                DatasetWarning(code="task_instruction_missing", message=message)
            ]
        }
    )

    rows = _section(render_terminal(warned, width=200), "Coverage")
    unwarned = _section(render_terminal(csv_report, width=200), "Coverage")

    assert [
        row.split(maxsplit=1)[1] for row in rows if row.split()[0] == "instructions"
    ] == [message]
    assert not any(row.split()[0] == "instructions" for row in unwarned)


def test_an_episode_count_warning_gets_an_episode_count_row(csv_report):
    """Verify a declared count that disagrees renders as its own coverage row."""

    message = (
        "ds: Inventory mismatch: 0 declared, 1 indexed, 2 found in frame data."
        " Episode 1 has 823 rows but no index entry."
    )
    warned = csv_report.model_copy(
        update={
            "dataset_warnings": [
                DatasetWarning(code="episode_count_mismatch", message=message)
            ]
        }
    )

    rows = _section(render_terminal(warned, width=200), "Coverage")
    unwarned = _section(render_terminal(csv_report, width=200), "Coverage")

    assert [
        row.strip().removeprefix("episode count").strip()
        for row in rows
        if row.strip().startswith("episode count")
    ] == [message]
    assert not any(row.strip().startswith("episode count") for row in unwarned)


def test_a_camera_name_warning_gets_a_camera_names_row(csv_report):
    """Verify declared cameras the index does not name render as their own row."""

    message = (
        "ds: info.json declares cameras the episode index has no columns for:"
        " observation.images.top; the episode index names cameras info.json does"
        " not declare: observation.images.camera1. Neither set was graded as"
        " video, and no camera was matched to another."
    )
    warned = csv_report.model_copy(
        update={
            "dataset_warnings": [
                DatasetWarning(code="camera_name_mismatch", message=message)
            ]
        }
    )

    rows = _section(render_terminal(warned, width=300), "Coverage")
    unwarned = _section(render_terminal(csv_report, width=300), "Coverage")

    assert [
        row.strip().removeprefix("camera names").strip()
        for row in rows
        if row.strip().startswith("camera names")
    ] == [message]
    assert not any(row.strip().startswith("camera names") for row in unwarned)


def test_an_inventory_whose_index_and_data_disagree_says_counts_disagree(csv_report):
    """Verify the inventory row names the cause only when the inventory notes it."""

    incomplete = csv_report.model_copy(
        update={
            "coverage": Coverage(inventory_complete=False),
            "dataset_warnings": [
                DatasetWarning(code="episode_count_mismatch", message="ds: counts")
            ],
        }
    )
    noted = incomplete.model_copy(
        update={
            "inventory": Inventory(
                complete=False, notes=[f"ds: {INDEX_DATA_DISAGREE_NOTE}"]
            )
        }
    )

    plain = _row(render_terminal(incomplete, width=200), "inventory")
    flagged = _row(render_terminal(noted, width=200), "inventory")

    assert not plain.endswith("episode counts disagree")
    assert flagged.startswith(plain)
    assert flagged.endswith("episode counts disagree")


def test_a_duplicate_label_warning_gets_a_channel_labels_row(csv_report):
    """Verify a name a feature repeats renders as its own coverage row."""

    message = (
        'observation.state uses "gripper" at indices 6 and 7. '
        "Both were checked separately; their meanings were not inferred."
    )
    warned = csv_report.model_copy(
        update={
            "dataset_warnings": [
                DatasetWarning(code="duplicate_channel_label", message=message)
            ]
        }
    )

    rows = _section(render_terminal(warned, width=200), "Coverage")
    unwarned = _section(render_terminal(csv_report, width=200), "Coverage")

    assert [
        row.strip().removeprefix("channel labels").strip()
        for row in rows
        if row.strip().startswith("channel labels")
    ] == [message]
    assert not any(row.strip().startswith("channel labels") for row in unwarned)


def test_an_undeclared_channel_count_warning_gets_a_channel_count_row(csv_report):
    """Verify a feature of unknown width renders as its own coverage row."""

    message = (
        "/data/ds: states declares no fixed width and no channel names; "
        "it was not graded."
    )
    warned = csv_report.model_copy(
        update={
            "dataset_warnings": [
                DatasetWarning(code="channel_count_undeclared", message=message)
            ]
        }
    )

    rows = _section(render_terminal(warned, width=200), "Coverage")
    unwarned = _section(render_terminal(csv_report, width=200), "Coverage")

    assert [
        row.strip().removeprefix("channel count").strip()
        for row in rows
        if row.strip().startswith("channel count")
    ] == [message]
    assert not any(row.strip().startswith("channel count") for row in unwarned)


def test_a_width_mismatch_warning_gets_a_channel_width_row(csv_report):
    """Verify a feature stored at another width renders as its own coverage row."""

    message = (
        "/data/ds: action declares 7 values per frame and stores 12 in 4 episodes; "
        "its channels were not graded."
    )
    warned = csv_report.model_copy(
        update={
            "dataset_warnings": [
                DatasetWarning(code="channel_width_mismatch", message=message)
            ]
        }
    )

    rows = _section(render_terminal(warned, width=200), "Coverage")
    unwarned = _section(render_terminal(csv_report, width=200), "Coverage")

    assert [
        row.strip().removeprefix("channel width").strip()
        for row in rows
        if row.strip().startswith("channel width")
    ] == [message]
    assert not any(row.strip().startswith("channel width") for row in unwarned)


def test_a_long_array_warning_gets_a_wrapped_long_arrays_row(csv_report):
    """Verify arrays left out for their length render whole at the default width."""

    message = (
        "/scan: arrays over 256 values with no joint name per value were not graded, "
        "in 1 of 1 episodes: intensities (up to 1081 values), "
        "ranges (up to 1081 values)"
    )
    warned = csv_report.model_copy(
        update={
            "dataset_warnings": [
                DatasetWarning(code="long_array_not_graded", message=message)
            ]
        }
    )

    rows = _section(render_terminal(warned), "Coverage")
    start = next(i for i, r in enumerate(rows) if r.split()[:2] == ["long", "arrays"])
    end = start + 1
    while end < len(rows) and rows[end][:3].isspace():
        end += 1
    joined = " ".join(row.strip() for row in rows[start:end])

    assert end - start > 1
    assert joined.removeprefix("long arrays").strip() == message


def test_a_non_text_task_warning_gets_an_instructions_row(csv_report):
    """Verify task values that are not text render as an instructions row."""

    message = (
        "/data/ds: 4 episodes store a task as a non-text value, such as 0; "
        "it was not read as an instruction."
    )
    warned = csv_report.model_copy(
        update={
            "dataset_warnings": [DatasetWarning(code="task_not_text", message=message)]
        }
    )

    rows = _section(render_terminal(warned, width=200), "Coverage")
    unwarned = _section(render_terminal(csv_report, width=200), "Coverage")

    assert [
        row.strip().removeprefix("instructions").strip()
        for row in rows
        if row.strip().startswith("instructions")
    ] == [message]
    assert not any(row.strip().startswith("instructions") for row in unwarned)


def test_an_identical_motion_warning_gets_an_identical_motion_row(csv_report):
    """Verify identical motion across labels renders as its own coverage row."""

    message = (
        "6 episodes share identical observation.state sequences:"
        " 3 blue, 2 green, 1 red. Camera footage was not compared."
    )
    warned = csv_report.model_copy(
        update={
            "dataset_warnings": [
                DatasetWarning(code="identical_motion_across_labels", message=message)
            ]
        }
    )

    rows = _section(render_terminal(warned, width=200), "Coverage")
    unwarned = _section(render_terminal(csv_report, width=200), "Coverage")

    assert [
        row.strip().removeprefix("identical motion").strip()
        for row in rows
        if row.strip().startswith("identical motion")
    ] == [message]
    assert not any(row.strip().startswith("identical motion") for row in unwarned)


def test_a_camera_swap_warning_gets_a_camera_swap_row(csv_report):
    """Verify two cameras holding each other's footage render as a coverage row."""

    message = "a and b hold each other's footage in 3 of 9 episodes, in 1 run: 5-7"
    warned = csv_report.model_copy(
        update={
            "dataset_warnings": [DatasetWarning(code="camera_swap", message=message)]
        }
    )

    rows = _section(render_terminal(warned, width=200), "Coverage")
    unwarned = _section(render_terminal(csv_report, width=200), "Coverage")

    assert [
        row.strip().removeprefix("camera swap").strip()
        for row in rows
        if row.strip().startswith("camera swap")
    ] == [message]
    assert not any(row.strip().startswith("camera swap") for row in unwarned)


def test_a_viewpoint_change_warning_gets_a_viewpoint_change_row(csv_report):
    """Verify a camera whose view changes renders as a coverage row."""

    message = "the view of a changes after episode 6 (score 2.35): 0-6 against 7-13"
    warned = csv_report.model_copy(
        update={
            "dataset_warnings": [
                DatasetWarning(code="camera_viewpoint_change", message=message)
            ]
        }
    )

    rows = _section(render_terminal(warned, width=200), "Coverage")
    unwarned = _section(render_terminal(csv_report, width=200), "Coverage")

    assert [
        row.strip().removeprefix("viewpoint change").strip()
        for row in rows
        if row.strip().startswith("viewpoint change")
    ] == [message]
    assert not any(row.strip().startswith("viewpoint change") for row in unwarned)


def test_a_container_hint_warning_gets_a_row_of_its_kind(csv_report):
    """Verify a `rotation` warning renders as a `rotation` coverage row."""

    message = "1 video file carries rotation metadata: cam cam/a.mp4 90 deg"
    warned = csv_report.model_copy(
        update={"dataset_warnings": [DatasetWarning(code="rotation", message=message)]}
    )

    rows = _section(render_terminal(warned, width=200), "Coverage")
    unwarned = _section(render_terminal(csv_report, width=200), "Coverage")

    assert [
        row.strip().removeprefix("rotation").strip()
        for row in rows
        if row.strip().startswith("rotation")
    ] == [message]
    assert not any(row.strip().startswith("rotation") for row in unwarned)


def test_a_task_label_warning_gets_a_task_labels_row(csv_report):
    message = (
        "Task-label correctness not assessed: no check compares the task labels"
        " of 2 of 4 episodes with what they record."
    )
    warned = csv_report.model_copy(
        update={
            "dataset_warnings": [
                DatasetWarning(code="task_label_not_assessed", message=message)
            ]
        }
    )

    rows = _section(render_terminal(warned, width=200), "Coverage")
    unwarned = _section(render_terminal(csv_report, width=200), "Coverage")

    assert [
        row.strip().removeprefix("task labels").strip()
        for row in rows
        if row.strip().startswith("task labels")
    ] == [message]
    assert not any(row.strip().startswith("task labels") for row in unwarned)


def test_a_selected_run_shows_its_selection_out_of_the_declared_episodes():
    """Verify the `selection` row gives graded of declared episodes, then which."""

    report = _grade(
        LEROBOT_FIXTURE, episodes=EpisodeSelection.parse("1"), keep_episodes=True
    )
    assert isinstance(report, Report)

    row = _row(render_terminal(report), "selection")

    assert row == "1 of 2 episodes - 1"


def test_a_selection_with_ids_not_found_names_them():
    """Verify the `selection` row ends with the selected ids the dataset lacks."""

    report = _grade(
        LEROBOT_FIXTURE, episodes=EpisodeSelection.parse("1:3"), keep_episodes=True
    )
    assert isinstance(report, Report)

    assert _row(render_terminal(report), "selection").endswith("not found: 2:3")


def test_a_full_run_has_no_selection_row(csv_report):
    """Verify a run without `--episodes` shows no `selection` row."""

    with pytest.raises(AssertionError, match="no 'selection' row"):
        _row(render_terminal(csv_report), "selection")


def test_a_filtered_run_shows_its_files_out_of_every_file(tmp_path):
    """Verify the `files` row gives matched of all files, then the patterns."""

    for name in ("run_a.csv", "run_b.csv", "day1/x_a.csv", "calib/c_a.csv"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(CSV_FIXTURE.read_bytes())
    report = _grade(
        tmp_path,
        files=FileFilter.parse(["*_a.csv"], ["**/calib/*"]),
        keep_episodes=True,
    )
    assert isinstance(report, Report)

    row = _row(render_terminal(report), "files")

    assert row == "2 of 4 files - include *_a.csv - exclude **/calib/*"


def test_a_full_run_has_no_files_row(csv_report):
    """Verify a run without `--include`/`--exclude` shows no `files` row."""

    with pytest.raises(AssertionError, match="no 'files' row"):
        _row(render_terminal(csv_report), "files")


def test_a_camera_without_actions_gets_a_not_checked_row(vision_report):
    """The LeRobot fixture has no action stream,
    so its camera is not checked for freezes.

    The row wraps at the default width, so the reason is never cut.
    """

    assert any(w.code == "camera_not_checked" for w in vision_report.dataset_warnings)

    rows = _not_checked_rows(render_terminal(vision_report))

    first = rows[0].split(maxsplit=2)[2]
    assert first.startswith("observation.images.up: not checked for freezes")
    joined = " ".join(row.strip() for row in rows)
    assert "no action stream to tell a frozen camera from an idle robot" in joined
    assert len(rows) > 1
    assert not any("..." in row for row in rows)


def test_the_not_checked_row_renders_without_episodes(vision_report):
    """A streamed run, which holds no episodes, still shows the row."""

    text = render_terminal(
        vision_report.model_copy(update={"episodes": []}),
        episodes=card_rows(vision_report.episodes),
        unmapped=frozenset(),
    )

    assert _not_checked_rows(text)


def test_a_repeated_frames_finding_names_the_frame_its_freeze_starts_at(vision_report):
    """One freeze names its frame and time range,
    and several name the first one's.

    Both fit the default width with the consequence still shown.
    """

    first, second = (e.id for e in vision_report.episodes[:2])
    runs_s = [[3.367, 4.333]]
    one = vision_report.model_copy(
        update={"findings": [_frozen(vision_report, first, 101, runs_s)]}
    )
    two = vision_report.model_copy(
        update={
            "findings": [
                _frozen(vision_report, first, 101, runs_s),
                _frozen(vision_report, second, 40),
            ]
        }
    )

    [row] = _section(render_terminal(one), "Findings")
    assert "repeated frames from frame 101 at 3.37-4.33 s  review" in row
    [row] = _section(render_terminal(two), "Findings")
    assert (
        "2 episodes - repeated frames, first from frame 101 at 3.37-4.33 s  review"
        in row
    )


def test_a_repeated_frames_row_too_wide_for_its_time_keeps_the_consequence(
    vision_report,
):
    """A row one cell too narrow for the freeze's time drops the time,
    so the frame and the consequence stay whole."""

    first, second = (e.id for e in vision_report.episodes[:2])
    report = vision_report.model_copy(
        update={
            "findings": [
                _frozen(vision_report, first, 12345, [[411.5, 412.467]]),
                _frozen(vision_report, second, 40),
            ]
        }
    )
    [wide] = _section(render_terminal(report, width=300), "Findings")
    assert "first from frame 12345 at 411.50-412.47 s  review" in wide

    [row] = _section(render_terminal(report, width=len(wide) - 1), "Findings")
    assert row.endswith("repeated frames, first from frame 12345  review")


def test_a_repeated_frames_finding_without_run_times_names_only_its_frame(
    vision_report,
):
    """A finding from a report written before run times keeps the frame alone."""

    first = vision_report.episodes[0].id
    report = vision_report.model_copy(
        update={"findings": [_frozen(vision_report, first, 101)]}
    )

    [row] = _section(render_terminal(report), "Findings")
    assert "repeated frames from frame 101  review" in row


@pytest.mark.parametrize(
    ("runs", "expected"),
    [
        ([[[40.0, 55.0]]], "1 episode - low sharpness at 40.00-55.00 s  review"),
        (
            [[[2.0, 4.5], [40.0, 55.0]]],
            "1 episode - low sharpness, first at 2.00-4.50 s  review",
        ),
        (
            [[], [[40.0, 55.0]]],
            "2 episodes - low sharpness, first at 40.00-55.00 s  review",
        ),
        ([[]], "1 episode - low sharpness  review"),
    ],
    ids=["one range", "two ranges", "two findings", "no range"],
)
def test_a_low_sharpness_finding_says_when_it_starts(vision_report, runs, expected):
    """A full scan's finding names its first range, and needs no note."""

    ids = [e.id for e in vision_report.episodes]
    report = vision_report.model_copy(
        update={
            "findings": [
                _soft(vision_report, ids[i], runs_s) for i, runs_s in enumerate(runs)
            ]
        }
    )

    [row] = _section(render_terminal(report), "Findings")
    assert expected in row


def test_a_low_sharpness_row_too_wide_for_its_time_keeps_the_consequence(
    vision_report,
):
    """A row one cell too narrow for the range drops it."""

    first = vision_report.episodes[0].id
    report = vision_report.model_copy(
        update={"findings": [_soft(vision_report, first, [[411.5, 412.75]])]}
    )
    [wide] = _section(render_terminal(report, width=300), "Findings")
    assert "low sharpness at 411.50-412.75 s  review" in wide

    [row] = _section(render_terminal(report, width=len(wide) - 1), "Findings")
    assert row.endswith("low sharpness  review")


@pytest.mark.parametrize(
    ("gaps", "expected"),
    [
        ([((3.9, 5.0), 1)], "1 episode - missing samples at 3.90-5.00 s  review"),
        (
            [((3.9, 5.0), 4)],
            "1 episode - missing samples, longest at 3.90-5.00 s  review",
        ),
        (
            [((3.9, 5.0), 1), ((7.0, 9.0), 1)],
            "2 episodes - missing samples, longest at 7.00-9.00 s  review",
        ),
    ],
    ids=["one gap", "several gaps", "two findings"],
)
def test_a_missing_samples_row_says_when(vision_report, gaps, expected):
    ids = [e.id for e in vision_report.episodes]
    report = vision_report.model_copy(
        update={
            "findings": [
                _missing(vision_report, ids[i], longest, n)
                for i, (longest, n) in enumerate(gaps)
            ]
        }
    )

    [wide] = _section(render_terminal(report, width=300), "Findings")
    assert expected in wide

    [narrow] = _section(render_terminal(report, width=len(wide) - 1), "Findings")
    assert narrow.endswith("missing samples  review")


@pytest.mark.parametrize(
    ("recorded", "expected"),
    [
        ([15.0], "1 episode - {label}: 15 Hz, declared 30 Hz  review"),
        ([29.0323], "1 episode - {label}: 29.03 Hz, declared 30 Hz  review"),
        ([25.0, 50.0, 15.0], "3 episodes - {label}: 50 Hz, declared 30 Hz  review"),
    ],
    ids=["one finding", "a fractional rate", "the furthest of three"],
)
def test_a_recorded_rate_row_gives_both_rates(csv_report, recorded, expected):
    """The rates are dropped from a row too narrow for them."""

    label = "recorded rate off the declared one"
    report = csv_report.model_copy(
        update={
            "findings": [
                _off_rate(csv_report, f"episode-{i}", hz)
                for i, hz in enumerate(recorded)
            ]
        }
    )

    [wide] = _section(render_terminal(report, width=300), "Findings")
    assert expected.format(label=label) in wide

    [narrow] = _section(render_terminal(report, width=len(wide) - 1), "Findings")
    assert narrow.endswith(f"{label}  review")


def test_a_recorded_rate_row_gives_the_rate_the_policy_graded_against(tmp_path):
    """A policy's own limit wins over the 20 Hz the file declares and records."""

    path = tmp_path / "policy.yaml"
    path.write_text(
        """
extends: default
metrics:
  timing.recorded_hz:
    mode: abs_dev
    target: nominal_hz
    target_source: nominal_rate_hz
    limits: {nominal_hz: 15}
    thresholds:
      default: {good: 0.01, bad: 0.03}
"""
    )

    report = grade(HDF5_FIXTURE, policy=load_policy(path))

    text = render_terminal(report, width=300)
    assert "recorded rate off the declared one: 20 Hz, declared 15 Hz" in text


def test_the_card_names_the_longest_gap_of_a_graded_recording(tmp_path):
    """A short early gap doesn't take the place of the long one behind the review."""

    lost = {20, *range(400, 415)}
    path = tmp_path / "recording.csv"
    pl.DataFrame(
        {
            "time_s": [i / 10 for i in range(600) if i not in lost],
            "position": [i for i in range(600) if i not in lost],
        }
    ).write_csv(path)

    text = render_terminal(grade(path), width=300)

    assert "missing samples, longest at 39.90-41.50 s" in text


def test_a_backwards_timestamp_row_says_after_when(vision_report):
    """The time is dropped from a row too narrow for it, and absent without one."""

    label = "repeated or backwards timestamps"
    finding = vision_report.findings[0].model_copy(
        update={
            "metric_id": "timing.monotonic_violations",
            "family": "timing",
            "evidence": {"first_backwards": {"previous_time_s": 3.9}},
        }
    )
    report = vision_report.model_copy(update={"findings": [finding]})

    [wide] = _section(render_terminal(report, width=300), "Findings")
    assert f"{label} after 3.90 s  review" in wide
    [narrow] = _section(render_terminal(report, width=len(wide) - 1), "Findings")
    assert narrow.endswith(f"{label}  review")

    untimed = finding.model_copy(update={"evidence": {}})
    report = vision_report.model_copy(update={"findings": [untimed]})
    [row] = _section(render_terminal(report, width=300), "Findings")
    assert f"{label}  review" in row


def test_a_sampled_low_sharpness_finding_points_to_the_full_scan(vision_report):
    """Findings without ranges share one note on how to get them."""

    ids = [e.id for e in vision_report.episodes[:2]]
    report = vision_report.model_copy(
        update={"findings": [_soft(vision_report, i) for i in ids]}
    )

    row, note = _section(render_terminal(report), "Findings")
    assert "low sharpness  review" in row
    assert "run with --full-frame-scan to see when sharpness is low" in note
