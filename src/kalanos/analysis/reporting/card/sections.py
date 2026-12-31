"""The report card's sections, each a function of the report and the layout.

A section returns its lines already fitted to the width,
or no lines at all when it has nothing to say about this report.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import math
import textwrap
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

# External
from rich.cells import cell_len
from rich.text import Text
from upath import UPath

# Internal
from kalanos.analysis.metrics.registry import metric_label
from kalanos.analysis.models.discovery import SkipReason
from kalanos.analysis.models.domain import UNMAPPED_TAXONOMY_PREFIX
from kalanos.analysis.models.eligibility import (
    _PRECEDENCE,
    Consequence,
    EligibilityReason,
    EligibilityStatus,
    EpisodeEligibility,
    ReasonKind,
    SufficiencyStatus,
)
from kalanos.analysis.models.provenance import FileSelection
from kalanos.analysis.models.report import GradedEpisode, Report
from kalanos.analysis.models.scoring import Finding
from kalanos.analysis.reporting.card.theme import Theme
from kalanos.analysis.reporting.families import (
    family_scores,
    format_family_score,
    format_low_episodes,
    format_lowest,
)
from kalanos.analysis.reporting.flagged import flagged_rows


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

# fmt: off
_MAX_ROWS   = 3
_INDENT     = 2
_GUTTER     = 2
_LEFT_LIMIT = 40
# fmt: on

_CONSEQUENCE_ORDER = (Consequence.BLOCK, Consequence.REVIEW, Consequence.REPORT_ONLY)

_CONSEQUENCE_ROLE = {
    Consequence.BLOCK: "bad",
    Consequence.REVIEW: "warn",
    Consequence.REPORT_ONLY: "muted",
}

_CONTAINER_HINT_LABELS = {
    "low_bitrate": "low bitrate",
    "high_bitrate": "high bitrate",
    "rotation": "rotation",
    "hdr_transfer": "hdr",
    "interlaced": "interlaced",
}

Cell = Text | str


# ░█▀▀░█░░░█▀█░█▀▀░█▀▀░█▀▀░█▀▀
# ░█░░░█░░░█▀█░▀▀█░▀▀█░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░▀▀▀░▀▀▀░▀▀▀


@dataclass(frozen=True)
class CardRow:
    """What the card reads of one episode that did not pass.

    Attributes
    ----------
    id : str
        The episode's id.
    source_paths : list[UPath]
        The files it was read from.
    score : float or None
        Its quality score.
    eligibility : EpisodeEligibility
        Its decision.
    """

    id: str
    source_paths: list[UPath]
    score: float | None
    eligibility: EpisodeEligibility


@dataclass(frozen=True)
class CardContext:
    """What every section needs besides the report.

    Attributes
    ----------
    theme : Theme
        The glyphs and styles to render with.
    width : int
        The column count no line may exceed.
    report_path : str or None
        Where `--report` wrote the full report, when it did.
    episodes : tuple[CardRow, ...]
        Every episode that did not pass, in report order.
    unmapped_types : frozenset[str]
        Every stream type no mapping typed, across the episodes.
    """

    theme: Theme
    width: int
    report_path: str | None
    episodes: tuple[CardRow, ...]
    unmapped_types: frozenset[str]


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


# LAYOUT


def _left_width(pairs: list[tuple[Cell, Cell]], ctx: CardContext) -> int:
    """How wide `_rows` lays out the left column of `pairs`.

    Parameters
    ----------
    pairs : list[tuple[Text or str, Text or str]]
        One `(left, right)` per row, at least one.
    ctx : CardContext
        The theme and width to lay out against.

    Returns
    -------
    int
        The widest left cell, capped at `_LEFT_LIMIT` and at half the line.
    """

    # Half the line at most, so a narrow terminal still shows the right column.
    return min(
        max(cell_len(str(left)) for left, _ in pairs),
        _LEFT_LIMIT,
        max((ctx.width - _INDENT - _GUTTER) // 2, 0),
    )


def _right_width(pairs: list[tuple[Cell, Cell]], ctx: CardContext) -> int:
    """How wide `_rows` lays out the right column of `pairs`.

    Parameters
    ----------
    pairs : list[tuple[Text or str, Text or str]]
        One `(left, right)` per row, at least one.
    ctx : CardContext
        The theme and width to lay out against.

    Returns
    -------
    int
        The cells left of `ctx.width` after the indent, the left column and the gutter.
    """

    return ctx.width - _INDENT - _left_width(pairs, ctx) - _GUTTER


def _rows(pairs: list[tuple[Cell, Cell]], ctx: CardContext) -> list[Text]:
    """Lay out two-column rows, the left column as wide as its widest cell.

    Parameters
    ----------
    pairs : list[tuple[Text or str, Text or str]]
        One `(left, right)` per row.
    ctx : CardContext
        The theme and width to lay out against.

    Returns
    -------
    list[Text]
        One indented line per pair, never wider than `ctx.width`.
    """

    if not pairs:
        return []
    left_width = _left_width(pairs, ctx)
    right_width = _right_width(pairs, ctx)
    lines = []
    for left, right in pairs:
        line = Text(" " * _INDENT)
        line.append_text(ctx.theme.fit(left, left_width))
        line.pad_right(_INDENT + left_width + _GUTTER - line.cell_len)
        line.append_text(ctx.theme.fit(right, right_width))
        line.rstrip()
        lines.append(line)
    return lines


def _note(text: str, role: str, ctx: CardContext) -> Text:
    """Lay out one indented line that belongs to no column, such as a `+ N more`.

    Parameters
    ----------
    text : str
        The line's content.
    role : str
        The theme role to style the whole line with.
    ctx : CardContext
        The theme and width to lay out against.

    Returns
    -------
    Text
        `text` indented like a row and fitted to `ctx.width`.
    """

    styled = Text(text, style=ctx.theme.style(role))
    return Text(" " * _INDENT) + ctx.theme.fit(styled, ctx.width - _INDENT)


def _parts(*parts: Cell, sep: str) -> Text:
    """Join cell parts with the theme's separator, each keeping its own style.

    Parameters
    ----------
    *parts : Text or str
        The parts to join, in order.
    sep : str
        The separator glyph, padded with a space on each side.

    Returns
    -------
    Text
        One cell, unfitted, for `_rows` to fit to its column.
    """

    return Text(f" {sep} ").join(Text(p) if isinstance(p, str) else p for p in parts)


# NAMES


def _under_root(path: UPath, root: UPath) -> str:
    """Render one path as the reader sees it: relative to the root in the title.

    Parameters
    ----------
    path : UPath
        The path to render.
    root : UPath
        The dataset root the title already prints in full.

    Returns
    -------
    str
        `path` relative to `root`.
        Its bare name when the two are the same path, so a run pointed at one file still
        names it. `path` in full when it sits outside `root` or on another protocol —
        `..` segments back out of a root would read worse than the absolute location.
    """

    try:
        relative = path.relative_to(root)
    except ValueError:
        return str(path)
    # Forward slashes on every OS, so the card reads the same on Windows.
    shown = relative.as_posix()
    return path.name if shown == "." else shown


def _episode_label(episode: CardRow, root: UPath) -> str:
    """Name an episode by the files it was read from, or by its id.

    An episode read out of a container shares its files with its siblings,
    so its container-qualified id (`container::episode`) is what tells it apart.

    Parameters
    ----------
    episode : CardRow
        The episode to name.
    root : UPath
        The dataset root its source paths are shown relative to.

    Returns
    -------
    str
        Its source paths under `root`, comma-separated,
        or its id with `::` shown as `/` when it has no paths of its own.
    """

    if not episode.source_paths or "::" in episode.id:
        return episode.id.replace("::", "/")
    return ", ".join(_under_root(path, root) for path in episode.source_paths)


def _reason_label(reason: EligibilityReason) -> str:
    """Name the condition behind one eligibility reason, in plain words.

    A finding reason's id ends in its metric's name; any other reason's id
    is a capability or binding key.

    Parameters
    ----------
    reason : EligibilityReason
        The reason to name.

    Returns
    -------
    str
        The metric's label for a finding reason,
        else the key with underscores shown as spaces.
    """

    if reason.kind is ReasonKind.FINDING:
        return metric_label(reason.id.rsplit(".", 1)[-1])
    return reason.id.replace("_", " ")


def _finding_source(finding: Finding) -> str:
    """Name the recorded source a finding sits on: instance, stream and channel.

    Parameters
    ----------
    finding : Finding
        The finding to locate.

    Returns
    -------
    str
        `instance:stream/channel`, leaving out whichever parts the finding lacks,
        or `episode` when it sits on no stream.
    """

    if finding.stream is None:
        source = "episode"
    elif finding.instance is not None:
        source = f"{finding.instance}:{finding.stream}"
    else:
        source = finding.stream
    if finding.channel is not None:
        source = f"{source}/{finding.channel}"
    return source


def _distinct(items: list[str]) -> list[str]:
    """Drop repeats, keeping first-seen order.

    Parameters
    ----------
    items : list[str]
        The items to deduplicate.

    Returns
    -------
    list[str]
        Each item once, where it first appeared.
    """

    return list(dict.fromkeys(items))


# SECTIONS


def title(report: Report, ctx: CardContext) -> list[Text]:
    """The card's first line: the product, then the root that was graded.

    Parameters
    ----------
    report : Report
        The report to render.
    ctx : CardContext
        The theme and width to lay out against.

    Returns
    -------
    list[Text]
        One line.
    """

    line = Text()
    line.append("Kalanos", style=ctx.theme.style("heading"))
    line.append(f" {ctx.theme.sep} {report.root}")
    return [ctx.theme.fit(line, ctx.width)]


def _assessment(report: Report, ctx: CardContext) -> Text:
    """The verdict: the first of the run's conditions that holds, worst first.

    Parameters
    ----------
    report : Report
        The report to judge.
    ctx : CardContext
        The theme to style the verdict with.

    Returns
    -------
    Text
        The verdict, styled `good`, `warn` or `bad`.
    """

    counts, sep = report.eligibility_counts, ctx.theme.sep
    if report.operational_errors:
        verdict, role = f"Incomplete {sep} operational errors", "bad"
    elif counts is None:
        verdict, role = "Not graded", "bad"
    elif not counts.inventory_complete:
        verdict, role = f"Incomplete {sep} inventory not fully read", "warn"
    elif counts.blocked:
        verdict, role = "Blocked episodes found", "bad"
    elif counts.review:
        verdict, role = "Review required", "warn"
    elif counts.unknown:
        verdict, role = "Evidence missing", "warn"
    else:
        verdict, role = "Ready", "good"
    return Text(verdict, style=ctx.theme.style(role))


def _readiness(report: Report, ctx: CardContext) -> str:
    """The readiness index, or why it is undefined.

    Parameters
    ----------
    report : Report
        The report to read the index from.
    ctx : CardContext
        The theme whose separator joins the reasons.

    Returns
    -------
    str
        The index out of 100, falling back to the score when no index was recorded,
        `undefined` and its reasons, or `not graded`.
    """

    readiness = report.readiness
    if readiness is None:
        score = report.score.score
        return "not graded" if score is None else f"{score:.0f}/100"
    if readiness.score is None:
        return f"undefined {ctx.theme.sep} {'; '.join(readiness.reasons)}"
    return f"{readiness.score:.0f}/100"


def headline(report: Report, ctx: CardContext) -> list[Text]:
    """The verdict, readiness and episode counts, and what they are relative to.

    Parameters
    ----------
    report : Report
        The report to render.
    ctx : CardContext
        The theme and width to lay out against.

    Returns
    -------
    list[Text]
        One row per label that applies to this report.
    """

    sep = ctx.theme.sep
    pairs: list[tuple[Cell, Cell]] = [
        ("Assessment", _assessment(report, ctx)),
        ("Readiness", _readiness(report, ctx)),
    ]
    counts = report.eligibility_counts
    if counts is not None:
        pairs.append(
            (
                "Episodes",
                f"{counts.total} {sep} eligible {counts.pass_count} {sep} "
                f"review {counts.review} {sep} blocked {counts.blocked} {sep} "
                f"unknown {counts.unknown}",
            )
        )
    if report.scope is not None:
        pairs.append(("Scope", report.scope.requirements_id))
    sufficiency = report.sufficiency
    if sufficiency is not None and sufficiency.status is not SufficiencyStatus.UNKNOWN:
        status = sufficiency.status.value
        detail = next(
            (
                check.detail
                for check in sufficiency.checks
                if check.status is not SufficiencyStatus.SUFFICIENT and check.detail
            ),
            None,
        )
        pairs.append(("Sufficiency", f"{status} {sep} {detail}" if detail else status))
    return _rows(pairs, ctx)


def families(report: Report, ctx: CardContext) -> list[Text]:
    """The dataset's 0-100 score for each family that scored.

    Parameters
    ----------
    report : Report
        The report to render.
    ctx : CardContext
        The theme and width to lay out against.

    Returns
    -------
    list[Text]
        One row per scored family, named families first,
        or no lines when no family scored.
        When the report carries family weights, a Weight column follows the
        score, left blank for a family the policy does not weight.
        When the dataset score carries family tails, `Below <cutoff>` and `Lowest`
        columns follow, left blank for a family with no tail. Either way a
        header row naming the columns comes first.
    """

    scored = family_scores(report.score.families)
    weights = report.family_weights
    tails = report.score.family_tails
    if not scored:
        return []
    # Right-aligned to three digits, so a 33 lines up under a 100.
    if not weights and not tails:
        return _rows(
            [
                (label, format_family_score(score).rjust(3))
                for _, label, score in scored
            ],
            ctx,
        )
    columns: list[tuple[str, list[str]]] = [
        ("Score", [format_family_score(score) for _, _, score in scored])
    ]
    if weights:
        columns.append(
            (
                "Weight",
                [
                    "" if (w := weights.get(family)) is None else f"{w:g}"
                    for family, _, _ in scored
                ],
            )
        )
    if tails:
        # Every tail on one report shares the policy's cutoff.
        cutoff = next(iter(tails.values())).below
        family_tails = [tails.get(family) for family, _, _ in scored]
        columns.append(
            (
                f"Below {cutoff:g}",
                ["" if t is None else format_low_episodes(t) for t in family_tails],
            )
        )
        columns.append(
            ("Lowest", ["" if t is None else format_lowest(t) for t in family_tails])
        )
    # Each value right-aligned under the last letter of its column heading,
    # in a column as wide as the wider of its heading and its widest value.
    widths = [max(len(heading), *map(len, values)) for heading, values in columns]
    header = "  ".join(
        heading.rjust(width)
        for (heading, _), width in zip(columns, widths, strict=True)
    )
    pairs: list[tuple[Cell, Cell]] = [
        ("", Text(header, style=ctx.theme.style("muted")))
    ]
    for row, (_, label, _) in enumerate(scored):
        pairs.append(
            (
                label,
                "  ".join(
                    values[row].rjust(width)
                    for (_, values), width in zip(columns, widths, strict=True)
                ),
            )
        )
    return _rows(pairs, ctx)


def flagged_channels(report: Report, ctx: CardContext) -> list[Text]:
    """The metrics that flagged channels, streams or cameras across the dataset.

    Parameters
    ----------
    report : Report
        The report to render.
    ctx : CardContext
        The theme and width to lay out against.

    Returns
    -------
    list[Text]
        Up to `_MAX_ROWS` rows, each naming the metric, how many subjects it
        flagged out of how many it graded, in how many episodes, and its family,
        then a count of the rest; no lines when nothing flagged.
    """

    rows = flagged_rows(report.score.metrics)
    if not rows:
        return []
    shown = rows[:_MAX_ROWS]
    # Each part padded to its widest, so the counts line up down the column.
    subjects_width = max(len(row.subjects) for row in shown)
    episodes_width = max(len(row.episodes or "") for row in shown)
    pairs: list[tuple[Cell, Cell]] = [
        (
            row.label,
            f"{row.subjects:<{subjects_width}}  "
            f"{row.episodes or '':<{episodes_width}}  {row.family}",
        )
        for row in shown
    ]
    lines = _rows(pairs, ctx)
    if len(rows) > _MAX_ROWS:
        lines.append(
            _note(f"+ {len(rows) - _MAX_ROWS} more metrics in report", "muted", ctx)
        )
    return lines


def card_rows(episodes: Iterable[GradedEpisode]) -> list[CardRow]:
    """What the card reads of the episodes that did not pass.

    Parameters
    ----------
    episodes : Iterable[GradedEpisode]
        The report's episodes.

    Returns
    -------
    list[CardRow]
        One row per decided episode that did not pass, in report order.
    """

    return [
        CardRow(
            id=episode.id,
            source_paths=list(episode.source_paths),
            score=episode.score.score,
            eligibility=episode.eligibility,
        )
        for episode in episodes
        if episode.eligibility is not None
        and episode.eligibility.status is not EligibilityStatus.PASS
    ]


def unmapped_types(episodes: Iterable[GradedEpisode]) -> frozenset[str]:
    """Every stream type no mapping typed, across some episodes.

    Parameters
    ----------
    episodes : Iterable[GradedEpisode]
        Graded episodes.

    Returns
    -------
    frozenset[str]
        The taxonomy types of their unmapped streams.
    """

    return frozenset(
        stream.taxonomy_type
        for episode in episodes
        for stream in episode.streams
        if stream.taxonomy_type.startswith(f"{UNMAPPED_TAXONOMY_PREFIX}.")
    )


def needs_attention(report: Report, ctx: CardContext) -> list[Text]:
    """The episodes that did not pass, worst first, and why each did not.

    An unknown row also counts the review findings its status outranks.

    Parameters
    ----------
    report : Report
        The report to render.
    ctx : CardContext
        The theme and width to lay out against.

    Returns
    -------
    list[Text]
        Up to `_MAX_ROWS` rows and a count of the rest,
        or nothing when every episode passed.
    """

    flagged = [
        (episode, episode.eligibility)
        for episode in ctx.episodes
        if episode.eligibility.status is not EligibilityStatus.PASS
    ]
    if not flagged:
        return []
    # A score of None sorts after every real score instead of reading as zero.
    flagged.sort(
        key=lambda pair: (
            _PRECEDENCE.index(pair[1].status),
            pair[0].score is None,
            pair[0].score or 0.0,
        )
    )

    pairs: list[tuple[Cell, Cell]] = []
    for episode, eligibility in flagged[:_MAX_ROWS]:
        status = eligibility.status
        score = "n/a" if episode.score is None else f"{episode.score:.1f}"
        reasons = _distinct(
            [_reason_label(r) for r in eligibility.reasons if r.status is status]
        )
        count = eligibility.review_findings
        if status is EligibilityStatus.UNKNOWN and count > 0:
            reasons.append(f"+{count} review finding{'' if count == 1 else 's'}")
        role = "bad" if status is EligibilityStatus.BLOCKED else "warn"
        right = Text()
        right.append(f"{status.value:<7}", style=ctx.theme.style(role))
        right.append(f" {score:>5}  {', '.join(reasons)}")
        pairs.append((_episode_label(episode, report.root), right))

    lines = _rows(pairs, ctx)
    remaining = len(flagged) - _MAX_ROWS
    if remaining > 0:
        lines.append(_note(f"+ {remaining} more in report", "muted", ctx))
    return lines


def _first_range(evidence: dict[str, object]) -> str | None:
    """Format the first time range of a finding's `runs_s`.

    Parameters
    ----------
    evidence : dict[str, object]
        The finding's evidence, which a loaded report can hold in any shape.

    Returns
    -------
    str or None
        `<start>-<end> s`, or `None` when the evidence gives no usable range.
    """

    runs = evidence.get("runs_s")
    if (
        isinstance(runs, list)
        and runs
        and isinstance(runs[0], list)
        and len(runs[0]) == 2
        and all(isinstance(t, int | float) and not isinstance(t, bool) for t in runs[0])
    ):
        start, end = runs[0]
        return f"{start:.2f}-{end:.2f} s"
    return None


def _freeze_start(members: list[Finding], times: bool = True) -> str:
    """Say where the freezes among one Findings row's members start.

    Parameters
    ----------
    members : list[Finding]
        Every finding of the row, in report order.
    times : bool
        Whether to add the first run's time range when the evidence gives it.

    Returns
    -------
    str
        ` from frame <i>` for the row's first repeated-frames finding with an integer
        `first_run_index`, or `, first from frame <i>` when there are several,
        since the row already counts its episodes.
        Either ends in ` at <start>-<end> s` when `times` is set
        and that finding's `runs_s` gives its first run's time range.
        Empty when no member has one, so the plain label stays.
    """

    frozen = [
        f
        for f in members
        if f.metric_id == "vision.frozen_frame_pct"
        and type(f.evidence.get("first_run_index")) is int
    ]
    if not frozen:
        return ""
    evidence = frozen[0].evidence
    where = f"frame {evidence['first_run_index']}"
    # Reports written before run times were recorded have no `runs_s`.
    first_range = _first_range(evidence)
    if times and first_range is not None:
        where += f" at {first_range}"
    if len(frozen) > 1:
        return f", first from {where}"
    return f" from {where}"


def _soft_start(members: list[Finding], times: bool = True) -> str:
    """Say when sharpness is first low among one Findings row's members.

    Parameters
    ----------
    members : list[Finding]
        Every finding of the row, in report order.
    times : bool
        Whether to give the time range at all.

    Returns
    -------
    str
        ` at <start>-<end> s` for one low-sharpness finding with one range,
        or `, first at <start>-<end> s` when there are more of either.
        Empty when `times` is unset or no finding has a range,
        as in a report without a full frame scan.
    """

    if not times:
        return ""
    soft = [f for f in members if f.metric_id == "vision.sharpness_score"]
    for finding in soft:
        first_range = _first_range(finding.evidence)
        if first_range is not None:
            single = len(soft) == 1 and len(finding.evidence["runs_s"]) == 1
            return f" at {first_range}" if single else f", first at {first_range}"
    return ""


def _gap_range(members: list[Finding], times: bool = True) -> str:
    """Say when the longest gap is among one Findings row's members.

    Parameters
    ----------
    members : list[Finding]
        Every finding of the row, in report order.
    times : bool
        Whether to give the time range at all.

    Returns
    -------
    str
        ` at <start>-<end> s` for one missing-samples finding with one gap,
        or `, longest at <start>-<end> s` when there are more of either.
        Empty when `times` is unset or no finding has a range.
    """

    if not times:
        return ""
    gaps = [f.evidence for f in members if f.metric_id == "timing.sample_gaps"]
    ranged = [evidence for evidence in gaps if _first_range(evidence) is not None]
    if not ranged:
        return ""
    # `runs_s` holds each finding's longest gap.
    longest = max(ranged, key=lambda e: e["runs_s"][0][1] - e["runs_s"][0][0])
    single = len(gaps) == 1 and longest.get("n_stretches") == 1
    return f"{' at' if single else ', longest at'} {_first_range(longest)}"


def _rate_mismatch(members: list[Finding], times: bool = True) -> str:
    """Give the recorded and declared rates of one Findings row's members.

    The declared rate is the one grading used, which a policy can set itself.

    Parameters
    ----------
    members : list[Finding]
        Every finding of the row, in report order.
    times : bool
        Whether to give the rates at all.

    Returns
    -------
    str
        `: <recorded> Hz, declared <declared> Hz`,
        from the recorded-rate finding furthest from its declared rate.
        Empty when `times` is unset or no finding holds both rates.
    """

    if not times:
        return ""
    rates: list[tuple[float, float]] = []
    for finding in members:
        declared = finding.evidence.get("target")
        if (
            finding.metric_id == "timing.recorded_hz"
            and isinstance(declared, int | float)
            and not isinstance(declared, bool)
            and math.isfinite(declared)
            and declared > 0
            and math.isfinite(finding.value)
        ):
            rates.append((finding.value, declared))
    if not rates:
        return ""
    recorded, declared = max(rates, key=lambda rate: abs(rate[0] / rate[1] - 1))
    return f": {recorded:.4g} Hz, declared {declared:.4g} Hz"


def _backwards_start(members: list[Finding], times: bool = True) -> str:
    """Say when the clock first steps back among one Findings row's members.

    Parameters
    ----------
    members : list[Finding]
        Every finding of the row, in report order.
    times : bool
        Whether to give the time at all.

    Returns
    -------
    str
        ` after <time> s`, the last time before the first located step.
        Empty when `times` is unset or no finding locates one.
    """

    if not times:
        return ""
    for finding in members:
        if finding.metric_id != "timing.monotonic_violations":
            continue
        step = finding.evidence.get("first_backwards")
        before = step.get("previous_time_s") if isinstance(step, dict) else None
        if isinstance(before, int | float) and not isinstance(before, bool):
            return f" after {before:.2f} s"
    return ""


def _finding_labels(members: list[Finding], times: bool = True) -> list[str]:
    """Name what one Findings row's members found, each label once.

    Parameters
    ----------
    members : list[Finding]
        Every finding of the row, in report order.
    times : bool
        Whether the labels that can say when something happened,
        or at what rates, do.

    Returns
    -------
    list[str]
        The distinct metric labels, the repeated-frames one carrying
        where its freeze starts, the low-sharpness, missing-samples
        and backwards-timestamps ones when,
        and the recorded-rate one both rates.
    """

    # Computed once per row, since a row can hold a finding per episode.
    starts = {
        "vision.frozen_frame_pct": _freeze_start(members, times),
        "vision.sharpness_score": _soft_start(members, times),
        "timing.sample_gaps": _gap_range(members, times),
        "timing.recorded_hz": _rate_mismatch(members, times),
        "timing.monotonic_violations": _backwards_start(members, times),
    }
    return _distinct(
        [
            metric_label(f.metric_id.removeprefix(f"{f.family}."))
            + starts.get(f.metric_id, "")
            for f in members
        ]
    )


def findings(report: Report, ctx: CardContext) -> list[Text]:
    """Findings grouped by the source they sit on and what they do to eligibility.

    Parameters
    ----------
    report : Report
        The report to render.
    ctx : CardContext
        The theme and width to lay out against.

    Returns
    -------
    list[Text]
        Up to `_MAX_ROWS` rows, each counting distinct episodes,
        then how many sources are left out,
        and how to get the times of a low-sharpness row that has none;
        `none` when nothing was found.
    """

    if not report.findings:
        return [_note("none", "good", ctx)]

    groups: dict[tuple[str, Consequence], list[Finding]] = {}
    for finding in report.findings:
        groups.setdefault((_finding_source(finding), finding.consequence), []).append(
            finding
        )
    rows = sorted(
        (
            (
                source,
                consequence,
                len({f.episode_id for f in members}),
                members,
            )
            for (source, consequence), members in groups.items()
        ),
        key=lambda row: (_CONSEQUENCE_ORDER.index(row[1]), -row[2], row[0]),
    )

    sep = ctx.theme.sep

    def right(n_episodes: int, labels: list[str], consequence: Consequence) -> Text:
        noun = "episode" if n_episodes == 1 else "episodes"
        cell = Text(f"{n_episodes} {noun} {sep} {', '.join(labels)}  ")
        cell.append(
            consequence.value.replace("_", "-"),
            style=ctx.theme.style(_CONSEQUENCE_ROLE[consequence]),
        )
        return cell

    shown = rows[:_MAX_ROWS]
    cells = [
        right(n_episodes, _finding_labels(members), consequence)
        for _, consequence, n_episodes, members in shown
    ]
    # A long topic name with a time range or rates can push the consequence off.
    # Those then go, since the report keeps them in the evidence.
    width = _right_width(
        [(row[0], cell) for row, cell in zip(shown, cells, strict=True)], ctx
    )
    pairs: list[tuple[Cell, Cell]] = [
        (
            source,
            cell
            if cell.cell_len <= width
            else right(n_episodes, _finding_labels(members, times=False), consequence),
        )
        for cell, (source, consequence, n_episodes, members) in zip(
            cells, shown, strict=True
        )
    ]

    lines = _rows(pairs, ctx)
    hidden = len({row[0] for row in rows[_MAX_ROWS:]})
    if hidden:
        lines.append(_note(f"+ {hidden} more sources in report", "muted", ctx))
    # An empty `runs_s` comes from a full scan that found no range.
    if any(
        f.metric_id == "vision.sharpness_score" and "runs_s" not in f.evidence
        for _, _, _, members in shown
        for f in members
    ):
        lines.append(
            _note(
                "run with --full-frame-scan to see when sharpness is low", "muted", ctx
            )
        )
    return lines


def _selection_cell(report: Report, selected: str, ctx: CardContext) -> Cell:
    """Say how many of the dataset's episodes a selected run graded, and which.

    Parameters
    ----------
    report : Report
        The report to render.
    selected : str
        The run's `--episodes`, as `inventory.selection` records it.
    ctx : CardContext
        The theme and width to lay out against.

    Returns
    -------
    Cell
        `<loaded> of <total> episodes`, the selection, and any selected ids
        not found. `<total>` sums the declared counts of the selected sources,
        `?` when none declares one.
    """

    theme, sep = ctx.theme, ctx.theme.sep
    sources = [d for d in report.datasets if d.selection is not None]
    declared = [d.episode_count for d in sources if d.episode_count is not None]
    total = str(sum(declared)) if declared else "?"
    loaded = report.inventory.loaded if report.inventory else 0
    parts: list[Cell] = [f"{loaded} of {total} episodes", selected]
    missing = [
        item
        for d in report.datasets
        if d.selection is not None
        for item in d.selection.missing
    ]
    if missing:
        parts.append(
            Text(f"not found: {', '.join(missing)}", style=theme.style("warn"))
        )
    return _parts(*parts, sep=sep)


def _files_cell(files: FileSelection, ctx: CardContext) -> Cell:
    """Say which patterns a filtered run applied, and how many files they matched.

    Parameters
    ----------
    files : FileSelection
        The run's `--include`/`--exclude`, as `inventory.files` records it.
    ctx : CardContext
        The theme and width to lay out against.

    Returns
    -------
    Cell
        `<matched> of <matched + left_out> files`, then `include <pattern>`
        for each include and `exclude <pattern>` for each exclude.
    """

    return _parts(
        f"{files.matched} of {files.matched + files.left_out} files",
        *(f"include {p}" for p in files.include),
        *(f"exclude {p}" for p in files.exclude),
        sep=ctx.theme.sep,
    )


def coverage(report: Report, ctx: CardContext) -> list[Text]:
    """How much of each applicable capability was computed, and the inventory.

    Parameters
    ----------
    report : Report
        The report to render.
    ctx : CardContext
        The theme and width to lay out against.

    Returns
    -------
    list[Text]
        One row per capability with eligible subjects, in model order,
        an `instructions` row for each `task_instruction_missing` dataset warning,
        an `instructions` row for each `task_not_text` dataset warning,
        a `task labels` row for each `task_label_not_assessed` dataset warning,
        a `camera swap` row for each `camera_swap` dataset warning,
        a `viewpoint change` row for each `camera_viewpoint_change` dataset warning,
        a `not checked` row for each `camera_not_checked` dataset warning,
        wrapped onto further lines instead of cut,
        an `episode count` row for each `episode_count_mismatch` dataset warning,
        a `camera names` row for each `camera_name_mismatch` dataset warning,
        a `channel labels` row for each `duplicate_channel_label` dataset warning,
        a `channel count` row for each `channel_count_undeclared` dataset warning,
        a `channel width` row for each `channel_width_mismatch` dataset warning,
        a `long arrays` row for each `long_array_not_graded` dataset warning,
        wrapped onto further lines instead of cut,
        a row for each container hint warning, labelled by its kind,
        a `mapping` row when any stream type went unmapped,
        a `files` row when the run graded `--include`/`--exclude`,
        a `selection` row when the run graded `--episodes`,
        then an `inventory` row.
    """

    theme, sep = ctx.theme, ctx.theme.sep
    recorded = report.coverage
    if recorded is None:
        return [_note("not recorded", "warn", ctx)]

    pairs: list[tuple[Cell, Cell]] = []
    for row in recorded.capabilities:
        if not row.eligible:
            continue
        parts: list[Cell] = [f"{row.computed}/{row.eligible} {row.unit}s"]
        for count, word, role in (
            (row.unavailable, "unavailable", "warn"),
            (row.skipped, "skipped", "warn"),
            (row.error, "errors", "bad"),
        ):
            if count:
                parts.append(Text(f"{count} {word}", style=theme.style(role)))
        if "video" in row.key and recorded.decoded_frames_examined:
            parts.append(f"{recorded.decoded_frames_examined} frames examined")
        # A gap carries its reason, so it never reads as an absence of problems.
        if row.unavailable and row.reasons:
            parts.append(Counter(row.reasons).most_common(1)[0][0])
        pairs.append((row.key.replace("_", " "), _parts(*parts, sep=sep)))

    pairs.extend(
        ("instructions", Text(warning.message, style=theme.style("warn")))
        for warning in report.dataset_warnings
        if warning.code == "task_instruction_missing"
    )
    pairs.extend(
        ("instructions", Text(warning.message, style=theme.style("warn")))
        for warning in report.dataset_warnings
        if warning.code == "task_not_text"
    )
    pairs.extend(
        ("task labels", Text(warning.message, style=theme.style("warn")))
        for warning in report.dataset_warnings
        if warning.code == "task_label_not_assessed"
    )
    pairs.extend(
        ("corrupt footage", Text(warning.message, style=theme.style("warn")))
        for warning in report.dataset_warnings
        if warning.code == "corrupt_footage"
    )
    pairs.extend(
        ("camera swap", Text(warning.message, style=theme.style("warn")))
        for warning in report.dataset_warnings
        if warning.code == "camera_swap"
    )
    pairs.extend(
        ("viewpoint change", Text(warning.message, style=theme.style("warn")))
        for warning in report.dataset_warnings
        if warning.code == "camera_viewpoint_change"
    )
    # Wrapped after every row is added, since the right column's width depends on
    # the widest label.
    wrapped = [
        (len(pairs) + k, "not checked", warning.message)
        for k, warning in enumerate(
            w for w in report.dataset_warnings if w.code == "camera_not_checked"
        )
    ]
    pairs.extend((label, "") for _, label, _ in wrapped)
    pairs.extend(
        ("episode count", Text(warning.message, style=theme.style("warn")))
        for warning in report.dataset_warnings
        if warning.code == "episode_count_mismatch"
    )
    pairs.extend(
        ("camera names", Text(warning.message, style=theme.style("warn")))
        for warning in report.dataset_warnings
        if warning.code == "camera_name_mismatch"
    )
    pairs.extend(
        ("channel labels", Text(warning.message, style=theme.style("warn")))
        for warning in report.dataset_warnings
        if warning.code == "duplicate_channel_label"
    )
    pairs.extend(
        ("channel count", Text(warning.message, style=theme.style("warn")))
        for warning in report.dataset_warnings
        if warning.code == "channel_count_undeclared"
    )
    pairs.extend(
        ("channel width", Text(warning.message, style=theme.style("warn")))
        for warning in report.dataset_warnings
        if warning.code == "channel_width_mismatch"
    )
    long_arrays = [
        (len(pairs) + k, "long arrays", warning.message)
        for k, warning in enumerate(
            w for w in report.dataset_warnings if w.code == "long_array_not_graded"
        )
    ]
    pairs.extend((label, "") for _, label, _ in long_arrays)
    wrapped.extend(long_arrays)
    pairs.extend(
        ("identical motion", Text(warning.message, style=theme.style("warn")))
        for warning in report.dataset_warnings
        if warning.code == "identical_motion_across_labels"
    )
    pairs.extend(
        (
            _CONTAINER_HINT_LABELS[warning.code],
            Text(warning.message, style=theme.style("warn")),
        )
        for warning in report.dataset_warnings
        if warning.code in _CONTAINER_HINT_LABELS
    )

    # Counted by type, since `--map` types a source field once for every episode.
    unmapped = ctx.unmapped_types
    if unmapped:
        noun = "stream type" if len(unmapped) == 1 else "stream types"
        pairs.append(
            (
                "mapping",
                _parts(
                    Text(f"{len(unmapped)} {noun} unmapped", style=theme.style("warn")),
                    "type them with --map",
                    sep=sep,
                ),
            )
        )

    files = report.inventory.files if report.inventory else None
    if files is not None:
        pairs.append(("files", _files_cell(files, ctx)))

    selected = report.inventory.selection if report.inventory else None
    if selected is not None:
        pairs.append(("selection", _selection_cell(report, selected, ctx)))

    if recorded.inventory_complete:
        inventory: Cell = "complete"
    else:
        counts_disagree = (
            report.inventory is not None and report.inventory.index_and_data_disagree
        )
        inventory = Text(
            f"incomplete {sep} {recorded.unassessed_episodes} episodes unassessed "
            f"{sep} {recorded.refused_sources} sources refused"
            + (f" {sep} episode counts disagree" if counts_disagree else ""),
            style=theme.style("warn"),
        )
    pairs.append(("inventory", inventory))

    width = _right_width(pairs, ctx)
    for index, label, message in reversed(wrapped):
        lines = textwrap.wrap(message, max(width, 1)) or [message]
        pairs[index : index + 1] = [
            (label if k == 0 else "", Text(line, style=theme.style("warn")))
            for k, line in enumerate(lines)
        ]
    return _rows(pairs, ctx)


def not_analysed(report: Report, ctx: CardContext) -> list[Text]:
    """The source files that never reached grading, and why.

    Refused files come first, then JSON files with no time axis,
    then other skipped files, then hidden entries,
    so a run with many hidden entries still shows what was refused.
    The path column is as wide as the longest path shown.
    When a row would not fit on one line, every row puts its reason on a line of
    its own under its path, indented.

    Parameters
    ----------
    report : Report
        The report to render.
    ctx : CardContext
        The theme and width to lay out against.

    Returns
    -------
    list[Text]
        Up to `_MAX_ROWS` rows and a count of the rest,
        or nothing when every file was graded.
    """

    sources: list[tuple[str, str]] = [
        (_under_root(item.path, report.root), f"no schema: {item.reason}")
        for item in report.unresolved
    ]
    order = {SkipReason.NO_TIME_AXIS: 0, SkipReason.HIDDEN: 2}
    skipped = sorted(report.skipped, key=lambda item: order.get(item.reason, 1))
    sources += [
        (_under_root(item.path, report.root), item.reason.value.replace("_", " "))
        for item in skipped
    ]
    if not sources:
        return []
    shown = sources[:_MAX_ROWS]
    left_width = max(cell_len(left) for left, _ in shown)
    right_width = max(cell_len(right) for _, right in shown)
    lines = []
    if _INDENT + left_width + _GUTTER + right_width <= ctx.width:
        for left, right in shown:
            line = Text(" " * _INDENT + left)
            line.pad_right(_INDENT + left_width + _GUTTER - line.cell_len)
            line.append(right)
            lines.append(line)
    else:
        for left, right in shown:
            lines.append(Text(" " * _INDENT) + ctx.theme.fit(left, ctx.width - _INDENT))
            lines.append(
                Text(" " * _INDENT * 2) + ctx.theme.fit(right, ctx.width - _INDENT * 2)
            )
    remaining = len(sources) - _MAX_ROWS
    if remaining > 0:
        lines.append(_note(f"+ {remaining} more in report", "muted", ctx))
    return lines


def footer(report: Report, ctx: CardContext) -> list[Text]:
    """Where the full report went, then the versions and duration of the run.

    Parameters
    ----------
    report : Report
        The report to render.
    ctx : CardContext
        The theme and width to lay out against.

    Returns
    -------
    list[Text]
        A `Report` row when one was written, then the meta line.
    """

    # The path is left whole even past the width: it is there to be copied.
    lines = [Text(f"  Report  {ctx.report_path}")] if ctx.report_path else []
    parts = [f"schema {report.schema_version}"]
    if report.policy_version is not None:
        parts.append(f"policy v{report.policy_version}")
    if report.duration_s is not None:
        parts.append(f"{report.duration_s:.2f}s")
    meta = Text(f" {ctx.theme.sep} ".join(parts), style=ctx.theme.style("muted"))
    lines.append(ctx.theme.fit(meta, ctx.width))
    return lines
