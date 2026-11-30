"""Flag episodes whose last row is not marked done, in a dataset that marks them.

LeRobot marks the row that ends an episode with `next.done=true`.
An episode whose last row has `next.done=false` was cut short of the end its
recording marked, or lost rows on conversion.
One episode can't tell whether its dataset sets the flag at all,
so `annotation.episode_end_not_done` only reports each episode's last flag,
and this pass decides once every episode has graded:

- when at least one episode ends with `next.done=true`, each episode that ends
  with `next.done=false` requests review;
- when none does, the dataset never set the flag, and nothing is flagged.

An episode whose last flag is null, or that carries no Boolean `next.done`,
is neither flagged nor counted as ending done.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
from collections.abc import Sequence

# Internal
from kalanos.analysis.models.eligibility import Consequence
from kalanos.analysis.models.metrics import Family, Level, MetricStatus
from kalanos.analysis.models.provenance import content_digest
from kalanos.analysis.models.report import GradedEpisode
from kalanos.analysis.models.scoring import Finding, Severity
from kalanos.analysis.models.summaries import EpisodeSummary


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

METRIC_ID = "annotation.episode_end_not_done"
_METRIC_NAME = "episode_end_not_done"

_UNCALIBRATED = {
    "accepted": False,
    "reason": "candidate cross-episode rule; not calibrated",
}


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def episode_end(episode: GradedEpisode) -> tuple[bool, int, str] | None:
    """What `find_unfinished_episodes` reads of one episode: how its last row ends.

    Parameters
    ----------
    episode : GradedEpisode
        A graded episode.

    Returns
    -------
    tuple[bool, int, str] or None
        Whether the last row is marked done, that row's `frame_index`, and the
        column that marks it. `None` when `episode_end_not_done` computed no value.
    """

    result = episode.metrics.get(_METRIC_NAME)
    if (
        result is None
        or result.status is not MetricStatus.REPORT_ONLY
        or result.value is None
    ):
        return None
    return (
        result.value == 0.0,
        int(result.evidence["frame_index"]),
        str(result.evidence["field"]),
    )


def find_unfinished_episodes(summaries: Sequence[EpisodeSummary]) -> list[Finding]:
    """Request review for each episode whose last row has `next.done=false`.

    Parameters
    ----------
    summaries : Sequence[EpisodeSummary]
        Every graded episode, in report order.

    Returns
    -------
    list[Finding]
        One review finding per episode ending with `next.done=false`, in summary
        order. Empty when no episode ends with `next.done=true`.
    """

    finished = [s for s in summaries if s.ends_done is True]
    if not finished:
        return []

    return [
        Finding(
            id=content_digest({"metric": METRIC_ID, "episode": s.id}),
            metric_id=METRIC_ID,
            family=Family.ANNOTATION.value,
            severity=Severity.CRITICAL,
            value=1.0,
            unit="flag",
            points=0,
            episode_id=s.id,
            source_field=s.end_field,
            subject_level=Level.EPISODE,
            evidence_strength="deterministic",
            evidence={
                "reason": (
                    f"The last row (frame_index {s.end_frame}) has "
                    f"{s.end_field}=false, while {len(finished)} of "
                    f"{len(summaries)} episodes end with {s.end_field}=true"
                ),
                "field": s.end_field,
                "frame_index": s.end_frame,
                "n_ending_done": len(finished),
            },
            consequence=Consequence.REVIEW,
            route=None,
            calibration=dict(_UNCALIBRATED),
        )
        for s in summaries
        if s.ends_done is False
    ]
