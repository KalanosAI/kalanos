"""Execute optional diagnostics once and feed the existing decision pipeline."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import json
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Any, Literal, cast

# Internal
from kalanos.analysis.diagnostics.common import DiagnosticSpec, Unavailable
from kalanos.analysis.diagnostics.dataset import CohortInput, run_dataset_diagnostics
from kalanos.analysis.diagnostics.paired import PairedRollup, paired_tracking
from kalanos.analysis.diagnostics.signals import motion, timing, tracking
from kalanos.analysis.diagnostics.vision import vision
from kalanos.analysis.diagnostics.windows import windows
from kalanos.analysis.identities import analysis_digest
from kalanos.analysis.metrics.vision import is_camera_footage
from kalanos.analysis.models.coverage import Availability
from kalanos.analysis.models.diagnostics import (
    CohortSpec,
    DiagnosticPlan,
    DiagnosticResult,
    DiagnosticsReport,
    MotionSpec,
    TimingSpec,
)
from kalanos.analysis.models.domain import Episode, Stream
from kalanos.analysis.models.eligibility import Consequence, EpisodeEligibility
from kalanos.analysis.models.metrics import Level
from kalanos.analysis.models.policy import Policy
from kalanos.analysis.models.provenance import ExecutionTier, content_digest
from kalanos.analysis.models.report import GradedEpisode, GradedStream
from kalanos.analysis.models.scoring import Finding, Severity


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def execute(
    kind: Literal["timing", "tracking", "motion", "vision", "windows", "cohort"],
    spec: DiagnosticSpec,
    episode: Episode | None,
    operation: Callable[[], DiagnosticResult],
    *,
    skipped: bool = False,
    subject: dict[str, Any] | None = None,
) -> DiagnosticResult:
    """Retain prerequisite/budget/error distinctions and reject nonfinite output."""
    episode_id = episode.id if episode else None
    if skipped:
        return DiagnosticResult(
            id=spec.id,
            kind=kind,
            episode_id=episode_id,
            subject=subject or {},
            availability=Availability.SKIPPED,
            reason="metadata tier does not execute payload diagnostics",
        )
    try:
        measured = operation()
        json.dumps(measured.model_dump(), allow_nan=False)
        return measured
    except Unavailable as exc:
        return DiagnosticResult(
            id=spec.id,
            kind=kind,
            episode_id=episode_id,
            subject=subject or {},
            availability=Availability.UNAVAILABLE,
            reason=str(exc),
        )
    except Exception as exc:
        return DiagnosticResult(
            id=spec.id,
            kind=kind,
            episode_id=episode_id,
            subject=subject or {},
            availability=Availability.ERROR,
            reason=f"{type(exc).__name__}: {exc}",
        )


def review_findings(results: list[DiagnosticResult]) -> list[Finding]:
    """Convert explicit configured review triggers into ordinary review findings.

    These first-version diagnostics cannot authorize a statistical block.
    They enter the same one-time eligibility calculation as existing findings.
    """
    findings = []
    for r in results:
        if r.consequence != "review" or r.episode_id is None:
            continue
        evidence = {"diagnostic_id": r.id, "measurements": r.measurements, **r.evidence}
        findings.append(
            Finding(
                id=content_digest(
                    {"diagnostic": r.id, "episode": r.episode_id, "subject": r.subject}
                ),
                metric_id=f"diagnostics.{r.kind}.{r.id}",
                family={"tracking": "consistency"}.get(r.kind, r.kind),
                severity=Severity.CRITICAL,
                value=1,
                unit="review trigger",
                points=0,
                episode_id=r.episode_id,
                subject_level=Level.EPISODE,
                source_path=r.subject.get("source_path"),
                source_field=r.subject.get("feature"),
                source_index=r.subject.get("index"),
                instance=r.subject.get("instance"),
                evidence=evidence,
                support=r.support,
                consequence=Consequence.REVIEW,
                route=None,
                calibration={
                    "accepted": False,
                    "reason": (
                        "diagnostic v1 supports review only; production "
                        "promotion is not enabled"
                    ),
                },
            )
        )
    return findings


def _graded_camera(
    graded_episode: GradedEpisode | None, stream: Stream
) -> GradedStream | None:
    """The graded stream of one episode that `stream` was graded as, or `None`."""
    if graded_episode is None:
        return None
    for graded in graded_episode.streams:
        if (graded.source_field, graded.instance, graded.source_path) == (
            stream.source_field,
            stream.instance,
            str(stream.source_path),
        ):
            return graded
    return None


def diagnose_episode(
    episode: Episode,
    plan: DiagnosticPlan,
    tier: ExecutionTier,
    findings: Sequence[Finding],
    policy: Policy,
    graded: GradedEpisode | None,
    pending: Collection[str] = (),
    *,
    rollup: PairedRollup | None = None,
) -> list[DiagnosticResult]:
    """Run signal and visual work before windows, without changing source arrays.

    Parameters
    ----------
    episode : Episode
        The loaded episode to run the diagnostics on.
    plan : DiagnosticPlan
        The diagnostics to run.
    tier : ExecutionTier
        The run's execution tier; the metadata tier skips every payload diagnostic.
    findings : Sequence[Finding]
        The episode's calibrated findings, which the window diagnostics anchor on.
    policy : Policy
        The episode's policy; its `diagnostic_reviews` set the review triggers.
    graded : GradedEpisode or None
        The episode graded; the vision diagnostic reads its camera reads.
    pending : Collection[str]
        Ids of findings whose consequence calibration may still change,
        which the window diagnostics record without applying.
    rollup : PairedRollup or None
        Pools the episode's paired tracking results for the dataset
        and drops the samples of those that request no review.

    Returns
    -------
    list[DiagnosticResult]
        The episode's diagnostic results.
    """

    items = []
    review = policy.diagnostic_reviews
    skip = tier.value == "metadata"
    for kind, specs, operation in (
        ("timing", plan.timing, timing),
        ("tracking", plan.tracking, tracking),
        ("motion", plan.motion, motion),
    ):
        for spec in specs:
            # Motion specs select by `channel`; timing and tracking specs by `left`.
            selector = (
                cast(MotionSpec, spec).channel
                if kind == "motion"
                else cast(TimingSpec, spec).left
            )
            items.append(
                execute(
                    cast(Literal["timing", "tracking", "motion"], kind),
                    spec,
                    episode,
                    partial(operation, episode, spec, review),
                    skipped=skip,
                    subject=selector.model_dump(),
                )
            )
    if plan.vision:
        for stream in episode.streams:
            if not is_camera_footage(stream.kind.value, stream.taxonomy_type):
                continue
            subject = {
                "feature": stream.source_field,
                "instance": stream.instance,
                "source_path": str(stream.source_path),
            }
            identifier = "camera_" + content_digest(subject)[:16]
            spec = SimpleNamespace(id=identifier)
            camera = _graded_camera(graded, stream)
            frames = camera.frames if camera is not None else None
            count = camera.metrics.get("frame_count_vs_timebase") if camera else None
            sharpness = camera.metrics.get("sharpness_score") if camera else None
            items.append(
                execute(
                    "vision",
                    spec,
                    episode,
                    partial(
                        vision,
                        episode,
                        stream,
                        frames,
                        identifier,
                        review,
                        segment_frames=count.evidence.get("present")
                        if count is not None
                        else None,
                        reason=sharpness.evidence.get("reason")
                        if frames is None and sharpness is not None
                        else None,
                    ),
                    skipped=skip,
                    subject=subject,
                )
            )
    if not skip:
        try:
            paired = paired_tracking(episode, review)
        except Exception as exc:
            paired = [
                DiagnosticResult(
                    id="paired",
                    kind="tracking",
                    episode_id=episode.id,
                    availability=Availability.ERROR,
                    reason=f"{type(exc).__name__}: {exc}",
                )
            ]
        items.extend(rollup.add(r) if rollup else r for r in paired)
    extra = review_findings(items)
    for spec in plan.windows:
        items.append(
            execute(
                "windows",
                spec,
                episode,
                lambda spec=spec: windows(
                    episode,
                    spec,
                    [*findings, *extra],
                    [r for r in items if r.kind == "vision"],
                    pending,
                ),
                skipped=skip,
                subject=spec.anchor.model_dump(),
            )
        )
    return items


def finish_diagnostics(
    cohort_inputs: Mapping[str, Mapping[str, CohortInput | BaseException]],
    plan: DiagnosticPlan,
    results: Mapping[str, list[DiagnosticResult]],
    decisions: Mapping[str, EpisodeEligibility],
    tier: ExecutionTier,
    *,
    rollup: PairedRollup | None = None,
) -> DiagnosticsReport:
    """Run dataset-level diagnostics after eligibility, preserving both populations.

    Parameters
    ----------
    cohort_inputs : Mapping[str, Mapping[str, CohortInput or BaseException]]
        What each cohort keeps of each episode it lists, by cohort id, then episode id.
    plan : DiagnosticPlan
        The diagnostics requested.
    results : Mapping[str, list[DiagnosticResult]]
        Each episode's diagnostic results, by episode id.
    decisions : Mapping[str, EpisodeEligibility]
        Each episode's eligibility decision, by episode id.
    tier : ExecutionTier
        The run's execution tier; the metadata tier skips every cohort.
    rollup : PairedRollup or None
        The paired tracking pooled over the episodes, appended as dataset results.

    Returns
    -------
    DiagnosticsReport
        Every episode and dataset result, under the plan's identity.
    """

    def execute_dataset(
        kind: str,
        spec: CohortSpec,
        episode: Episode | None,
        operation: Callable[[], DiagnosticResult],
    ) -> DiagnosticResult:
        """Respect the execution tier at dataset level too."""
        # run_dataset_diagnostics always calls this with "cohort".
        return execute(
            cast(Literal["cohort"], kind),
            spec,
            episode,
            operation,
            skipped=tier.value == "metadata",
        )

    dataset = run_dataset_diagnostics(
        cohort_inputs,
        plan.cohorts,
        {k: v.status.value for k, v in decisions.items()},
        execute_dataset,
    )
    return DiagnosticsReport(
        plan_digest=content_digest(plan.model_dump(mode="json")),
        implementation_digest=analysis_digest(),
        plan=plan,
        results=[r for rs in results.values() for r in rs]
        + dataset
        + (rollup.results() if rollup else []),
    )


def diagnostic_lines(report: DiagnosticsReport | None) -> list[str]:
    """Produce shared, concise terminal/HTML/inspect wording from recorded results."""
    if report is None:
        return []
    states = Counter(r.availability.value for r in report.results)
    return [
        "Diagnostics: "
        + ", ".join(f"{n} {state}" for state, n in sorted(states.items())),
        (
            "Diagnostic thresholds request review only; descriptive "
            "results do not certify training success."
        ),
    ]


def validate_review_plan(plan: DiagnosticPlan | None, policy: Policy) -> None:
    """Reject review rules that would silently target no configured diagnostic."""
    from kalanos.analysis.models.errors import MappingOverrideError

    review = policy.diagnostic_reviews
    timing_ids = {s.id for s in plan.timing} if plan else set()
    tracking_ids = {s.id for s in plan.tracking} if plan else set()
    unmatched = (set(review.timing_max_unmatched_fraction) - timing_ids) | (
        set(review.tracking_max_abs_error) - tracking_ids
    )
    if unmatched:
        raise MappingOverrideError(
            "diagnostic review policy targets unknown check ids: "
            + ", ".join(sorted(unmatched))
        )
    if (
        review.vision_max_clipped_fraction is not None
        or review.vision_min_blur_score is not None
        or review.review_video_integrity
    ) and (plan is None or not plan.vision):
        raise MappingOverrideError(
            "visual review policy requires an explicit vision plan"
        )
    if review.review_motion_limits and (plan is None or not plan.motion):
        raise MappingOverrideError(
            "motion review policy requires an explicit motion plan"
        )
