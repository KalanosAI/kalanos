"""Regrade against the policy, then roll the result up to a grade.

`metrics` cannot grade anything — it has no policy to read —
so every result it produces that carries a value comes back `report_only`,
with the reason parked in `evidence["ungraded_reason"]`.
This is where that gets resolved: each metric's value interpolates between
its policy's `good` and `bad` bound into a 0-100 score, metrics fold into a
family score by weight, families fold into a level score the same way,
and the result becomes a letter grade at every level from Channel up to Dataset.

An episode's score folds each metric once, at the worst channel, stream or
camera it graded in the episode. Channel and stream scores fold only their
own metrics and are for display; the dataset averages its episodes.
The dataset also records, per family, how many episodes scored below the
policy's `low_episode_score` and the lowest of them.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import math
import statistics
from collections.abc import Iterator, Mapping, Sequence
from typing import TypeAlias

from kalanos.analysis.models.coverage import Availability
from kalanos.analysis.models.eligibility import BlockingRoute, Consequence

# Internal
from kalanos.analysis.models.errors import MixedWeights
from kalanos.analysis.models.metrics import Level, MetricResult, MetricStatus
from kalanos.analysis.models.policy import Band, MetricPolicy, Policy, ScoreMode
from kalanos.analysis.models.report import GradedEpisode, GradedStream
from kalanos.analysis.models.scoring import (
    FamilyTail,
    Finding,
    FindingLocation,
    Grade,
    MetricRollup,
    ScoreResult,
    Severity,
)
from kalanos.analysis.models.summaries import EpisodeSummary, MetricSubject


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

# Since schema 7 no score threshold decides training readiness. `train_ready`
# is a compatibility field that report assembly fills from the episode's
# eligibility; scoring leaves it `None` at every level.

# Smooth/residual ratios. Critical stays a review even under a contract label,
# and calibration never promotes one whose noise was not measured above a reference.
SMOOTH_RESIDUAL_METRICS = frozenset({"integrity.snr_db", "integrity.rotation_snr_db"})

# A metric that lands exactly on the bad bound scores 0 points,
# which this module treats as a failure for `fail_penalty` purposes.
_FAILING_POINTS = 0.0

# The statuses that count a subject as flagged in a metric's rollup.
_FLAGGED = (MetricStatus.WARNING, MetricStatus.CRITICAL)

# Where one graded result sits in its episode: the stream identity, plus the
# channel name for a channel metric; empty for an episode metric.
_Subject: TypeAlias = tuple[str | None, ...]


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def grade_for(score: float, policy: Policy) -> Grade:
    """Map a 0-100 score to its letter, per the policy's own table.

    Parameters
    ----------
    score : float
        The rolled-up score.
    policy : Policy
        The loaded grading policy, carrying the letter minimums.

    Returns
    -------
    Grade
        The highest grade whose minimum `score` clears, or `F` if it clears none.
    """

    bands = sorted(
        ((minimum, Grade(letter)) for letter, minimum in policy.letters.items()),
        key=lambda pair: pair[0],
        reverse=True,
    )
    for minimum, grade in bands:
        if score >= minimum:
            return grade
    return Grade.F


def _band_for(metric_policy: MetricPolicy, taxonomy_type: str) -> Band | None:
    """Pick one metric's band for one taxonomy type, falling back to its default.

    Parameters
    ----------
    metric_policy : MetricPolicy
        The metric's policy, as `policy.yaml` declared it.
    taxonomy_type : str
        The stream's taxonomy type, e.g. `"unmapped.arm"` until `mapping`
        grows type matching.

    Returns
    -------
    Band or None
        The band keyed by `taxonomy_type`, the band keyed `"default"`,
        or `None` if neither exists.
    """

    return metric_policy.thresholds.get(
        taxonomy_type, metric_policy.thresholds.get("default")
    )


def _reduce_value(
    value: float, *, metric_policy: MetricPolicy
) -> tuple[float, str | None]:
    """Turn a metric's raw value into what its band actually grades.

    `direct` mode grades the value as-is.
    `abs_dev` mode grades the relative deviation from a named target,
    resolved against the metric's own `limits`.

    Parameters
    ----------
    value : float
        The metric's computed value.
    metric_policy : MetricPolicy
        The metric's policy, carrying its mode, target and limits.

    Returns
    -------
    tuple[float, str or None]
        The value to grade, and `None` on success — or `0.0` alongside a reason
        when `abs_dev` needs a target the deployment never declared.
    """

    if metric_policy.mode == ScoreMode.DIRECT:
        return value, None

    # mode is ABS_DEV: metric_policy.target is guaranteed set by the model's
    # own validator, but the deployment still has to supply the number itself.
    assert metric_policy.target is not None
    target = metric_policy.limits.get(metric_policy.target)
    if target is None or target == 0:
        return 0.0, f"no {metric_policy.target!r} declared under limits"
    return abs(value - target) / abs(target), None


def _points_for(value: float, band: Band, *, higher_is_better: bool) -> float | None:
    """Interpolate one value between a band's good and bad bounds.

    Parameters
    ----------
    value : float
        The value to grade, already reduced by `_reduce_value`.
    band : Band
        The good/bad boundaries to interpolate between.
    higher_is_better : bool
        Whether a larger value scores higher.

    Returns
    -------
    float or None
        A 0-100 score, or `None` when the band is missing either bound —
        there is nothing to interpolate across yet.
    """

    if band.good is None or band.bad is None:
        return None

    good, bad = band.good, band.bad
    if higher_is_better:
        if value >= good:
            return 100.0
        if value <= bad:
            return 0.0
        return 100.0 * (value - bad) / (good - bad)

    if value <= good:
        return 100.0
    if value >= bad:
        return 0.0
    return 100.0 * (bad - value) / (bad - good)


def _status_for_points(points: float) -> MetricStatus:
    """Map a metric's 0-100 points to its status.

    Parameters
    ----------
    points : float
        The interpolated score `_points_for` produced.

    Returns
    -------
    MetricStatus
        `good` at 100, `critical` at 0, `warning` in between —
        so a value at exactly its `good` bound scores 100 and grades `good`
        by construction, rather than by a second, separately-tuned rule.
    """

    if points >= 100.0:
        return MetricStatus.GOOD
    if points <= 0.0:
        return MetricStatus.CRITICAL
    return MetricStatus.WARNING


def _severity_for_status(status: MetricStatus) -> Severity | None:
    """Map a regraded status to a Finding severity, or None for a non-defect.

    Parameters
    ----------
    status : MetricStatus
        The status a metric result was regraded to.

    Returns
    -------
    Severity or None
        `critical` or `warning`, or `None` for `good`, `report_only` and
        `not_applicable` — a Finding exists to report a defect, and none
        of those three is one.
    """

    if status == MetricStatus.CRITICAL:
        return Severity.CRITICAL
    if status == MetricStatus.WARNING:
        return Severity.WARNING
    return None


def consequence_for(
    severity: Severity, *, metric_policy: MetricPolicy, policy: Policy, key: str
) -> tuple[Consequence, BlockingRoute | None]:
    """Decide what a finding does to eligibility, and by which route.

    A warning is report-only. A critical result blocks unless its metric
    policy says `review`. A statistical block is downgraded to review when the
    policy enforces calibration and no accepted manifest covers this metric;
    a contract block never is.

    Parameters
    ----------
    severity : Severity
        The assessment the bands assigned.
    metric_policy : MetricPolicy
        The metric's own policy entry.
    policy : Policy
        The whole policy.
    key : str
        The metric's policy key, for the calibration lookup.

    Returns
    -------
    tuple[Consequence, BlockingRoute or None]
        The consequence, and the route when it is `BLOCK`.
    """

    if severity != Severity.CRITICAL:
        return Consequence.REPORT_ONLY, None
    consequence = metric_policy.consequence or Consequence.BLOCK
    if consequence != Consequence.BLOCK:
        return consequence, None
    route = metric_policy.route or BlockingRoute.STATISTICAL
    # A smooth/residual ratio is statistical even if a policy labels it contract.
    if route == BlockingRoute.STATISTICAL or key in SMOOTH_RESIDUAL_METRICS:
        return Consequence.REVIEW, None
    return Consequence.BLOCK, route


def _finding_for(
    result: MetricResult,
    *,
    metric_name: str,
    family: str,
    points: float,
    location: FindingLocation,
    metric_policy: MetricPolicy,
    policy: Policy,
    key: str,
) -> Finding | None:
    """Build one Finding from a regraded metric result, if it graded a defect.

    Parameters
    ----------
    result : MetricResult
        The metric's result, already regraded by `_resolve`.
    metric_name : str
        The metric's own bare name.
    family : str
        The family this metric belongs to, from its policy entry.
    points : float
        The 0-100 this metric scored — its own contribution to the rollup.
    location : FindingLocation
        Where the node this metric ran on sits in the graded tree.
    metric_policy : MetricPolicy
        This metric's policy entry, for its declared consequence and route.
    policy : Policy
        The whole policy, for calibration enforcement.
    key : str
        The metric's policy key, `family.metric`.

    Returns
    -------
    Finding or None
        The finding, or `None` when `result.status` is not `warning` or `critical`.
    """

    severity = _severity_for_status(result.status)
    if severity is None:
        return None

    # result.value is guaranteed set: _resolve demotes any value-less or
    # non-finite result to not_applicable before a status can grade.
    assert result.value is not None
    consequence, route = consequence_for(
        severity, metric_policy=metric_policy, policy=policy, key=key
    )
    return Finding(
        subject_level=Level.CHANNEL
        if location.channel is not None
        else Level.STREAM
        if location.stream is not None
        else Level.EPISODE,
        evidence_strength="deterministic"
        if route == BlockingRoute.CONTRACT
        else "heuristic",
        metric_id=f"{family}.{metric_name}",
        family=family,
        severity=severity,
        value=result.value,
        unit=result.unit,
        points=points,
        episode_id=location.episode_id,
        source_index=location.source_index,
        source_field=location.source_field,
        source_path=location.source_path,
        support=result.support,
        stream=location.stream,
        instance=location.instance,
        channel=location.channel,
        evidence=result.evidence,
        consequence=consequence,
        route=route,
    )


def sort_findings(findings: Sequence[Finding]) -> list[Finding]:
    """Order findings worst first: critical before warning, lowest points first.

    Parameters
    ----------
    findings : Sequence[Finding]
        The findings to order.

    Returns
    -------
    list[Finding]
        `findings` sorted so the first element is the worst thing found —
        the finding a CI gate or a report would read first.
    """

    return sorted(
        findings,
        key=lambda finding: (finding.severity != Severity.CRITICAL, finding.points),
    )


def _resolve(
    result: MetricResult, *, metric_name: str, taxonomy_type: str, policy: Policy
) -> tuple[MetricResult, float | None]:
    """Recompute one metric result against the policy, and its points if graded.

    Parameters
    ----------
    result : MetricResult
        One metric's result, exactly as `metrics` produced it.
    metric_name : str
        The metric's own bare name, looked up in `policy.metrics` via
        `Policy.entry_for`.
    taxonomy_type : str
        The stream's taxonomy type, for a type-keyed threshold lookup.
    policy : Policy
        The loaded grading policy.

    Returns
    -------
    tuple[MetricResult, float or None]
        The regraded result, alongside its 0-100 points when it graded —
        `None` when the result stayed `not_applicable` or `report_only`.
    """

    # Step 1: nothing to grade — pass the not_applicable verdict through untouched.
    if result.status == MetricStatus.NOT_APPLICABLE or (
        result.availability is not None and result.availability != Availability.COMPUTED
    ):
        return (
            result.model_copy(
                update={"status": MetricStatus.NOT_APPLICABLE, "points": None}
            ),
            None,
        )

    evidence = dict(result.evidence)

    # Step 2: a result claiming a status but carrying no value, or a value
    # that is NaN or infinite, would leave every step below with nothing
    # real to compare — treat it the same as not_applicable rather than
    # propagating a NaN into a score no reader could then explain.
    if result.value is None or not math.isfinite(result.value):
        evidence["ungraded_reason"] = (
            "status is not not_applicable but value is missing or non-finite"
        )
        return (
            result.model_copy(
                update={
                    "status": MetricStatus.NOT_APPLICABLE,
                    "evidence": evidence,
                    "points": None,
                }
            ),
            None,
        )

    def _stay_report_only(reason: str) -> tuple[MetricResult, float | None]:
        evidence["ungraded_reason"] = reason
        return (
            result.model_copy(
                update={
                    "status": MetricStatus.REPORT_ONLY,
                    "evidence": evidence,
                    "points": None,
                }
            ),
            None,
        )

    if result.evidence.get("noise_assessment", {}).get("status") == "within_reference":
        return _stay_report_only(
            "residual is within the validated reference; "
            "the ratio cannot establish a noise defect"
        )
    if result.evidence.get("footage") == "simulated":
        return _stay_report_only(
            "simulated footage repeats its frames exactly when the scene is still"
        )

    # Step 3: no policy entry, permanently report-only, or graded with
    # nothing to grade against — several different reasons to stay report_only,
    # each recorded as its own evidence.
    entry = policy.entry_for(metric_name)
    if entry is None:
        return _stay_report_only(f"policy carries no entry for {metric_name!r}")
    _family, metric_policy = entry
    if metric_policy.report_only:
        return _stay_report_only("report_only by policy design")

    band = _band_for(metric_policy, taxonomy_type)
    if band is None:
        return _stay_report_only(
            f"no threshold band for {taxonomy_type!r} or 'default'"
        )

    reduced, reduction_reason = _reduce_value(
        value=result.value, metric_policy=metric_policy
    )
    if reduction_reason is not None:
        return _stay_report_only(reduction_reason)

    points = _points_for(reduced, band, higher_is_better=metric_policy.higher_is_better)
    if points is None:
        missing = ", ".join(
            name
            for name, bound in (("good", band.good), ("bad", band.bad))
            if bound is None
        )
        return _stay_report_only(
            f"band for {taxonomy_type!r} has no {missing} bound to interpolate against"
        )

    # Step 4: graded, and there is a full band to grade against.
    evidence.pop("ungraded_reason", None)
    if metric_policy.mode == ScoreMode.ABS_DEV and metric_policy.target is not None:
        evidence["target"] = metric_policy.limits[metric_policy.target]
    status = _status_for_points(points)
    # A channel that never changed in an episode is an unused joint or a
    # disconnected sensor, and the data cannot tell which; either way it does
    # not show the episode is worse than the others, so it grades as a warning
    # at the middle of the band, never critical. A channel that froze partway
    # through an episode is the stuck sensor, and stays critical.
    if status == MetricStatus.CRITICAL and evidence.get("never_changed") is True:
        # The points of the value halfway between the band's bounds: the middle
        # of the warning range, derived from the band rather than written here.
        # `_points_for` scored the value, so both bounds are set.
        assert band.good is not None and band.bad is not None
        midway = statistics.fmean((band.good, band.bad))
        status = MetricStatus.WARNING
        points = _points_for(
            midway, band, higher_is_better=metric_policy.higher_is_better
        )
        evidence["capped_reason"] = (
            "never changed in this episode: unused or disconnected"
        )
    return (
        result.model_copy(
            update={"status": status, "evidence": evidence, "points": points}
        ),
        points,
    )


def resolve_status(
    result: MetricResult, *, metric_name: str, taxonomy_type: str, policy: Policy
) -> MetricResult:
    """Recompute one metric result's status against the policy.

    Parameters
    ----------
    result : MetricResult
        One metric's result, exactly as `metrics` produced it.
    metric_name : str
        The metric's own bare name, looked up in `policy.metrics`.
    taxonomy_type : str
        The stream's taxonomy type, for a type-keyed threshold lookup.
    policy : Policy
        The loaded grading policy.

    Returns
    -------
    MetricResult
        The regraded result. See `_resolve` for the full set of outcomes.
    """

    return _resolve(
        result,
        metric_name=metric_name,
        taxonomy_type=taxonomy_type,
        policy=policy,
    )[0]


def _weighted_mean(
    contributions: Sequence[tuple[str, float, float | None]],
    *,
    family: str | None,
) -> float | None:
    """Weighted-average a list of (name, points, weight) contributions.

    An undecided weight (`None`) only stands in for equal weighting when
    every contribution in the list is equally undecided — mixed with a
    decided one, it would silently fix a ratio nobody chose.

    Parameters
    ----------
    contributions : Sequence[tuple[str, float, float or None]]
        Each contribution's name (for the error message), its points, and its weight.
    family : str or None
        The family whose metrics are folded, or `None` when folding families.

    Returns
    -------
    float or None
        The weighted mean, or `None` when `contributions` is empty.

    Raises
    ------
    MixedWeights
        If some contributions carry a decided weight and others do not.
    """

    if not contributions:
        return None

    weights = [weight for _, _, weight in contributions]
    if any(weight is not None for weight in weights) and any(
        weight is None for weight in weights
    ):
        undecided = [name for name, _, weight in contributions if weight is None]
        names = ", ".join(undecided)
        pronoun = "it" if len(undecided) == 1 else "them"
        if family is None:
            raise MixedWeights(
                f"the policy weights some families but not {names}; "
                f"give {pronoun} a family weight or leave every family without one"
            )
        raise MixedWeights(
            f"the policy weights some {family} metrics but not {names}; "
            f"give {pronoun} a weight or leave every {family} metric without one"
        )

    resolved = [
        (points, 1.0 if weight is None else weight)
        for _, points, weight in contributions
    ]
    total_weight = sum(weight for _, weight in resolved)
    if total_weight <= 0:
        return None
    return sum(points * weight for points, weight in resolved) / total_weight


def _apply_fail_penalty(score: float, failing: int, *, policy: Policy) -> float:
    """Subtract the policy's capped per-failure penalty from a score.

    Parameters
    ----------
    score : float
        The score before the penalty.
    failing : int
        How many distinct metrics scored `_FAILING_POINTS` or less.
    policy : Policy
        The loaded grading policy, carrying the penalty and its cap.

    Returns
    -------
    float
        `score` less the penalty, floored at 0,
        or `score` unchanged when the policy declares no penalty.
    """

    if policy.fail_penalty is None:
        return score
    penalty = failing * policy.fail_penalty
    if policy.fail_penalty_cap is not None:
        penalty = min(penalty, policy.fail_penalty_cap)
    return max(0.0, score - penalty)


def finding_for_result(
    result: MetricResult,
    *,
    metric_name: str,
    taxonomy_type: str,
    policy: Policy,
    location: FindingLocation,
) -> Finding | None:
    """Grade one metric result against the policy and build its finding, if any.

    It does what `score_metrics` does for each metric of a node,
    for a result computed outside the node's own grading.

    Parameters
    ----------
    result : MetricResult
        The metric's result, as the metric produced it.
    metric_name : str
        The metric's own bare name.
    taxonomy_type : str
        The stream's taxonomy type, for a type-keyed threshold lookup.
    policy : Policy
        The loaded grading policy.
    location : FindingLocation
        Where the stream sits in the graded tree.

    Returns
    -------
    Finding or None
        The finding, or `None` when the result does not grade
        or grades without a defect.
    """

    regraded, points = _resolve(
        result, metric_name=metric_name, taxonomy_type=taxonomy_type, policy=policy
    )
    if points is None:
        return None
    entry = policy.entry_for(metric_name)
    if entry is None:
        return None
    family, metric_policy = entry
    return _finding_for(
        regraded,
        metric_name=metric_name,
        family=family,
        points=points,
        location=location,
        metric_policy=metric_policy,
        policy=policy,
        key=f"{family}.{metric_name}",
    )


def score_metrics(
    results: dict[str, MetricResult],
    *,
    level: Level,
    taxonomy_type: str,
    policy: Policy,
    location: FindingLocation,
) -> tuple[dict[str, MetricResult], ScoreResult, list[Finding]]:
    """Regrade one node's metric results, roll them up, and find its defects.

    The same function grades a channel or a stream — whichever level's
    metrics `results` holds — since nothing below differs by level beyond
    which `ScoreResult.level` the answer carries.

    Parameters
    ----------
    results : dict[str, MetricResult]
        One node's metric results, keyed by metric name,
        exactly as `run_channel_metrics` or `run_stream_metrics` produced them.
    level : Level
        Which level `results` was computed at, and the level the returned
        `ScoreResult` attaches to.
    taxonomy_type : str
        The key a type-keyed threshold band is looked up under: the stream's
        taxonomy type at channel and stream level, `Level.EPISODE.value` at
        episode level.
    policy : Policy
        The loaded grading policy.
    location : FindingLocation
        Where this node sits in the graded tree, for addressing
        any finding it raises.

    Returns
    -------
    tuple[dict[str, MetricResult], ScoreResult, list[Finding]]
        The same metrics, each regraded against `policy`; the score at
        `level` rolled up from the graded ones, with `report_only` and
        `not_applicable` results excluded from that rollup's denominator;
        and one Finding per metric that graded `warning` or `critical`,
        unsorted — a caller flattening several nodes sorts once, over
        the whole list.

    Raises
    ------
    MixedWeights
        If the node's graded metrics mix a policy-decided weight with
        an undecided one, at either the per-family or the cross-family step.
    """

    # Step 1: recompute every metric's status against the policy, keeping
    # its points and family alongside — never trust what `metrics` wrote,
    # since it had no policy to grade against. A finding is raised here too,
    # since this is the only place a metric's regraded status, its points
    # and its family are all in scope together.
    graded: dict[str, MetricResult] = {}
    findings: list[Finding] = []
    by_family: dict[str, list[tuple[str, float, float | None]]] = {}

    for name, result in results.items():
        regraded, points = _resolve(
            result,
            metric_name=name,
            taxonomy_type=taxonomy_type,
            policy=policy,
        )
        graded[name] = regraded
        if points is None:
            continue

        # entry_for can't miss here: _resolve only returns points once
        # entry_for already found the entry.
        entry = policy.entry_for(name)
        assert entry is not None
        family, metric_policy = entry
        by_family.setdefault(family, []).append((name, points, metric_policy.weight))

        finding = _finding_for(
            regraded,
            metric_name=name,
            family=family,
            points=points,
            location=location,
            metric_policy=metric_policy,
            policy=policy,
            key=f"{family}.{name}",
        )
        if finding is not None:
            findings.append(finding)

    # Step 2: fold each family's graded metrics into that family's score.
    # A failing metric only counts toward the penalty once its family
    # actually contributed — a metric whose own family's weights cancel
    # out to zero never reaches this node's score, so it should not cost
    # its points either.
    family_scores: list[tuple[str, float, float | None]] = []
    families: dict[str, float] = {}
    contributing_metrics = 0
    failing = 0
    for family, contributions in by_family.items():
        family_points = _weighted_mean(contributions, family=family)
        if family_points is not None:
            family_scores.append(
                (family, family_points, policy.family_weights.get(family))
            )
            families[family] = family_points
            contributing_metrics += len(contributions)
            failing += sum(
                1 for _, points, _ in contributions if points <= _FAILING_POINTS
            )

    # Step 3: fold family scores into this node's own — this is missing_family:
    # skip, since a family that graded nothing simply never enters `family_scores`
    # in the first place.
    score = _weighted_mean(family_scores, family=None)
    if score is None:
        return (
            graded,
            ScoreResult(
                level=level,
                score=None,
                grade=None,
                train_ready=None,
                n_contributing=0,
                families=families,
            ),
            findings,
        )

    # Step 4: apply the capped per-failure penalty, if the policy declares one.
    score = _apply_fail_penalty(score, failing, policy=policy)

    return (
        graded,
        ScoreResult(
            level=level,
            score=score,
            grade=grade_for(score, policy),
            train_ready=None,
            n_contributing=contributing_metrics,
            families=families,
        ),
        findings,
    )


def _graded_subjects(
    streams: Sequence[GradedStream], own_metrics: Mapping[str, MetricResult]
) -> Iterator[tuple[str, Level, _Subject, float, bool]]:
    """Walk every graded result in one episode, wherever it ran.

    Parameters
    ----------
    streams : Sequence[GradedStream]
        The episode's graded streams, unmapped ones included.
    own_metrics : Mapping[str, MetricResult]
        The episode's own regraded metrics.

    Yields
    ------
    tuple[str, Level, tuple[str or None, ...], float, bool]
        The metric's bare name, the level it ran at, the subject it ran on,
        its points, and whether it graded `warning` or `critical`.
    """

    for stream in streams:
        stream_subject = (stream.instance, stream.taxonomy_type, stream.source_field)
        for channel in stream.channels:
            for name, result in channel.metrics.items():
                if result.points is not None:
                    yield (
                        name,
                        Level.CHANNEL,
                        (*stream_subject, channel.channel.name),
                        result.points,
                        result.status in _FLAGGED,
                    )
        for name, result in stream.metrics.items():
            if result.points is not None:
                yield (
                    name,
                    Level.STREAM,
                    stream_subject,
                    result.points,
                    result.status in _FLAGGED,
                )
    for name, result in own_metrics.items():
        if result.points is not None:
            yield name, Level.EPISODE, (), result.points, result.status in _FLAGGED


def score_episode(
    streams: Sequence[GradedStream],
    own_metrics: Mapping[str, MetricResult],
    *,
    policy: Policy,
) -> ScoreResult:
    """Score one episode from its metrics, each counted at its worst subject.

    A metric that ran on several channels, streams or cameras counts once,
    at the points of the worst of them, so one failing channel among many
    moves its family as much as a failing single channel would.

    Parameters
    ----------
    streams : Sequence[GradedStream]
        The episode's graded streams, whose channel and stream metrics
        `score_metrics` already regraded.
    own_metrics : Mapping[str, MetricResult]
        The episode's own regraded metrics.
    policy : Policy
        The loaded grading policy.

    Returns
    -------
    ScoreResult
        The episode's score and family scores, with `metrics` holding every
        metric that graded in the episode, including those whose family did
        not score.

    Raises
    ------
    MixedWeights
        If a family's graded metrics, or the scoring families, mix a
        policy-decided weight with an undecided one.
    """

    # Step 1: every graded result in the episode, grouped by metric.
    by_metric: dict[str, list[tuple[Level, float, bool]]] = {}
    for name, level, _subject, points, flagged in _graded_subjects(
        streams, own_metrics
    ):
        by_metric.setdefault(name, []).append((level, points, flagged))

    # Step 2: each metric counts once, at its worst subject.
    metrics: dict[str, MetricRollup] = {}
    by_family: dict[str, list[tuple[str, float, float | None]]] = {}
    for name, graded in by_metric.items():
        # entry_for can't miss here: _resolve only sets points once
        # entry_for already found the entry.
        entry = policy.entry_for(name)
        assert entry is not None
        family, metric_policy = entry
        worst = min(points for _, points, _ in graded)
        metrics[f"{family}.{name}"] = MetricRollup(
            level=graded[0][0],
            points=worst,
            n_graded=len(graded),
            n_flagged=sum(1 for _, _, flagged in graded if flagged),
        )
        by_family.setdefault(family, []).append((name, worst, metric_policy.weight))

    # Step 3: a family scores only when one of its core metrics graded;
    # the rest of its graded metrics renormalise around that one.
    core: dict[str, set[str]] = {}
    for key, metric_policy in policy.metrics.items():
        if metric_policy.core:
            family, _, bare = key.partition(".")
            core.setdefault(family, set()).add(bare)

    family_scores: list[tuple[str, float, float | None]] = []
    families: dict[str, float] = {}
    contributing_metrics = 0
    failing = 0
    for family, contributions in by_family.items():
        family_core = core.get(family)
        if family_core and not any(name in family_core for name, _, _ in contributions):
            continue
        family_points = _weighted_mean(contributions, family=family)
        if family_points is None:
            continue
        family_scores.append((family, family_points, policy.family_weights.get(family)))
        families[family] = family_points
        contributing_metrics += len(contributions)
        failing += sum(1 for _, points, _ in contributions if points <= _FAILING_POINTS)

    metrics = dict(sorted(metrics.items()))

    # Step 4: the episode score is the family-weighted mean of its families.
    score = _weighted_mean(family_scores, family=None)
    if score is None:
        return ScoreResult(
            level=Level.EPISODE,
            score=None,
            grade=None,
            train_ready=None,
            n_contributing=0,
            families=families,
            metrics=metrics,
        )

    # Step 5: the penalty counts each failing metric once, however many
    # subjects failed it.
    score = _apply_fail_penalty(score, failing, policy=policy)

    return ScoreResult(
        level=Level.EPISODE,
        score=score,
        grade=grade_for(score, policy),
        train_ready=None,
        n_contributing=contributing_metrics,
        families=families,
        metrics=metrics,
    )


def metric_subjects(episode: GradedEpisode) -> list[MetricSubject]:
    """Every result one episode graded, keyed as the dataset's metric rollups count it.

    Parameters
    ----------
    episode : GradedEpisode
        A graded episode, carrying its own `score.metrics`.

    Returns
    -------
    list[MetricSubject]
        The metric as `family.metric`, the level it ran at, its subject,
        the episode's id standing for the subject at episode level,
        and whether it flagged.
    """

    # The family is read off the episode's own rollup, so this needs no policy.
    keys: dict[str, str] = {}
    for key in episode.score.metrics:
        _family, _dot, name = key.partition(".")
        keys[name] = key
    return [
        (keys[name], level, (episode.id,) if level == Level.EPISODE else subject, flag)
        for name, level, subject, _points, flag in _graded_subjects(
            episode.streams, episode.metrics
        )
    ]


def dataset_metric_rollups(
    episodes: Sequence[EpisodeSummary],
) -> dict[str, MetricRollup]:
    """Count, per metric, the distinct subjects it graded and flagged in a dataset.

    Parameters
    ----------
    episodes : Sequence[EpisodeSummary]
        Every graded episode's summary, each carrying its own `score.metrics`
        and `metric_subjects`.

    Returns
    -------
    dict[str, MetricRollup]
        Keyed `family.metric`. A channel, stream or camera counts once
        however many episodes graded or flagged it, and `n_episodes_flagged`
        counts the episodes where the metric flagged anything.
    """

    levels: dict[str, Level] = {}
    graded: dict[str, set[_Subject]] = {}
    flagged: dict[str, set[_Subject]] = {}
    episodes_flagged: dict[str, int] = {}

    for episode in episodes:
        for key, level, subject, is_flagged in episode.metric_subjects:
            levels.setdefault(key, level)
            graded.setdefault(key, set()).add(subject)
            if is_flagged:
                flagged.setdefault(key, set()).add(subject)
        for key, rollup_ in episode.score.metrics.items():
            if rollup_.n_flagged > 0:
                episodes_flagged[key] = episodes_flagged.get(key, 0) + 1

    return {
        key: MetricRollup(
            level=levels[key],
            points=None,
            n_graded=len(graded[key]),
            n_flagged=len(flagged.get(key, ())),
            n_episodes_flagged=episodes_flagged.get(key, 0),
        )
        for key in sorted(graded)
    }


def dataset_family_tails(
    episode_scores: Sequence[ScoreResult], *, policy: Policy
) -> dict[str, FamilyTail]:
    """Count, per family, the episodes that scored it below the policy's cutoff.

    Parameters
    ----------
    episode_scores : Sequence[ScoreResult]
        Every graded episode's score, the same ones the dataset mean averages.
    policy : Policy
        The loaded grading policy, carrying `low_episode_score`.

    Returns
    -------
    dict[str, FamilyTail]
        Keyed by family id, in id order. An episode that did not score a
        family adds nothing to its tail.
    """

    family_values: dict[str, list[float]] = {}
    for score in episode_scores:
        for family, value in score.families.items():
            family_values.setdefault(family, []).append(value)
    cutoff = policy.low_episode_score
    return {
        family: FamilyTail(
            below=cutoff,
            n_below=sum(value < cutoff for value in family_values[family]),
            n_scored=len(family_values[family]),
            lowest=min(family_values[family]),
        )
        for family in sorted(family_values)
    }


def rollup(
    level: Level, children: Sequence[ScoreResult], *, policy: Policy
) -> ScoreResult:
    """Combine one level's child ScoreResults into this level's own.

    The same function serves Channel to Stream and Episode to Dataset,
    since nothing decides a different weight between children at either
    step; each child with a score counts once. An episode's own score comes
    from `score_episode` instead.

    Parameters
    ----------
    level : Level
        The level this result attaches to — normally one step above every child's level.
        Exception: a Stream's `children` can include that stream's own
        `score_metrics` result alongside its channels', so one child may sit
        at `level` itself rather than one below it.
    children : Sequence[ScoreResult]
        The level below's results, exactly as `score_metrics`
        or a prior `rollup` call produced them.
    policy : Policy
        The loaded grading policy, carrying the letter minimums.

    Returns
    -------
    ScoreResult
        `score=None` when every child was itself `None` —
        nothing graded anywhere beneath this level.
    """

    family_values: dict[str, list[float]] = {}
    for child in children:
        for family, value in child.families.items():
            family_values.setdefault(family, []).append(value)
    families = {
        family: sum(values) / len(values) for family, values in family_values.items()
    }

    scores = [child.score for child in children if child.score is not None]
    if not scores:
        return ScoreResult(
            level=level,
            score=None,
            grade=None,
            train_ready=None,
            n_contributing=0,
            families=families,
        )
    score = sum(scores) / len(scores)

    return ScoreResult(
        level=level,
        score=score,
        grade=grade_for(score, policy),
        train_ready=None,
        n_contributing=len(scores),
        families=families,
    )
