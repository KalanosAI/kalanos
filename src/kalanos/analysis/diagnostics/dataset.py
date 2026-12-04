"""Dataset-level execution over explicitly comparable, named cohorts."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import hashlib
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

# Internal
from kalanos.analysis.diagnostics.common import (
    Unavailable,
    axis,
    numeric,
    result,
    select,
    validated,
)
from kalanos.analysis.models.coverage import Availability
from kalanos.analysis.models.diagnostics import CohortSpec, DiagnosticResult
from kalanos.analysis.models.domain import Episode


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

# Query rows and pool rows compared at once in action divergence,
# which bounds each distance matrix at 16M floats.
QUERY_CHUNK = 1024
POOL_CHUNK = 16384


# ░█▀▀░█░░░█▀█░█▀▀░█▀▀░█▀▀░█▀▀
# ░█░░░█░░░█▀█░▀▀█░▀▀█░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░▀▀▀░▀▀▀░▀▀▀


@dataclass(frozen=True)
class CohortInput:
    """What one listed episode contributes to a cohort, held without the episode."""

    rows: list[int] | None
    valid: list[bool]
    total_rows: int
    finite_rows: int
    excluded: dict[str, Any] | None
    item: dict[str, Any] | None


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def cohort_input(episode: Episode, spec: CohortSpec) -> CohortInput:
    """Take the normalized feature rows a cohort compares from one listed episode.

    Parameters
    ----------
    episode : Episode
        An episode the cohort lists.
    spec : CohortSpec
        The cohort.

    Returns
    -------
    CohortInput
        The episode's rows, their validity and, when any row is finite,
        the values the cohort's summaries and comparisons read.

    Raises
    ------
    Unavailable
        If numpy is missing, the episode's declared task differs from the cohort's,
        its features or actions are not comparable,
        or its actions do not share the features' source grid.
    """

    try:
        import numpy as np
    except ImportError as exc:
        raise Unavailable("dataset diagnostics require kalanos[numeric]") from exc
    identifier = episode.id
    if episode.tasks is not None and spec.task not in episode.tasks:
        raise Unavailable(f"cohort task does not match declared task of {identifier}")
    vectors, natives, reference_times, reference_rows = [], [], None, None
    first_stream = None
    for feature in spec.features:
        stream, channel = select(episode, feature.channel)
        b = validated(
            channel, ["identity", "quantity", "unit", "representation"], "cohort"
        )
        if b.unit != feature.unit or b.representation.value != "continuous":
            raise Unavailable(
                "cohort requires matching native units and continuous representations"
            )
        rows, positions, times = axis(stream)
        if reference_times is not None and (
            reference_times != times
            or reference_rows != rows
            or stream is not first_stream
        ):
            raise Unavailable(
                "cohort features must share one resolved stream and source grid"
            )
        first_stream = stream
        reference_times, reference_rows = times, rows
        values = numeric(stream, channel, positions)
        natives.append([v if v is not None else float("nan") for v in values])
        vectors.append(
            [
                (v - feature.lower) / (feature.upper - feature.lower)
                if v is not None
                else float("nan")
                for v in values
            ]
        )
    actions = []
    for action in spec.actions:
        stream, channel = select(episode, action.channel)
        b = validated(
            channel, ["identity", "quantity", "unit", "representation"], "cohort"
        )
        if b.unit != action.unit or b.representation.value != "continuous":
            raise Unavailable(
                "cohort requires matching native units and continuous representations"
            )
        rows, positions, times = axis(stream)
        if rows != reference_rows or times != reference_times:
            raise Unavailable("cohort actions must share the features' source grid")
        values = numeric(stream, channel, positions)
        natives.append([v if v is not None else float("nan") for v in values])
        actions.append(
            [
                (v - action.lower) / (action.upper - action.lower)
                if v is not None
                else float("nan")
                for v in values
            ]
        )
    x = np.array(vectors, dtype=float).T
    u = (
        np.array(actions, dtype=float).T
        if actions
        else np.empty((len(x), 0), dtype=float)
    )
    native = np.array(natives, dtype=float)
    valid = np.isfinite(x).all(axis=1)
    excluded = (
        None
        if valid.all()
        else {
            "episode_id": identifier,
            "reason": "nonfinite rows; excluded from trajectory comparisons",
            "invalid_rows": int((~valid).sum()),
        }
    )
    item = None
    if valid.any():
        t = np.array(reference_times)
        trajectory = None
        if valid.all():
            trajectory = np.stack(
                [
                    np.interp(
                        np.linspace(0, 1, spec.trajectory_points), t / t[-1], x[:, i]
                    )
                    for i in range(x.shape[1])
                ],
                axis=1,
            )
        digest = (
            hashlib.sha256(
                json.dumps(
                    [reference_times, x.tolist()],
                    allow_nan=False,
                    separators=(",", ":"),
                ).encode()
            ).hexdigest()
            if valid.all()
            else None
        )
        finite_native = np.isfinite(native)
        item = {
            "id": identifier,
            "x": x[valid],
            "trajectory": trajectory,
            "duration": float(t[-1]),
            "digest": digest,
            "times": t[valid],
            "rows": np.array(reference_rows)[valid],
            "actions": u[valid],
            "native_min": [
                float(np.min(row[keep])) if keep.any() else None
                for row, keep in zip(native, finite_native, strict=True)
            ],
            "native_max": [
                float(np.max(row[keep])) if keep.any() else None
                for row, keep in zip(native, finite_native, strict=True)
            ],
        }
    return CohortInput(
        rows=reference_rows,
        valid=valid.tolist(),
        total_rows=len(x),
        finite_rows=int(valid.sum()),
        excluded=excluded,
        item=item,
    )


def cohort_inputs(
    episodes: Sequence[Episode], spec: CohortSpec
) -> dict[str, CohortInput | BaseException]:
    """Take each listed episode's cohort input, or the error taking it raised.

    Parameters
    ----------
    episodes : Sequence[Episode]
        Episodes, listed by the cohort or not.
    spec : CohortSpec
        The cohort.

    Returns
    -------
    dict[str, CohortInput or BaseException]
        By episode id, for the episodes the cohort lists.
    """

    return {
        episode.id: stored_cohort_input(episode, spec)
        for episode in episodes
        if episode.id in spec.episode_ids
    }


def stored_cohort_input(
    episode: Episode, spec: CohortSpec
) -> CohortInput | BaseException:
    """Take one episode's cohort input, keeping an error to raise when the cohort runs.

    Parameters
    ----------
    episode : Episode
        An episode the cohort lists.
    spec : CohortSpec
        The cohort.

    Returns
    -------
    CohortInput or BaseException
        The input, or the exception `cohort_input` raised.
    """

    try:
        return cohort_input(episode, spec)
    except Exception as exc:
        # A traceback holds the frames that read the episode, keeping it alive,
        # and every exception the error was chained from carries its own.
        pending: list[BaseException | None] = [exc]
        seen: set[int] = set()
        while pending:
            link = pending.pop()
            if link is None or id(link) in seen:
                continue
            seen.add(id(link))
            link.__traceback__ = None
            pending += [link.__cause__, link.__context__]
        return exc


def cohort(
    episodes: Sequence[Episode], spec: CohortSpec, decisions: Mapping[str, str]
) -> DiagnosticResult:
    """Measure a cohort over its listed episodes.

    Parameters
    ----------
    episodes : Sequence[Episode]
        Episodes, listed by the cohort or not.
    spec : CohortSpec
        The cohort.
    decisions : Mapping[str, str]
        Each episode's eligibility status, by id.

    Returns
    -------
    DiagnosticResult
        The result `cohort_of` gives over the listed episodes' inputs.
    """

    return cohort_of(cohort_inputs(episodes, spec), spec, decisions)


def cohort_of(
    inputs: Mapping[str, CohortInput | BaseException],
    spec: CohortSpec,
    decisions: Mapping[str, str],
) -> DiagnosticResult:
    """Measure occupancy, dimension, trajectory repetition and labelled phase balance.

    No inferred task labels, fitted transition model
    or universal good/bad threshold is used.
    Raw finite observations and passing-only summaries remain separate;
    passing alone does not establish a representative training set.

    Parameters
    ----------
    inputs : Mapping[str, CohortInput or BaseException]
        Each listed episode's input, or the error taking it raised, by episode id.
    spec : CohortSpec
        The cohort.
    decisions : Mapping[str, str]
        Each episode's eligibility status, by id.

    Returns
    -------
    DiagnosticResult
        The cohort's measurements.

    Raises
    ------
    Unavailable
        If numpy is missing, a listed episode is absent,
        the first listed episode with a stored error raised it,
        or no listed episode has a finite row.
    """

    try:
        import numpy as np
    except ImportError as exc:
        raise Unavailable("dataset diagnostics require kalanos[numeric]") from exc
    missing = sorted(set(spec.episode_ids) - inputs.keys())
    if missing:
        raise Unavailable("cohort episodes absent: " + ", ".join(missing))
    items, excluded, total_rows, finite_rows, raw_rows = [], [], 0, 0, {}
    for identifier in spec.episode_ids:
        taken = inputs[identifier]
        if isinstance(taken, BaseException):
            raise taken
        total_rows += taken.total_rows
        finite_rows += taken.finite_rows
        raw_rows[identifier] = (taken.rows, taken.valid)
        if taken.excluded is not None:
            excluded.append(taken.excluded)
        if taken.item is not None:
            items.append(taken.item)
    if not items:
        raise Unavailable("cohort has no finite observations")

    def summarize(selected):
        """Describe a named subset using fixed normalization and histogram edges."""
        if not selected:
            return {
                "episodes": 0,
                "samples": 0,
                "effective_dimensionality": None,
                "features": [],
            }
        values = np.concatenate([item["x"] for item in selected])
        features = []
        for column in values.T:
            hist, _ = np.histogram(column, bins=np.linspace(0, 1, spec.bins + 1))
            probabilities = hist[hist > 0] / max(1, hist.sum())
            features.append(
                {
                    "bin_counts": hist.tolist(),
                    "outside_range": int(np.sum((column < 0) | (column > 1))),
                    "occupied_bins": int(np.sum(hist > 0)),
                    "entropy_nats": float(
                        -np.sum(probabilities * np.log(probabilities))
                    ),
                    "constant": bool(np.ptp(column) == 0),
                }
            )
        eig = (
            np.linalg.eigvalsh(np.atleast_2d(np.cov(values, rowvar=False)))
            if len(values) > 1
            else np.array([0.0])
        )
        eig = np.maximum(eig, 0)
        dimension = (
            float(eig.sum() ** 2 / (eig * eig).sum()) if (eig * eig).sum() > 0 else None
        )
        return {
            "episodes": len(selected),
            "samples": len(values),
            "effective_dimensionality": dimension,
            "features": features,
        }

    similar, exact, comparisons, total_pairs = [], [], 0, 0
    trajectories = [i for i in items if i["trajectory"] is not None]
    for a, left in enumerate(trajectories):
        for right in trajectories[a + 1 :]:
            total_pairs += 1
            if comparisons >= spec.max_pair_comparisons:
                continue
            comparisons += 1
            ids = [left["id"], right["id"]]
            if left["digest"] == right["digest"]:
                exact.append(ids)
            duration_difference = abs(left["duration"] - right["duration"]) / max(
                left["duration"], right["duration"]
            )
            distance = float(
                np.sqrt(np.mean((left["trajectory"] - right["trajectory"]) ** 2))
            )
            if (
                distance <= spec.similarity_rmse
                and duration_difference <= spec.duration_tolerance_fraction
            ):
                similar.append(
                    {
                        "episodes": ids,
                        "normalized_rmse": distance,
                        "relative_duration_difference": duration_difference,
                    }
                )
    features = np.stack([np.mean(item["x"], axis=0) for item in items])
    distances = (
        robust_distances(features)
        if len(items) >= spec.min_peer_episodes
        else [None] * len(items)
    )
    outliers = [
        {"episode_id": item["id"], "robust_mean_distance": distance}
        for item, distance in zip(items, distances, strict=True)
    ]
    uncertainty = {
        "status": "unavailable",
        "reason": "independent session identities not established",
    }
    if spec.independent_sessions and spec.sessions:
        names = sorted(set(spec.sessions.values()))
        groups = [
            np.mean(
                [
                    features[i]
                    for i, item in enumerate(items)
                    if spec.sessions[item["id"]] == name
                ],
                axis=0,
            )
            for name in names
            if any(spec.sessions[item["id"]] == name for item in items)
        ]
        if len(groups) >= 3:
            group_means = np.stack(groups)
            rng = np.random.default_rng(spec.bootstrap_seed)
            draws = np.stack(
                [
                    group_means[rng.integers(0, len(groups), len(groups))].mean(axis=0)
                    for _ in range(spec.bootstrap_resamples)
                ]
            )
            uncertainty = {
                "status": "computed",
                "method": "session_mean_percentile_bootstrap_v1",
                "session_count": len(groups),
                "resamples": spec.bootstrap_resamples,
                "seed": spec.bootstrap_seed,
                "normalized_mean": group_means.mean(axis=0).tolist(),
                "interval_95_percentile": np.quantile(
                    draws, [0.025, 0.975], axis=0
                ).T.tolist(),
                "interpretation": (
                    "declared independent sessions, equal session weight; "
                    "descriptive approximate intervals, not detector calibration"
                ),
            }
        else:
            uncertainty["reason"] = "fewer than three sessions with finite observations"
    phases = Counter()
    labelled = 0
    for label in spec.phase_labels:
        rows, valid = raw_rows[label.episode_id]
        addressed = [
            i for i, row in enumerate(rows) if label.start <= row < label.end_exclusive
        ]
        if len(addressed) != label.end_exclusive - label.start:
            raise Unavailable("phase label contains absent source rows")
        count = sum(valid[i] for i in addressed)
        labelled += count
        phases[label.phase] += count
    measured = result(
        "cohort",
        spec,
        measurements={
            "raw_finite": summarize(items),
            "passing_episodes_only": summarize(
                [i for i in items if decisions.get(i["id"]) == "pass"]
            ),
            "total_source_rows": total_rows,
            "finite_source_rows": finite_rows,
            "exact_feature_trajectory_duplicates": exact,
            "similar_trajectories": similar,
            "cohort_outliers": outliers,
            "peer_comparison": peer_comparison(items, distances, spec),
            "uncertainty": uncertainty,
            "pair_comparisons": comparisons,
            "unexamined_pairs": total_pairs - comparisons,
            "phase_balance": {
                "labelled_samples": labelled,
                "unlabelled_finite_samples": finite_rows - labelled,
                "fractions_of_labelled": {k: v / labelled for k, v in phases.items()}
                if labelled
                else None,
            },
        },
        evidence={
            "specification": spec.model_dump(),
            "excluded_trajectories": excluded,
            "trajectory_digest_scope": (
                "selected normalized feature values and relative "
                "timestamps, not source bytes"
            ),
            "phase_index_space": "source rows of the cohort feature stream",
            "interpretation": (
                "similarity is not semantic equivalence; rare behavior "
                "and constrained tasks are not defects; no automatic "
                "deletion"
            ),
        },
    )

    if total_pairs > comparisons:
        measured.availability = Availability.SKIPPED
        measured.reason = (
            "pair-comparison budget reached; partial descriptive results retained"
        )
    return measured


def robust_distances(means: Any) -> list[float | None]:
    """Measure each episode's mean against the cohort median in MADs.

    Parameters
    ----------
    means : numpy.ndarray
        One row of normalized feature means per episode.

    Returns
    -------
    list[float or None]
        The root mean square of the per-feature deviations, one per episode,
        or None for every episode when no feature varies across the cohort.
    """

    import numpy as np

    med = np.median(means, axis=0)
    mad = np.median(np.abs(means - med), axis=0)
    usable = mad > 0
    if not usable.any():
        return [None] * len(means)
    return [
        float(np.sqrt(np.mean(((row[usable] - med[usable]) / mad[usable]) ** 2)))
        for row in means
    ]


def peer_comparison(
    items: Sequence[dict[str, Any]],
    distances: Sequence[float | None],
    spec: CohortSpec,
) -> dict[str, Any]:
    """Describe how unusual each episode is against its same-cohort peers.

    Three measures, each report-only: an outlier rank by robust mean distance,
    the feature and action bounds an episode alone extends,
    and how far its actions diverge from its peers' at similar feature states.
    Unusual is something to inspect, not a defect.
    A measure that cannot run carries a reason in place of its value.

    Parameters
    ----------
    items : Sequence[dict[str, Any]]
        The cohort inputs' items, one per episode with a finite row.
    distances : Sequence[float or None]
        Each item's robust mean distance, in median absolute deviations.
    spec : CohortSpec
        The cohort.

    Returns
    -------
    dict[str, Any]
        The availability, its reason, the cohort size and one entry per episode,
        most unusual first.
    """

    n = len(items)
    if n < spec.min_peer_episodes:
        return {
            "availability": "unavailable",
            "reason": (
                f"cohort has {n} episodes with finite rows; "
                f"peer comparison needs at least {spec.min_peer_episodes}"
            ),
            "cohort_size": n,
            "episodes": [],
        }
    ranked = sorted(
        (i for i in range(n) if distances[i] is not None),
        key=lambda i: (-cast(float, distances[i]), items[i]["id"]),
    )
    ranks = {i: rank for rank, i in enumerate(ranked, start=1)}
    order = ranked + sorted(
        (i for i in range(n) if i not in ranks), key=lambda i: items[i]["id"]
    )
    bounds = extended_bounds(items, spec)
    divergence = action_divergence(items, spec)
    return {
        "availability": "computed",
        "reason": None,
        "cohort_size": n,
        "episodes": [
            {
                "episode_id": items[i]["id"],
                "outlier_rank": ranks.get(i),
                "robust_mean_distance": {
                    "value": distances[i],
                    "unit": "MAD",
                    "reason": None
                    if distances[i] is not None
                    else "no feature varies across the cohort",
                },
                "normalization_dimensions_affected": {
                    "value": len({d for d, _ in bounds[i]}),
                    "unit": "dimensions",
                    "dimensions": [entry for _, entry in bounds[i]],
                },
                "action_divergence": divergence[i],
            }
            for i in order
        ],
    }


def extended_bounds(
    items: Sequence[dict[str, Any]], spec: CohortSpec
) -> list[list[tuple[int, dict[str, Any]]]]:
    """Find the feature and action bounds each episode alone extends.

    An episode extends a lower bound when its minimum is strictly below
    every other episode's minimum, and an upper bound likewise with maxima,
    so a tie with a peer extends nothing.

    Parameters
    ----------
    items : Sequence[dict[str, Any]]
        The cohort inputs' items.
    spec : CohortSpec
        The cohort, whose features then actions name the dimensions.

    Returns
    -------
    list[list[tuple[int, dict[str, Any]]]]
        Per item, one entry per extended bound, in native units,
        each with the position of its dimension among features then actions.
    """

    declared = [*spec.features, *spec.actions]
    found: list[list[tuple[int, dict[str, Any]]]] = [[] for _ in items]
    for d, feature in enumerate(declared):
        selector = feature.channel
        name = selector.feature + (
            f"[{selector.index}]" if selector.index is not None else ""
        )
        if selector.instance is not None:
            name += f" ({selector.instance})"
        for side, key, beyond in (
            ("lower", "native_min", lambda v, bound: v < bound),
            ("upper", "native_max", lambda v, bound: v > bound),
        ):
            values = [item[key][d] for item in items]
            for i, value in enumerate(values):
                peers = [v for j, v in enumerate(values) if j != i and v is not None]
                if value is None or not peers:
                    continue
                bound = min(peers) if side == "lower" else max(peers)
                if beyond(value, bound):
                    found[i].append(
                        (
                            d,
                            {
                                "channel": name,
                                "side": side,
                                "value": value,
                                "peers_bound": bound,
                                "unit": feature.unit,
                            },
                        )
                    )
    return found


def earliest_smallest(d: Any, k: int) -> Any:
    """Pick each row's k smallest columns, the earliest first among equal values.

    Parameters
    ----------
    d : numpy.ndarray
        Distances, one row per query.
    k : int
        How many columns to keep per row.

    Returns
    -------
    numpy.ndarray
        Per row, the kept column positions in ascending order,
        or every column when a row has at most k.
    """

    import numpy as np

    if d.shape[1] <= k:
        return np.broadcast_to(np.arange(d.shape[1]), d.shape).copy()
    kth = np.partition(d, k - 1, axis=1)[:, k - 1 : k]
    below = d < kth
    tied = d == kth
    room = k - below.sum(axis=1, keepdims=True)
    keep = below | (tied & (np.cumsum(tied, axis=1, dtype=np.int32) <= room))
    return np.nonzero(keep)[1].reshape(len(d), k)


def action_divergence(
    items: Sequence[dict[str, Any]], spec: CohortSpec
) -> list[dict[str, Any]]:
    """Compare each episode's actions with its nearest peers' at similar states.

    For each strided row of an episode, the nearest peer rows
    by Euclidean distance on normalized features give an expected action;
    the row's divergence is the root mean square difference from it,
    in fractions of the declared action ranges.
    The evidence window is the longest run of an episode's rows
    above the 95th percentile of every row's divergence in the cohort.

    Parameters
    ----------
    items : Sequence[dict[str, Any]]
        The cohort inputs' items.
    spec : CohortSpec
        The cohort.

    Returns
    -------
    list[dict[str, Any]]
        Per item, the mean divergence or the reason it is unavailable,
        and the evidence window.
    """

    import numpy as np

    def unavailable(reason: str) -> dict[str, Any]:
        """Describe a divergence that cannot be computed."""

        return {
            "value": None,
            "unit": "range fraction",
            "reason": reason,
            "window": None,
        }

    if not spec.actions:
        return [unavailable("cohort declares no action features") for _ in items]

    # Step 1: take each episode's strided rows with every action finite.
    picked = []
    for item in items:
        usable = np.flatnonzero(np.isfinite(item["actions"]).all(axis=1))
        if len(usable):
            k = min(len(usable), spec.divergence_rows)
            usable = usable[
                np.unique(np.linspace(0, len(usable) - 1, k).round().astype(int))
            ]
        picked.append(usable)
    # The pool runs in episode id then source row order, and ties between
    # equally near rows go to the earliest, so the listed order of the cohort's
    # episodes cannot change a value.
    by_id = sorted(range(len(items)), key=lambda i: items[i]["id"])
    pool_x = np.concatenate([items[i]["x"][picked[i]] for i in by_id])
    pool_a = np.concatenate([items[i]["actions"][picked[i]] for i in by_id])
    owner = np.concatenate([np.full(len(picked[i]), i) for i in by_id])
    neighbors = spec.divergence_neighbors

    # Step 2: per row, the mean action of its nearest peer rows.
    per_row: list[Any] = []
    for i, (item, p) in enumerate(zip(items, picked, strict=True)):
        if not len(p) or int((owner != i).sum()) < neighbors:
            per_row.append(None)
            continue
        query = item["x"][p]
        expected = np.empty((len(query), pool_a.shape[1]))
        for start in range(0, len(query), QUERY_CHUNK):
            block = query[start : start + QUERY_CHUNK]
            best_d = np.empty((len(block), 0))
            best_j = np.empty((len(block), 0), dtype=np.int64)
            for pool_start in range(0, len(pool_x), POOL_CHUNK):
                stop = pool_start + POOL_CHUNK
                pool = pool_x[pool_start:stop]
                # Squared distances in place, without a rows x rows x features array.
                d = block @ pool.T
                d *= -2
                d += (block**2).sum(1)[:, None]
                d += (pool**2).sum(1)[None, :]
                np.maximum(d, 0, out=d)
                d[:, owner[pool_start:stop] == i] = np.inf
                kept = earliest_smallest(d, neighbors)
                # Earlier chunks hold earlier pool rows, so the merged columns
                # stay in pool order for the tie rule.
                merged_d = np.concatenate(
                    [best_d, np.take_along_axis(d, kept, axis=1)], axis=1
                )
                merged_j = np.concatenate([best_j, kept + pool_start], axis=1)
                del d
                kept = earliest_smallest(merged_d, neighbors)
                best_d = np.take_along_axis(merged_d, kept, axis=1)
                best_j = np.take_along_axis(merged_j, kept, axis=1)
            expected[start : start + len(block)] = pool_a[best_j].mean(axis=1)
        actual = item["actions"][p]
        per_row.append(np.sqrt(np.mean((actual - expected) ** 2, axis=1)))

    # Step 3: the cohort-wide threshold and each episode's longest run above it.
    computed = [r for r in per_row if r is not None]
    threshold = float(np.percentile(np.concatenate(computed), 95)) if computed else None
    found = []
    for item, p, rows in zip(items, picked, per_row, strict=True):
        if rows is None:
            found.append(
                unavailable(
                    "no rows with finite actions"
                    if not len(p)
                    else f"fewer than {neighbors} peer rows with finite actions"
                )
            )
            continue
        window = None
        run_start, best = None, (0, None, None)
        for j, above in enumerate([*(rows > threshold), False]):
            if above and run_start is None:
                run_start = j
            elif not above and run_start is not None:
                if j - run_start > best[0]:
                    best = (j - run_start, run_start, j - 1)
                run_start = None
        if best[1] is not None:
            first, last = p[best[1]], p[best[2]]
            window = {
                "start_s": float(item["times"][first]),
                "end_s": float(item["times"][last]),
                "source_rows": [int(item["rows"][first]), int(item["rows"][last])],
            }
        found.append(
            {
                "value": float(np.mean(rows)),
                "unit": "range fraction",
                "reason": None,
                "window": window,
            }
        )
    return found


def run_dataset_diagnostics(
    inputs: Mapping[str, Mapping[str, CohortInput | BaseException]],
    specs: Sequence[CohortSpec],
    decisions: Mapping[str, str],
    execute: Callable[
        [str, CohortSpec, Episode | None, Callable[[], DiagnosticResult]],
        DiagnosticResult,
    ],
) -> list[DiagnosticResult]:
    """Execute dataset-level checks independently of the episode score rollup.

    Parameters
    ----------
    inputs : Mapping[str, Mapping[str, CohortInput or BaseException]]
        Each cohort's stored inputs, by cohort id, then by episode id.
    specs : Sequence[CohortSpec]
        The cohorts.
    decisions : Mapping[str, str]
        Each episode's eligibility status, by id.
    execute : Callable
        Runs one diagnostic, recording an error or an unavailable reason as a result.

    Returns
    -------
    list[DiagnosticResult]
        One result per cohort, in `specs` order.
    """

    return [
        execute(
            "cohort",
            spec,
            None,
            lambda spec=spec: cohort_of(inputs.get(spec.id, {}), spec, decisions),
        )
        for spec in specs
    ]
