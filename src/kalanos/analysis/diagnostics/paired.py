"""Default command tracking for action channels paired with same-named state.

Streams with identical timestamps are compared row for row.
Streams on one declared clock domain are compared by nearest time.
Any other pair is unavailable.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import math
from collections import defaultdict
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast

# External
import polars as pl

# Internal
from kalanos.analysis.diagnostics.common import Unavailable, result
from kalanos.analysis.localization import support_for
from kalanos.analysis.models.binding import ActuatorKind, CommandSemantics, Quantity
from kalanos.analysis.models.coverage import Availability
from kalanos.analysis.models.diagnostics import (
    DiagnosticResult,
    DiagnosticReviewPolicy,
)
from kalanos.analysis.models.domain import Channel, Episode, FramePayload, Stream


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀


ID_PREFIX = "paired:"
MAX_SAMPLES = 200
FORMULA = (
    "mean |action - state| over rows where both are finite, same source row, no lag"
)
FORMULA_NEAREST = (
    "mean |action - state| over action samples, each with the state sample nearest"
    " in time within one state sample interval, no lag"
)
PAIRING = "same channel name in the same source table"
INTERPRETATION = (
    "tracking discrepancy candidate; contact and controller dynamics are not inferred"
)

# An action declared as one of these is not an absolute position target,
# so comparing it with a position reading would report a meaningless error.
_RELATIVE_COMMANDS = {CommandSemantics.DELTA, CommandSemantics.RATE}
_NON_POSITION = {
    Quantity.VELOCITY,
    Quantity.ACCELERATION,
    Quantity.EFFORT,
    Quantity.CURRENT,
}


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _name(channel: Channel) -> str:
    """The channel's display name, as its binding resolved it or as the source had it.

    Parameters
    ----------
    channel : Channel
        The channel to name.

    Returns
    -------
    str
        The name pairing matches on.
    """

    if channel.binding is not None and channel.binding.name:
        return channel.binding.name
    return channel.name


def _identifier(stream: Stream, channel: Channel) -> str:
    """The stable result id of one action channel, e.g. `paired:action[6]`.

    Parameters
    ----------
    stream : Stream
        The action stream.
    channel : Channel
        The action channel.

    Returns
    -------
    str
        The result id.
    """

    feature = stream.source_field or stream.taxonomy_type
    index = channel.source_index if channel.source_index is not None else channel.name
    return f"{ID_PREFIX}{feature}[{index}]"


def _column(stream: Stream, channel: Channel) -> pl.DataFrame:
    """Read one channel as a frame of source rows and float values.

    Parameters
    ----------
    stream : Stream
        The stream holding the channel.
    channel : Channel
        The channel to read.

    Returns
    -------
    pl.DataFrame
        Columns `row` (source row id) and `value` (Float64), in payload order.

    Raises
    ------
    Unavailable
        If the payload is not eager, the channel is not numeric,
        or the stream's source row order is unknown.
    """

    if not isinstance(stream.payload, FramePayload):
        raise Unavailable("one numeric channel with an eager payload is required")
    values = stream.payload.frame[channel.name]
    if not values.dtype.is_numeric():
        raise Unavailable("channel is not numeric")
    order = stream.source_order
    if not order.preserved and order.original_index is None:
        raise Unavailable("source row order is unavailable")
    rows = (
        pl.Series(order.original_index, dtype=pl.Int64)
        if order.original_index is not None
        else pl.int_range(values.len(), dtype=pl.Int64, eager=True)
    )
    return pl.DataFrame({"row": rows, "value": values.cast(pl.Float64)})


def _nearest_join(
    action: tuple[Stream, Channel], state: tuple[Stream, Channel]
) -> tuple[pl.DataFrame, int, float]:
    """Join each action sample to the state sample nearest in time.

    Parameters
    ----------
    action : tuple[Stream, Channel]
        The action stream and channel.
    state : tuple[Stream, Channel]
        The position state stream and channel, on the action's clock domain.

    Returns
    -------
    tuple[pl.DataFrame, int, float]
        Columns `row` (the action's source row), `value` and `value_state`,
        one row per action sample with a finite state sample within the tolerance;
        the number of action samples; and the tolerance in seconds,
        one median state sample interval.

    Raises
    ------
    Unavailable
        If either channel cannot be read,
        or the state has fewer than two distinct sample times.
    """

    def timed(stream: Stream, channel: Channel) -> pl.DataFrame:
        frame = _column(stream, channel).with_columns(
            time=stream.timestamps.cast(pl.Float64)
        )
        # `join_asof` needs both sides sorted on the key.
        return frame.sort("time")

    commanded = timed(*action)
    measured = timed(*state)
    steps = measured["time"].diff().filter(measured["time"].diff() > 0)
    if steps.is_empty():
        raise Unavailable("state has fewer than two distinct sample times")
    tolerance = float(cast(float, steps.median()))
    # A missing reading must not hide a finite one within the tolerance,
    # so the tolerance comes from every sample and the join from the finite ones.
    joined = commanded.join_asof(
        measured.filter(pl.col("value").is_finite()).select(
            "time", pl.col("value").alias("value_state")
        ),
        on="time",
        strategy="nearest",
        tolerance=tolerance,
    ).drop_nulls("value_state")
    return joined.select("row", "value", "value_state"), commanded.height, tolerance


def _runs(flags: list[bool]) -> list[tuple[int, int]]:
    """Group consecutive set positions into half-open ranges.

    Parameters
    ----------
    flags : list[bool]
        One flag per position.

    Returns
    -------
    list[tuple[int, int]]
        `(start, end_exclusive)` for each run of set flags.
    """

    ranges: list[tuple[int, int]] = []
    start = None
    for i, flag in enumerate([*flags, False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            ranges.append((start, i))
            start = None
    return ranges


def _not_computed(
    identifier: str,
    episode: Episode,
    subject: dict[str, Any],
    availability: Availability,
    reason: str,
) -> DiagnosticResult:
    """A paired result that measured nothing, with the reason why.

    Parameters
    ----------
    identifier : str
        The result id.
    episode : Episode
        The episode it belongs to.
    subject : dict[str, Any]
        The action channel's address.
    availability : Availability
        `SKIPPED` when no pair could be formed,
        `UNAVAILABLE` when its values could not be read.
    reason : str
        Why nothing was measured.

    Returns
    -------
    DiagnosticResult
        The result.
    """

    return DiagnosticResult(
        id=identifier,
        kind="tracking",
        episode_id=episode.id,
        subject=subject,
        availability=availability,
        reason=reason,
    )


def _correlation(joined: pl.DataFrame) -> float | None:
    """Correlate the commanded and measured values of one pair.

    Parameters
    ----------
    joined : pl.DataFrame
        Finite `value` and `value_state` columns, one row per matched sample.

    Returns
    -------
    float or None
        The Pearson correlation, or `None` when either side never changes.
    """

    # Rounding can give a constant a non-zero variance, and so a meaningless ratio.
    if min(joined["value"].n_unique(), joined["value_state"].n_unique()) < 2:
        return None
    correlation = joined.select(pl.corr("value", "value_state")).item()
    if correlation is None or not math.isfinite(correlation):
        return None
    return float(correlation)


def _measure(
    identifier: str,
    episode: Episode,
    subject: dict[str, Any],
    action: tuple[Stream, Channel],
    state: tuple[Stream, Channel],
    threshold: float | None,
    min_gripper_correlation: float | None,
) -> DiagnosticResult:
    """Compare one action channel with its paired state channel.

    Identical timestamps join by source row.
    Different timestamps on one clock domain join by nearest time,
    within one state sample interval.

    Parameters
    ----------
    identifier : str
        The result id.
    episode : Episode
        The episode both channels belong to.
    subject : dict[str, Any]
        The pair's address.
    action : tuple[Stream, Channel]
        The action stream and channel.
    state : tuple[Stream, Channel]
        The position state stream and channel.
    threshold : float or None
        The review threshold on the mean absolute error; `None` reports only.
    min_gripper_correlation : float or None
        A gripper over the threshold is not reviewed when its command and state
        correlate at least this well; `None` judges it by its error alone.

    Returns
    -------
    DiagnosticResult
        The computed result, or an unavailable one when no row has both values finite.

    Raises
    ------
    Unavailable
        If either channel cannot be read as numeric values in source row order,
        or the streams have different timestamps and no shared clock domain.
    """

    action_stream, state_stream = action[0], state[0]
    alignment: dict[str, Any] = {}
    if action_stream.timestamps.equals(state_stream.timestamps, check_names=False):
        commanded = _column(*action)
        paired = commanded.join(_column(*state), on="row", how="inner", suffix="_state")
        action_samples = commanded.height
    else:
        action_clock, state_clock = action_stream.clock_info, state_stream.clock_info
        if (
            action_clock is None
            or state_clock is None
            or not action_clock.domain
            or action_clock.domain != state_clock.domain
        ):
            raise Unavailable(
                "action and state have different timestamps and no shared clock domain"
            )
        paired, action_samples, tolerance = _nearest_join(action, state)
        alignment = {
            "formula": FORMULA_NEAREST,
            "alignment": "nearest_time",
            "tolerance_s": tolerance,
        }
    joined = (
        paired.filter(pl.col("value").is_finite() & pl.col("value_state").is_finite())
        .sort("row")
        .with_columns((pl.col("value") - pl.col("value_state")).alias("error"))
        .with_columns(pl.col("error").abs().alias("abs_error"))
    )
    matched = joined.height
    if not matched:
        return _not_computed(
            identifier,
            episode,
            subject,
            Availability.UNAVAILABLE,
            "no row has both values finite",
        )
    stats = joined.select(
        pl.col("abs_error").mean().alias("mean"),
        pl.col("abs_error").quantile(0.95, interpolation="linear").alias("p95"),
        pl.col("abs_error").max().alias("max"),
        pl.col("error").mean().alias("signed"),
    ).row(0, named=True)
    mean = float(stats["mean"])
    correlation = _correlation(joined)
    state_binding = state[1].binding
    gripper = (
        state_binding is not None and state_binding.actuator == ActuatorKind.GRIPPER
    )
    # Contact or calibration can hold a working gripper off its command,
    # so its error alone does not tell it from one that ignores the command.
    follows = (
        gripper
        and min_gripper_correlation is not None
        and correlation is not None
        and correlation >= min_gripper_correlation
    )
    review = threshold is not None and mean > threshold and not follows
    stride = max(1, math.ceil(matched / MAX_SAMPLES))
    samples = [
        {
            "source_row": row,
            "expected_response": expected,
            "observed_response": observed,
            "error": error,
        }
        for row, expected, observed, error in joined.gather_every(stride)
        .select("row", "value", "value_state", "error")
        .iter_rows()
    ]
    support = None
    if review:
        rows = joined["row"].to_list()
        over = (joined["abs_error"] > threshold).to_list()
        support = support_for(rows, _runs(over))
    return result(
        "tracking",
        SimpleNamespace(id=identifier),
        episode,
        subject=subject,
        measurements={
            "mean_abs_error": mean,
            "abs_error_p95": float(stats["p95"]),
            "max_abs_error": float(stats["max"]),
            "signed_error_mean": float(stats["signed"]),
            "correlation": correlation,
            "matched_samples": matched,
            "unmatched_samples": action_samples - matched,
            "native_unit": state_binding.unit if state_binding else None,
            "threshold": threshold,
            **({"min_correlation": min_gripper_correlation} if gripper else {}),
        },
        evidence={
            "formula": FORMULA,
            "pairing": PAIRING,
            **alignment,
            "interpretation": INTERPRETATION,
            "samples": samples,
        },
        consequence="review" if review else "report_only",
        **({"support": support} if support is not None else {}),
    )


def paired_tracking(
    episode: Episode, review: DiagnosticReviewPolicy
) -> list[DiagnosticResult]:
    """Measure how closely each action channel follows its same-named position state.

    An action channel pairs with the one position state channel of the same name
    read from the same source table.
    Streams with identical timestamps are compared row for row;
    streams with different timestamps on one clock domain are compared
    by the state sample nearest in time, within one state sample interval;
    any other pair is unavailable.
    No lag, unit conversion or channel remapping is applied,
    so the error is in the channels' native units.

    Parameters
    ----------
    episode : Episode
        The loaded episode.
    review : DiagnosticReviewPolicy
        Its `paired_tracking_max_mean_abs_error` sets the review threshold,
        and its `paired_tracking_min_gripper_correlation` the correlation
        at which a gripper over that threshold is not reviewed.

    Returns
    -------
    list[DiagnosticResult]
        One `tracking` result per action channel, carrying up to 200 evenly strided
        samples when computed, or skipped with the reason it could not be paired.
        Empty when the episode has no position state channel.
    """

    threshold = review.paired_tracking_max_mean_abs_error

    # Step 1: the position state candidates, by table and name.
    states: dict[tuple[str, str], list[tuple[Stream, Channel]]] = defaultdict(list)
    for stream in episode.streams:
        if not stream.taxonomy_type.startswith("proprio."):
            continue
        for channel in stream.channels:
            if channel.binding is not None and (
                channel.binding.quantity == Quantity.POSITION
            ):
                key = (str(stream.source_path), _name(channel))
                states[key].append((stream, channel))
    if not states:
        return []

    # Step 2: one result per action channel.
    results = []
    for stream in episode.streams:
        if not stream.taxonomy_type.startswith("action."):
            continue
        for channel in stream.channels:
            name = _name(channel)
            identifier = _identifier(stream, channel)
            subject: dict[str, Any] = {
                "feature": stream.source_field,
                "index": channel.source_index,
                "name": name,
                "source_path": str(stream.source_path),
                "state_feature": None,
                "state_index": None,
            }
            candidates = states.get((str(stream.source_path), name), [])
            binding = channel.binding
            state_unit = (
                candidates[0][1].binding.unit
                if len(candidates) == 1 and candidates[0][1].binding
                else None
            )
            reason = None
            if not candidates:
                reason = f"no position state channel named '{name}' in the same table"
            elif len(candidates) > 1:
                reason = (
                    f"{len(candidates)} position state channels named '{name}' "
                    "in the same table"
                )
            elif binding is not None and (
                binding.command in _RELATIVE_COMMANDS
                or binding.quantity in _NON_POSITION
            ):
                reason = "command is not an absolute position"
            elif (
                binding is not None
                and binding.unit is not None
                and state_unit is not None
                and binding.unit != state_unit
            ):
                reason = f"units differ: {binding.unit} vs {state_unit}"
            if reason is not None:
                results.append(
                    _not_computed(
                        identifier, episode, subject, Availability.SKIPPED, reason
                    )
                )
                continue
            state_stream, state_channel = candidates[0]
            subject["state_feature"] = state_stream.source_field
            subject["state_index"] = state_channel.source_index
            try:
                results.append(
                    _measure(
                        identifier,
                        episode,
                        subject,
                        (stream, channel),
                        (state_stream, state_channel),
                        threshold,
                        review.paired_tracking_min_gripper_correlation,
                    )
                )
            except Unavailable as exc:
                results.append(
                    _not_computed(
                        identifier,
                        episode,
                        subject,
                        Availability.UNAVAILABLE,
                        str(exc),
                    )
                )
    return results


@dataclass
class _Totals:
    """What the rollup keeps of one paired id across episodes."""

    subject: dict[str, Any]
    native_unit: str | None
    method: dict[str, Any]
    weighted: float = 0.0
    matched: int = 0
    episodes: int = 0
    review_episodes: int = 0
    worst_episode: str | None = None
    worst_mean: float = -math.inf
    worst_samples: list[dict[str, Any]] = field(default_factory=list)


class PairedRollup:
    """Pool per-episode paired tracking results into one dataset result per pair.

    Only the worst episode's samples are kept per pair,
    so a long dataset does not hold every episode's samples in memory.
    """

    def __init__(self, review: DiagnosticReviewPolicy) -> None:
        """Start an empty rollup.

        Parameters
        ----------
        review : DiagnosticReviewPolicy
            The run's review policy; its `paired_tracking_max_mean_abs_error`
            decides each pair's `over_threshold`.
        """

        self._threshold = review.paired_tracking_max_mean_abs_error
        self._totals: dict[str, _Totals] = {}

    def add(self, result: DiagnosticResult) -> DiagnosticResult:
        """Count one per-episode result and return it as the report keeps it.

        Parameters
        ----------
        result : DiagnosticResult
            One result from `paired_tracking`, or any other diagnostic result,
            which passes through unchanged.

        Returns
        -------
        DiagnosticResult
            The result, without its samples unless it requests review.
        """

        if (
            not result.id.startswith(ID_PREFIX)
            or result.availability != Availability.COMPUTED
        ):
            return result
        m = result.measurements
        totals = self._totals.get(result.id)
        if totals is None:
            # One pair pools rows from every table the dataset is split over.
            subject = {**result.subject, "source_path": None}
            method = {
                k: v
                for k, v in result.evidence.items()
                if k in ("formula", "pairing", "alignment")
            }
            totals = _Totals(
                subject=subject, native_unit=m["native_unit"], method=method
            )
            self._totals[result.id] = totals
        totals.weighted += m["mean_abs_error"] * m["matched_samples"]
        totals.matched += m["matched_samples"]
        totals.episodes += 1
        totals.review_episodes += result.consequence == "review"
        samples = result.evidence.get("samples", [])
        if m["mean_abs_error"] > totals.worst_mean:
            totals.worst_mean = m["mean_abs_error"]
            totals.worst_episode = result.episode_id
            totals.worst_samples = samples
        if result.consequence == "review":
            return result
        evidence = {k: v for k, v in result.evidence.items() if k != "samples"}
        return result.model_copy(update={"evidence": evidence})

    def results(self) -> list[DiagnosticResult]:
        """One dataset-level result per pair that computed in any episode.

        Returns
        -------
        list[DiagnosticResult]
            Report-only `tracking` results, in the order each pair was first seen.
        """

        out = []
        for identifier, totals in self._totals.items():
            pooled = totals.weighted / totals.matched
            out.append(
                DiagnosticResult(
                    id=identifier,
                    kind="tracking",
                    episode_id=None,
                    subject=totals.subject,
                    availability=Availability.COMPUTED,
                    measurements={
                        "mean_abs_error": pooled,
                        "episodes": totals.episodes,
                        "review_episodes": totals.review_episodes,
                        "worst_episode": {
                            "episode_id": totals.worst_episode,
                            "mean_abs_error": totals.worst_mean,
                        },
                        "over_threshold": self._threshold is not None
                        and pooled > self._threshold,
                        "threshold": self._threshold,
                        "native_unit": totals.native_unit,
                    },
                    evidence={**totals.method, "samples": totals.worst_samples},
                    consequence="report_only",
                )
            )
        return out
