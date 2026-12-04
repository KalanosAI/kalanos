"""Paired command tracking: action channels against same-named position state."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
from collections.abc import Sequence
from pathlib import Path

# External
import pytest
import yaml
from diagnostics_helpers import episode, signal

# Internal
import kalanos
from kalanos.analysis.diagnostics.paired import PairedRollup, paired_tracking
from kalanos.analysis.models.binding import (
    Bundle,
    CommandSemantics,
    Quantity,
    RequirementsSection,
)
from kalanos.analysis.models.coverage import Availability
from kalanos.analysis.models.diagnostics import DiagnosticReviewPolicy
from kalanos.analysis.models.domain import Episode, Stream
from kalanos.analysis.models.report import Report
from kalanos.analysis.reporting.render import render_html
from kalanos.assets.policy import load_default_policy, load_policy

from helpers import LEROBOT_FIXTURE, with_action


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _stream(
    feature: str,
    values: Sequence[float],
    *,
    taxonomy: str = "proprio.joint_position",
    quantity: Quantity = Quantity.POSITION,
    command: str = "none",
    unit: str | None = "rad",
) -> Stream:
    """One single-channel stream named `value`, typed and bound as given.

    Parameters
    ----------
    feature : str
        The source field.
    values : Sequence[float]
        The channel's values, one per 100 Hz row.
    taxonomy : str
        The stream's taxonomy type.
    quantity : Quantity
        The binding's quantity.
    command : str
        The binding's command semantics.
    unit : str or None
        The binding's unit.

    Returns
    -------
    Stream
        The stream.
    """

    stream = signal(feature, values)
    binding = stream.channels[0].binding
    assert binding is not None
    binding = binding.model_copy(
        update={
            "taxonomy_type": taxonomy,
            "quantity": quantity,
            "command": CommandSemantics(command),
            "unit": unit,
        }
    )
    channel = stream.channels[0].model_copy(update={"binding": binding})
    return stream.model_copy(update={"taxonomy_type": taxonomy, "channels": [channel]})


def _action(values: Sequence[float], **updates: object) -> Stream:
    """An `action` stream whose channel shares the state's name.

    Parameters
    ----------
    values : Sequence[float]
        The commanded values.
    **updates : object
        Overrides forwarded to `_stream`, such as `command` or `unit`.

    Returns
    -------
    Stream
        The action stream.
    """

    options: dict = {
        "taxonomy": "action.action_vector",
        "quantity": Quantity.UNKNOWN,
        "command": "unknown",
        **updates,
    }
    return _stream("action", values, **options)


def _review(threshold: float | None) -> DiagnosticReviewPolicy:
    """A review policy with only the paired tracking threshold set.

    Parameters
    ----------
    threshold : float or None
        The threshold.

    Returns
    -------
    DiagnosticReviewPolicy
        The policy.
    """

    return DiagnosticReviewPolicy(paired_tracking_max_mean_abs_error=threshold)


def _offset(n: int, error: float, identifier: str = "e") -> Episode:
    """An episode whose action leads its position state by `error` on every row.

    Parameters
    ----------
    n : int
        Rows in the episode.
    error : float
        The constant action minus state.
    identifier : str
        The episode id.

    Returns
    -------
    Episode
        The episode, with one action and one position state stream.
    """

    state = [0.0] * n
    return episode(_action([error] * n), _stream("state", state), identifier=identifier)


# ░█░█░█▀█░▀█▀░▀█▀
# ░█░█░█░█░░█░░░█░
# ░▀▀▀░▀░▀░▀▀▀░░▀░


def test_pairs_action_with_same_named_position_state():
    """Effort and position state share the name; only position pairs."""

    results = paired_tracking(
        episode(
            _action([1.0] * 10),
            _stream("state", [0.75] * 10),
            _stream(
                "effort",
                [-5.0] * 10,
                taxonomy="proprio.joint_torque",
                quantity=Quantity.EFFORT,
            ),
        ),
        _review(None),
    )

    assert len(results) == 1
    assert results[0].availability == Availability.COMPUTED
    assert results[0].subject["state_feature"] == "state"
    assert results[0].measurements["mean_abs_error"] == 0.25
    assert results[0].measurements["signed_error_mean"] == 0.25


def test_velocity_state_with_same_name_is_ignored():
    """A same-named velocity reading is no position to track against."""

    results = paired_tracking(
        episode(
            _action([1.0] * 10),
            _stream("velocity", [9.0] * 10, quantity=Quantity.VELOCITY),
            _stream("state", [0.5] * 10),
        ),
        _review(None),
    )

    assert [r.subject["state_feature"] for r in results] == ["state"]
    assert results[0].measurements["mean_abs_error"] == 0.5


def test_missing_counterpart_is_skipped_with_reason():
    """An action with no state of its name is skipped and says so."""

    state = _stream("state", [0.0] * 10)
    state.channels[0].name = "other"
    state.payload.frame.columns = ["other"]  # type: ignore[union-attr]

    results = paired_tracking(episode(_action([1.0] * 10), state), _review(None))

    assert len(results) == 1
    assert results[0].availability == Availability.SKIPPED
    assert results[0].reason == (
        "no position state channel named 'value' in the same table"
    )


def test_ambiguous_counterpart_is_skipped():
    """Two position states of one name in one table pair with neither."""

    results = paired_tracking(
        episode(
            _action([1.0] * 10),
            _stream("state", [0.0] * 10),
            _stream("other_state", [0.0] * 10),
        ),
        _review(None),
    )

    assert results[0].availability == Availability.SKIPPED
    assert results[0].reason == (
        "2 position state channels named 'value' in the same table"
    )


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({"command": "delta"}, "command is not an absolute position"),
        ({"command": "rate"}, "command is not an absolute position"),
        ({"quantity": Quantity.VELOCITY}, "command is not an absolute position"),
        ({"unit": "deg"}, "units differ: deg vs rad"),
    ],
)
def test_non_absolute_or_mismatched_action_is_skipped(updates: dict, reason: str):
    """An action that is not an absolute position in the state's unit is skipped."""

    results = paired_tracking(
        episode(_action([1.0] * 10, **updates), _stream("state", [0.0] * 10)),
        _review(0.5),
    )

    assert results[0].availability == Availability.SKIPPED
    assert results[0].reason == reason


def test_no_finite_row_is_unavailable():
    """A state that is never finite measures nothing and says why."""

    results = paired_tracking(
        episode(_action([1.0] * 10), _stream("state", [float("nan")] * 10)),
        _review(0.5),
    )

    assert results[0].availability == Availability.UNAVAILABLE
    assert results[0].reason == "no row has both values finite"


def test_threshold_boundary():
    """A mean exactly at the threshold reports; just above it reviews."""

    at = paired_tracking(_offset(10, 0.5), _review(0.5))[0]
    above = paired_tracking(_offset(10, 0.625), _review(0.5))[0]

    assert at.measurements["mean_abs_error"] == 0.5
    assert at.consequence == "report_only"
    assert not at.support.intervals
    assert above.consequence == "review"
    assert [(i.start, i.end_exclusive) for i in above.support.intervals] == [(0, 10)]


def test_no_threshold_is_report_only():
    """Without a threshold, any error is reported and nothing goes to review."""

    result = paired_tracking(_offset(10, 100.0), _review(None))[0]

    assert result.consequence == "report_only"
    assert result.measurements["threshold"] is None


def test_samples_only_on_review_results_and_capped():
    """The report keeps at most 200 samples, and only on a result asking for review."""

    rollup = PairedRollup(_review(0.5))
    over = rollup.add(paired_tracking(_offset(1000, 1.0, "over"), _review(0.5))[0])
    under = rollup.add(paired_tracking(_offset(1000, 0.25, "under"), _review(0.5))[0])

    assert over.consequence == "review"
    assert len(over.evidence["samples"]) == 200
    assert over.evidence["samples"][1]["source_row"] == 5
    assert under.consequence == "report_only"
    assert "samples" not in under.evidence


def test_rollup_pools_by_matched_samples_and_flags():
    """The dataset mean weighs each episode by its matched rows."""

    review = _review(0.5)
    rollup = PairedRollup(review)
    short = rollup.add(paired_tracking(_offset(4, 0.25, "short"), review)[0])
    long = rollup.add(paired_tracking(_offset(8, 1.0, "long"), review)[0])

    (dataset,) = rollup.results()

    assert dataset.episode_id is None
    assert dataset.consequence == "report_only"
    assert dataset.measurements["mean_abs_error"] == (0.25 * 4 + 1.0 * 8) / 12
    assert dataset.measurements["over_threshold"] is True
    assert dataset.measurements["episodes"] == 2
    assert dataset.measurements["review_episodes"] == 1
    assert dataset.measurements["worst_episode"] == {
        "episode_id": "long",
        "mean_abs_error": 1.0,
    }
    assert len(dataset.evidence["samples"]) == 8
    assert "samples" not in short.evidence
    assert len(long.evidence["samples"]) == 8


def test_no_state_channels_emits_nothing():
    """An episode with actions and no position state gets no paired result."""

    assert paired_tracking(episode(_action([1.0] * 10)), _review(0.5)) == []


# ░█▀▀░█▀█░█▀▄░░░▀█▀░█▀█░░░█▀▀░█▀█░█▀▄
# ░█▀▀░█░█░█░█░░░░█░░█░█░░░█▀▀░█░█░█░█
# ░▀▀▀░▀░▀░▀▀░░░░░▀░░▀▀▀░░░▀▀▀░▀░▀░▀▀░


@pytest.fixture(scope="module")
def graded(tmp_path_factory: pytest.TempPathFactory) -> Report:
    """The LeRobot v3 fixture with an action 0.1 off on channel 0 and 0.01 on channel 1.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Where the copy goes.

    Returns
    -------
    Report
        Its default grade.
    """

    root = tmp_path_factory.mktemp("paired") / "ds"
    return kalanos.grade(with_action(LEROBOT_FIXTURE, root, [0.1, 0.01, 0, 0, 0, 0]))


def test_default_grade_tracks_every_pair(graded: Report):
    """Each episode gets one result per action channel, and the dataset one per pair."""

    assert graded.diagnostics is not None
    tracking = [r for r in graded.diagnostics.results if r.kind == "tracking"]
    per_episode = [r for r in tracking if r.episode_id is not None]
    dataset = [r for r in tracking if r.episode_id is None]

    assert len(graded.episodes) == 2
    assert len(per_episode) == 12
    assert all(r.availability == Availability.COMPUTED for r in per_episode)
    assert [r.id for r in dataset] == [f"paired:action[{i}]" for i in range(6)]


def test_default_grade_reviews_the_channel_over_threshold(graded: Report):
    """0.1 off goes to review in the consistency family; 0.01 off does not."""

    assert graded.diagnostics is not None
    dataset = {r.id: r for r in graded.diagnostics.results if r.episode_id is None}
    findings = [f for f in graded.findings if f.metric_id.startswith("diagnostics.")]

    assert dataset["paired:action[0]"].measurements["over_threshold"] is True
    assert dataset["paired:action[1]"].measurements["over_threshold"] is False
    assert {f.metric_id for f in findings} == {"diagnostics.tracking.paired:action[0]"}
    assert {f.family for f in findings} == {"consistency"}
    assert [e.eligibility and e.eligibility.status.value for e in graded.episodes] == [
        "review",
        "review",
    ]


def test_default_grade_previews_tracking_in_html(graded: Report):
    """The HTML draws the expected and observed response of a paired result."""

    html = render_html(graded)

    assert 'aria-label="Command response preview"' in html
    assert "native units" in html


def test_paired_tracking_does_not_satisfy_action_consistency(tmp_path: Path):
    """A required `action_consistency` still needs explicit tracking."""

    root = with_action(LEROBOT_FIXTURE, tmp_path / "ds", [0.0] * 6)
    bundle = Bundle(
        requirements=RequirementsSection(required_capabilities=["action_consistency"])
    )

    report = kalanos.grade(root, bundle=bundle)

    assert [e.eligibility and e.eligibility.status.value for e in report.episodes] == [
        "unknown",
        "unknown",
    ]


def test_report_without_actions_has_no_diagnostics():
    """A dataset with state and no action gets the report it got before."""

    assert kalanos.grade(LEROBOT_FIXTURE).diagnostics is None


def test_packaged_policies_carry_the_paired_threshold(tmp_path: Path):
    """A policy extending the default inherits the threshold.

    A policy file that leaves it out reports only.
    """

    language = load_policy(Path("language_conditioned")).diagnostic_reviews
    bare = tmp_path / "bare.yaml"
    default = load_default_policy().model_dump(mode="json")
    del default["diagnostic_reviews"]
    bare.write_text(yaml.safe_dump(default))

    default_reviews = load_default_policy().diagnostic_reviews
    bare_reviews = load_policy(bare).diagnostic_reviews

    assert (
        language.paired_tracking_max_mean_abs_error
        == default_reviews.paired_tracking_max_mean_abs_error
    )
    assert bare_reviews.paired_tracking_max_mean_abs_error is None
