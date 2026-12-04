"""Verifies the explicit diagnostics and their decision boundaries."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import builtins
import json
from copy import deepcopy

# External
import numpy as np
import polars as pl
import pytest
from diagnostics_helpers import (
    audit,
    episode,
    relation,
    signal,
    two_channels,
    window_spec,
)
from pydantic import ValidationError
from typer.testing import CliRunner
from upath import UPath

# Internal
from kalanos.analysis import coverage
from kalanos.analysis.diagnostics.common import Unavailable
from kalanos.analysis.diagnostics.dataset import cohort, cohort_of, stored_cohort_input
from kalanos.analysis.diagnostics.runner import execute
from kalanos.analysis.diagnostics.signals import motion, timing, tracking
from kalanos.analysis.diagnostics.validation import summarize_study
from kalanos.analysis.diagnostics.windows import windows
from kalanos.analysis.localization import support_for
from kalanos.analysis.models.binding import (
    Bundle,
    RequirementsSection,
)
from kalanos.analysis.models.coverage import Availability
from kalanos.analysis.models.diagnostics import (
    ClockRelation,
    CohortFeature,
    CohortSpec,
    DiagnosticPlan,
    DiagnosticResult,
    DiagnosticReviewPolicy,
    ModalitySpec,
    MotionSpec,
    Selector,
    TimingSpec,
    TrackingSpec,
    VisionSpec,
)
from kalanos.analysis.models.domain import (
    ClockInfo,
    ClockOrigin,
    FramePayload,
    Kind,
    MappingSource,
    OriginEvidence,
    SourceOrder,
    Stream,
    TimestampDtype,
)
from kalanos.analysis.models.report import Report
from kalanos.analysis.models.scoring import Finding
from kalanos.analysis.reporting.render import render_html
from kalanos.assets.policy import load_default_policy
from kalanos.cli import app, failing_statuses, parse_fail_on
from kalanos.testing import clean_recording
from kalanos.testing.injectors import SyntheticFrames


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def pair(**updates):
    """Return a basic stream-pair request."""
    return TimingSpec(
        id="pair",
        left=Selector(feature="command", index=0),
        right=Selector(feature="state", index=0),
        relation=relation(),
        tolerance_s=0.004,
        **updates,
    )


def finding(**updates):
    """Construct a scoped review with ordinary source identity fields."""
    return Finding(
        **{
            "id": "fixture-finding",
            "metric_id": "integrity.fixture",
            "family": "integrity",
            "severity": "critical",
            "value": 1,
            "unit": None,
            "points": 0,
            "episode_id": "e",
            "source_path": "fixture.csv",
            "source_field": "state",
            "source_index": 1,
            "channel": "other",
            "consequence": "review",
            **updates,
        }
    )


def native_signal(unit="ns", origin=0, *, feature="state", rate=10):
    """Record exact integer native ticks, independently of float display times."""
    units_per_second = {"ns": 10**9, "us": 10**6, "ms": 1000}[unit]
    step = int(units_per_second / rate)
    s = signal(
        feature, values=list(np.arange(10, dtype=float)), times=np.arange(10) / rate
    )
    s.native_timestamps = pl.Series(
        [origin + i * step for i in range(10)], dtype=pl.Int64
    )
    s.clock_info = ClockInfo(
        native_unit=unit,
        origin=ClockOrigin.CAPTURE,
        origin_evidence=OriginEvidence.PRODUCER,
        domain="fixture",
    )
    return s


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


def test_timing_offset_is_explicit_and_unmatched_rows_are_retained():
    a = signal("command")
    b = signal(times=np.arange(101) / 100 + 0.025)
    e = episode(a, b)
    spec = pair()
    r = timing(
        e, spec, DiagnosticReviewPolicy(timing_max_unmatched_fraction={"pair": 0.1})
    )
    assert r.measurements["unmatched_fraction"] == 1
    assert r.consequence == "review"
    spec.relation.offset_s = -0.025
    fixed = timing(e, spec)
    assert fixed.measurements["matched_samples"] == 101
    assert fixed.measurements["absolute_skew_p95_s"] < 1e-12
    assert b.timestamps[0] == 0.025


@pytest.mark.parametrize(
    "change",
    ["source_scope", "capture_origin", "unknown_units", "source_order", "clock_reset"],
)
def test_pair_abstains_when_clock_evidence_is_missing(change):
    a, b = signal("command"), signal()
    assert b.clock_info is not None
    spec = pair()
    spec.relation.claim = "capture_alignment"
    if change == "source_scope":
        spec.relation.right_scope = "another-session"
    if change == "capture_origin":
        b.clock_info.origin = ClockOrigin.GENERATED
    if change == "unknown_units":
        b.native_timestamps = b.timestamps
        b.clock_info.native_unit = "unknown"
    if change == "source_order":
        b.source_order = SourceOrder(preserved=False)
    if change == "clock_reset":
        b.timestamps = b.timestamps.scatter([5], [0.0])
    with pytest.raises(Unavailable):
        timing(episode(a, b), spec)


def test_large_integer_epoch_preserves_small_cross_stream_differences():
    a, b = signal("command"), signal()
    for s, offset in [(a, 0), (b, 1)]:
        s.native_timestamps = pl.Series(
            [10**18 + i * 1000 + offset for i in range(101)], dtype=pl.Int64
        )
        assert s.clock_info is not None
        s.clock_info.native_unit = "ns"
    spec = pair()
    spec.tolerance_s = 2e-9
    r = timing(episode(a, b), spec)
    assert r.measurements["signed_skew_median_s"] == pytest.approx(1e-9, abs=1e-15)


def test_event_fit_requires_explicit_correspondence_and_is_not_applied():
    a = signal("command")
    b = signal(times=np.arange(101) / 100 * 1.0001 + 0.02)
    spec = pair(events=[(0, 0), (50, 50), (100, 100)])
    fit = timing(episode(a, b), spec).measurements["event_fit"]
    assert fit["remaining_drift_ppm"] == pytest.approx(-100 / 1.0001)
    assert not fit["applied_to_data"]
    assert timing(episode(a, b), pair()).measurements["event_fit"] is None


def test_tracking_preserves_raw_error_and_declared_delay_comparison():
    times = np.arange(101) / 100
    command = signal("command", values=times, command="absolute")
    state = signal(values=times - 0.02)
    spec = TrackingSpec(
        **pair().model_dump(), semantics="absolute", response_delay_s=0.02
    )
    r = tracking(episode(command, state), spec)
    assert r.measurements["raw_rmse"] == pytest.approx(0.02)
    assert r.measurements["adjusted_rmse"] < 1e-12
    assert r.measurements["unmatched_samples"] == 2


@pytest.mark.parametrize(
    "prop", ["identity", "unit", "quantity", "frame", "representation", "command"]
)
def test_tracking_requires_each_scoped_property(prop):
    command = signal("command", command="absolute")
    binding = command.channels[0].binding
    assert binding is not None
    binding.validations = [v for v in binding.validations if v.property != prop]
    with pytest.raises(Unavailable):
        tracking(
            episode(command, signal()),
            TrackingSpec(**pair().model_dump(), semantics="absolute"),
        )


def test_delta_is_relative_to_state_at_command_time():
    values = np.arange(101) / 100
    command = signal("command", values=[0.02] * 101, command="delta")
    spec = TrackingSpec(**pair().model_dump(), semantics="delta", response_delay_s=0.02)
    r = tracking(episode(command, signal(values=values)), spec)
    assert r.measurements["adjusted_rmse"] < 1e-12
    spec.response_delay_s = 0
    with pytest.raises(Unavailable):
        tracking(episode(command, signal()), spec)


def test_tracking_review_enters_existing_gate_without_score_penalty_or_block():
    e = episode(
        signal("command", command="absolute"), signal(values=np.linspace(2, 3, 101))
    )
    plan = DiagnosticPlan(
        tracking=[TrackingSpec(**pair().model_dump(), semantics="absolute")]
    )
    base, new = (
        audit([e]),
        audit(
            [e],
            plan,
            review=DiagnosticReviewPolicy(tracking_max_abs_error={"pair": 0.1}),
        ),
    )
    assert new.eligibility_counts is not None
    assert new.eligibility_counts.review == 1 and new.eligibility_counts.blocked == 0
    assert new.score.score == base.score.score
    assert any(
        f.metric_id.startswith("diagnostics.tracking")
        and f.consequence.value == "review"
        for f in new.findings
    )
    assert failing_statuses(new, parse_fail_on("blocked,review,unknown")) == 1
    assert new.readiness is not None
    assert new.readiness.score is None


def test_dimensionless_motion_invariant_to_uniform_time_and_amplitude_scaling():
    x = np.sin(np.linspace(0, 2, 101))
    spec = MotionSpec(
        id="smooth", channel=Selector(feature="state", index=0), max_gap_s=0.1
    )
    values = []
    for duration, amplitude in [(1, 1), (3, 1), (1, 5)]:
        r = motion(
            episode(signal(values=x * amplitude, times=np.linspace(0, duration, 101))),
            spec,
        )
        values.append(r.measurements["segments"][0]["dimensionless_jerk"])
    assert values == pytest.approx([values[0]] * 3, rel=1e-8)


def test_stationary_motion_retains_evidence_without_infinite_smoothness():
    spec = MotionSpec(
        id="smooth", channel=Selector(feature="state", index=0), max_gap_s=0.1
    )
    r = motion(episode(signal(values=[0.0] * 101)), spec)
    assert r.measurements["segments"][0]["stationary"]
    assert r.measurements["segments"][0]["dimensionless_jerk"] is None


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf")])
def test_motion_segments_break_at_invalid_samples(bad):
    values = np.sin(np.linspace(0, 3, 101)).tolist()
    values[50] = bad
    r = motion(
        episode(signal(values=values)),
        MotionSpec(
            id="smooth", channel=Selector(feature="state", index=0), max_gap_s=0.1
        ),
    )
    assert len(r.measurements["segments"]) == 2
    assert r.measurements["examined_samples"] == 100


def test_motion_limits_require_evidence_and_localize_review():
    with pytest.raises(ValidationError):
        MotionSpec(
            id="m",
            channel=Selector(feature="state"),
            max_gap_s=0.1,
            max_abs_velocity=0.5,
        )
    r = motion(
        episode(signal()),
        MotionSpec(
            id="m",
            channel=Selector(feature="state", index=0),
            max_gap_s=0.1,
            max_abs_velocity=0.5,
            limits_evidence="fixture-only specification",
        ),
        DiagnosticReviewPolicy(review_motion_limits=True),
    )
    assert r.consequence == "review" and r.support.intervals


def test_windows_count_boundary_and_invalid_context():
    values = list(np.arange(10, dtype=float))
    values[4] = None
    r = windows(episode(signal(values=values, times=np.arange(10) / 10)), window_spec())
    assert r.measurements["candidate_windows"] == 7
    assert r.measurements["counts"] == {
        "pass": 3,
        "blocked": 4,
        "review": 0,
        "unknown": 0,
    }
    assert r.evidence["windows"][0]["consumed"][0]["source_rows"] == [0, 1, 2, 3]


def test_window_budgets_keep_unexamined_in_denominator():
    r = windows(
        episode(
            signal(values=list(np.arange(10, dtype=float)), times=np.arange(10) / 10)
        ),
        window_spec(max_windows=2),
    )
    assert r.availability.value == "skipped"
    assert r.measurements["counts"]["unknown"] == 5
    assert sum(r.measurements["counts"].values()) == 7


def test_window_non_anchor_modality_needs_relation():
    spec = window_spec()
    spec.modalities.append(
        spec.modalities[0].model_copy(
            update={"selector": Selector(feature="command", index=0)}
        )
    )
    with pytest.raises(Unavailable):
        windows(episode(signal(), signal("command")), spec)


def test_window_sufficiency_never_counts_review_episodes():
    e = episode(
        signal(values=list(np.arange(10, dtype=float)), times=np.arange(10) / 10)
    )
    req = RequirementsSection(min_pass_windows={"train": 8})
    r = audit([e], DiagnosticPlan(windows=[window_spec()]), req)
    assert r.sufficiency is not None
    assert r.sufficiency.checks[0].observed == 7
    assert r.sufficiency.status.value == "insufficient"
    req.min_pass_windows = {"absent": 1}
    narrowed = audit([e], None, req).sufficiency
    assert narrowed is not None
    assert narrowed.status.value == "unknown"


def camera(count=10):
    """Return a deterministic nonuniform static image sequence."""
    image = np.indices((16, 16)).sum(axis=0).astype(np.uint8) * 10
    rgb = np.stack([image] * 3, axis=2)
    return Stream(
        taxonomy_type="extero.camera_rgb",
        kind=Kind.VIDEO,
        mapping_source=MappingSource.DECLARED_NAMES,
        source_path=UPath("camera.mp4"),
        source_field="camera",
        timestamps=pl.Series(np.arange(count) / 10),
        timestamp_dtype=TimestampDtype.FLOAT64,
        payload=SyntheticFrames(frames=[rgb.copy() for _ in range(count)]),
    )


def camera_read(report):
    """The vision diagnostic result of a report graded with one camera."""
    assert report.diagnostics is not None
    return next(x for x in report.diagnostics.results if x.kind == "vision")


def test_sampled_video_does_not_certify_every_frame_or_block_static_scene():
    cam = camera()
    e = episode(signal(), cam)
    r = audit(
        [e],
        DiagnosticPlan(vision=True),
        RequirementsSection(required_capabilities=["video_quality"]),
        vision=VisionSpec(sample_frames=4),
    )
    assert r.coverage is not None
    assert r.eligibility_counts is not None
    assert r.coverage.decoded_frames_examined == 4
    assert r.eligibility_counts.unknown == 1
    assert camera_read(r).consequence == "report_only"
    sampled = audit(
        [e],
        DiagnosticPlan(vision=True),
        RequirementsSection(required_capabilities=["sampled_video_quality"]),
        vision=VisionSpec(sample_frames=4),
    )
    assert sampled.eligibility_counts is not None
    assert sampled.eligibility_counts.unknown == 0


def test_a_full_scan_decoding_every_frame_satisfies_video_quality(monkeypatch):
    """A full scan lists only its summary frames, and still counts as a full read."""

    # Only the vision diagnostic may grant the capability here.
    monkeypatch.setattr(
        coverage, "vision_metric_coverage", lambda streams: (True, False)
    )
    r = audit(
        [episode(signal(), camera(count=200))],
        DiagnosticPlan(vision=True),
        RequirementsSection(required_capabilities=["video_quality"]),
        vision=VisionSpec(sample_frames=2, full_frame_scan=True),
    )

    vr = camera_read(r)
    assert vr.measurements["examined_frames"] < vr.measurements["declared_frames"]
    assert vr.measurements["decoded_frames"] == 200
    assert r.eligibility_counts is not None
    assert r.eligibility_counts.unknown == 0


def test_full_visual_evaluation_satisfies_required_capability():
    r = audit(
        [episode(signal(), camera())],
        DiagnosticPlan(vision=True),
        RequirementsSection(required_capabilities=["video_quality"]),
        vision=VisionSpec(sample_frames=10),
    )
    assert r.eligibility_counts is not None
    assert r.coverage is not None
    assert r.eligibility_counts.unknown == 0
    assert r.coverage.decoded_frames_examined == 10
    # A static scene repeats every frame, which stays a candidate, not a fault.
    vr = camera_read(r)
    assert vr.measurements["identical_adjacent_pairs"]
    assert vr.consequence == "report_only"


def test_dark_frame_threshold_is_configured_and_review_only():
    cam = camera()
    assert isinstance(cam.payload, SyntheticFrames)
    cam.payload.frames[3] = np.zeros((16, 16, 3), dtype=np.uint8)
    r = camera_read(
        audit(
            [episode(cam)],
            DiagnosticPlan(vision=True),
            review=DiagnosticReviewPolicy(vision_max_clipped_fraction=0.9),
            vision=VisionSpec(sample_frames=10),
        )
    )
    assert r.consequence == "review"
    assert any(x.start == 3 for x in r.support.intervals)


def test_video_budget_never_claims_complete_scan():
    # Moving actions make the frozen-frame read take every frame, past the budget.
    actions = clean_recording(
        hz=10.0, samples=10, taxonomy_type="action.joint_position_command"
    )
    r = camera_read(
        audit(
            [episode(camera(), actions)],
            DiagnosticPlan(vision=True),
            vision=VisionSpec(sample_frames=2, max_decode_frames=3),
        )
    )
    assert r.availability.value == "unavailable"
    assert r.measurements["segment_frames"] is None
    assert r.evidence["missing_rows"]
    assert not r.evidence["scan"]["complete"]


def cohort_spec():
    """Declare a two-recording comparable fixture cohort."""
    return CohortSpec(
        id="cohort",
        episode_ids=["a", "b"],
        robot_configuration="fixture robot",
        task="fixture task",
        evidence="fixture scope",
        features=[
            CohortFeature(
                channel=Selector(feature="state", index=0),
                unit="rad",
                lower=0,
                upper=1,
            )
        ],
        similarity_rmse=0.01,
    )


def test_dataset_runner_keeps_raw_and_passing_summaries_separate():
    spec = cohort_spec()
    episodes = [episode(signal(), identifier=x) for x in spec.episode_ids]
    r = cohort(episodes, spec, {"a": "pass", "b": "review"})
    assert r.measurements["raw_finite"]["episodes"] == 2
    assert r.measurements["passing_episodes_only"]["episodes"] == 1
    assert r.measurements["raw_finite"]["effective_dimensionality"] == pytest.approx(1)
    assert r.measurements["exact_feature_trajectory_duplicates"] == [["a", "b"]]
    assert r.measurements["phase_balance"]["fractions_of_labelled"] is None
    integrated = audit(episodes, DiagnosticPlan(cohorts=[spec]))
    assert integrated.diagnostics is not None
    assert integrated.diagnostics.results[0].kind == "cohort"


def test_dataset_invalid_samples_do_not_become_diversity():
    spec = cohort_spec()
    values = [float(v) for v in np.linspace(0, 1, 101)]
    values[50] = float("inf")
    r = cohort(
        [
            episode(signal(), identifier="a"),
            episode(signal(values=values), identifier="b"),
        ],
        spec,
        {},
    )
    assert r.measurements["finite_source_rows"] == 201
    assert not r.measurements["similar_trajectories"]
    assert r.evidence["excluded_trajectories"][0]["invalid_rows"] == 1


def test_phase_balance_requires_reviewed_nonoverlapping_labels():
    data = cohort_spec().model_dump()
    data["phase_labels"] = [
        {
            "episode_id": "a",
            "phase": "approach",
            "start": 0,
            "end_exclusive": 10,
            "evidence": "reviewed",
        }
    ]
    spec = CohortSpec(**data)
    r = cohort(
        [episode(signal(), identifier="a"), episode(signal(), identifier="b")], spec, {}
    )
    assert r.measurements["phase_balance"]["labelled_samples"] == 10
    data["phase_labels"] *= 2
    with pytest.raises(ValidationError):
        CohortSpec(**data)


@pytest.mark.parametrize("kind", ["timing", "tracking", "motion", "windows"])
def test_metadata_tier_records_skipped_required_diagnostics(kind):
    specs = {
        "timing": pair(),
        "tracking": TrackingSpec(**pair().model_dump(), semantics="absolute"),
        "motion": MotionSpec(
            id="m", channel=Selector(feature="state", index=0), max_gap_s=0.1
        ),
        "windows": window_spec(),
    }
    spec = specs[kind]
    r = audit(
        [episode(signal("command", command="absolute"), signal())],
        DiagnosticPlan.model_validate({kind: [spec]}),
        RequirementsSection(required_metrics=[f"diagnostics.{kind}.{spec.id}"]),
        tier="metadata",
    )
    assert r.diagnostics is not None
    assert r.eligibility_counts is not None
    assert r.diagnostics.results[0].availability.value == "skipped"
    assert r.eligibility_counts.unknown == 1


def test_operational_errors_are_retained_and_fail_with_exit_two(monkeypatch):
    def broken(*args):
        raise RuntimeError("test decoder failed")

    monkeypatch.setattr("kalanos.analysis.diagnostics.runner.timing", broken)
    r = audit([episode(signal("command"), signal())], DiagnosticPlan(timing=[pair()]))
    assert r.operational_errors
    monkeypatch.setattr("kalanos.cli.api._grade", lambda *a, **k: r)
    invoked = CliRunner().invoke(app, ["grade", "fixture.csv", "--json"])
    assert invoked.exit_code == 2
    assert r.eligibility_counts is not None
    assert r.eligibility_counts.unknown == 1


def test_report_roundtrip_html_and_inspect_preserve_diagnostic_evidence(tmp_path):
    r = audit([episode(signal("command"), signal())], DiagnosticPlan(timing=[pair()]))
    assert Report.model_validate_json(r.model_dump_json()) == r
    assert "DIAGNOSTIC EVIDENCE" in render_html(r)
    path = tmp_path / "report.json"
    path.write_text(r.model_dump_json())
    out = CliRunner().invoke(app, ["inspect", str(path)])
    assert out.exit_code == 0 and "matched_samples" in out.stdout
    data = r.model_dump(mode="json")
    data["diagnostics"]["plan_digest"] = "bad"
    with pytest.raises(ValidationError):
        Report.model_validate(data)


def test_plan_changes_execution_identity(tmp_path):
    from kalanos.assets.bundle import prepare_configuration

    path = UPath(tmp_path)
    a = prepare_configuration(path, bundle=Bundle(), sidecar=False)[2]
    b = prepare_configuration(
        path, bundle=Bundle(diagnostics=DiagnosticPlan(timing=[pair()])), sidecar=False
    )[2]
    assert a.execution_id is not None
    assert b.execution_id is not None
    assert a.execution_id.digest != b.execution_id.digest


def test_study_summary_never_creates_accepted_manifest_and_rejects_leakage():
    rows = [
        {
            "episode_id": "a",
            "session_id": "s1",
            "split": "validation",
            "truth": "valid",
            "decision": "blocked",
            "evidence": "reviewed",
        },
        {
            "episode_id": "b",
            "session_id": "s2",
            "split": "validation",
            "truth": "fault",
            "decision": "review",
            "evidence": "reviewed",
            "real_fault": True,
        },
    ]
    r = summarize_study(rows)
    assert r["false_blocks"] == 1 and r["detected_faults"] == 0
    assert not r["can_authorize_blocking"] and r["status"] == "draft"
    rows.append({**rows[0], "episode_id": "c", "split": "tuning"})
    with pytest.raises(ValueError, match="overlap"):
        summarize_study(rows)


def test_configuration_rejects_nonfinite_numbers_and_duplicate_ids():
    with pytest.raises(ValidationError):
        relation(offset_s=float("nan"))
    with pytest.raises(ValidationError):
        DiagnosticPlan(timing=[pair(), pair()])
    with pytest.raises(ValidationError):
        Bundle(diagnostics={"auto_align": True})  # pyright: ignore[reportArgumentType]


def test_nonfinite_computed_output_is_an_error():
    from kalanos.analysis.models.diagnostics import DiagnosticResult

    r = execute(
        "timing",
        pair(),
        episode(),
        lambda: DiagnosticResult(
            id="pair",
            kind="timing",
            availability=Availability.COMPUTED,
            measurements={"bad": float("inf")},
        ),
    )
    assert r.availability.value == "error"


def test_video_decoder_failure_preserves_already_examined_frames(monkeypatch):
    from kalanos.analysis.adapters.video import DecodeFailed

    gray_windows = SyntheticFrames.gray_windows

    def broken(self, windows, size, native=frozenset(), **caps):
        yield next(gray_windows(self, windows, size, native, **caps))
        raise DecodeFailed("corrupt packet")

    monkeypatch.setattr(SyntheticFrames, "gray_windows", broken)
    r = camera_read(audit([episode(camera())], DiagnosticPlan(vision=True)))
    assert r.availability.value == "unavailable"
    assert r.measurements["examined_frames"] == 1
    assert r.evidence["frames"][0]["source_row"] == 0


def test_video_shape_change_requests_review_and_records_shapes():
    cam = camera()
    assert isinstance(cam.payload, SyntheticFrames)
    cam.payload.frames[2] = np.zeros((8, 8, 3), dtype=np.uint8)
    r = camera_read(
        audit(
            [episode(cam)],
            DiagnosticPlan(vision=True),
            review=DiagnosticReviewPolicy(review_video_integrity=True),
        )
    )
    assert r.measurements["distinct_image_shapes"] == 2
    assert r.consequence == "review"


def test_video_missing_decoder_is_unavailable_not_pass_or_operational_failure(
    monkeypatch,
):
    from kalanos.analysis.adapters.video import VideoPayload

    monkeypatch.setattr("kalanos.analysis.adapters.video.av", None)
    cam = camera()
    cam.payload = VideoPayload(UPath("camera.mp4"), 10, 0, 1)
    r = audit(
        [episode(signal(), cam)],
        DiagnosticPlan(vision=True),
        RequirementsSection(required_capabilities=["video_quality"]),
    )
    assert r.eligibility_counts is not None
    assert r.diagnostics is not None
    assert r.eligibility_counts.unknown == 1
    assert r.diagnostics.results[0].availability.value == "unavailable"
    assert not r.operational_errors


def test_session_bootstrap_is_reproducible_and_requires_declaration():
    spec = cohort_spec()
    spec.episode_ids = ["a", "b", "c"]
    spec.sessions = {"a": "s1", "b": "s2", "c": "s3"}
    episodes = [
        episode(signal(values=np.linspace(0, 0.3 * (i + 1), 101)), identifier=x)
        for i, x in enumerate(spec.episode_ids)
    ]
    assert (
        cohort(episodes, spec, {}).measurements["uncertainty"]["status"]
        == "unavailable"
    )
    spec.independent_sessions = True
    a, b = cohort(episodes, spec, {}), cohort(episodes, spec, {})
    assert a.measurements["uncertainty"] == b.measurements["uncertainty"]
    assert a.measurements["uncertainty"]["session_count"] == 3


def test_dataset_comparison_budget_is_explicit():
    spec = cohort_spec()
    spec.episode_ids = ["a", "b", "c"]
    spec.max_pair_comparisons = 1
    r = cohort([episode(signal(), identifier=x) for x in spec.episode_ids], spec, {})
    assert r.measurements["pair_comparisons"] == 1
    assert r.measurements["unexamined_pairs"] == 2


def peer_cohort(n=5, *, actions=True, **updates):
    """Declare a same-task cohort over `n` episodes, with `action` as its action."""
    return CohortSpec(
        id="peers",
        episode_ids=list("abcdefgh"[:n]),
        robot_configuration="fixture robot",
        task="fixture task",
        evidence="fixture scope",
        features=[
            CohortFeature(
                channel=Selector(feature="state", index=0), unit="rad", lower=0, upper=1
            )
        ],
        actions=[
            CohortFeature(
                channel=Selector(feature="action", index=0),
                unit="rad",
                lower=0,
                upper=1,
            )
        ]
        if actions
        else [],
        similarity_rmse=0.01,
        **updates,
    )


def peers(spec, state=None, action=None):
    """Build the cohort's episodes: a shared 0-1 state ramp, action equal to state.

    `state` and `action` map an episode id to its own values.
    """
    ramp = np.linspace(0, 1, 101)
    state, action = state or {}, action or {}
    return [
        episode(
            signal(values=state.get(x, ramp)),
            signal("action", values=action.get(x, state.get(x, ramp))),
            identifier=x,
        )
        for x in spec.episode_ids
    ]


def peer_entry(r, identifier):
    """Return one episode's peer comparison entry."""
    return next(
        e
        for e in r.measurements["peer_comparison"]["episodes"]
        if e["episode_id"] == identifier
    )


def test_changing_an_action_raises_its_divergence_against_the_same_peers():
    spec = peer_cohort()
    before = peer_entry(cohort(peers(spec), spec, {}), "a")["action_divergence"]
    edited = np.linspace(0, 1, 101)
    edited[40:61] += 0.3

    runs = [cohort(peers(spec, action={"a": edited}), spec, {}) for _ in range(2)]

    after = peer_entry(runs[0], "a")["action_divergence"]
    assert after == peer_entry(runs[1], "a")["action_divergence"]
    assert after["value"] > before["value"]
    assert after["unit"] == "range fraction"
    assert 0.40 <= after["window"]["start_s"] <= after["window"]["end_s"] <= 0.60
    assert (
        40
        <= after["window"]["source_rows"][0]
        <= after["window"]["source_rows"][1]
        <= 60
    )


def test_divergence_does_not_depend_on_the_listed_order():
    spec = peer_cohort()
    edited = np.linspace(0, 1, 101)
    edited[40:61] += 0.3
    episodes = peers(spec, action={"a": edited})
    reordered = spec.model_copy(update={"episode_ids": ["c", "e", "a", "d", "b"]})

    def divergences(cohort_spec):
        r = cohort(episodes, cohort_spec, {})
        return {
            e["episode_id"]: e["action_divergence"]
            for e in r.measurements["peer_comparison"]["episodes"]
        }

    assert divergences(spec) == divergences(reordered)


def test_an_episode_without_finite_actions_says_why():
    spec = peer_cohort()

    r = cohort(peers(spec, action={"a": [float("nan")] * 101}), spec, {})

    assert peer_entry(r, "a")["action_divergence"]["value"] is None
    assert (
        peer_entry(r, "a")["action_divergence"]["reason"]
        == "no rows with finite actions"
    )
    assert peer_entry(r, "b")["action_divergence"]["value"] is not None


def test_a_small_row_budget_still_gives_a_divergence():
    spec = peer_cohort(divergence_rows=8)

    r = cohort(peers(spec), spec, {})

    for e in r.measurements["peer_comparison"]["episodes"]:
        assert e["action_divergence"]["reason"] is None
        assert np.isfinite(e["action_divergence"]["value"])


def two_state(first, second):
    """Build one stream whose two validated `state` channels hold the given values."""
    s = signal(values=first)
    other = s.channels[0].model_copy(deep=True)
    other.name, other.source_index = "other", 1
    assert other.binding is not None
    other.binding.index = 1
    for v in other.binding.validations:
        if v.property == "identity":
            v.value = "state[1]"
    s.channels.append(other)
    s.payload = FramePayload(frame=pl.DataFrame({"value": first, "other": second}))
    return s


def test_an_episode_alone_extending_two_bounds_affects_two_dimensions():
    spec = peer_cohort(actions=False)
    spec.features.append(
        CohortFeature(
            channel=Selector(feature="state", index=1), unit="rad", lower=0, upper=1
        )
    )
    ramp = list(np.linspace(0.1, 0.9, 101))
    wide_top, wide_bottom = [*ramp[:-1], 0.95], [0.05, *ramp[1:]]

    def measured(extended):
        episodes = [
            episode(
                two_state(
                    *((wide_top, wide_bottom) if x in extended else (ramp, ramp))
                ),
                identifier=x,
            )
            for x in spec.episode_ids
        ]
        return peer_entry(cohort(episodes, spec, {}), "a")[
            "normalization_dimensions_affected"
        ]

    alone = measured({"a"})
    assert alone["value"] == 2
    assert alone["unit"] == "dimensions"
    assert {(d["channel"], d["side"]) for d in alone["dimensions"]} == {
        ("state[0]", "upper"),
        ("state[1]", "lower"),
    }
    assert measured({"a", "b"})["value"] == 0


def test_peer_comparison_ranks_each_episode_out_of_the_cohort_size():
    spec = peer_cohort()
    offsets = {"a": 0.0, "b": 0.01, "c": 0.5, "d": 0.02, "e": 0.03}
    state = {x: np.linspace(0, 1, 101) + offset for x, offset in offsets.items()}

    comparison = cohort(peers(spec, state=state), spec, {}).measurements[
        "peer_comparison"
    ]

    assert comparison["availability"] == "computed"
    assert comparison["cohort_size"] == 5
    ranks = {e["episode_id"]: e["outlier_rank"] for e in comparison["episodes"]}
    assert sorted(ranks.values()) == [1, 2, 3, 4, 5]
    assert ranks["c"] == 1
    assert comparison["episodes"][0]["robust_mean_distance"]["unit"] == "MAD"


def test_an_undersized_cohort_gives_no_peer_comparison():
    spec = peer_cohort(4)

    comparison = cohort(peers(spec), spec, {}).measurements["peer_comparison"]

    assert comparison == {
        "availability": "unavailable",
        "reason": "cohort has 4 episodes with finite rows; "
        "peer comparison needs at least 5",
        "cohort_size": 4,
        "episodes": [],
    }


def test_without_actions_divergence_is_unavailable_not_zero():
    spec = peer_cohort(actions=False)

    r = cohort(peers(spec), spec, {})

    for e in r.measurements["peer_comparison"]["episodes"]:
        assert e["action_divergence"]["value"] is None
        assert e["action_divergence"]["reason"] == "cohort declares no action features"


def test_an_alternate_goal_episode_keeps_its_decision():
    spec = peer_cohort()
    episodes = peers(spec, action={"a": 1 - np.linspace(0, 1, 101)})

    plain = audit(episodes)
    compared = audit(episodes, DiagnosticPlan(cohorts=[spec]))

    assert [e.eligibility for e in compared.episodes] == [
        e.eligibility for e in plain.episodes
    ]
    assert compared.score == plain.score
    assert compared.readiness == plain.readiness
    assert compared.diagnostics is not None
    result = compared.diagnostics.results[-1]
    assert result.consequence == "report_only"
    assert peer_entry(result, "a")["action_divergence"]["value"] > 0


def test_the_html_card_shows_the_peer_table():
    spec = peer_cohort()
    edited = np.linspace(0, 1, 101)
    edited[40:61] += 0.3

    html = render_html(
        audit(peers(spec, action={"a": edited}), DiagnosticPlan(cohorts=[spec]))
    )

    assert "<td>a</td>" in html
    assert " of 5" in html
    assert "range fraction" in html
    assert "0.4-0.6 s" in html


@pytest.mark.parametrize("size", [2, 6])
def test_a_cohort_rejects_a_peer_minimum_it_cannot_use(size):
    with pytest.raises(ValidationError):
        peer_cohort(min_peer_episodes=size)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("missing", "cohort episodes absent: b"),
        ("task", "cohort task does not match declared task of b"),
        ("nonfinite", "cohort has no finite observations"),
        ("actions", "cohort actions must share the features' source grid"),
    ],
)
def test_a_cohort_raises_from_its_stored_inputs(case, message):
    spec = cohort_spec()
    values = [float("nan")] * 101 if case == "nonfinite" else None
    episodes = [episode(signal(values=values), identifier=x) for x in ("a", "b")]
    if case == "actions":
        spec.actions = [
            CohortFeature(
                channel=Selector(feature="action", index=0),
                unit="rad",
                lower=0,
                upper=1,
            )
        ]
        for e in episodes:
            e.streams.append(signal("action", times=np.arange(101) / 50))
    if case == "task":
        episodes[1].tasks = ["another task"]
    inputs = {
        e.id: stored_cohort_input(e, spec)
        for e in episodes
        if case != "missing" or e.id == "a"
    }
    if case == "task":
        assert isinstance(inputs["b"], BaseException)
        assert inputs["b"].__traceback__ is None

    with pytest.raises(Unavailable) as excinfo:
        cohort_of(inputs, spec, {})

    assert str(excinfo.value) == message


def test_a_stored_cohort_error_holds_no_episode(monkeypatch):
    import gc
    import sys
    import weakref

    monkeypatch.setitem(sys.modules, "numpy", None)
    listed = episode(signal(), identifier="a")
    held = weakref.ref(listed)
    stored = stored_cohort_input(listed, cohort_spec())
    del listed
    gc.collect()

    assert isinstance(stored, Unavailable)
    assert stored.__cause__ is not None
    assert stored.__cause__.__traceback__ is None
    assert held() is None


def test_configured_error_and_motion_period_controls():
    s = signal(values=np.sin(np.linspace(0, 2, 101)))
    b = s.channels[0].binding
    from kalanos.analysis.models.binding import Representation

    assert b is not None
    b.representation = Representation.ANGLE
    for v in b.validations:
        if v.property == "representation":
            v.value = "angle"
    spec = MotionSpec(id="m", channel=Selector(feature="state", index=0), max_gap_s=0.1)
    with pytest.raises(Unavailable, match="period"):
        motion(episode(s), spec)
    spec.angle_period = 2 * np.pi
    assert motion(episode(s), spec).availability.value == "computed"


def test_window_visual_sampling_leaves_unsampled_training_windows_unknown():
    cam = camera()
    s = signal(values=np.arange(10, dtype=float), times=np.arange(10) / 10)
    e = episode(s, cam)
    vr = camera_read(
        audit([e], DiagnosticPlan(vision=True), vision=VisionSpec(sample_frames=2))
    )
    spec = window_spec()
    from kalanos.analysis.models.diagnostics import ModalitySpec

    spec.modalities.append(
        ModalitySpec(
            selector=Selector(feature="camera"),
            relation=ClockRelation(
                left_scope="fixture-session",
                right_scope="camera.mp4",
                domain="fixture",
                evidence="fixture",
            ),
            max_age_s=0.001,
            matching="nearest",
            require_decoded_frames=True,
        )
    )
    r = windows(e, spec, visual=[vr])
    assert r.measurements["counts"]["unknown"] == 7
    assert r.measurements["counts"]["pass"] == 0


def test_diagnostic_comparison_lists_changes_and_rejects_changed_plan():
    from kalanos.analysis.compare import compare_reports

    e = episode(signal("command"), signal())
    first = audit([e], DiagnosticPlan(timing=[pair()]))
    spec = pair()
    spec.tolerance_s = 0.001
    second = audit([e], DiagnosticPlan(timing=[spec]))
    comparison = compare_reports(first, second)
    assert "diagnostics.plan_digest" in comparison.identity_changes
    assert comparison.diagnostic_changes


def test_camera_source_scope_survives_channel_free_binding_resolution():
    from kalanos.analysis.bindings import resolve_stream
    from kalanos.analysis.diagnostics.common import scope_of
    from kalanos.assets.dictionary import load_default_dictionary

    cam = resolve_stream(
        camera(), dictionary=load_default_dictionary(), source_identity="dataset-root"
    )
    assert cam.channels == [] and scope_of(cam) == "dataset-root"
    r = audit([episode(signal(), cam)], DiagnosticPlan(vision=True))
    assert (
        next(s for s in r.episodes[0].streams if s.kind == "video").source_identity
        == "dataset-root"
    )


def test_mixed_native_units_at_large_epoch_remain_precise():
    a, b = signal("command"), signal()
    a.native_timestamps = pl.Series(
        [10**18 + i * 1000 for i in range(101)], dtype=pl.Int64
    )
    b.native_timestamps = pl.Series([10**15 + i for i in range(101)], dtype=pl.Int64)
    assert a.clock_info is not None
    assert b.clock_info is not None
    a.clock_info.native_unit = "ns"
    b.clock_info.native_unit = "us"
    r = timing(episode(a, b), pair())
    assert r.measurements["absolute_skew_p95_s"] < 1e-18


def test_rate_tracking_uses_velocity_quantity_and_native_units():
    from kalanos.analysis.models.binding import Quantity

    a, b = signal("command", command="rate"), signal()
    for s in (a, b):
        binding = s.channels[0].binding
        assert binding is not None
        binding.taxonomy_type = "proprio.joint_velocity"
        binding.quantity = Quantity.VELOCITY
        binding.unit = "rad/s"
        for v in binding.validations:
            if v.property == "quantity":
                v.value = "velocity"
            if v.property == "unit":
                v.value = "rad/s"
    spec = TrackingSpec(**pair().model_dump(), semantics="rate")
    assert tracking(episode(a, b), spec).measurements["raw_rmse"] == 0
    spec.semantics = "absolute"
    with pytest.raises(Unavailable):
        tracking(episode(a, b), spec)


def test_unmatched_review_rule_is_a_configuration_error():
    from kalanos.analysis.models.errors import MappingOverrideError

    with pytest.raises(MappingOverrideError, match="unknown check"):
        audit(
            [episode(signal())],
            DiagnosticPlan(),
            review=DiagnosticReviewPolicy(timing_max_unmatched_fraction={"typo": 0.1}),
        )


def test_review_threshold_changes_policy_identity_without_changing_plan(tmp_path):
    from kalanos.assets.bundle import prepare_configuration

    bundle = Bundle(diagnostics=DiagnosticPlan(timing=[pair()]))
    first = load_default_policy()
    second = first.model_copy(deep=True)
    second.diagnostic_reviews.timing_max_unmatched_fraction = {"pair": 0.1}
    a = prepare_configuration(
        UPath(tmp_path), bundle=bundle, policy=first, sidecar=False
    )[2]
    b = prepare_configuration(
        UPath(tmp_path), bundle=bundle, policy=second, sidecar=False
    )[2]
    assert a.policy_id.digest != b.policy_id.digest
    assert a.execution_id is not None
    assert b.execution_id is not None
    assert a.execution_id.digest == b.execution_id.digest


def test_counts_cannot_be_forged_on_report_loading():
    e = episode(
        signal(values=list(np.arange(10, dtype=float)), times=np.arange(10) / 10)
    )
    r = audit([e], DiagnosticPlan(windows=[window_spec()]))
    data = r.model_dump(mode="json")
    data["diagnostics"]["results"][0]["measurements"]["counts"]["pass"] += 1
    with pytest.raises(ValidationError, match="reconcile"):
        Report.model_validate(data)


def test_a_result_for_an_unknown_episode_is_refused_on_report_loading():
    report = audit([episode(camera())], DiagnosticPlan(vision=True))
    data = report.model_dump(mode="json")
    data["diagnostics"]["results"][0]["episode_id"] = "ghost"
    with pytest.raises(ValidationError, match="not in the report"):
        Report.model_validate(data)


def test_example_bundle_loads_through_cli():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "docs/examples/diagnostics.yaml"
    from kalanos.assets.bundle import load_bundle

    bundle = load_bundle(UPath(path))
    assert bundle.diagnostics is not None
    assert bundle.diagnostics.windows[0].id == "train"
    result = CliRunner().invoke(app, ["profiles", "validate", str(path)])
    assert result.exit_code == 0


def test_a_visual_preview_is_one_webp_of_the_blurriest_frame():
    import base64

    sharp = np.indices((16, 16)).sum(axis=0).astype(np.uint8) * 10
    flat = np.full((16, 16), 120, dtype=np.uint8)
    frames = [np.stack([sharp] * 3, axis=2) for _ in range(10)]
    frames[5] = np.stack([flat] * 3, axis=2)
    cam = camera().model_copy(update={"payload": SyntheticFrames(frames=frames)})
    report = audit(
        [episode(cam)],
        DiagnosticPlan(vision=True),
        vision=VisionSpec(sample_frames=10, preview_size=16),
    )
    r = camera_read(report)
    assert r.measurements["preview_row"] == 5
    previews = [f for f in r.evidence["frames"] if "thumbnail_webp_base64" in f]
    assert [f["source_row"] for f in previews] == [5]
    webp = base64.b64decode(previews[0]["thumbnail_webp_base64"])
    assert webp[:4] == b"RIFF" and webp[8:12] == b"WEBP"
    assert "thumbnail_png_base64" not in report.model_dump_json()
    page = render_html(report)
    assert "data:image/webp;base64," in page
    assert "data:image/png" not in page
    off = camera_read(
        audit(
            [episode(cam)],
            DiagnosticPlan(vision=True),
            vision=VisionSpec(preview_frames=0),
        )
    )
    assert off.measurements["preview_row"] is None
    assert not any("thumbnail_webp_base64" in f for f in off.evidence["frames"])


def test_episode_diagnostics_are_stored_once():
    wrist = camera().model_copy(update={"source_field": "wrist"})
    report = audit([episode(signal(), camera(), wrist)], DiagnosticPlan(vision=True))
    data = json.loads(report.model_dump_json())
    assert not any("diagnostics" in e for e in data["episodes"])
    assert report.diagnostics is not None
    vision = [r for r in report.diagnostics.results if r.kind == "vision"]
    assert len(vision) == 2
    assert {r.episode_id for r in vision} == {"e"}
    coverage = report.episodes[0].coverage
    assert coverage is not None
    computed = {r.key: r.computed for r in coverage.metrics}
    assert all(computed[f"diagnostics.vision.{r.id}"] == 1 for r in vision)


def test_tracking_preview_is_bounded_and_retains_command_response():
    from kalanos.analysis.diagnostics.previews import tracking_preview

    r = tracking(
        episode(signal("command", command="absolute"), signal()),
        TrackingSpec(**pair().model_dump(), semantics="absolute"),
    )
    preview = tracking_preview(r)
    assert preview is not None
    assert preview["expected"] == preview["observed"]
    assert preview["samples"] <= 200
    assert r.evidence["samples"][0]["expected_response"] == 0


def test_unused_channel_review_keeps_selected_windows_pass_but_episode_review():
    e = two_channels(missing=True)
    r = audit([e], DiagnosticPlan(windows=[window_spec()]))
    eligibility = r.episodes[0].eligibility
    assert eligibility is not None
    assert r.diagnostics is not None
    assert eligibility.status.value == "review"
    assert r.diagnostics.results[0].measurements["counts"]["pass"] == 7
    assert Report.model_validate_json(r.model_dump_json()) == r


@pytest.mark.parametrize("consequence", ["review", "block"])
@pytest.mark.parametrize("by_name", [False, True])
def test_channel_findings_only_affect_consumed_indices(consequence, by_name):
    e = two_channels()
    f = finding(consequence=consequence, source_index=None if by_name else 1)
    spec = window_spec()
    assert windows(e, spec, [f]).measurements["counts"]["pass"] == 7
    spec.modalities[0].selector.index = 1
    expected = "blocked" if consequence == "block" else "review"
    assert windows(e, spec, [f]).measurements["counts"][expected] == 7
    spec.modalities[0].selector.index = None
    assert windows(e, spec, [f]).measurements["counts"][expected] == 7


@pytest.mark.parametrize(
    "updates",
    [
        {"episode_id": "other"},
        {"source_path": "elsewhere.csv"},
        {"source_field": "different"},
        {"instance": "other-arm"},
    ],
)
def test_findings_from_other_subjects_do_not_leak(updates):
    f = finding(source_index=0, channel="value", **updates)
    assert (
        windows(two_channels(), window_spec(), [f]).measurements["counts"]["pass"] == 7
    )


@pytest.mark.parametrize("episode_wide", [False, True])
def test_broad_findings_still_propagate(episode_wide):
    f = finding(
        source_index=None,
        channel=None,
        source_path=None if episode_wide else "fixture.csv",
        source_field=None if episode_wide else "state",
    )
    assert (
        windows(two_channels(), window_spec(), [f]).measurements["counts"]["review"]
        == 7
    )


@pytest.mark.parametrize("shared", [False, True])
def test_a_finding_shared_by_the_consumed_stream_marks_its_windows(shared):
    """Verify a finding kept on another stream reaches the streams under `shared_by`."""
    entry = {
        "stream": "proprio.joint_position",
        "source_field": "state",
        "instance": None,
    }
    f = finding(
        source_path="other.parquet",
        source_field="different",
        stream="unmapped.different",
        source_index=None,
        channel=None,
        evidence={"shared_by": [entry]} if shared else {},
    )
    counts = windows(two_channels(), window_spec(), [f]).measurements["counts"]
    assert counts["review" if shared else "pass"] == 7


def test_selected_channel_intervals_only_mark_overlapping_windows():
    f = finding(
        source_index=0,
        channel="value",
        support=support_for(list(range(10)), [(4, 5)]),
    )
    counts = windows(two_channels(), window_spec(), [f]).measurements["counts"]
    assert counts == {"pass": 3, "blocked": 0, "review": 4, "unknown": 0}


@pytest.mark.parametrize("unit", ["ns", "us", "ms"])
@pytest.mark.parametrize("epoch", [False, True])
@pytest.mark.parametrize("rate", [10, 12.5])
def test_causal_windows_match_exact_native_grid_without_roundoff(unit, epoch, rate):
    origin = {"ns": 10**18, "us": 10**15, "ms": 10**12}[unit] if epoch else 0
    e = episode(native_signal(unit, origin, rate=rate))
    spec = window_spec()
    spec.sample_rate_hz = rate
    spec.max_gap_s = 1 / rate
    spec.modalities[0].matching = "previous"
    spec.modalities[0].max_age_s = 0
    r = windows(e, spec)
    assert r.measurements["counts"] == {
        "pass": 7,
        "blocked": 0,
        "review": 0,
        "unknown": 0,
    }
    assert r.evidence["windows"][0]["consumed"][0]["source_rows"] == [0, 1, 2, 3]
    assert DiagnosticResult.model_validate_json(r.model_dump_json()) == r


def test_float_native_origin_is_subtracted_without_manufacturing_an_age():
    s = signal(
        values=list(np.arange(10, dtype=float)), times=[1 + i / 10 for i in range(10)]
    )
    spec = window_spec()
    spec.modalities[0].matching = "previous"
    spec.modalities[0].max_age_s = 0
    assert windows(episode(s), spec).measurements["counts"]["pass"] == 7


@pytest.mark.parametrize("future", [1, 100])
def test_causal_matching_does_not_accept_a_genuinely_future_native_tick(future):
    left, right = native_signal(), native_signal(feature="camera-state")
    right.native_timestamps = right.native_timestamps + future
    spec = window_spec()
    spec.modalities = [
        ModalitySpec(
            selector=Selector(feature="camera-state", index=0),
            relation=relation(),
            matching="previous",
            max_age_s=0.00001,
        )
    ]
    assert windows(episode(left, right), spec).measurements["counts"]["blocked"] == 7


def test_causal_matching_preserves_a_distinct_future_float_timestamp():
    left = signal(values=list(np.arange(10, dtype=float)), times=np.arange(10) / 10)
    times = list(np.arange(10) / 10)
    times[3] = float(np.nextafter(0.3, np.inf))
    right = signal("camera-state", values=list(np.arange(10, dtype=float)), times=times)
    spec = window_spec()
    spec.modalities = [
        ModalitySpec(
            selector=Selector(feature="camera-state", index=0),
            relation=relation(),
            matching="previous",
            max_age_s=0.00001,
        )
    ]
    counts = windows(episode(left, right), spec).measurements["counts"]
    assert counts == {"pass": 3, "blocked": 4, "review": 0, "unknown": 0}


@pytest.mark.parametrize("late", [False, True])
def test_exact_max_age_boundary_is_inclusive_without_widening_it(late):
    left, right = native_signal(), native_signal(feature="camera-state")
    assert right.native_timestamps is not None
    right.native_timestamps = right.native_timestamps - 10_000_000 - int(late)
    spec = window_spec()
    spec.modalities = [
        ModalitySpec(
            selector=Selector(feature="camera-state", index=0),
            relation=relation(),
            matching="previous",
            max_age_s=0.01,
        )
    ]
    status = "blocked" if late else "pass"
    assert windows(episode(left, right), spec).measurements["counts"][status] == 7


def test_mixed_units_and_declared_affine_transform_match_exactly():
    left = native_signal("ns", 10**18)
    right = native_signal("us", 10**15, feature="camera-state")
    # Right runs at half the left rate; the declared relation maps it exactly.
    right.native_timestamps = pl.Series([10**15 + i * 50_000 for i in range(10)])
    spec = window_spec()
    spec.modalities = [
        ModalitySpec(
            selector=Selector(feature="camera-state", index=0),
            relation=relation(drift_ppm=1_000_000, anchor_s=1_000_000_000),
            matching="previous",
            max_age_s=0,
        )
    ]
    assert windows(episode(left, right), spec).measurements["counts"]["pass"] == 7


def test_window_summary_must_match_the_recorded_statuses():
    r = windows(
        two_channels(), window_spec(), [finding(source_index=0, channel="value")]
    )
    data = r.model_dump(mode="json")
    data["measurements"]["counts"] = {
        "pass": 7,
        "blocked": 0,
        "review": 0,
        "unknown": 0,
    }
    with pytest.raises(ValidationError, match="window"):
        DiagnosticResult.model_validate(data)


@pytest.mark.parametrize(
    "change",
    ["missing", "duplicate", "invalid_status", "invalid_bounds", "absent_records"],
)
def test_window_evidence_requires_complete_unique_valid_records(change):
    data = windows(two_channels(), window_spec()).model_dump(mode="json")
    records = data["evidence"]["windows"]
    if change == "missing":
        records.pop()
    elif change == "duplicate":
        records[1] = deepcopy(records[0])
    elif change == "invalid_status":
        records[0]["status"] = "approved"
    elif change == "invalid_bounds":
        records[0]["grid_end_exclusive"] = records[0]["grid_start"]
    else:
        del data["evidence"]["windows"]
    with pytest.raises(ValidationError, match="window"):
        DiagnosticResult.model_validate(data)


def test_budget_unknowns_reconcile_with_examined_records_on_roundtrip():
    r = windows(two_channels(), window_spec(max_windows=2))
    assert r.measurements["counts"] == {
        "pass": 2,
        "blocked": 0,
        "review": 0,
        "unknown": 5,
    }
    assert DiagnosticResult.model_validate_json(r.model_dump_json()) == r


def test_missing_extra_only_changes_eligibility_when_capability_required(monkeypatch):
    e = episode(signal())
    plan = DiagnosticPlan(
        motion=[
            MotionSpec(
                id="shape", channel=Selector(feature="state", index=0), max_gap_s=0.11
            )
        ]
    )
    original = builtins.__import__

    def no_numpy(name, *args, **kwargs):
        """Simulate a plain installation without altering the environment."""
        if name == "numpy" or name.startswith("numpy."):
            raise ImportError("missing optional NumPy")
        return original(name, *args, **kwargs)

    # Each ndarray reduction imports numpy._core._methods on its own first call.
    # Warm the ones the duplicate fingerprint uses, so the patch only hides numpy
    # from kalanos.
    warm = np.zeros((1, 1))
    warm.all()
    warm.mean(axis=1)
    warm.var(axis=1)
    monkeypatch.setattr(builtins, "__import__", no_numpy)
    optional = audit([e], plan)
    required = audit(
        [e], plan, RequirementsSection(required_capabilities=["motion_shape"])
    )
    assert optional.eligibility_counts is not None
    assert required.eligibility_counts is not None
    assert optional.eligibility_counts.pass_count == 1
    assert required.eligibility_counts.unknown == 1
    for report in (optional, required):
        assert report.diagnostics is not None
        result = report.diagnostics.results[0]
        assert result.reason is not None
        assert result.availability.value == "unavailable"
        assert "kalanos[numeric]" in result.reason
