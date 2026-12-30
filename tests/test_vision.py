"""Verifies the vision metrics skip what they would misread, and share one sample."""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import dataclasses
import json
import math
import random
import shutil
from contextlib import closing
from fractions import Fraction
from pathlib import Path
from typing import Any

# External
import polars as pl
import pytest
from fsspec.implementations.memory import MemoryFile, MemoryFileSystem
from upath import UPath

# Internal
import kalanos.api
from kalanos.analysis.adapters import video
from kalanos.analysis.adapters.video import (
    ContainerHeader,
    DeclaredFormat,
    DecodeFailed,
    ReadInterrupted,
    SegmentPackets,
    VideoPayload,
)
from kalanos.analysis.coverage import coverage_lines, state_of, vision_metric_coverage
from kalanos.analysis.execution import use_tier
from kalanos.analysis.metrics import vision
from kalanos.analysis.metrics.continuity import (
    _plan_cuts,
    _window_thumbnails,
    cut_count,
)
from kalanos.analysis.metrics.registry import run_episode_metrics, run_stream_metrics
from kalanos.analysis.metrics.vision import (
    blank_frame_pct,
    bright_frame_pct,
    camera_frames,
    camera_stream_present,
    contrast_score,
    corrupt_frame_pct,
    dark_frame_pct,
    delivery_spec_met,
    exposure_level,
    exposure_shift_pct,
    footage_vector,
    frame_count_vs_timebase,
    frames_readable,
    frozen_frame_pct,
    max_gap_s,
    pts_defect_pct,
    sharpness_score,
    still_scene_pct,
    video_format_consistency,
)
from kalanos.analysis.models.binding import RequirementsSection
from kalanos.analysis.models.coverage import Availability
from kalanos.analysis.models.diagnostics import DeliverySpec, VisionSpec
from kalanos.analysis.models.domain import (
    Clock,
    Episode,
    FramePayload,
    Kind,
    MappingSource,
    SourceOrder,
    Stream,
    TimestampDtype,
)
from kalanos.analysis.models.eligibility import BlockingRoute, Consequence
from kalanos.analysis.models.metrics import (
    EpisodeContext,
    MetricResult,
    MetricStatus,
    StreamContext,
)
from kalanos.analysis.models.provenance import ExecutionTier
from kalanos.analysis.models.report import CameraSummary, GradedEpisode
from kalanos.analysis.models.scoring import Finding
from kalanos.analysis.models.support import TemporalSupport
from kalanos.analysis.reporting.assemble import (
    grade_episode,
    grade_stream,
    scope_policy,
)
from kalanos.analysis.scoring.cameras import (
    _TOO_FEW_FOOTAGE,
    FootageVariation,
    camera_key,
    camera_samples,
    compare_cameras,
)
from kalanos.analysis.scoring.score import score_episode
from kalanos.assets.dictionary import load_default_dictionary
from kalanos.assets.policy import load_default_policy
from kalanos.testing import (
    check_metric,
    clean_frames,
    clean_recording,
    clip_frames,
    freeze_frames,
    stream_context,
)
from kalanos.testing.injectors import SyntheticFrames, blur_frames

# Local
from helpers import (
    LEROBOT_FIXTURE,
    LEROBOT_V2_0_FIXTURE,
    LEROBOT_V2_1_FIXTURE,
    all_noise,
    noise_frame,
    replaced_frames,
    scene_frames,
    shapes_scene,
)


numpy = pytest.importorskip("numpy")


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

LEROBOT_VIDEO = (
    LEROBOT_FIXTURE / "videos" / "observation.images.up" / "chunk-000" / "file-000.mp4"
)

VISION_METRICS = [
    sharpness_score,
    exposure_shift_pct,
    frame_count_vs_timebase,
    pts_defect_pct,
    max_gap_s,
    frames_readable,
]

ACTION_TYPE = "action.joint_position_command"

# Vision metrics the default policy grades in every scope.
STRUCTURAL_VISION_METRICS = frozenset(
    key
    for key, entry in load_default_policy().metrics.items()
    if entry.graded_in_every_scope
)


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _video_stream(payload: VideoPayload, frames: int) -> Stream:
    """Build a `Kind.VIDEO` stream with `frames` timestamps over `payload`."""

    return Stream(
        taxonomy_type="unmapped.observation.images.up",
        kind=Kind.VIDEO,
        timestamps=pl.Series("time_s", [index / 30 for index in range(frames)]),
        timestamp_dtype=TimestampDtype.FLOAT64,
        payload=payload,
        source_path=payload.path,
        clock=Clock.UNKNOWN,
        is_regular=True,
        channels=[],
    )


def _moving_actions(samples: int) -> Stream:
    """A 30 Hz action stream whose sine channels move throughout."""

    return clean_recording(hz=30.0, samples=samples, taxonomy_type=ACTION_TYPE)


def _with_frames(stream: Stream, frames: list, start: int, end: int) -> Stream:
    """Copy `stream` with its frames in `[start, end)` replaced by those of `frames`."""

    assert isinstance(stream.payload, SyntheticFrames)
    spliced = list(stream.payload.frames)
    spliced[start:end] = frames[start:end]
    return stream.model_copy(update={"payload": SyntheticFrames(frames=spliced)})


def _flickering(scale: float, freeze: tuple[int, int] | None = None) -> Stream:
    """100 frames of fixed noise scaled by `scale`, a corner flickering by one level.

    With `freeze=(start, end)`, frames `start` to `end - 1` all repeat frame `start`.
    """

    base = (
        (numpy.random.default_rng(42).integers(0, 256, (64, 64, 3)) * scale)
        .round()
        .astype(numpy.uint8)
    )
    frames = []
    for index in range(100):
        frame = base.copy()
        frame[:16, :16] = numpy.minimum(
            frame[:16, :16].astype(numpy.int16) + index % 2, 255
        ).astype(numpy.uint8)
        frames.append(frame)
    if freeze is not None:
        start, end = freeze
        frames[start:end] = [frames[start]] * (end - start)
    return clean_frames(frames=100, height=64, width=64).model_copy(
        update={"payload": SyntheticFrames(frames=frames)}
    )


def _full_scan_freeze(stream: Stream):
    """Grade `frozen_frame_pct` over every frame of `stream`, with moving actions."""

    return frozen_frame_pct(
        stream_context(
            stream, episode_streams=[_moving_actions(100)], full_frame_scan=True
        )
    )


def _large_camera(blur: bool = False) -> Stream:
    """10 frames of `shapes_scene` at 1452x1452, over the 2,097,152 pixels of 2 ** 21.

    With `blur`, each frame gets a 9x9 box blur.
    """

    cv2 = pytest.importorskip("cv2")
    frames = [shapes_scene(seed) for seed in range(10)]
    if blur:
        frames = [cv2.blur(frame, (9, 9)) for frame in frames]
    return clean_frames(frames=10, height=16, width=16).model_copy(
        update={"payload": SyntheticFrames(frames=frames)}
    )


def _write_paced_video(path: UPath, pts: list[int], vary: bool = False) -> None:
    """Encode one 64x64 gray frame at each of `pts`, in ticks of 1/30 s, at 30 fps.

    With `vary`, each frame is a ramp whose level follows its tick,
    so no two frames look alike and none reads as blank.
    """

    av = pytest.importorskip("av")

    container = av.open(str(path), "w")
    stream = container.add_stream("libx264", rate=30, options={"bf": "0"})
    stream.width = stream.height = 64
    stream.pix_fmt = "yuv420p"
    stream.codec_context.time_base = Fraction(1, 30)
    for tick in pts:
        pixels = numpy.full((64, 64, 3), 128, dtype=numpy.uint8)
        if vary:
            ramp = 20 + (tick * 7) % 150 + numpy.arange(64)
            pixels[:] = ramp[None, :, None].astype(numpy.uint8)
        frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
        frame.pts = tick
        frame.time_base = Fraction(1, 30)
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def _paced_camera(
    path: UPath,
    pts: list[int],
    source_field: str,
    frames: int | None = None,
    start: int = 0,
    whole_file: bool = True,
) -> Stream:
    """Encode `pts` to `path` as a camera of `frames` timestamps `index / 30`.

    `frames` defaults to one per pts; the segment starts at tick `start`.
    """

    _write_paced_video(path, pts)
    frames = len(pts) if frames is None else frames
    payload = VideoPayload(
        path=path,
        frame_count=frames,
        start_s=start / 30,
        end_s=(start + frames) / 30,
        whole_file=whole_file,
    )
    return _video_stream(payload, frames).model_copy(
        update={
            "taxonomy_type": f"unmapped.observation.images.{source_field}",
            "source_field": source_field,
        }
    )


def _skew(*cameras: Stream):
    """Run `camera_sync_skew_ms` over one episode holding `cameras`."""

    return run_episode_metrics(
        EpisodeContext(episode=Episode(id="episode_0", streams=list(cameras)))
    )["camera_sync_skew_ms"]


def _grade(stream: Stream, policy):
    """Grade `stream` under `policy`, returning its findings by metric id."""

    _graded, findings = grade_stream(
        stream, policy=policy, is_regular=True, episode_id="episode_0", category=None
    )
    return {finding.metric_id: finding for finding in findings}


def _assert_not_applicable(result) -> str:
    """Assert `result` is `not_applicable` with a reason, and return that reason."""

    assert result.status == MetricStatus.NOT_APPLICABLE
    reason = result.evidence["reason"]
    assert isinstance(reason, str) and reason
    return reason


def _fail_after_the_first_frame(monkeypatch, failure: type[DecodeFailed]) -> None:
    """Make every video read yield its first frame and then raise `failure`."""

    windows = VideoPayload._windows

    def failing(self, *args, **kwargs):
        with closing(windows(self, *args, **kwargs)) as frames:
            for count, item in enumerate(frames):
                if count:
                    raise failure(f"{self.path}: corrupt packet")
                yield item

    monkeypatch.setattr(VideoPayload, "_windows", failing)


def _fail_the_packet_probe(monkeypatch, failure: type[DecodeFailed]) -> None:
    """Make every packet probe raise `failure`."""

    def failing(self):
        raise failure(f"{self.path}: unreadable packet")

    monkeypatch.setattr(VideoPayload, "packet_times", failing)


def _scopes():
    """The packaged policy under a video scope and under the default scope."""

    video_scope = scope_policy(
        load_default_policy(),
        RequirementsSection(required_capabilities=["sampled_video_quality"]),
    )
    return video_scope, scope_policy(load_default_policy(), RequirementsSection())


def _grade_camera(stream: Stream, policy, full_frame_scan: bool = False):
    """Grade `stream` under `policy`, returning its metrics and its findings by id."""

    graded, findings = grade_stream(
        stream,
        policy=policy,
        is_regular=True,
        episode_id="episode_0",
        category=None,
        full_frame_scan=full_frame_scan,
    )
    return graded, {finding.metric_id: finding for finding in findings}


def _assert_blocks_the_camera(finding: Finding, stage: str, message: str) -> None:
    """Assert `finding` blocks by contract, naming the camera, file and `stage`."""

    assert (finding.consequence, finding.route) == (
        Consequence.BLOCK,
        BlockingRoute.CONTRACT,
    )
    assert finding.source_field == CAMERA_FIELD
    assert finding.source_path is not None
    assert finding.source_path.endswith(LEROBOT_VIDEO.name)
    assert finding.evidence["stage"] == stage
    assert message in finding.evidence["reason"]


def _eligibility_reasons(report) -> list[set[str]]:
    """Each episode's eligibility reason ids."""

    return [
        {reason.id for reason in episode.eligibility.reasons}
        for episode in report.episodes
    ]


def _with_payload(frames: list) -> Stream:
    """Build a 30-frame clean stream carrying `frames` instead.

    Parameters
    ----------
    frames : list of numpy.ndarray
        The `(height, width, 3)` uint8 frames.

    Returns
    -------
    Stream
        A copy of `clean_frames(frames=30)` with a `SyntheticFrames` payload.
    """

    return clean_frames(frames=30).model_copy(
        update={"payload": SyntheticFrames(frames=frames)}
    )


def _gray_disc(blur: int = 1) -> Any:
    """Draw a white disc on a diagonal gray gradient, box-blurred `blur` x `blur`.

    Parameters
    ----------
    blur : int
        The box blur's side; 1 leaves the frame sharp.

    Returns
    -------
    numpy.ndarray
        A `(96, 96)` uint8 frame, neither dark nor blank.
    """

    cv2 = pytest.importorskip("cv2")
    rows, columns = numpy.mgrid[0:96, 0:96]
    gray = ((columns + rows) + 30).astype(numpy.uint8)
    cv2.circle(gray, (40, 48), 8, 255, -1)
    return cv2.blur(gray, (blur, blur)) if blur > 1 else gray


def _plain_wall(side: int = 96) -> Any:
    """Draw a wall in focus: a faint gradient with a little pixel noise.

    Parameters
    ----------
    side : int
        The frame's height and width.

    Returns
    -------
    numpy.ndarray
        A `(side, side, 3)` uint8 frame, neither dark nor blank.
    """

    gradient = numpy.linspace(100, 130, side).round().astype(numpy.uint8)
    noise = numpy.random.default_rng(67).random((side, side)) < 0.05
    return numpy.dstack([numpy.tile(gradient, (side, 1)) + noise.astype("uint8")] * 3)


# ░█▀▀░▀█▀░█░█░▀█▀░█░█░█▀▄░█▀▀░█▀▀
# ░█▀▀░░█░░▄▀▄░░█░░█░█░█▀▄░█▀▀░▀▀█
# ░▀░░░▀▀▀░▀░▀░░▀░░▀▀▀░▀░▀░▀▀▀░▀▀▀


@pytest.fixture(autouse=True)
def _empty_vision_cache():
    """Start every test with no frames sampled, so no test reads another's."""

    vision.clear_cache()


@pytest.fixture
def _fixture_stream() -> Stream:
    """The second episode of `LEROBOT_VIDEO`, six frames starting mid-file."""

    payload = VideoPayload(
        path=LEROBOT_VIDEO, frame_count=6, start_s=8 / 30, end_s=14 / 30
    )
    return _video_stream(payload, 6)


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


def test_a_corrupt_video_is_not_applicable_and_the_stream_still_grades(tmp_path):
    """A file PyAV cannot parse degrades both readers rather than aborting the grade."""

    corrupt = UPath(tmp_path / "corrupt.mp4")
    corrupt.write_bytes(random.Random(42).randbytes(4096))
    stream = _video_stream(
        VideoPayload(path=corrupt, frame_count=6, start_s=0.0, end_s=6 / 30), 6
    )

    graded, _findings = grade_stream(
        stream,
        policy=load_default_policy(),
        is_regular=True,
        episode_id="episode_0",
        category=None,
    )

    _assert_not_applicable(graded.metrics["sharpness_score"])
    _assert_not_applicable(graded.metrics["frame_count_vs_timebase"])
    assert graded.metrics["sharpness_score"].availability == Availability.UNAVAILABLE


def test_a_short_video_blocks_in_every_scope():
    """A frame-count mismatch blocks through its contract in either scope."""

    truncated = _video_stream(
        VideoPayload(path=LEROBOT_VIDEO, frame_count=8, start_s=8 / 30, end_s=16 / 30),
        8,
    )
    video_scope = scope_policy(
        load_default_policy(),
        RequirementsSection(required_capabilities=["sampled_video_quality"]),
    )
    default_scope = scope_policy(load_default_policy(), RequirementsSection())
    metric_id = "vision.frame_count_vs_timebase"

    for scoped in (video_scope, default_scope):
        finding = _grade(truncated, scoped)[metric_id]
        assert (finding.consequence, finding.route) == (
            Consequence.BLOCK,
            BlockingRoute.CONTRACT,
        )


CAMERA_FIELD = "observation.images.up"


def _camera(
    path: UPath, declared: DeclaredFormat | None = None, start_s: float = 8 / 30
) -> Stream:
    """A six-frame camera stream over `path` from `start_s`, as a LeRobot video key."""

    payload = VideoPayload(
        path=path,
        frame_count=6,
        start_s=start_s,
        end_s=start_s + 6 / 30,
        declared=declared,
    )
    return _video_stream(payload, 6).model_copy(update={"source_field": CAMERA_FIELD})


def _frameless_mp4(path: UPath) -> UPath:
    """Write an mp4 whose one h264 stream holds no frame."""

    av = pytest.importorskip("av")
    # Without empty_moov the muxer drops a track that never received a packet.
    with av.open(str(path), "w", options={"movflags": "empty_moov"}) as out:
        stream = out.add_stream("h264", rate=30)
        stream.width, stream.height, stream.pix_fmt = 32, 32, "yuv420p"
        out.start_encoding()
    return path


def _unreadable(tmp_path) -> UPath:
    """Random bytes no demuxer recognises."""

    corrupt = UPath(tmp_path / "corrupt.mp4")
    corrupt.write_bytes(random.Random(42).randbytes(4096))
    return corrupt


@pytest.mark.parametrize(
    "build",
    [
        lambda tmp_path: _camera(UPath(tmp_path / "absent.mp4")),
        lambda tmp_path: _camera(_unreadable(tmp_path)),
        lambda tmp_path: _camera(_frameless_mp4(UPath(tmp_path / "frameless.mp4"))),
        # A shared file that ends before this episode's segment begins.
        lambda tmp_path: _camera(LEROBOT_VIDEO, start_s=500.0),
        lambda tmp_path: _camera(UPath("memory://videos/absent.mp4")),
    ],
    ids=["missing", "unreadable", "frameless", "segment_past_the_end", "remote"],
)
def test_an_absent_camera_blocks_in_every_scope(tmp_path, build):
    """A camera with no first frame to read blocks through its contract, naming it."""

    stream = build(tmp_path)
    video_scope = scope_policy(
        load_default_policy(),
        RequirementsSection(required_capabilities=["sampled_video_quality"]),
    )
    default_scope = scope_policy(load_default_policy(), RequirementsSection())
    metric_id = "vision.camera_stream_present"

    for scoped in (video_scope, default_scope):
        finding = _grade(stream, scoped)[metric_id]
        assert (finding.consequence, finding.route) == (
            Consequence.BLOCK,
            BlockingRoute.CONTRACT,
        )
        assert finding.source_field == CAMERA_FIELD
        assert "vision.frames_readable" not in _grade(stream, scoped)


@pytest.mark.parametrize("failing", ["open", "read"])
def test_a_network_error_leaves_presence_unknown_and_uncached(monkeypatch, failing):
    """A remote read that fails outside the file neither blocks nor sticks."""

    remote = UPath("memory://videos/flaky.mp4")
    remote.write_bytes(LEROBOT_VIDEO.read_bytes())
    stream = _camera(remote)
    video_scope = scope_policy(
        load_default_policy(),
        RequirementsSection(required_capabilities=["sampled_video_quality"]),
    )

    def unreachable(*_args, **_kwargs):
        """Fail as a hub answering 503 does."""

        raise ConnectionError("503 Service Unavailable")

    target = MemoryFileSystem if failing == "open" else MemoryFile
    method = "_open" if failing == "open" else "read"
    try:
        with monkeypatch.context() as patched:
            patched.setattr(target, method, unreachable)
            result = camera_stream_present(stream_context(stream))
            findings = _grade(stream, video_scope)

        assert result.value is None
        assert result.availability == Availability.UNAVAILABLE
        assert "vision.camera_stream_present" not in findings
        assert camera_stream_present(stream_context(stream)).value == 1.0
    finally:
        video.close_video_files()
        remote.unlink()


def test_a_dropped_first_frame_is_still_present(tmp_path):
    """A segment whose first frame the encoder dropped reads its next one."""

    path = UPath(tmp_path / "dropped.mp4")
    _write_paced_video(path, [tick for tick in range(20) if tick != 8])

    result = camera_stream_present(stream_context(_camera(path)))

    assert result.value == 1.0
    assert result.evidence["reason"] is None


def test_an_unverifiable_file_bound_keeps_the_read_failure(monkeypatch):
    """A header stating no length leaves the read failure as the reason, with counts."""

    monkeypatch.setattr(
        VideoPayload,
        "header",
        lambda self: ContainerHeader(width=32, height=32, fps=30.0, pix_fmt="yuv420p"),
    )

    result = camera_stream_present(
        stream_context(_camera(LEROBOT_VIDEO, start_s=500.0))
    )

    assert result.value == 0.0
    assert result.evidence["reason"] == "no frame could be decoded"
    assert "file_bounds_s" not in result.evidence
    assert result.evidence["declared_window_s"] == [500.0, 500.0 + 6 / 30]
    assert (result.evidence["observed_frames"], result.evidence["expected_frames"]) == (
        0,
        6,
    )
    assert result.evidence["window_check"] == "unverified"


def test_an_unopenable_header_leaves_the_window_unverified(monkeypatch):
    """An unreadable header keeps its failure as the reason, the window unverified."""

    def unopenable(self):
        """Fail as a container that cannot be opened does."""

        raise DecodeFailed("cannot open container")

    monkeypatch.setattr(VideoPayload, "header", unopenable)

    result = camera_stream_present(
        stream_context(_camera(LEROBOT_VIDEO, start_s=500.0))
    )

    assert result.value == 0.0
    assert result.evidence["reason"] == "cannot open container"
    assert result.evidence["window_check"] == "unverified"
    assert "file_bounds_s" not in result.evidence


def test_a_failure_inside_the_window_is_checked_inside(monkeypatch):
    """A window the file's bounds cover keeps the read failure, checked inside."""

    monkeypatch.setattr(
        VideoPayload,
        "header",
        lambda self: ContainerHeader(
            width=32,
            height=32,
            fps=30.0,
            pix_fmt="yuv420p",
            duration_s=1000.0,
            start_s=0.0,
        ),
    )

    result = camera_stream_present(
        stream_context(_camera(LEROBOT_VIDEO, start_s=500.0))
    )

    assert result.value == 0.0
    assert result.evidence["reason"] == "no frame could be decoded"
    assert result.evidence["window_check"] == "inside"
    assert "file_bounds_s" not in result.evidence


@pytest.mark.parametrize(
    ("start_s", "file_start", "outside"),
    [(0.0, 0.0, False), (4.4, 0.0, True), (4.4 - 1e-6, 0.0, True), (0.0, 10.0, True)],
    ids=["at_end", "past_end", "just_short_of_end", "before_start"],
)
def test_a_window_ending_at_the_file_end_is_inside(start_s, file_start, outside):
    """A window ending where its file ends is inside; one within half a frame of
    the end, or ending before the file starts, is outside."""

    payload = VideoPayload(
        path=LEROBOT_VIDEO, frame_count=66, start_s=start_s, end_s=start_s + 4.4
    )
    header = ContainerHeader(
        width=16,
        height=16,
        fps=15.0,
        pix_fmt="yuv420p",
        duration_s=4.4,
        start_s=file_start,
    )

    bounds = vision._window_outside_file(payload, header)

    expected = (file_start, pytest.approx(file_start + 4.4))
    assert bounds == (expected if outside else None)


def test_presence_reads_the_shared_decode_and_format_decodes_none(monkeypatch):
    """Presence takes its first frame from the vision read; format reads no frame."""

    calls: list[int] = []
    gray_windows = VideoPayload.gray_windows

    def counting(self, windows, size, native=frozenset(), **caps):
        calls.append(0)
        for item in gray_windows(self, windows, size, native, **caps):
            calls[-1] += 1
            yield item

    monkeypatch.setattr(VideoPayload, "gray_windows", counting)
    ctx = stream_context(_camera(LEROBOT_VIDEO, DeclaredFormat(fps=30.0)))

    sharpness_score(ctx)
    assert len(calls) == 1
    assert camera_stream_present(ctx).value == 1.0
    assert video_format_consistency(ctx).value == 0.0
    assert len(calls) == 1


def _indexed_decodes(monkeypatch) -> list[list[int]]:
    """Record the frame indices each `VideoPayload.gray_windows` call yields."""

    calls: list[list[int]] = []
    gray_windows = VideoPayload.gray_windows

    def recording(self, windows, size, native=frozenset(), **caps):
        calls.append([])
        counts = [0] * len(windows)
        for item in gray_windows(self, windows, size, native, **caps):
            position = item[0]
            calls[-1].append(windows[position][0] + counts[position])
            counts[position] += 1
            yield item

    monkeypatch.setattr(VideoPayload, "gray_windows", recording)
    return calls


def test_every_camera_metric_shares_one_decode(monkeypatch, tmp_path):
    """The vision metrics, cut_count and presence decode each frame once in all."""

    calls = _indexed_decodes(monkeypatch)
    camera = _paced_camera(UPath(tmp_path / "paced.mp4"), list(range(60)), "up")
    ctx = stream_context(camera, episode_streams=[camera, _moving_actions(60)])

    results = run_stream_metrics(ctx)

    assert results["cut_count"].status == MetricStatus.REPORT_ONLY
    assert results["camera_stream_present"].value == 1.0
    # Sixty frames make one vision window, which holds every cut window too.
    assert calls == [list(range(60))]


def test_a_dropped_first_frame_is_present_with_one_sample(tmp_path):
    """With no sampled range at a dropped first frame, presence reads one alone."""

    path = UPath(tmp_path / "dropped.mp4")
    pts = [tick for tick in range(80) if tick != 8]
    camera = _paced_camera(path, pts, CAMERA_FIELD, frames=60, start=8)

    result = camera_stream_present(stream_context(camera, vision_samples=1))

    assert result.value == 1.0
    assert result.evidence["reason"] is None


def test_a_failure_between_ranges_leaves_presence_to_read_alone(monkeypatch, tmp_path):
    """A stop the shared read cannot place leaves presence to read its first frame."""

    path = UPath(tmp_path / "dropped.mp4")
    pts = [tick for tick in range(80) if tick != 8]
    camera = _paced_camera(path, pts, CAMERA_FIELD, frames=60, start=8)
    gray_windows = VideoPayload.gray_windows
    calls: list[int] = []

    def failing(self, windows, size, native=frozenset(), **caps):
        calls.append(1)
        for item in gray_windows(self, windows, size, native, **caps):
            if len(calls) == 1 and item[0] > 0:
                raise DecodeFailed("corrupt packet")
            yield item

    monkeypatch.setattr(VideoPayload, "gray_windows", failing)
    result = camera_stream_present(stream_context(camera, vision_samples=1))

    assert result.value == 1.0


def test_a_decode_cap_before_the_first_frame_leaves_presence_unknown(tmp_path):
    """A cap the seek preroll alone exhausts says nothing about the file."""

    camera = _paced_camera(
        UPath(tmp_path / "late.mp4"),
        list(range(100)),
        CAMERA_FIELD,
        frames=60,
        start=40,
    )
    ctx = stream_context(camera).model_copy(
        update={"vision": VisionSpec(sample_frames=2, max_decode_frames=2)}
    )

    result = camera_stream_present(ctx)

    assert result.value is None
    assert result.availability == Availability.UNAVAILABLE


@pytest.mark.parametrize(
    ("windows", "cut_windows"),
    [([(10, 30)], [(5, 20)]), ([(5, 30)], [(10, 20)])],
    ids=["cut_first", "cut_inside"],
)
def test_the_shared_read_numbers_frames_as_each_read_alone(
    tmp_path, windows, cut_windows
):
    """On video missing a frame, each window takes the frames its own read would."""

    path = UPath(tmp_path / "gap.mp4")
    _write_paced_video(path, [tick for tick in range(60) if tick != 7], vary=True)
    payload = VideoPayload(path=path, frame_count=60, start_s=0.0, end_s=2.0)
    sampled = [15, 25]
    spec = VisionSpec()
    limits: dict[str, Any] = {
        "dark_level": spec.dark_level,
        "bright_level": spec.bright_level,
        "max_decode_frames": spec.max_decode_frames,
    }

    ranges = vision._split(windows + cut_windows + [(0, 1)], 60)
    shared = vision._pass(
        payload, ranges, windows, sampled, sampled, sampled, cut_windows, **limits
    )
    alone = vision._read(payload, windows, sampled, sampled, sampled, **limits)
    cut, failure = _window_thumbnails(payload, cut_windows)

    assert isinstance(shared.frames, vision._Frames)
    assert isinstance(alone, vision._Frames)
    assert (shared.frames.pts, shared.frames.luma_sha256) == (
        alone.pts,
        alone.luma_sha256,
    )
    [(start, diffs)] = shared.frames.diffs
    assert start == alone.diffs[0][0]
    assert numpy.array_equal(diffs, alone.diffs[0][1])
    assert (shared.cut_failure, failure) == (None, None)
    assert shared.cut.keys() == cut.keys()
    assert all(numpy.array_equal(shared.cut[index], cut[index]) for index in cut)


def test_a_failing_control_stream_fails_cut_count_alone(monkeypatch):
    """A control payload that cannot be fetched leaves the vision read whole."""

    action = _moving_actions(1000)
    assert action.payload is not None
    payload_type = type(action.payload)
    fetch = payload_type.fetch
    calls: list[int] = []

    def failing(self, *args, **kwargs):
        if self is action.payload:
            calls.append(1)
            raise OSError("503 Service Unavailable")
        return fetch(self, *args, **kwargs)

    monkeypatch.setattr(payload_type, "fetch", failing)
    ctx = stream_context(clean_frames(frames=1000), episode_streams=[action])

    assert sharpness_score(ctx).status == MetricStatus.REPORT_ONLY
    with pytest.raises(OSError):
        cut_count(ctx)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "doctored",
    [
        {"width": 64},
        {"height": 64},
        {"fps": 25.0},
        {"pix_fmt": "yuv444p"},
    ],
    ids=lambda doctored: next(iter(doctored)),
)
def test_video_format_consistency_names_each_differing_field(doctored):
    """One declared field that disagrees with the header is the one reported."""

    declared = {"width": 32, "height": 32, "fps": 30.0, "pix_fmt": "yuv420p"}
    declared.update(doctored)
    result = video_format_consistency(
        stream_context(_camera(LEROBOT_VIDEO, DeclaredFormat(**declared)))
    )

    field = next(iter(doctored))
    assert result.value == 1.0
    assert [entry["field"] for entry in result.evidence["differs"]] == [field]
    assert result.evidence["differs"][0]["declared"] == doctored[field]
    assert result.evidence["undeclared"] == []


def test_video_format_consistency_lists_undeclared_fields():
    """Undeclared fields are listed, not compared; with none declared, nothing is."""

    result = video_format_consistency(
        stream_context(_camera(LEROBOT_VIDEO, DeclaredFormat(fps=30.0)))
    )
    assert result.value == 0.0
    assert result.evidence["undeclared"] == ["width", "height", "pix_fmt"]

    _assert_not_applicable(
        video_format_consistency(stream_context(_camera(LEROBOT_VIDEO)))
    )


def _with_spec(**fields) -> StreamContext:
    """A camera context whose bundle declares a delivery spec of `fields`."""

    ctx = stream_context(_camera(LEROBOT_VIDEO))
    return ctx.model_copy(
        update={"vision": VisionSpec(delivery=DeliverySpec(**fields))}
    )


def _fixture_header() -> ContainerHeader:
    """The header of the fixture video."""

    payload = _camera(LEROBOT_VIDEO).payload
    assert isinstance(payload, VideoPayload)
    header = vision._header(payload)
    assert isinstance(header, ContainerHeader)
    assert header.fps is not None and header.codec is not None
    return header


@pytest.mark.parametrize(
    "field",
    ["min_width", "min_height", "min_fps", "min_duration_s", "codecs"],
)
def test_delivery_spec_names_each_missed_field(field):
    """One field below its minimum is the one miss, with both values."""

    header = _fixture_header()
    payload = _camera(LEROBOT_VIDEO).payload
    assert isinstance(payload, VideoPayload)
    span = payload.end_s - payload.start_s
    required, found = {
        "min_width": (header.width + 1, header.width),
        "min_height": (header.height + 1, header.height),
        "min_fps": (float(header.fps or 0) * 2, header.fps),
        "min_duration_s": (span + 1, span),
        "codecs": (["not-a-codec"], header.codec),
    }[field]

    result = delivery_spec_met(_with_spec(**{field: required}))

    assert result.value == 0.0
    (miss,) = result.evidence["misses"]
    assert miss["field"] == field
    assert miss["required"] == required
    assert miss["found"] == pytest.approx(found)


def test_delivery_spec_met_at_the_minimums():
    """A spec equal to the header's values passes, and the rate keeps its tolerance."""

    header = _fixture_header()
    result = delivery_spec_met(
        _with_spec(
            min_width=header.width,
            min_height=header.height,
            min_fps=float(header.fps or 0) * (1 + vision._FPS_REL_TOL / 2),
            min_duration_s=6 / 30,
            codecs=[str(header.codec).upper()],
        )
    )

    assert result.value == 1.0
    assert result.evidence["misses"] == []


def test_delivery_spec_lists_unstated_fields(monkeypatch):
    """A header that does not state the codec contradicts no allowed list."""

    header = dataclasses.replace(_fixture_header(), codec=None)
    monkeypatch.setattr(vision, "_header", lambda payload: header)

    result = delivery_spec_met(_with_spec(codecs=["h264"]))

    assert result.value == 1.0
    assert result.evidence["unstated"] == ["codec"]
    assert result.evidence["misses"] == []


def test_delivery_spec_not_applicable_without_a_spec():
    """The default bundle declares no spec, so nothing is checked."""

    _assert_not_applicable(delivery_spec_met(stream_context(_camera(LEROBOT_VIDEO))))
    _assert_not_applicable(delivery_spec_met(_with_spec()))


def test_a_camera_above_the_old_pixel_limit_is_measured_whole():
    """Frames of 1452x1452 are measured at native resolution, every check reporting."""

    ctx = stream_context(_large_camera())

    for metric in (sharpness_score, exposure_shift_pct, corrupt_frame_pct):
        result = metric(ctx)
        assert result.availability is None, metric.__name__
        assert result.value is not None, metric.__name__
    frames = camera_frames(ctx)
    assert frames is not None and frames.frames
    assert all(frame.shape == [1452, 1452] for frame in frames.frames)


def test_a_blurred_camera_above_the_old_pixel_limit_is_flagged():
    """Of two 1452x1452 cameras, the default policy flags only the blurred one."""

    policy = load_default_policy()

    assert "vision.sharpness_score" in _grade(_large_camera(blur=True), policy)
    assert "vision.sharpness_score" not in _grade(_large_camera(), policy)


def test_a_video_above_the_old_pixel_limit_is_measured(tmp_path):
    """A 1452x1452 video file reports sharpness, exposure shifts and corrupt frames."""

    av = pytest.importorskip("av")
    path = UPath(tmp_path / "large.mp4")
    container = av.open(str(path), "w")
    stream = container.add_stream("libx264", rate=30, options={"bf": "0"})
    stream.width = stream.height = 1452
    stream.pix_fmt = "yuv420p"
    stream.codec_context.time_base = Fraction(1, 30)
    for tick in range(3):
        frame = av.VideoFrame.from_ndarray(shapes_scene(tick), format="rgb24")
        frame.pts = tick
        frame.time_base = Fraction(1, 30)
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    payload = VideoPayload(path=path, frame_count=3, start_s=0.0, end_s=3 / 30)
    ctx = stream_context(_video_stream(payload, 3))

    for metric in (sharpness_score, exposure_shift_pct, corrupt_frame_pct):
        result = metric(ctx)
        assert result.availability is None, metric.__name__
        assert result.value is not None, metric.__name__


def test_camera_frames_parameters_leave_out_the_delivery_spec():
    """The frame evidence does not change when a spec is declared."""

    plain = camera_frames(stream_context(_camera(LEROBOT_VIDEO)))
    with_spec = camera_frames(_with_spec(min_width=1))

    assert plain is not None and with_spec is not None
    assert "delivery" not in with_spec.parameters
    assert with_spec.parameters == plain.parameters


def test_format_reads_the_header_without_numpy(monkeypatch):
    """Comparing the header needs only the decoder; presence still names numpy."""

    monkeypatch.setattr(vision, "load_numpy", lambda: None)
    stream = _camera(LEROBOT_VIDEO, DeclaredFormat(fps=30.0))

    assert video_format_consistency(stream_context(stream)).value == 0.0
    assert "numpy" in _assert_not_applicable(
        camera_stream_present(stream_context(stream))
    )


def test_vision_reads_need_opencv(monkeypatch):
    """Sampling frames needs OpenCV for the blur; comparing the header does not."""

    monkeypatch.setattr(vision, "load_cv2", lambda: None)
    stream = _camera(LEROBOT_VIDEO, DeclaredFormat(fps=30.0))

    assert video_format_consistency(stream_context(stream)).value == 0.0
    assert "OpenCV" in _assert_not_applicable(
        camera_stream_present(stream_context(stream))
    )


def test_a_field_the_container_does_not_state_is_not_a_difference(monkeypatch):
    """A header with no average rate or pixel format contradicts no declaration."""

    monkeypatch.setattr(
        VideoPayload,
        "header",
        lambda self: ContainerHeader(width=32, height=32, fps=None, pix_fmt=None),
    )
    declared = DeclaredFormat(width=32, height=32, fps=30.0, pix_fmt="yuv420p")

    result = video_format_consistency(stream_context(_camera(LEROBOT_VIDEO, declared)))

    assert result.value == 0.0
    assert result.evidence["differs"] == []
    assert result.evidence["unstated"] == ["fps", "pix_fmt"]


@pytest.mark.parametrize(
    ("found", "declared", "differs"),
    [
        (30000 / 1001, 29.97, False),
        (30.0, 30.0, False),
        (29.0, 30.0, True),
        (25.0, 30.0, True),
    ],
)
def test_fps_tolerance_absorbs_ntsc_rounding_only(found, declared, differs):
    """A rounded NTSC rate matches its declaration; a real rate change does not."""

    assert vision._fps_differs(found, declared) is differs


def test_presence_and_format_skip_in_memory_frames():
    """Frames held in memory have no file to be missing or to declare a format."""

    stream = clean_frames()
    for check in (camera_stream_present, video_format_consistency, delivery_spec_met):
        _assert_not_applicable(check(stream_context(stream)))


def test_presence_leaves_the_vision_score_unchanged_on_clean_video():
    """A readable camera grades presence under a video scope, vision score unmoved."""

    requirements = RequirementsSection(required_capabilities=["sampled_video_quality"])
    with_presence = scope_policy(load_default_policy(), requirements)
    without = load_default_policy()
    del without.metrics["vision.camera_stream_present"]
    without = scope_policy(without, requirements)
    stream = _camera(LEROBOT_VIDEO)

    def graded(policy):
        """Grade the clean camera under `policy`."""

        stream_grade, _findings = grade_stream(
            stream, policy=policy, is_regular=True, episode_id="e0", category=None
        )
        return stream_grade

    present, absent = graded(with_presence), graded(without)
    assert present.metrics["camera_stream_present"].status == MetricStatus.GOOD
    assert present.score.families["vision"] == pytest.approx(
        absent.score.families["vision"]
    )
    assert score_episode([present], {}, policy=with_presence).families[
        "vision"
    ] == pytest.approx(score_episode([absent], {}, policy=without).families["vision"])


def test_an_absent_camera_alone_gives_vision_no_score(tmp_path):
    """Presence failing with nothing else graded leaves vision unscored, not zero."""

    video_scope = scope_policy(
        load_default_policy(),
        RequirementsSection(required_capabilities=["sampled_video_quality"]),
    )
    stream_grade, _findings = grade_stream(
        _camera(UPath(tmp_path / "absent.mp4")),
        policy=video_scope,
        is_regular=True,
        episode_id="e0",
        category=None,
    )

    assert stream_grade.metrics["camera_stream_present"].points == 0.0
    assert "vision" not in stream_grade.score.families
    episode = score_episode([stream_grade], {}, policy=video_scope)
    assert "vision" not in episode.families
    assert episode.metrics["vision.camera_stream_present"].points == 0.0


def test_the_default_scope_grades_only_the_structural_vision_checks():
    """Outside a video scope only the structural checks grade, and at weight 0."""

    scoped = scope_policy(load_default_policy(), RequirementsSection())

    vision_keys = [key for key in scoped.metrics if key.startswith("vision.")]
    assert STRUCTURAL_VISION_METRICS == {
        "vision.frame_count_vs_timebase",
        "vision.camera_stream_present",
        "vision.frames_readable",
        "vision.corrupt_frame_pct",
        "vision.delivery_spec_met",
    }
    for key in vision_keys:
        entry = scoped.metrics[key]
        if key in STRUCTURAL_VISION_METRICS:
            assert (entry.report_only, entry.weight) == (False, 0), key
        else:
            assert entry.report_only, key
    video_scope = scope_policy(
        load_default_policy(),
        RequirementsSection(required_capabilities=["sampled_video_quality"]),
    )
    assert video_scope.metrics["vision.frame_count_vs_timebase"].weight == 4
    assert video_scope.metrics["vision.frames_readable"].weight == 0


def test_a_users_report_only_structural_check_stays_report_only():
    """The default scope keeps a policy's own report_only on a structural check."""

    policy = load_default_policy()
    key = "vision.frame_count_vs_timebase"
    policy.metrics[key] = policy.metrics[key].model_copy(update={"report_only": True})

    assert scope_policy(policy, RequirementsSection()).metrics[key].report_only


@pytest.mark.parametrize("truncated", [False, True], ids=["clean", "truncated"])
def test_the_structural_checks_leave_the_default_score_unchanged(truncated):
    """At weight 0 the structural checks score an episode as report-only ones do."""

    stream = (
        _video_stream(
            VideoPayload(
                path=LEROBOT_VIDEO, frame_count=8, start_s=8 / 30, end_s=16 / 30
            ),
            8,
        ).model_copy(update={"source_field": CAMERA_FIELD})
        if truncated
        else _camera(LEROBOT_VIDEO)
    )
    requirements = RequirementsSection()
    graded = scope_policy(load_default_policy(), requirements)
    reported = load_default_policy()
    for key in STRUCTURAL_VISION_METRICS:
        reported.metrics[key] = reported.metrics[key].model_copy(
            update={"report_only": True}
        )
    reported = scope_policy(reported, requirements)

    def scored(policy):
        """Grade the camera beside a clean numeric stream, scored as one episode."""

        stream_grade, findings = grade_stream(
            stream, policy=policy, is_regular=True, episode_id="e0", category=None
        )
        # Without a numeric stream the episode has no score to move.
        numeric, _findings = grade_stream(
            clean_recording(),
            policy=policy,
            is_regular=True,
            episode_id="e0",
            category=None,
        )
        episode = score_episode([stream_grade, numeric], {}, policy=policy)
        return stream_grade, findings, episode

    stream_grade, findings, episode = scored(graded)
    _reported_stream, _reported_findings, baseline = scored(reported)
    assert "vision" not in stream_grade.score.families
    assert "vision" not in episode.families
    assert episode.score is not None
    assert (episode.score, episode.n_contributing) == (
        baseline.score,
        baseline.n_contributing,
    )
    blocking = [
        finding.metric_id
        for finding in findings
        if finding.consequence == Consequence.BLOCK
    ]
    assert blocking == (["vision.frame_count_vs_timebase"] if truncated else [])


@pytest.mark.parametrize(
    "fixture",
    [LEROBOT_FIXTURE, LEROBOT_V2_0_FIXTURE, LEROBOT_V2_1_FIXTURE],
    ids=lambda fixture: fixture.name,
)
def test_the_video_fixtures_keep_their_decisions_in_the_default_scope(fixture):
    """Clean video datasets block nothing and keep a full score in the default scope."""

    report = kalanos.api.grade(str(fixture))

    assert report.gate is not None and not report.gate.failing_episodes
    assert not [
        finding
        for finding in report.findings
        if finding.metric_id in STRUCTURAL_VISION_METRICS
    ]
    assert report.readiness is not None and report.readiness.score == 100.0


def _lerobot_with_a_cut_short_video(tmp_path: Path) -> Path:
    """The tiny LeRobot v3 fixture with its shared video cut after episode 0's frames.

    Both episodes share one file: episode 0 holds frames 0-7 and episode 1 frames 8-13.
    Keeping only the first 8 leaves episode 1's declared segment with no frame in it.
    """

    av = pytest.importorskip("av")

    copy = tmp_path / "lerobot_v3_tiny"
    shutil.copytree(str(LEROBOT_FIXTURE), copy)
    video_file = copy / "videos" / CAMERA_FIELD / "chunk-000" / "file-000.mp4"
    source = video_file.with_suffix(".source.mp4")
    video_file.rename(source)
    with av.open(str(source)) as reader, av.open(str(video_file), "w") as writer:
        decoded = reader.streams.video[0]
        encoded = writer.add_stream("libx264", rate=30, options={"bf": "0"})
        encoded.width, encoded.height = decoded.width, decoded.height
        encoded.pix_fmt = "yuv420p"
        for index, frame in enumerate(reader.decode(decoded)):
            if index == 8:
                break
            frame.pts, frame.time_base = index, Fraction(1, 30)
            for packet in encoded.encode(frame):
                writer.mux(packet)
        for packet in encoded.encode():
            writer.mux(packet)
    source.unlink()
    return copy


def test_a_video_cut_short_blocks_only_the_episodes_it_lost(tmp_path):
    """A shared video that ends early blocks the episode it lost, by contract."""

    report = kalanos.api.grade(str(_lerobot_with_a_cut_short_video(tmp_path)))

    assert report.gate is not None
    failing = report.gate.failing_episodes
    assert [item.episode_id.rpartition("::")[2] for item in failing] == [
        "episode_000001"
    ]
    assert all(
        reason.endswith(tuple(f".{metric}" for metric in STRUCTURAL_VISION_METRICS))
        for reason in failing[0].reasons
    )
    findings = {
        finding.metric_id: finding
        for finding in report.findings
        if finding.episode_id is not None
        and finding.episode_id.endswith("episode_000001")
    }
    frame_count = findings["vision.frame_count_vs_timebase"]
    assert (frame_count.consequence, frame_count.route) == (
        Consequence.BLOCK,
        BlockingRoute.CONTRACT,
    )
    assert (frame_count.evidence["present"], frame_count.evidence["implied"]) == (0, 6)
    assert frame_count.source_path is not None
    assert frame_count.source_path.endswith(f"{CAMERA_FIELD}/chunk-000/file-000.mp4")
    assert findings["vision.camera_stream_present"].consequence == Consequence.BLOCK


@pytest.mark.parametrize("full_frame_scan", [False, True], ids=["sampled", "full"])
def test_a_frame_that_fails_to_decode_blocks_in_every_scope(
    monkeypatch, full_frame_scan
):
    """A frame that fails to decode after the first blocks, naming camera and file."""

    _fail_after_the_first_frame(monkeypatch, DecodeFailed)
    stream = _camera(LEROBOT_VIDEO)

    for scoped in _scopes():
        vision.clear_cache()
        graded, findings = _grade_camera(stream, scoped, full_frame_scan)
        _assert_blocks_the_camera(
            findings["vision.frames_readable"], "decode", "corrupt packet"
        )
        assert graded.metrics["sharpness_score"].availability == (
            Availability.UNAVAILABLE
        )
        assert "vision.camera_stream_present" not in findings


def test_unreadable_packets_block_in_every_scope(monkeypatch):
    """A segment whose packets cannot be demuxed blocks, naming camera and file."""

    _fail_the_packet_probe(monkeypatch, DecodeFailed)
    stream = _camera(LEROBOT_VIDEO)

    for scoped in _scopes():
        vision.clear_cache()
        _graded, findings = _grade_camera(stream, scoped)
        _assert_blocks_the_camera(
            findings["vision.frames_readable"], "demux", "unreadable packet"
        )


def test_a_failure_only_in_cut_windows_reads_as_a_defect(monkeypatch, tmp_path):
    """A frame that fails to decode in cut_count's windows alone is still a defect."""

    stream = _paced_camera(
        UPath(tmp_path / "long.mp4"), list(range(1000)), CAMERA_FIELD
    )
    ctx = stream_context(stream, episode_streams=[_moving_actions(1000)])
    windows, _sampled = vision._layout(ctx, False)
    plan = _plan_cuts(ctx)
    assert not isinstance(plan, MetricResult)
    cut_only = [
        (start, end)
        for start, end in vision._merge(windows + plan.windows, 1000)
        if not any(s < end and start < e for s, e in windows)
    ]
    failing_at = cut_only[0][0]

    gray_windows = VideoPayload.gray_windows

    def failing(self, windows, size, native=frozenset(), **caps):
        counts = [0] * len(windows)
        for item in gray_windows(self, windows, size, native, **caps):
            index = windows[item[0]][0] + counts[item[0]]
            counts[item[0]] += 1
            if index == failing_at:
                raise DecodeFailed("corrupt packet")
            yield item

    monkeypatch.setattr(VideoPayload, "gray_windows", failing)
    result = frames_readable(ctx)

    assert sharpness_score(ctx).value is not None
    assert result.value == 0.0
    assert (result.evidence["stage"], result.evidence["reason"]) == (
        "decode",
        "corrupt packet",
    )


@pytest.mark.parametrize("stage", ["decode", "demux"])
def test_a_network_interruption_reads_no_defect(monkeypatch, stage):
    """A read that fails outside the file says nothing about it, and blocks nothing."""

    if stage == "decode":
        _fail_after_the_first_frame(monkeypatch, ReadInterrupted)
    else:
        _fail_the_packet_probe(monkeypatch, ReadInterrupted)
    stream = _camera(LEROBOT_VIDEO)

    for scoped in _scopes():
        vision.clear_cache()
        graded, findings = _grade_camera(stream, scoped)
        result = graded.metrics["frames_readable"]
        assert (result.value, result.availability) == (None, Availability.UNAVAILABLE)
        assert "vision.frames_readable" not in findings
        if stage == "decode":
            assert graded.metrics["sharpness_score"].availability == (
                Availability.ERROR
            )


@pytest.mark.parametrize("probe", ["header", "packets"])
def test_a_network_failure_elsewhere_still_blocks_a_corrupt_frame(monkeypatch, probe):
    """A corrupt frame blocks though another read of its file fails on the network."""

    _fail_after_the_first_frame(monkeypatch, DecodeFailed)
    if probe == "header":

        def interrupted(self):
            raise ReadInterrupted(f"{self.path}: connection reset")

        monkeypatch.setattr(VideoPayload, "header", interrupted)
    else:
        _fail_the_packet_probe(monkeypatch, ReadInterrupted)
    stream = _camera(LEROBOT_VIDEO)

    for scoped in _scopes():
        vision.clear_cache()
        _graded, findings = _grade_camera(stream, scoped)
        _assert_blocks_the_camera(
            findings["vision.frames_readable"], "decode", "corrupt packet"
        )


def test_an_undecodable_frame_blocks_the_episode_by_name(monkeypatch):
    """A corrupt frame blocks each episode it falls in, as an unreadable camera."""

    _fail_after_the_first_frame(monkeypatch, DecodeFailed)

    report = kalanos.api.grade(str(LEROBOT_FIXTURE))

    assert report.gate is not None
    failing = report.gate.failing_episodes
    assert len(failing) == len(report.episodes) == 2
    assert all(
        reason.endswith(".vision.frames_readable")
        for item in failing
        for reason in item.reasons
    )
    assert all("analysis_error" not in ids for ids in _eligibility_reasons(report))
    findings = [
        finding
        for finding in report.findings
        if finding.metric_id == "vision.frames_readable"
    ]
    assert len(findings) == 2
    for finding in findings:
        assert finding.source_path is not None
        assert finding.source_path.endswith(f"{CAMERA_FIELD}/chunk-000/file-000.mp4")


def test_an_interrupted_read_leaves_the_episode_unknown(monkeypatch):
    """A read that fails on the network keeps the episode unknown and blocks nothing."""

    _fail_after_the_first_frame(monkeypatch, ReadInterrupted)

    report = kalanos.api.grade(str(LEROBOT_FIXTURE))

    assert not [
        finding
        for finding in report.findings
        if finding.metric_id == "vision.frames_readable"
    ]
    assert all("analysis_error" in ids for ids in _eligibility_reasons(report))


def test_the_metadata_tier_blocks_no_undecodable_frame(monkeypatch):
    """The metadata tier reads no frame and no packet, so it blocks on neither."""

    _fail_after_the_first_frame(monkeypatch, DecodeFailed)
    _fail_the_packet_probe(monkeypatch, DecodeFailed)

    report = kalanos.api.grade(str(LEROBOT_FIXTURE), tier=ExecutionTier.METADATA)

    assert report.gate is not None
    assert not report.gate.failing_episodes


@pytest.mark.parametrize(
    ("dropped", "declared", "gaps"),
    [([10, 11, 12], 23, 1), (list(range(1, 40, 2)), 40, 19)],
    ids=["one_gap", "every_other_frame"],
)
def test_pts_defect_pct_catches_dropped_frames(tmp_path, dropped, declared, gaps):
    """Frames missing from a 30 fps timeline read as gaps, a steady drop included."""

    clean_path, gapped_path = UPath(tmp_path / "clean.mp4"), UPath(tmp_path / "gap.mp4")
    _write_paced_video(clean_path, list(range(declared)))
    _write_paced_video(gapped_path, [t for t in range(declared) if t not in dropped])
    clean, gapped = (
        _video_stream(
            VideoPayload(
                path=path, frame_count=declared, start_s=0.0, end_s=declared / 30
            ),
            declared,
        )
        for path in (clean_path, gapped_path)
    )

    check_metric(
        pts_defect_pct,
        clean=stream_context(clean, is_regular=True),
        defective=stream_context(gapped, is_regular=True),
        policy=load_default_policy(),
    )
    result = pts_defect_pct(stream_context(gapped, is_regular=True))
    assert (result.evidence["duplicates"], result.evidence["gaps"]) == (0, gaps)


def test_pts_defect_pct_counts_duplicates(monkeypatch, _fixture_stream):
    """Two packets presented at one instant count as a duplicate, not a gap."""

    monkeypatch.setattr(
        VideoPayload,
        "packet_times",
        lambda self: SegmentPackets(pts=(0, 1, 1, 2), time_base=1 / 30, fps=30.0),
    )

    result = pts_defect_pct(stream_context(_fixture_stream, is_regular=True))

    assert (result.evidence["duplicates"], result.evidence["gaps"]) == (1, 0)
    assert result.value == pytest.approx(100 / 3)


def test_max_gap_reports_the_longest_gap_and_where(tmp_path):
    """Three frames missing after row 9 read as one gap of four periods, located."""

    clean_path, gapped_path = UPath(tmp_path / "clean.mp4"), UPath(tmp_path / "gap.mp4")
    _write_paced_video(clean_path, list(range(30)))
    _write_paced_video(gapped_path, [t for t in range(30) if t not in (10, 11, 12)])
    clean, gapped = (
        _video_stream(
            VideoPayload(path=path, frame_count=30, start_s=0.0, end_s=1.0), 30
        )
        for path in (clean_path, gapped_path)
    )

    check_metric(
        max_gap_s,
        clean=stream_context(clean, is_regular=True),
        defective=stream_context(gapped, is_regular=True),
        policy=load_default_policy(),
    )
    result = max_gap_s(stream_context(gapped, is_regular=True))
    assert result.value == pytest.approx(4 / 30)
    assert result.evidence["after_row"] == 9
    assert result.evidence["gap_start_s"] == pytest.approx(9 / 30)
    assert result.evidence["gap_end_s"] == pytest.approx(13 / 30)
    assert result.evidence["gap_periods"] == pytest.approx(4)
    assert max_gap_s(stream_context(clean, is_regular=True)).value == pytest.approx(
        1 / 30
    )


def test_camera_sync_skew_reports_a_known_offset(tmp_path):
    """A camera whose frames sit 100 ms late against its timestamps reads 100 ms."""

    up = _paced_camera(UPath(tmp_path / "up.mp4"), list(range(30)), "up")
    side = _paced_camera(UPath(tmp_path / "side.mp4"), list(range(3, 33)), "side")

    result = _skew(up, side)

    assert result.status == MetricStatus.REPORT_ONLY
    assert result.value == pytest.approx(100)
    offsets = {
        camera["stream"]: camera["offset_ms"] for camera in result.evidence["cameras"]
    }
    assert offsets == {"up": pytest.approx(0), "side": pytest.approx(100)}


def test_camera_sync_skew_reads_zero_on_aligned_cameras(tmp_path):
    """Two cameras whose frames sit on their timestamps read no skew."""

    up = _paced_camera(UPath(tmp_path / "up.mp4"), list(range(30)), "up")
    side = _paced_camera(UPath(tmp_path / "side.mp4"), list(range(30)), "side")

    assert _skew(up, side).value == pytest.approx(0)


def test_camera_sync_skew_needs_two_cameras(tmp_path):
    """One camera has nothing to be skewed against."""

    up = _paced_camera(UPath(tmp_path / "up.mp4"), list(range(30)), "up")

    _assert_not_applicable(_skew(up, _moving_actions(30)))


def test_camera_sync_skew_skips_an_unreadable_camera(tmp_path):
    """A camera whose file cannot be read is set aside, and the others still compare."""

    up = _paced_camera(UPath(tmp_path / "up.mp4"), list(range(30)), "up")
    side = _paced_camera(UPath(tmp_path / "side.mp4"), list(range(3, 33)), "side")
    corrupt = UPath(tmp_path / "corrupt.mp4")
    corrupt.write_bytes(random.Random(42).randbytes(4096))
    broken = up.model_copy(
        update={
            "payload": VideoPayload(
                path=corrupt, frame_count=30, start_s=0.0, end_s=1.0, whole_file=True
            ),
            "source_field": "broken",
        }
    )

    result = _skew(up, broken, side)

    assert result.value == pytest.approx(100)
    assert [skip["stream"] for skip in result.evidence["skipped"]] == ["broken"]


def test_camera_sync_skew_is_the_spread_between_cameras(tmp_path):
    """Cameras late by 100, 300 and 200 ms read 200 ms between the extremes."""

    up = _paced_camera(UPath(tmp_path / "up.mp4"), list(range(3, 33)), "up")
    side = _paced_camera(UPath(tmp_path / "side.mp4"), list(range(9, 39)), "side")
    low = _paced_camera(UPath(tmp_path / "low.mp4"), list(range(6, 36)), "low")

    assert _skew(up, side, low).value == pytest.approx(200)


def test_camera_sync_skew_measures_from_the_segment_start(tmp_path):
    """A segment starting 8 frames into its file, on time there, reads no offset."""

    up = _paced_camera(UPath(tmp_path / "up.mp4"), list(range(30)), "up")
    side = _paced_camera(
        UPath(tmp_path / "side.mp4"), list(range(38)), "side", frames=30, start=8
    )

    assert _skew(up, side).value == pytest.approx(0)


def test_camera_sync_skew_pairs_from_the_first_frame(tmp_path):
    """Frames past the last timestamp, as a whole file holds, shift no offset."""

    up = _paced_camera(UPath(tmp_path / "up.mp4"), list(range(30)), "up")
    side = _paced_camera(UPath(tmp_path / "side.mp4"), list(range(33)), "side", 30)

    assert _skew(up, side).value == pytest.approx(0)


def test_camera_sync_skew_reads_only_camera_footage_in_source_order(tmp_path):
    """A depth map and a reordered camera take no part, however late."""

    up = _paced_camera(UPath(tmp_path / "up.mp4"), list(range(30)), "up")
    side = _paced_camera(UPath(tmp_path / "side.mp4"), list(range(3, 33)), "side")
    depth = _paced_camera(UPath(tmp_path / "d.mp4"), list(range(9, 39)), "d")
    depth = depth.model_copy(
        update={
            "taxonomy_type": "extero.depth",
            "mapping_source": MappingSource.DICTIONARY,
        }
    )
    reordered = _paced_camera(UPath(tmp_path / "r.mp4"), list(range(9, 39)), "r")
    reordered = reordered.model_copy(
        update={"source_order": SourceOrder(preserved=False)}
    )

    result = _skew(up, side, depth, reordered)

    assert result.value == pytest.approx(100)
    assert {camera["stream"] for camera in result.evidence["cameras"]} == {
        "up",
        "side",
    }


def test_camera_sync_skew_skips_a_camera_sharing_its_file(tmp_path):
    """A segment of a file holding several episodes is placed by its recorded start.

    Its frames then sit on its timestamps whatever happened,
    so the camera is set aside rather than read as on time.
    """

    up = _paced_camera(UPath(tmp_path / "up.mp4"), list(range(30)), "up")
    side = _paced_camera(UPath(tmp_path / "side.mp4"), list(range(3, 33)), "side")
    shared = _paced_camera(
        UPath(tmp_path / "shared.mp4"),
        list(range(93)),
        "shared",
        frames=30,
        start=33,
        whole_file=False,
    )

    result = _skew(up, side, shared)

    assert result.value == pytest.approx(100)
    assert [skip["stream"] for skip in result.evidence["skipped"]] == ["shared"]
    assert "several episodes" in result.evidence["skipped"][0]["reason"]
    assert "several episodes" in _assert_not_applicable(_skew(up, shared))


@pytest.mark.parametrize(
    "pts",
    [
        [t for t in range(31) if t != 5],
        [0, 1, 2, 2, *range(3, 29)],
    ],
    ids=["dropped", "repeated"],
)
def test_camera_sync_skew_skips_a_camera_with_a_missing_or_repeated_frame(
    tmp_path, pts
):
    """A lost or repeated frame shifts pairing by index, so that camera is set aside."""

    up = _paced_camera(UPath(tmp_path / "up.mkv"), list(range(30)), "up")
    side = _paced_camera(UPath(tmp_path / "side.mkv"), list(range(3, 33)), "side")
    broken = _paced_camera(UPath(tmp_path / "broken.mkv"), pts, "broken", 30)

    result = _skew(up, side, broken)

    assert result.value == pytest.approx(100)
    assert [skip["stream"] for skip in result.evidence["skipped"]] == ["broken"]


@pytest.mark.parametrize("stamp", [None, float("nan")], ids=["null", "nan"])
def test_camera_sync_skew_skips_a_camera_with_an_unreadable_timestamp(tmp_path, stamp):
    """A null or NaN recorded timestamp gives no offset, so that camera is set aside."""

    up = _paced_camera(UPath(tmp_path / "up.mp4"), list(range(30)), "up")
    side = _paced_camera(UPath(tmp_path / "side.mp4"), list(range(3, 33)), "side")
    broken = _paced_camera(UPath(tmp_path / "broken.mp4"), list(range(30)), "broken")
    stamps = [index / 30 for index in range(30)]
    stamps[7] = stamp
    broken = broken.model_copy(
        update={"timestamps": pl.Series("time_s", stamps, dtype=pl.Float64)}
    )

    result = _skew(broken, up, side)

    assert result.value == pytest.approx(100)
    assert [skip["stream"] for skip in result.evidence["skipped"]] == ["broken"]


def test_camera_sync_skew_without_the_decoder_names_the_extra(monkeypatch, tmp_path):
    """With PyAV missing, the skew says which extra to install."""

    up = _paced_camera(UPath(tmp_path / "up.mp4"), list(range(30)), "up")
    side = _paced_camera(UPath(tmp_path / "side.mp4"), list(range(30)), "side")
    monkeypatch.setattr(video, "av", None)

    assert "kalanos[video]" in _assert_not_applicable(_skew(up, side))


def test_max_gap_locates_its_gap_in_segment_seconds(_fixture_stream):
    """A segment starting mid-file reports its gap from the segment's own start."""

    result = max_gap_s(stream_context(_fixture_stream, is_regular=True))

    assert 0 <= result.evidence["gap_start_s"] < 6 / 30


def test_max_gap_never_starts_before_its_segment(tmp_path):
    """A first frame a little before the recorded start places its gap at 0, not below.

    Bounds sit half a frame early, so a segment's first packet can precede `start_s`,
    and on a clean stream the longest step is the first one.
    """

    path = UPath(tmp_path / "shared.mp4")
    _write_paced_video(path, list(range(93)))
    payload = VideoPayload(
        path=path, frame_count=30, start_s=33 / 30 + 0.001, end_s=63 / 30 + 0.001
    )

    result = max_gap_s(stream_context(_video_stream(payload, 30), is_regular=True))

    assert result.evidence["after_row"] == 0
    assert result.evidence["gap_start_s"] == 0


def test_gap_and_skew_decode_no_frame(monkeypatch, tmp_path):
    """Both metrics read packet timestamps alone, never a frame."""

    up = _paced_camera(UPath(tmp_path / "up.mp4"), list(range(30)), "up")
    side = _paced_camera(UPath(tmp_path / "side.mp4"), list(range(3, 33)), "side")
    for method in ("fetch", "gray_windows", "rgb_frame", "rgb_frames", "_windows"):
        monkeypatch.setattr(
            VideoPayload,
            method,
            lambda self, *args, **kwargs: pytest.fail("a frame was decoded"),
        )

    assert max_gap_s(stream_context(up, is_regular=True)).value == pytest.approx(1 / 30)
    assert _skew(up, side).value == pytest.approx(100)


def test_gap_and_skew_are_report_only(tmp_path):
    """Graded under the default policy, neither metric raises a finding."""

    up = _paced_camera(UPath(tmp_path / "up.mp4"), list(range(30)), "up")
    side = _paced_camera(UPath(tmp_path / "side.mp4"), list(range(3, 33)), "side")

    graded, findings = grade_episode(
        Episode(id="episode_0", streams=[up, side]),
        adapter="test",
        adapter_confidence=1.0,
        policy=load_default_policy(),
        dictionary=load_default_dictionary(),
    )

    assert graded.metrics["camera_sync_skew_ms"].status == MetricStatus.REPORT_ONLY
    for stream in graded.streams:
        assert stream.metrics["max_gap_s"].status == MetricStatus.REPORT_ONLY
    assert not {finding.metric_id for finding in findings} & {
        "vision.max_gap_s",
        "vision.camera_sync_skew_ms",
    }


def test_frame_count_vs_timebase_catches_a_truncated_video(_fixture_stream):
    """A segment whose mp4 ends two frames early reads as a deviation."""

    truncated = _video_stream(
        VideoPayload(path=LEROBOT_VIDEO, frame_count=8, start_s=8 / 30, end_s=16 / 30),
        8,
    )

    check_metric(
        frame_count_vs_timebase,
        clean=stream_context(_fixture_stream, is_regular=True),
        defective=stream_context(truncated, is_regular=True),
        policy=load_default_policy(),
    )


def test_frame_count_vs_timebase_skips_in_memory_frames():
    """A frame list has no container whose count could disagree with it."""

    ctx = stream_context(clean_frames(frames=30), is_regular=True)

    _assert_not_applicable(frame_count_vs_timebase(ctx))


@pytest.mark.parametrize(
    "func", [*VISION_METRICS, frozen_frame_pct], ids=lambda func: func.__name__
)
@pytest.mark.parametrize(
    "stream",
    [
        clean_recording(),
        clean_frames(frames=30).model_copy(update={"payload": None}),
        clean_frames(frames=30, taxonomy_type="extero.depth"),
        clean_frames(frames=30, taxonomy_type="extero.radar"),
    ],
    ids=["series", "no_payload", "depth", "radar"],
)
def test_vision_metrics_skip_what_is_not_camera_footage(func, stream):
    """A series, an image stream with no frames, a depth map and a radar are skipped."""

    ctx = stream_context(stream, episode_streams=[_moving_actions(100)])

    _assert_not_applicable(func(ctx))


@pytest.mark.parametrize("func", VISION_METRICS, ids=lambda func: func.__name__)
def test_vision_metrics_without_the_decoder_name_the_extra(
    monkeypatch, func, _fixture_stream
):
    """With PyAV missing, each metric says which extra to install."""

    monkeypatch.setattr(video, "av", None)

    reason = _assert_not_applicable(
        func(stream_context(_fixture_stream, is_regular=True))
    )
    assert "kalanos[video]" in reason


def test_frozen_frame_pct_without_the_decoder_names_the_extra(monkeypatch):
    """With PyAV missing, a stream long enough to window says which extra to install."""

    monkeypatch.setattr(video, "av", None)
    payload = VideoPayload(path=LEROBOT_VIDEO, frame_count=60, start_s=0.0, end_s=2.0)
    ctx = stream_context(
        _video_stream(payload, 60), episode_streams=[_moving_actions(60)]
    )

    assert "kalanos[video]" in _assert_not_applicable(frozen_frame_pct(ctx))


def test_a_freeze_while_the_robot_idles_is_not_counted():
    """A still camera over constant actions is an idle robot, not a frozen camera."""

    actions = _moving_actions(100)
    assert isinstance(actions.payload, FramePayload)
    constant = actions.payload.frame.with_columns(
        pl.lit(1.0).alias(channel.name) for channel in actions.channels
    )
    idle = actions.model_copy(update={"payload": FramePayload(frame=constant)})
    frames = freeze_frames(clean_frames(frames=100), start=25, length=25)

    result = frozen_frame_pct(stream_context(frames, episode_streams=[idle]))

    assert result.value == 0
    assert result.evidence["n_idle_runs"] >= 1


@pytest.mark.parametrize(
    "episode_streams",
    [None, [clean_recording(hz=30.0, samples=100)]],
    ids=["no_episode", "no_action_stream"],
)
def test_frozen_frame_pct_without_an_action_stream_is_not_applicable(episode_streams):
    """Without actions, a frozen camera cannot be told from an idle robot."""

    ctx = stream_context(clean_frames(frames=100), episode_streams=episode_streams)

    _assert_not_applicable(frozen_frame_pct(ctx))


def test_frozen_frame_pct_on_under_a_second_of_frames_is_not_applicable():
    """20 frames at 30 Hz cannot hold two minimum runs."""

    ctx = stream_context(clean_frames(frames=20), episode_streams=[_moving_actions(20)])

    _assert_not_applicable(frozen_frame_pct(ctx))


def test_a_sampled_window_finds_a_freeze_inside_it():
    """A freeze inside a later window is found where it starts."""

    frames = freeze_frames(clean_frames(frames=1000), start=220, length=20)

    result = frozen_frame_pct(
        stream_context(frames, episode_streams=[_moving_actions(1000)])
    )

    assert result.evidence["n_runs"] == 1
    assert result.evidence["first_run_index"] == 220
    assert result.value == pytest.approx(100 * 20 / 300)


def test_a_stream_with_no_action_readings_is_not_applicable():
    """An action stream that is all NaN cannot tell a freeze from an idle robot."""

    actions = _moving_actions(100)
    assert isinstance(actions.payload, FramePayload)
    empty = actions.payload.frame.with_columns(
        pl.lit(None, dtype=pl.Float64).alias(channel.name)
        for channel in actions.channels
    )
    blank = actions.model_copy(update={"payload": FramePayload(frame=empty)})
    frames = freeze_frames(clean_frames(frames=100), start=25, length=25)

    _assert_not_applicable(
        frozen_frame_pct(stream_context(frames, episode_streams=[blank]))
    )


def test_sampled_windows_miss_a_freeze_the_full_scan_finds():
    """A freeze between two windows is invisible until every frame is read."""

    frames = freeze_frames(clean_frames(frames=1000), start=40, length=30)
    actions = [_moving_actions(1000)]

    sampled = frozen_frame_pct(stream_context(frames, episode_streams=actions))
    full = frozen_frame_pct(
        stream_context(frames, episode_streams=actions, full_frame_scan=True)
    )

    assert sampled.evidence["n_read"] == 300
    assert sampled.value == 0
    assert full.evidence["n_read"] == 1000
    assert full.value == pytest.approx(3.0)


@pytest.mark.parametrize(
    ("shards", "merge", "expected"),
    [
        ([[10, 11, 12], [13, 14, 15]], True, [(10, 15)]),
        ([[10, 11, 12], [14, 15]], True, [(10, 12), (14, 15)]),
        ([[10, 11, 12], [13, 14, 15]], False, [(10, 12), (13, 15)]),
    ],
    ids=["continuous", "missing_frame", "pair_never_compared"],
)
def test_freeze_candidates_join_only_across_compared_frames(shards, merge, expected):
    """Runs keep their frame indices and join only where the pair between was read.

    Every frame shows the same image. Pieces that touch are read as one,
    so their run continues; a frame never read, or a pair never compared,
    ends it. Each run is an inclusive `(first, last)` pair.
    """

    windows = [(shard[0], shard[-1] + 1) for shard in shards]
    if merge:
        windows = vision._merge(windows, 20)
    diffs = [(start, numpy.zeros(end - start - 1)) for start, end in windows]

    assert vision._candidate_runs(diffs, eps=0.1) == expected


def test_touching_sampled_windows_are_read_as_one():
    """Windows that touch merge, and a frame between two windows stays unread."""

    ctx = stream_context(
        clean_frames(frames=301), episode_streams=[_moving_actions(301)]
    )

    windows, _sampled = vision._layout(ctx, False)

    assert windows == [(0, 150), (151, 301)]


@pytest.mark.parametrize(("start", "length"), [(18, 24), (10, 40)])
def test_a_freeze_across_touching_windows_is_one_run(start, length):
    """A freeze crossing the edge of two touching windows counts as one run."""

    frames = freeze_frames(clean_frames(frames=301), start=start, length=length)
    actions = [_moving_actions(301)]

    sampled = frozen_frame_pct(stream_context(frames, episode_streams=actions))
    full = frozen_frame_pct(
        stream_context(frames, episode_streams=actions, full_frame_scan=True)
    )

    support = [(i.start, i.end_exclusive) for i in sampled.support.intervals]
    assert sampled.evidence["n_read"] == 300
    assert sampled.evidence["n_runs"] == 1
    assert sampled.evidence["first_run_index"] == start
    assert support == [(start, start + length)]
    assert sampled.value == pytest.approx(100 * length / 300)
    assert support == [(i.start, i.end_exclusive) for i in full.support.intervals]


def test_a_freeze_never_joins_across_cameras():
    """Two cameras each repeating one image briefly at their shared edge hold no freeze.

    Together the repeats would be long enough to count,
    but each camera is read by itself.
    """

    actions = [_moving_actions(100)]
    first = freeze_frames(clean_frames(frames=100), start=90, length=10)
    assert isinstance(first.payload, SyntheticFrames)
    repeated = first.payload.frames[-1]
    second = clean_frames(frames=100, seed=1000)
    assert isinstance(second.payload, SyntheticFrames)
    second = second.model_copy(
        update={
            "payload": SyntheticFrames(
                frames=[repeated.copy()] * 10 + list(second.payload.frames[10:])
            )
        }
    )

    for camera in (first, second):
        result = frozen_frame_pct(stream_context(camera, episode_streams=actions))

        assert result.evidence["n_runs"] == 0
        assert result.value == 0


def test_isolated_duplicates_do_not_count():
    """Every fourth frame repeating, as a rate conversion leaves it, is no freeze."""

    stream = clean_frames(frames=100)
    assert isinstance(stream.payload, SyntheticFrames)
    frames = list(stream.payload.frames)
    for index in range(4, len(frames), 4):
        frames[index] = frames[index - 1].copy()
    repeating = stream.model_copy(update={"payload": SyntheticFrames(frames=frames)})

    result = frozen_frame_pct(
        stream_context(repeating, episode_streams=[_moving_actions(100)])
    )

    assert result.value == 0
    assert result.evidence["runs_s"] == []


def test_a_dim_camera_is_not_read_as_frozen():
    """A camera at a fifth of full contrast still changes between frames."""

    assert _full_scan_freeze(_flickering(0.2)).value == 0


def test_a_freeze_in_dim_footage_is_still_found():
    """Scaling a dim camera's differences leaves its real repeats frozen."""

    result = _full_scan_freeze(_flickering(0.2, freeze=(40, 70)))

    assert result.value is not None
    assert result.value > 0


def test_a_blank_pair_is_never_frozen():
    """A run of black frames breaks the camera's picture, not its frame rate."""

    stream = _flickering(0.2)
    black = [numpy.zeros((64, 64, 3), numpy.uint8)] * 100

    result = _full_scan_freeze(_with_frames(stream, black, 40, 70))

    assert result.value == 0
    assert result.evidence["n_blank_pairs"] >= 29


def test_blurring_lowers_sharpness_score():
    """A blurred copy of sharp frames loses less Laplacian variance to a re-blur."""

    stream = clean_frames(frames=30, height=64, width=64)

    sharp = sharpness_score(stream_context(stream)).value
    blurred = sharpness_score(stream_context(blur_frames(stream))).value

    assert sharp is not None and blurred is not None
    band = load_default_policy().metrics["vision.sharpness_score"].thresholds["default"]
    good = band.good
    assert good is not None and sharp >= good
    assert blurred < sharp


def _reference_laplacian_var(frame) -> float:
    """Variance of the 3x3 Laplacian over the frame's interior, in float64.

    Parameters
    ----------
    frame : numpy.ndarray
        A 2-D luminance frame.

    Returns
    -------
    float
        The variance, or `nan` for a frame under 3 pixels in either dimension.
    """

    image = frame.astype("float64")
    laplacian = (
        image[:-2, 1:-1]
        + image[2:, 1:-1]
        + image[1:-1, :-2]
        + image[1:-1, 2:]
        - 4 * image[1:-1, 1:-1]
    )
    return float(laplacian.var())


def _reference_reblur_loss(frame, laplacian: float) -> float:
    """Share of `laplacian` a normalised 3x3 box blur removes, in float64.

    Parameters
    ----------
    frame : numpy.ndarray
        A 2-D luminance frame.
    laplacian : float
        `_reference_laplacian_var` of the frame.

    Returns
    -------
    float
        The share, or 0.0 for a frame with no edges.
    """

    if laplacian == 0:
        return 0.0
    height, width = frame.shape
    padded = numpy.pad(frame.astype("float64"), 1, mode="edge")
    blurred = numpy.zeros((height, width))
    for dy in range(3):
        for dx in range(3):
            blurred += padded[dy : dy + height, dx : dx + width]
    blurred /= 9
    return 1 - _reference_laplacian_var(blurred) / laplacian


def _blur_frame(kind: str, height: int, width: int):
    """Build a uint8 luminance frame for the blur reference test.

    Parameters
    ----------
    kind : str
        `noise`, `smooth` (Gaussian-smoothed noise), `ramp` (0 to 255 left to right),
        `edge` (left half black, right half white), `black` or `white`.
    height : int
        Rows of the frame.
    width : int
        Columns of the frame.

    Returns
    -------
    numpy.ndarray
        The frame.
    """

    rng = numpy.random.default_rng(42)
    if kind == "noise":
        return rng.integers(0, 256, (height, width), dtype=numpy.uint8)
    if kind == "smooth":
        taps = numpy.exp(-0.5 * (numpy.arange(-6, 7) / 2.0) ** 2)
        taps /= taps.sum()
        image = rng.integers(0, 256, (height, width)).astype("float64")
        for axis in (0, 1):
            image = numpy.apply_along_axis(
                lambda line: numpy.convolve(line, taps, mode="same"), axis, image
            )
        return numpy.clip(numpy.rint(image), 0, 255).astype(numpy.uint8)
    if kind == "ramp":
        row = numpy.rint(numpy.linspace(0, 255, width)).astype(numpy.uint8)
        return numpy.tile(row, (height, 1))
    if kind == "edge":
        frame = numpy.zeros((height, width), numpy.uint8)
        frame[:, width // 2 :] = 255
        return frame
    return numpy.full((height, width), 255 if kind == "white" else 0, numpy.uint8)


@pytest.mark.parametrize("kind", ["noise", "smooth", "ramp", "edge", "black", "white"])
@pytest.mark.parametrize("shape", [(5, 7), (448, 448), (480, 640), (720, 1280)])
def test_opencv_blur_matches_the_float64_reference(kind, shape):
    """The float32 OpenCV blur stays within 1e-12 of the float64 computation."""

    pytest.importorskip("cv2")
    frame = _blur_frame(kind, *shape)

    laplacian = vision._laplacian_var(frame)
    loss = vision._reblur_loss(frame, laplacian)

    if kind in ("black", "white"):
        assert laplacian == 0.0
        assert loss == 0.0
        return
    reference = _reference_laplacian_var(frame)
    assert laplacian == pytest.approx(reference, rel=1e-12, abs=0)
    assert loss == pytest.approx(
        _reference_reblur_loss(frame, reference), rel=0, abs=1e-12
    )


@pytest.mark.parametrize("kind", ["noise", "smooth", "ramp", "edge", "black", "white"])
@pytest.mark.parametrize("shape", [(5, 7), (480, 640), (720, 1280)])
def test_noise_score_matches_the_numpy_reference(kind, shape):
    """The OpenCV histogram and its variance match numpy's bincount and var."""

    pytest.importorskip("cv2")
    frame = _blur_frame(kind, *shape)

    ratio, spread = vision._noise_score(frame)

    cumulative = numpy.cumsum(numpy.bincount(frame.ravel(), minlength=256))
    assert spread == vision._percentile(cumulative, 95) - vision._percentile(
        cumulative, 5
    )
    variance = float(frame.var())
    if variance == 0:
        assert math.isnan(ratio)
        return
    assert ratio == pytest.approx(
        _reference_laplacian_var(frame) / variance, rel=1e-12, abs=0
    )


def test_noise_score_counts_frames_over_two_to_the_24_pixels_exactly():
    """A gray level held by an odd count above 2 ** 24 pixels is not rounded."""

    pytest.importorskip("cv2")
    frame = numpy.zeros((4097, 4097), numpy.uint8)
    frame[0, :2] = 255

    ratio, _spread = vision._noise_score(frame)

    assert ratio == pytest.approx(
        _reference_laplacian_var(frame) / float(frame.var()), rel=1e-12, abs=0
    )


def test_a_frame_under_three_pixels_has_no_laplacian_variance():
    """A frame with no interior pixel has no Laplacian to take the variance of."""

    pytest.importorskip("cv2")

    assert math.isnan(vision._laplacian_var(numpy.zeros((2, 8), numpy.uint8)))


def test_a_flat_frame_reads_as_fully_blurred():
    """A frame with no edges has nothing a re-blur could remove."""

    flat = [numpy.full((16, 16, 3), 128, numpy.uint8)] * 30
    stream = clean_frames(frames=30).model_copy(
        update={"payload": SyntheticFrames(frames=flat)}
    )

    assert sharpness_score(stream_context(stream)).value == 0.0


def test_a_frame_with_too_little_detail_reads_fully_blurred():
    """A frame blurred past measuring scores 0, though its re-blur loss reads high."""

    blurred = _gray_disc(25)
    sharp = _gray_disc()
    assert vision._laplacian_var(blurred) < vision._MIN_LAPLACIAN_VAR
    assert vision._reblur_loss(blurred, vision._laplacian_var(blurred)) > 0.5

    weak = sharpness_score(
        stream_context(_with_payload([numpy.dstack([blurred] * 3)] * 30))
    )
    control = sharpness_score(
        stream_context(_with_payload([numpy.dstack([sharp] * 3)] * 30))
    )

    assert weak.value == 0.0
    assert control.value == pytest.approx(
        vision._reblur_loss(sharp, vision._laplacian_var(sharp))
    )


def test_dark_and_blank_frames_are_left_out_of_sharpness():
    """Dark and blank frames, which other metrics report, do not lower sharpness.

    A stream of nothing else is scored over all its frames.
    """

    gray = _gray_disc()
    sharp = numpy.dstack([gray] * 3)
    black = numpy.zeros_like(sharp)
    # Black frames are most of the summary, so only leaving them out keeps it sharp.
    mixed = [black if i % 3 else sharp for i in range(30)]
    ctx = stream_context(_with_payload(mixed))
    frames = vision._frames(ctx)
    assert not isinstance(frames, MetricResult)
    black_summary = [i for i in frames.summary if i % 3]
    # Black frames have no edges, so they pull the stream-wide median down.
    every_frame = [
        0.0 if i % 3 else vision._laplacian_var(gray) for i in frames.summary
    ]

    alone = sharpness_score(stream_context(_with_payload([sharp] * 30)))
    result = sharpness_score(ctx)
    dark = sharpness_score(stream_context(_with_payload([black] * 30)))

    assert len(black_summary) > len(frames.summary) / 2
    assert result.value == alone.value
    assert result.evidence["n_skipped"] == len(black_summary)
    assert result.evidence["laplacian_var"] == pytest.approx(
        float(numpy.median(every_frame))
    )
    # A camera that is dark throughout still counts as checked for coverage.
    assert state_of(dark) == Availability.COMPUTED
    assert (dark.value, dark.evidence["n_skipped"]) == (0.0, 0)


def test_plain_frames_are_left_out_of_sharpness():
    """A wall in focus has little fine detail, but no coarse detail either."""

    wall, sharp = _plain_wall(), numpy.dstack([_gray_disc()] * 3)
    assert vision._laplacian_var(wall[:, :, 0]) < vision._MIN_LAPLACIAN_VAR
    # The wall fills most of the summary, so only leaving it out keeps the score.
    ctx = stream_context(_with_payload([wall if i % 3 else sharp for i in range(30)]))
    frames = vision._frames(ctx)
    assert not isinstance(frames, MetricResult)
    n_walls = sum(1 for i in frames.summary if i % 3)

    alone = sharpness_score(stream_context(_with_payload([sharp] * 30)))
    result = sharpness_score(ctx)

    assert n_walls > len(frames.summary) / 2
    assert result.value == alone.value
    assert (result.evidence["n_plain"], result.evidence["n_skipped"]) == (
        n_walls,
        n_walls,
    )


def test_a_camera_facing_only_a_plain_wall_is_scored_and_not_called_blurry():
    """The camera counts as checked, and its grade stays good."""

    result = sharpness_score(stream_context(_with_payload([_plain_wall()] * 30)))

    band = load_default_policy().metrics["vision.sharpness_score"].thresholds["default"]
    assert state_of(result) == Availability.COMPUTED
    assert result.value is not None and band.good is not None
    assert result.value >= band.good
    assert result.evidence["n_plain"] == result.evidence["n_sampled"]
    assert result.evidence["n_skipped"] == 0


def test_detail_ratios_drop_with_blur_and_ignore_dimming():
    """The ratio tells a lens out of focus from a view that is only dimmer."""

    disc = _gray_disc()
    [sharp, dimmed, blurred] = [
        sharpness_score(
            stream_context(_with_payload([numpy.dstack([frame] * 3)] * 30))
        ).evidence["detail_ratios"]
        for frame in (disc, (disc * 0.5).astype(numpy.uint8), _gray_disc(9))
    ]

    assert len(sharp) == len(dimmed) == len(blurred) == 10
    assert dimmed == pytest.approx(sharp, rel=0.05)
    assert max(blurred) < min(sharp) / 10


def test_a_full_scan_gives_the_detail_ratios_of_a_sampled_read():
    """Cameras compare alike however many frames the scan summarizes."""

    stream = _part_soft(300, [(100, 200)])

    sampled = sharpness_score(stream_context(stream)).evidence["detail_ratios"]
    full = sharpness_score(_every_frame(stream)).evidence["detail_ratios"]

    assert len(set(sampled)) == 2
    assert full == sampled


def test_a_frame_too_small_for_coarse_detail_is_never_plain():
    """Under 3 blocks a side nothing tells a wall from a blur, so the floor holds."""

    result = sharpness_score(stream_context(_with_payload([_plain_wall(20)] * 30)))

    assert (result.value, result.evidence["n_plain"]) == (0.0, 0)
    assert result.evidence["detail_ratios"] == []


def _gray_frames(kind: str) -> list:
    """Build square gray frames of side `_SAMPLE_SIZE`, as `gray_windows` yields them.

    Parameters
    ----------
    kind : str
        `random`, `black`, `white`, `dim` (a narrow spread around level 30),
        `two_level` (half black, half white)
        or `between_levels` (P5 and P95 both fall between two gray levels).

    Returns
    -------
    list of numpy.ndarray
        50 uint8 frames, or one for a constant or `between_levels` kind.
    """

    rng = numpy.random.default_rng(42)
    side = vision._SAMPLE_SIZE
    if kind == "black":
        return [numpy.zeros((side, side), numpy.uint8)]
    if kind == "white":
        return [numpy.full((side, side), 255, numpy.uint8)]
    if kind == "between_levels":
        # P5 sits between ranks 819 and 820, P95 between 15563 and 15564,
        # so 820 pixels at 10 and 820 at 30 put each pair on two levels.
        frame = numpy.full(side * side, 20, numpy.uint8)
        frame[:820] = 10
        frame[-820:] = 30
        return [frame.reshape(side, side)]
    frames = []
    for _ in range(50):
        if kind == "random":
            frame = rng.integers(0, 256, (side, side), dtype=numpy.uint8)
        elif kind == "dim":
            frame = numpy.clip(rng.normal(30, 3, (side, side)), 0, 255).astype(
                numpy.uint8
            )
        else:
            frame = numpy.where(rng.random((side, side)) < 0.5, 0, 255).astype(
                numpy.uint8
            )
        frames.append(frame)
    return frames


FRAME_KINDS = ["random", "black", "white", "dim", "two_level", "between_levels"]


@pytest.mark.parametrize("kind", FRAME_KINDS)
def test_frame_percentiles_match_numpy_to_the_bit(kind):
    """P5 and P95 from a frame's histogram equal `numpy.percentile` exactly."""

    for frame in _gray_frames(kind):
        cumulative = numpy.cumsum(numpy.bincount(frame.ravel(), minlength=256))
        for q in (5, 95):
            assert vision._percentile(cumulative, q) == float(
                numpy.percentile(frame, q)
            )


@pytest.mark.parametrize("kind", FRAME_KINDS)
def test_thumbnails_match_the_block_mean_to_the_bit(kind):
    """Integer block sums give the same float32 thumbnail as a float32 block mean."""

    for frame in _gray_frames(kind):
        for size in (vision._FREEZE_SIZE, vision._VARIATION_SIZE):
            k = vision._SAMPLE_SIZE // size
            thumbnail = vision._thumbnail(frame, size)
            assert thumbnail.dtype == numpy.float32
            assert numpy.array_equal(
                thumbnail,
                frame.reshape(size, k, size, k).mean(axis=(1, 3), dtype=numpy.float32),
            )


def test_a_graded_video_stream_serializes_to_json(_fixture_stream):
    """Every vision value and evidence entry is a plain Python type."""

    graded, _findings = grade_stream(
        _fixture_stream,
        policy=load_default_policy(),
        is_regular=True,
        episode_id="episode_0",
        category=None,
    )

    for name in (
        "sharpness_score",
        "exposure_shift_pct",
        "frame_count_vs_timebase",
        "camera_stream_present",
    ):
        assert graded.metrics[name].value is not None
    json.loads(graded.model_dump_json())


def _count_decodes(monkeypatch) -> list[int]:
    """Count the frames each `gray_windows` call yields, one entry per call."""

    calls: list[int] = []
    gray_windows = SyntheticFrames.gray_windows

    def counting(self, windows, size, native=frozenset(), **caps):
        calls.append(0)
        for item in gray_windows(self, windows, size, native, **caps):
            calls[-1] += 1
            yield item

    monkeypatch.setattr(SyntheticFrames, "gray_windows", counting)
    return calls


def test_blur_exposure_and_freezes_decode_the_stream_once(monkeypatch):
    """The three frame metrics read one shared pass rather than decoding three times.

    The pass also reads cut_count's windows, around the actions' largest jumps.
    """

    calls = _count_decodes(monkeypatch)

    ctx = stream_context(
        clean_frames(frames=1000), episode_streams=[_moving_actions(1000)]
    )
    windows, _sampled = vision._layout(ctx, False)
    plan = _plan_cuts(ctx)
    assert not isinstance(plan, MetricResult)
    ranges = vision._merge(windows + plan.windows, 1000)

    results = [
        func(ctx) for func in (sharpness_score, exposure_shift_pct, frozen_frame_pct)
    ]

    assert [result.status for result in results] == [MetricStatus.REPORT_ONLY] * 3
    assert calls == [sum(end - start for start, end in ranges)]
    assert results[0].evidence["n_sampled"] == 10


def test_a_failure_in_a_cut_range_leaves_vision_as_before(monkeypatch):
    """A decode failure in frames only cut_count reads leaves the vision read whole."""

    ctx = stream_context(
        clean_frames(frames=1000), episode_streams=[_moving_actions(1000)]
    )
    windows, _sampled = vision._layout(ctx, False)
    plan = _plan_cuts(ctx)
    assert not isinstance(plan, MetricResult)
    cut_only = [
        (start, end)
        for start, end in vision._merge(windows + plan.windows, 1000)
        if not any(s < end and start < e for s, e in windows)
    ]
    # A vision window after the failure, which the pass never reaches.
    failing_at = next(
        start for start, _end in cut_only if any(s > start for s, _e in windows)
    )
    clean = sharpness_score(ctx)
    vision.clear_cache()

    gray_windows = SyntheticFrames.gray_windows
    calls: list[int] = []

    def failing(self, windows, size, native=frozenset(), **caps):
        calls.append(1)
        counts = [0] * len(windows)
        for item in gray_windows(self, windows, size, native, **caps):
            index = windows[item[0]][0] + counts[item[0]]
            counts[item[0]] += 1
            if len(calls) == 1 and index == failing_at:
                raise DecodeFailed("corrupt packet")
            yield item

    monkeypatch.setattr(SyntheticFrames, "gray_windows", failing)
    result = sharpness_score(ctx)

    assert len(calls) > 1
    assert (result.value, result.evidence) == (clean.value, clean.evidence)


def test_without_an_action_stream_only_the_sampled_frames_are_decoded(monkeypatch):
    """With no freeze to look for, blur and exposure decode their own frames alone."""

    calls = _count_decodes(monkeypatch)
    ctx = stream_context(clean_frames(frames=1000))

    sharpness_score(ctx)
    exposure_shift_pct(ctx)

    assert calls == [10]


def test_new_frame_metrics_decode_nothing_extra(monkeypatch):
    """The four frame-statistic metrics decode no frame beyond the shared sample."""

    calls = _count_decodes(monkeypatch)
    ctx = stream_context(clean_frames(frames=1000))

    for func in (
        sharpness_score,
        exposure_shift_pct,
        blank_frame_pct,
        contrast_score,
        dark_frame_pct,
        bright_frame_pct,
    ):
        func(ctx)

    assert calls == [10]


def test_a_depth_stream_sharing_a_cached_payload_is_still_skipped():
    """A camera's cached sample is never handed to a depth stream built on it."""

    camera = clean_frames(frames=30)
    depth = camera.model_copy(
        update={
            "taxonomy_type": "extero.depth",
            "mapping_source": MappingSource.DICTIONARY,
        }
    )

    sharpness_score(stream_context(camera, is_regular=True))

    _assert_not_applicable(sharpness_score(stream_context(depth, is_regular=True)))


def _part_soft(frames: int, soft: list[tuple[int, int]]) -> Stream:
    """`frames` frames at 30 Hz of a sharp disc, blurred over each `[start, end)`."""

    sharp, blurred = (numpy.dstack([_gray_disc(blur)] * 3) for blur in (1, 25))
    gray = _gray_disc()
    assert vision._reblur_loss(gray, vision._laplacian_var(gray)) > vision._SOFT_SCORE
    images = [
        blurred if any(start <= i < end for start, end in soft) else sharp
        for i in range(frames)
    ]
    return clean_frames(frames=frames).model_copy(
        update={"payload": SyntheticFrames(frames=images)}
    )


def _every_frame(stream: Stream) -> StreamContext:
    """A full scan of `stream` that measures the sharpness of every frame."""

    return _with_ratio(stream_context(stream, full_frame_scan=True), 1.0)


def test_a_full_scan_lists_when_sharpness_is_low():
    """A blur over a fifth of a stream is listed, and the grade stays good."""

    ctx = _every_frame(_part_soft(300, [(100, 160)]))
    timestamps = ctx.timestamps.to_numpy()

    result = sharpness_score(ctx)

    assert result.evidence["runs_s"] == [
        [round(float(timestamps[100]), 3), round(float(timestamps[159]), 3)]
    ]
    assert (result.evidence["runs_below"], result.evidence["runs_min_s"]) == (0.55, 1.0)
    band = load_default_policy().metrics["vision.sharpness_score"].thresholds["default"]
    assert band.good is not None and result.value is not None
    assert result.value >= band.good
    # Intervals would narrow the diagnostic windows a sharpness finding covers.
    assert result.support == TemporalSupport()


def test_low_sharpness_edges_are_within_one_measured_step():
    """At the default summary ratio each edge is off by at most one step inward."""

    ctx = stream_context(_part_soft(600, [(205, 395)]), full_frame_scan=True)
    timestamps = ctx.timestamps.to_numpy()
    step = 599 / 59 / 30

    [[start, end]] = sharpness_score(ctx).evidence["runs_s"]

    assert timestamps[205] - 1e-3 <= start <= timestamps[205] + step + 1e-3
    assert timestamps[394] - step - 1e-3 <= end <= timestamps[394] + 1e-3


@pytest.mark.parametrize(
    ("soft", "expected"),
    [
        ([(0, 300)], [(0, 299)]),
        ([(100, 125)], []),
        ([(100, 101)], []),
        ([(20, 80), (200, 260)], [(20, 79), (200, 259)]),
    ],
    ids=["whole recording", "under a second", "one frame", "two stretches"],
)
def test_low_sharpness_ranges_span_at_least_a_second(soft, expected):
    """Each stretch of a second or more is its own range, and shorter ones are not."""

    ctx = _every_frame(_part_soft(300, soft))
    timestamps = ctx.timestamps.to_numpy()

    assert sharpness_score(ctx).evidence["runs_s"] == [
        [round(float(timestamps[first]), 3), round(float(timestamps[last]), 3)]
        for first, last in expected
    ]


def test_dark_frames_split_a_low_sharpness_range():
    """Dark frames are not measured for sharpness, so no range runs across them."""

    stream = _part_soft(300, [(50, 200)])
    black = [numpy.zeros((96, 96, 3), numpy.uint8)] * 300
    split = _every_frame(_with_frames(stream, black, 110, 130))
    timestamps = split.timestamps.to_numpy()

    assert sharpness_score(split).evidence["runs_s"] == [
        [round(float(timestamps[first]), 3), round(float(timestamps[last]), 3)]
        for first, last in [(50, 109), (130, 199)]
    ]
    dark = _every_frame(_with_frames(stream, black, 0, 300))
    assert sharpness_score(dark).evidence["runs_s"] == []


def test_plain_frames_split_a_low_sharpness_range():
    """A plain frame says nothing of the focus, so no range runs across it."""

    stream = _part_soft(300, [(50, 200)])
    walls = [_plain_wall()] * 300
    split = _every_frame(_with_frames(stream, walls, 110, 130))
    timestamps = split.timestamps.to_numpy()

    assert sharpness_score(split).evidence["runs_s"] == [
        [round(float(timestamps[first]), 3), round(float(timestamps[last]), 3)]
        for first, last in [(50, 109), (130, 199)]
    ]
    only_walls = _every_frame(_with_frames(stream, walls, 0, 300))
    assert sharpness_score(only_walls).evidence["runs_s"] == []


def test_a_sampled_read_lists_no_low_sharpness_range():
    """Ten sampled frames cannot say when a camera turned soft."""

    evidence = sharpness_score(stream_context(_part_soft(300, [(0, 300)]))).evidence

    assert not evidence.keys() & {"runs_s", "runs_below", "runs_min_s"}


def test_the_low_sharpness_bound_is_the_default_policys():
    """The ranges list the frames that would grade bad on their own."""

    band = load_default_policy().metrics["vision.sharpness_score"].thresholds["default"]

    assert vision._SOFT_SCORE == band.bad


def test_a_different_read_decodes_its_own_frames():
    """Two sample counts, or a full scan, on one payload each measure their own."""

    stream = clean_frames(frames=1000)

    ten = sharpness_score(stream_context(stream))
    three = sharpness_score(stream_context(stream, vision_samples=3))
    full = sharpness_score(stream_context(stream, full_frame_scan=True))

    full_ctx = stream_context(stream, full_frame_scan=True)
    rows = camera_frames(full_ctx)

    assert ten.evidence["n_sampled"] == 10
    assert three.evidence["n_sampled"] == 3
    assert rows is not None
    assert full.evidence["n_sampled"] == len(rows.requested_rows)
    assert 100 <= full.evidence["n_sampled"] <= 110
    assert exposure_shift_pct(full_ctx).evidence["n_sampled"] == 1000


def test_a_stream_without_a_frame_rate_samples_single_frames():
    """With no timestamp gap to size a window by, each window is one frame."""

    stream = clean_frames(frames=100)
    still = stream.model_copy(update={"timestamps": pl.Series("time_s", [0.0] * 100)})

    result = sharpness_score(stream_context(still))

    assert result.evidence["n_sampled"] == 10


def test_a_full_scan_finds_a_blown_out_moment_the_windows_miss():
    """Exposure over every frame sees a flash that falls between the sampled windows."""

    stream = clean_frames(frames=1000)
    assert isinstance(stream.payload, SyntheticFrames)
    frames = list(stream.payload.frames)
    for index in range(40, 70):
        frames[index] = frames[index] * 0 + 255
    flashed = stream.model_copy(update={"payload": SyntheticFrames(frames=frames)})

    sampled = exposure_shift_pct(stream_context(flashed))
    full = exposure_shift_pct(stream_context(flashed, full_frame_scan=True))

    assert sampled.value == 0
    assert full.value == pytest.approx(3.0)


def _with_ratio(ctx: StreamContext, ratio: float) -> StreamContext:
    """The same context with `VisionSpec.summary_ratio` set to `ratio`."""

    return ctx.model_copy(update={"vision": VisionSpec(summary_ratio=ratio)})


def _summary_count(n: int, ratio: float, sampled: list[int]) -> int:
    """How many frames a full scan of `n` frames summarizes at `ratio`."""

    return len(set(vision._spread(n, math.ceil(ratio * n))) | set(sampled))


def test_a_full_scan_measures_native_frames_only_for_the_summary(monkeypatch):
    """Blur runs once per summary frame, not once per decoded frame."""

    stream = clean_frames(frames=1000)
    sampled = camera_frames(stream_context(stream))
    reblur = vision._reblur_loss
    calls: list[int] = []

    def counting(frame, laplacian):
        calls.append(1)
        return reblur(frame, laplacian)

    monkeypatch.setattr(vision, "_reblur_loss", counting)
    vision.clear_cache()
    full = camera_frames(stream_context(stream, full_frame_scan=True))

    assert sampled is not None and full is not None
    assert full.decoded_frames == 1000
    assert len(calls) == _summary_count(1000, 0.1, sampled.requested_rows)


@pytest.mark.parametrize("ratio", [0.1, 0.5])
def test_summary_metrics_use_the_ratio_and_the_sampled_frames(ratio):
    """Sharpness, contrast and exposure level measure the ratio plus the sample."""

    stream = clean_frames(frames=1000)
    sampled = camera_frames(stream_context(stream))
    ctx = _with_ratio(stream_context(stream, full_frame_scan=True), ratio)
    assert sampled is not None
    expected = _summary_count(1000, ratio, sampled.requested_rows)

    counts = [
        func(ctx).evidence["n_sampled"]
        for func in (sharpness_score, contrast_score, exposure_level)
    ]
    rows = camera_frames(ctx)

    assert counts == [expected] * 3
    assert rows is not None
    assert rows.parameters["summary_ratio"] == ratio


def test_a_ratio_of_one_measures_every_frame():
    """At a ratio of 1 a full scan summarizes, and lists, every frame."""

    ctx = _with_ratio(
        stream_context(clean_frames(frames=200), full_frame_scan=True), 1.0
    )

    rows = camera_frames(ctx)

    assert sharpness_score(ctx).evidence["n_sampled"] == 200
    assert rows is not None and len(rows.frames) == 200


@pytest.mark.parametrize(
    ("func", "level"),
    [(blank_frame_pct, 128), (dark_frame_pct, 0), (bright_frame_pct, 255)],
    ids=["blank", "dark", "bright"],
)
def test_event_metrics_read_every_frame_under_a_full_scan(func, level):
    """A full scan's per-frame shares count frames outside the summary."""

    stream = clean_frames(frames=1000)
    assert isinstance(stream.payload, SyntheticFrames)
    frames = list(stream.payload.frames)
    for index in range(40, 70):
        frames[index] = frames[index] * 0 + level
    altered = stream.model_copy(update={"payload": SyntheticFrames(frames=frames)})

    result = func(stream_context(altered, full_frame_scan=True))

    assert result.evidence["n_sampled"] == 1000
    assert result.value == pytest.approx(3.0)


def test_a_sampled_read_ignores_the_ratio():
    """Without a full scan the summary is the sample, whatever the ratio."""

    stream = clean_frames(frames=1000)

    default = sharpness_score(stream_context(stream))
    vision.clear_cache()
    halved = sharpness_score(_with_ratio(stream_context(stream), 0.5))

    assert halved == default


def test_exposure_catches_part_of_a_stream_blown_out():
    """Frames overexposed against the rest of their camera read as bad."""

    clean = clean_frames(frames=100)
    blown = clip_frames(clean)
    assert isinstance(blown.payload, SyntheticFrames)

    check_metric(
        exposure_shift_pct,
        clean=stream_context(clean),
        defective=stream_context(_with_frames(clean, blown.payload.frames, 20, 60)),
        policy=load_default_policy(),
    )


def test_exposure_catches_frames_darker_than_their_camera():
    """A light going out part-way through reads as darker frames."""

    clean = clean_frames(frames=100)
    assert isinstance(clean.payload, SyntheticFrames)
    dim = [(frame * 0.3).astype(frame.dtype) for frame in clean.payload.frames]

    result = exposure_shift_pct(stream_context(_with_frames(clean, dim, 20, 60)))

    assert result.evidence["darker"] == 4
    assert result.value == pytest.approx(40.0)


def test_a_camera_exposed_one_way_throughout_reads_clean():
    """A camera overexposed in every frame, like a white scene, is its own norm."""

    result = exposure_shift_pct(stream_context(clip_frames(clean_frames(frames=100))))

    assert result.value == 0


def test_a_blank_frame_is_bad_on_any_camera():
    """A uniform frame fails even where most of the camera's frames are blank too."""

    clean = clean_frames(frames=100)
    assert isinstance(clean.payload, SyntheticFrames)
    grey = [frame * 0 + 128 for frame in clean.payload.frames]

    partly = exposure_shift_pct(stream_context(_with_frames(clean, grey, 20, 60)))
    wholly = exposure_shift_pct(stream_context(_with_frames(clean, grey, 0, 100)))

    assert partly.evidence["blank"] == 4
    assert wholly.value == 100


def test_exposure_level_is_the_median_frame_mean():
    """A camera filming one gray level reads it, with nothing crushed or clipped."""

    frames = [numpy.full((16, 16, 3), 100, numpy.uint8) for _ in range(30)]
    stream = clean_frames(frames=30).model_copy(
        update={"payload": SyntheticFrames(frames=frames)}
    )

    result = exposure_level(stream_context(stream))

    assert result.value == pytest.approx(100.0)
    assert result.evidence["dark_share"] == 0
    assert result.evidence["bright_share"] == 0


@pytest.mark.parametrize(("level", "share"), [(0, "dark_share"), (255, "bright_share")])
def test_exposure_level_reports_crushed_and_clipped_pixels(level, share):
    """An all-black camera is wholly crushed, an all-white one wholly clipped."""

    frames = [numpy.full((16, 16, 3), level, numpy.uint8) for _ in range(30)]
    stream = clean_frames(frames=30).model_copy(
        update={"payload": SyntheticFrames(frames=frames)}
    )

    result = exposure_level(stream_context(stream))

    assert result.evidence[share] == 1


def _uniform_stream(level: int) -> Stream:
    """30 frames of 16x16x3 at one gray level."""

    frames = [numpy.full((16, 16, 3), level, numpy.uint8) for _ in range(30)]
    return clean_frames(frames=30).model_copy(
        update={"payload": SyntheticFrames(frames=frames)}
    )


def test_blank_frame_pct_reads_100_on_blank_frames():
    """A stream blank throughout reads 100, and exposure_shift_pct still counts it."""

    ctx = stream_context(_uniform_stream(128))

    assert blank_frame_pct(ctx).value == 100
    assert exposure_shift_pct(ctx).value == 100


def test_blank_frame_pct_counts_only_blank_frames():
    """Blank frames spliced into a clean stream are counted and located."""

    clean = clean_frames(frames=100)
    assert isinstance(clean.payload, SyntheticFrames)
    grey = [frame * 0 + 128 for frame in clean.payload.frames]

    result = blank_frame_pct(stream_context(_with_frames(clean, grey, 20, 60)))

    assert result.value == pytest.approx(40.0)
    assert all(20 <= index < 60 for index in result.evidence["bad_indices"])
    intervals = [(i.start, i.end_exclusive) for i in result.support.intervals]
    assert intervals == [(i, i + 1) for i in result.evidence["bad_indices"]]


def test_corrupt_frames_read_zero_on_a_clean_scene():
    """Structured frames hold detail, and the noise rule leaves them alone."""

    result = corrupt_frame_pct(stream_context(scene_frames(30)))

    assert result.value == 0
    assert (result.evidence["noise"], result.evidence["blank"]) == (0, 0)
    assert result.evidence["median_score"] < 1


def test_corrupt_frame_pct_passes_the_contract():
    """Noise reads unlike a clean scene, and the policy declares the metric."""

    clean = scene_frames(30)
    check_metric(
        corrupt_frame_pct,
        clean=stream_context(clean),
        defective=stream_context(all_noise(clean)),
        policy=load_default_policy(),
    )


def test_noise_in_every_frame_reads_100():
    """Uniform noise in every frame is all noise, and none of it blank."""

    result = corrupt_frame_pct(stream_context(all_noise(scene_frames(30))))

    assert result.value == 100
    assert result.evidence["noise"] == result.evidence["n_sampled"]
    assert result.evidence["blank"] == 0


def test_noise_alternating_with_real_frames_is_counted():
    """Every other frame noise reads 50 under a full scan."""

    stream = scene_frames(40)
    noisy = replaced_frames(stream, {i: noise_frame(64, i) for i in range(0, 40, 2)})

    result = corrupt_frame_pct(stream_context(noisy, full_frame_scan=True))

    assert result.value == 50
    assert result.evidence["bad_indices"] == list(range(0, 40, 2))


def test_black_alternating_with_noise_is_counted():
    """Black and noise alternating are all corrupt, half of each."""

    stream = scene_frames(40)
    black = numpy.zeros((64, 64, 3), numpy.uint8)
    frames = {i: black if i % 2 else noise_frame(64, i) for i in range(40)}

    result = corrupt_frame_pct(
        stream_context(replaced_frames(stream, frames), full_frame_scan=True)
    )

    assert result.value == 100
    assert (result.evidence["blank"], result.evidence["noise"]) == (20, 20)


def test_a_black_stream_reads_100():
    """A stream black in every frame is blank throughout."""

    stream = replaced_frames(
        scene_frames(30), {i: numpy.zeros((64, 64, 3), numpy.uint8) for i in range(30)}
    )

    result = corrupt_frame_pct(stream_context(stream))

    assert result.value == 100
    assert result.evidence["median_score"] is None


def test_a_white_simulator_scene_reads_clean():
    """A white background with a coloured disc has crisp edges and no noise."""

    frames = []
    for index in range(30):
        frame = numpy.full((64, 64, 3), 250, numpy.uint8)
        frame[20:40, 5 + index : 25 + index] = (200, 30, 30)
        frames.append(frame)
    stream = scene_frames(30).model_copy(
        update={"payload": SyntheticFrames(frames=frames)}
    )

    assert corrupt_frame_pct(stream_context(stream)).value == 0


def test_a_dark_noisy_scene_reads_clean():
    """Gaussian noise on a dim scene scores high but spans under 32 gray levels."""

    clean = scene_frames(30)
    assert isinstance(clean.payload, SyntheticFrames)
    rng = numpy.random.default_rng(42)
    dark = [
        numpy.clip(frame * 0.03 + rng.normal(0, 3, frame.shape), 0, 255).astype(
            numpy.uint8
        )
        for frame in clean.payload.frames
    ]
    stream = clean.model_copy(update={"payload": SyntheticFrames(frames=dark)})

    frames = vision._frames(stream_context(stream))
    assert isinstance(frames, vision._Frames)
    assert max(frames.noise) >= 5
    assert max(frames.native_spread) < 32
    assert corrupt_frame_pct(stream_context(stream)).value == 0


def test_frames_under_32_px_are_not_applicable():
    """Frames that small have too little structure to tell noise from detail."""

    result = corrupt_frame_pct(stream_context(clean_frames()))

    assert result.status == MetricStatus.NOT_APPLICABLE
    assert result.evidence["reason"] == "frames too small to tell noise from detail"


def test_a_corrupt_stream_blocks_its_episode():
    """An all-noise camera blocks through the contract route, in every scope."""

    stream = all_noise(scene_frames(30)).model_copy(
        update={"source_field": CAMERA_FIELD}
    )

    for scoped in _scopes():
        vision.clear_cache()
        _graded, findings = _grade_camera(stream, scoped)
        finding = findings["vision.corrupt_frame_pct"]
        assert (finding.consequence, finding.route) == (
            Consequence.BLOCK,
            BlockingRoute.CONTRACT,
        )
        assert finding.source_field == CAMERA_FIELD


def test_contrast_score_is_low_on_a_flat_stream():
    """Compressing a stream's gray levels to a narrow band lowers its contrast score."""

    clean = clean_frames(frames=30)
    assert isinstance(clean.payload, SyntheticFrames)
    flat = clean.model_copy(
        update={
            "payload": SyntheticFrames(
                frames=[
                    (frame * (10 / 255) + 120).astype(numpy.uint8)
                    for frame in clean.payload.frames
                ]
            )
        }
    )

    low = contrast_score(stream_context(flat)).value
    high = contrast_score(stream_context(clean)).value
    assert low is not None and high is not None
    assert low < 15
    assert high > 50


def test_a_blank_dark_stream_is_flagged_by_both():
    """A uniformly dark camera is dark and blank, so exposure_shift_pct fails it too."""

    ctx = stream_context(_uniform_stream(2))

    assert dark_frame_pct(ctx).value == 100
    assert bright_frame_pct(ctx).value == 0
    assert exposure_shift_pct(ctx).value == 100


def test_a_stream_dim_throughout_is_flagged_but_reads_clean_on_shift():
    """A camera dimmed to a tenth reads 100 dark, though few of its pixels are crushed.

    Its P95 sits near 20 and under a sixth of its pixels at or below the dark level,
    both far from the rules' thresholds;
    exposure_shift_pct reads it clean, since every frame is dimmed alike.
    """

    clean = clean_frames(frames=30)
    assert isinstance(clean.payload, SyntheticFrames)
    dim = clean.model_copy(
        update={
            "payload": SyntheticFrames(
                frames=[
                    (frame * 0.1).astype(numpy.uint8) for frame in clean.payload.frames
                ]
            )
        }
    )
    ctx = stream_context(dim)

    assert dark_frame_pct(stream_context(clean)).value == 0
    assert dark_frame_pct(ctx).value == 100
    assert blank_frame_pct(ctx).value == 0
    assert exposure_shift_pct(ctx).value == 0


def test_a_stream_mostly_crushed_but_not_dim_is_flagged():
    """A frame three quarters black is dark, though its P95 is bright."""

    frame = numpy.zeros((16, 16, 3), numpy.uint8)
    frame[12:] = 200
    crushed = clean_frames(frames=30).model_copy(
        update={"payload": SyntheticFrames(frames=[frame.copy() for _ in range(30)])}
    )

    assert dark_frame_pct(stream_context(crushed)).value == 100


def test_bright_frame_pct_flags_a_white_stream():
    """A stream white in every frame is wholly bright and not dark."""

    ctx = stream_context(_uniform_stream(255))

    assert bright_frame_pct(ctx).value == 100
    assert dark_frame_pct(ctx).value == 0


@pytest.mark.parametrize(
    "func", [blank_frame_pct, contrast_score, dark_frame_pct, bright_frame_pct]
)
def test_new_frame_metrics_are_report_only(func):
    """Each new frame metric is reported, and the default policy grades none of them."""

    stream = clean_frames(frames=30)

    assert func(stream_context(stream)).status == MetricStatus.REPORT_ONLY
    graded, _findings = grade_stream(
        stream,
        policy=load_default_policy(),
        is_regular=True,
        episode_id="episode_0",
        category=None,
    )
    result = graded.metrics[func.__name__]
    assert result.status == MetricStatus.REPORT_ONLY
    assert result.evidence["ungraded_reason"] == "report_only by policy design"


def test_the_metadata_tier_reads_no_frames(monkeypatch, _fixture_stream):
    """Under the metadata tier every vision metric is skipped before any decode."""

    monkeypatch.setattr(
        VideoPayload,
        "gray_windows",
        lambda self, windows, size, native=frozenset(): pytest.fail(
            "metadata tier decoded frames"
        ),
    )
    monkeypatch.setattr(
        VideoPayload,
        "packet_times",
        lambda self: pytest.fail("metadata tier counted frames"),
    )
    monkeypatch.setattr(
        VideoPayload,
        "header",
        lambda self: pytest.fail("metadata tier read the header"),
    )

    graded, _findings = grade_stream(
        _fixture_stream,
        policy=load_default_policy(),
        is_regular=True,
        episode_id="episode_0",
        category=None,
        tier=ExecutionTier.METADATA,
    )

    for name in (
        "sharpness_score",
        "exposure_shift_pct",
        "frame_count_vs_timebase",
        "pts_defect_pct",
        "max_gap_s",
        "camera_stream_present",
        "frames_readable",
        "video_format_consistency",
    ):
        assert "metadata tier" in _assert_not_applicable(graded.metrics[name])
    with use_tier(ExecutionTier.METADATA):
        skew = _skew(_fixture_stream, _fixture_stream)
    assert "metadata tier" in _assert_not_applicable(skew)


def test_vision_metric_coverage_leaves_depth_out():
    """A depth stream is no camera: it neither counts as one nor holds a camera back."""

    camera, depth = (
        grade_stream(
            stream,
            policy=load_default_policy(),
            is_regular=True,
            episode_id="episode_0",
            category=None,
        )[0]
        for stream in (
            clean_frames(frames=30),
            clean_frames(frames=30, taxonomy_type="extero.depth"),
        )
    )

    assert vision_metric_coverage([]) == (False, False)
    assert vision_metric_coverage([camera, depth]) == (True, False)


def test_full_coverage_needs_only_exposure_on_every_frame():
    """A full scan reads every frame for exposure and covers the camera fully."""

    graded, _findings = grade_stream(
        clean_frames(frames=300),
        policy=load_default_policy(),
        is_regular=True,
        episode_id="episode_0",
        category=None,
        full_frame_scan=True,
    )
    sharpness = graded.metrics["sharpness_score"].evidence

    assert sharpness["n_sampled"] < sharpness["n_frames"]
    assert vision_metric_coverage([graded]) == (True, True)


def test_a_read_that_runs_out_early_leaves_the_camera_unsampled(monkeypatch):
    """A truncated file the metrics still compute on has not finished its sample."""

    gray_windows = SyntheticFrames.gray_windows

    def truncated(self, windows, size, native=frozenset(), **caps):
        for index, item in enumerate(gray_windows(self, windows, size, native, **caps)):
            if index == 3:
                return
            yield item

    monkeypatch.setattr(SyntheticFrames, "gray_windows", truncated)
    graded, _findings = grade_stream(
        clean_frames(frames=30),
        policy=load_default_policy(),
        is_regular=True,
        episode_id="episode_0",
        category=None,
    )

    assert graded.frames is not None and graded.frames.missing_rows
    assert graded.metrics["sharpness_score"].value is not None
    assert vision_metric_coverage([graded]) == (False, False)


def test_coverage_counts_the_frames_the_vision_metrics_examined():
    """Without the diagnostic, coverage reports the frames the metrics measured."""

    report = kalanos.api.grade(str(LEROBOT_FIXTURE), vision_samples=2)

    assert report.coverage is not None
    assert report.coverage.decoded_frames_examined == 2 * len(report.episodes)
    assert report.coverage.eligible_visual_frames == 8 + 6
    assert not any(
        line.startswith("Visual quality not evaluated")
        for line in coverage_lines(report.coverage)
    )


def test_a_capped_read_is_unavailable_and_keeps_its_frames():
    """A read stopped by max_decode_frames grades nothing and shows what it read."""

    ctx = StreamContext(
        stream=clean_frames(frames=100),
        is_regular=True,
        vision=VisionSpec(sample_frames=2, max_decode_frames=4),
    )

    for func in (
        sharpness_score,
        exposure_shift_pct,
        exposure_level,
        blank_frame_pct,
        contrast_score,
        dark_frame_pct,
        bright_frame_pct,
    ):
        assert func(ctx).availability == Availability.UNAVAILABLE
    frames = camera_frames(ctx)
    assert frames is not None
    assert frames.availability == Availability.UNAVAILABLE
    assert len(frames.frames) == 4
    assert frames.missing_rows == frames.requested_rows[4:]


def test_a_full_scan_reads_past_the_decode_budget():
    """A full scan is asked for every frame, so max_decode_frames does not stop it."""

    ctx = StreamContext(
        stream=clean_frames(frames=100),
        is_regular=True,
        full_frame_scan=True,
        vision=VisionSpec(sample_frames=2, max_decode_frames=4),
    )

    frames = camera_frames(ctx)

    assert frames is not None
    assert frames.availability == Availability.COMPUTED
    assert frames.decoded_frames == 100
    assert not frames.missing_rows


@pytest.mark.parametrize(
    ("failure", "availability"),
    [
        (DecodeFailed, Availability.UNAVAILABLE),
        (ReadInterrupted, Availability.ERROR),
    ],
    ids=["in_the_file", "network"],
)
def test_a_decode_failure_keeps_its_frames(monkeypatch, failure, availability):
    """A decode that fails part-way keeps the frame before it.

    A failure in the file is unavailable, since frames_readable grades it,
    and one outside the file is an error.
    """

    gray_windows = SyntheticFrames.gray_windows

    def failing(self, windows, size, native=frozenset(), **caps):
        yield next(gray_windows(self, windows, size, native, **caps))
        raise failure("corrupt packet")

    monkeypatch.setattr(SyntheticFrames, "gray_windows", failing)
    ctx = stream_context(clean_frames(frames=100))

    assert sharpness_score(ctx).availability == availability
    frames = camera_frames(ctx)
    assert frames is not None
    assert (frames.availability, frames.reason) == (availability, "corrupt packet")
    assert len(frames.frames) == 1


def test_a_reordered_stream_is_not_decoded(monkeypatch):
    """Frame positions only name source rows while the adapter kept the frame order."""

    monkeypatch.setattr(
        SyntheticFrames,
        "gray_windows",
        lambda *args, **kwargs: pytest.fail("a reordered stream was decoded"),
    )
    stream = clean_frames(frames=30)
    reordered = stream.model_copy(
        update={
            "source_order": SourceOrder(
                preserved=False, original_index=list(range(30))[::-1]
            )
        }
    )

    reason = _assert_not_applicable(sharpness_score(stream_context(reordered)))
    assert "frame order" in reason


def test_exposure_shift_locates_its_bad_frames():
    """Each sampled frame the light went out on is one support interval."""

    clean = clean_frames(frames=100)
    assert isinstance(clean.payload, SyntheticFrames)
    dim = [(frame * 0.3).astype(frame.dtype) for frame in clean.payload.frames]

    result = exposure_shift_pct(stream_context(_with_frames(clean, dim, 20, 60)))

    intervals = [(i.start, i.end_exclusive) for i in result.support.intervals]
    assert len(intervals) == 4
    assert all(20 <= start and end <= 60 for start, end in intervals)
    assert intervals == [(i, i + 1) for i in result.evidence["bad_indices"]]


def test_frozen_frames_locate_their_runs():
    """A counted freeze is supported by exactly the frames that repeat,
    and its time range runs from the first of them to the last."""

    frames = freeze_frames(clean_frames(frames=1000), start=220, length=20)
    ctx = stream_context(frames, episode_streams=[_moving_actions(1000)])
    timestamps = ctx.timestamps.to_numpy()

    result = frozen_frame_pct(ctx)

    assert [(i.start, i.end_exclusive) for i in result.support.intervals] == [
        (220, 240)
    ]
    assert result.evidence["runs_s"] == [
        [round(float(timestamps[220]), 3), round(float(timestamps[239]), 3)]
    ]


@pytest.mark.parametrize("full_frame_scan", [False, True])
def test_frame_count_finds_frames_past_the_timestamps_on_every_read(full_frame_scan):
    """Six frames under four timestamps read as surplus under a full scan too."""

    payload = VideoPayload(
        path=LEROBOT_VIDEO, frame_count=4, start_s=8 / 30, end_s=14 / 30
    )

    result = frame_count_vs_timebase(
        stream_context(_video_stream(payload, 4), full_frame_scan=full_frame_scan)
    )

    assert (result.evidence["present"], result.evidence["implied"]) == (6, 4)
    assert result.value == pytest.approx(0.5)


def test_a_full_scan_lists_and_hashes_the_summary_frames():
    """A full scan lists its summary frames, hashing the sample's and bad ones.

    Each row carries its own frame's clipped share,
    the one a scan listing every frame gives it.
    """

    clean = clean_frames(frames=300)
    assert isinstance(clean.payload, SyntheticFrames)
    dim = [(frame * 0.02).astype(frame.dtype) for frame in clean.payload.frames]
    stream = _with_frames(clean, dim, 20, 120)
    sampled = camera_frames(stream_context(stream))
    full_ctx = stream_context(stream, full_frame_scan=True)

    full = camera_frames(full_ctx)
    every = camera_frames(_with_ratio(full_ctx, 1.0))
    bad = exposure_shift_pct(full_ctx).evidence["bad_indices"]

    assert sampled is not None and full is not None and every is not None
    rows = [f.source_row for f in full.frames]
    assert rows == sorted(set(vision._spread(300, 30)) | set(sampled.requested_rows))
    assert bad == list(range(20, 120))
    assert {f.source_row for f in full.frames if f.luma_sha256} == {
        *sampled.requested_rows,
        *(row for row in bad if row in rows),
    }
    clipped = {f.source_row: f.clipped_fraction for f in every.frames}
    assert any(f.clipped_fraction > 0 for f in full.frames)
    assert all(f.clipped_fraction == clipped[f.source_row] for f in full.frames)


def test_a_critical_vision_result_carries_its_worst_frame():
    """A soft camera's sharpness shows its worst frame; a sharp one's does not."""

    y, x = numpy.mgrid[0:64, 0:64]
    soft = [
        numpy.repeat(
            (128 + 100 * numpy.sin(2 * numpy.pi * (x + k) / 32) * numpy.sin(y / 5))[
                ..., None
            ],
            3,
            axis=2,
        )
        .round()
        .astype(numpy.uint8)
        for k in range(30)
    ]
    sharp = clean_frames(frames=30, height=64, width=64)

    results = [
        grade_stream(
            stream,
            policy=load_default_policy(),
            is_regular=True,
            episode_id="episode_0",
            category=None,
        )[0].metrics["sharpness_score"]
        for stream in (
            sharp.model_copy(update={"payload": SyntheticFrames(frames=soft)}),
            sharp,
        )
    ]

    assert results[0].status == MetricStatus.CRITICAL
    assert "worst_index" in results[0].evidence
    assert "thumbnail_png_base64" not in results[0].evidence
    assert results[1].status == MetricStatus.GOOD


def test_a_payload_that_raises_still_grades_its_stream(monkeypatch):
    """A read failing outside the decode errors marks the metrics, not the whole run."""

    def broken(self, *args, **kwargs):
        raise ValueError("plugin bug")
        yield

    monkeypatch.setattr(SyntheticFrames, "gray_windows", broken)

    graded, _findings = grade_stream(
        clean_frames(frames=30),
        policy=load_default_policy(),
        is_regular=True,
        episode_id="episode_0",
        category=None,
    )

    assert graded.metrics["sharpness_score"].availability == Availability.ERROR
    assert graded.frames is None


def _compare(
    episodes: list[GradedEpisode], **options
) -> tuple[list[CameraSummary], list[Finding]]:
    """Compare the cameras of graded episodes, through their camera samples.

    Parameters
    ----------
    episodes : list[GradedEpisode]
        The graded episodes.
    **options
        Passed on to `compare_cameras`.

    Returns
    -------
    tuple of (list of CameraSummary, list of Finding)
        What `compare_cameras` returns.
    """

    return compare_cameras(
        [sample for e in episodes for sample in camera_samples(e)], **options
    )


def _visual_variation(streams: list[Stream]):
    """Grade each of `streams` as one episode; return the camera's visual variation."""

    footage = FootageVariation()
    episodes = [
        grade_episode(
            Episode(id=f"episode_{index}", streams=[stream]),
            adapter="test",
            adapter_confidence=1.0,
            policy=load_default_policy(),
            dictionary=load_default_dictionary(),
            footage=footage,
        )[0]
        for index, stream in enumerate(streams)
    ]
    (summary,), _findings = _compare(episodes, grades_vision=True, footage=footage)
    return summary.visual_variation


def test_noisy_copies_vary_less_than_distinct_episodes():
    """50 copies of one episode with 1% noise vary far less than 50 distinct ones."""

    base = clean_frames(frames=30, height=128, width=128, seed=0)
    assert isinstance(base.payload, SyntheticFrames)
    frames = base.payload.frames
    rng = numpy.random.default_rng(42)
    noisy = [
        base.model_copy(
            update={
                "payload": SyntheticFrames(
                    frames=[
                        numpy.clip(frame + rng.normal(0, 2.55, frame.shape), 0, 255)
                        .round()
                        .astype(numpy.uint8)
                        for frame in frames
                    ]
                )
            }
        )
        for _ in range(50)
    ]
    distinct = [
        clean_frames(frames=30, height=128, width=128, seed=1000 * index)
        for index in range(50)
    ]

    copies, varied = _visual_variation(noisy), _visual_variation(distinct)
    assert copies is not None and varied is not None
    assert copies.value is not None and varied.value is not None
    assert copies.episodes == varied.episodes == 50
    assert copies.value * 10 < varied.value


def test_footage_reuses_the_vision_read(monkeypatch):
    """The footage vector comes from the read the vision metrics already made."""

    calls = []
    read = vision._pass

    def counting(*args, **kwargs):
        calls.append(1)
        return read(*args, **kwargs)

    monkeypatch.setattr(vision, "_pass", counting)
    stream = clean_frames(frames=30, height=128, width=128)

    footage = FootageVariation()

    graded, _findings = grade_stream(
        stream,
        policy=load_default_policy(),
        is_regular=True,
        episode_id="episode_0",
        category=None,
        footage=footage,
    )
    vector = footage_vector(stream_context(stream))

    assert len(calls) == 1
    assert footage.result(camera_key(graded)).episodes == 1
    assert vector is not None and len(vector) == 10 * 16 * 16


def test_full_scan_pools_the_sampled_frames():
    """A full scan pools the frames a sample takes, so its vector matches a sample's."""

    stream = clean_frames(frames=30, height=128, width=128)

    sampled = footage_vector(stream_context(stream))
    scanned = footage_vector(stream_context(stream, full_frame_scan=True))

    assert sampled is not None and scanned is not None
    assert numpy.array_equal(sampled, scanned)


def test_an_incomplete_read_is_not_counted():
    """A read the decode cap cuts short misses sampled frames, so it counts for none."""

    stream = clean_frames(frames=30, height=128, width=128)
    counted = {}
    for name, spec in (
        ("capped", VisionSpec(sample_frames=2, max_decode_frames=3)),
        ("whole", None),
    ):
        vision.clear_cache()
        footage = FootageVariation()
        graded, _findings = grade_stream(
            stream,
            policy=load_default_policy(),
            is_regular=True,
            episode_id="episode_0",
            category=None,
            vision=spec,
            footage=footage,
        )
        counted[name] = footage.result(camera_key(graded))

    assert counted["capped"].episodes == 0
    assert counted["capped"].reason == _TOO_FEW_FOOTAGE
    assert counted["whole"].episodes == 1


def test_simulated_footage_marks_a_freeze_it_still_measures():
    """A freeze on simulated footage keeps its value and gains the footage mark."""

    frames = freeze_frames(clean_frames(frames=100), start=25, length=25)
    actions = [_moving_actions(100)]

    real = frozen_frame_pct(stream_context(frames, episode_streams=actions))
    simulated = frozen_frame_pct(
        stream_context(frames, episode_streams=actions, simulated=True)
    )

    assert real.value is not None and real.value > 0
    assert "footage" not in real.evidence
    assert simulated.value == real.value
    assert simulated.evidence == {**real.evidence, "footage": "simulated"}


@pytest.mark.parametrize("simulated", [False, True])
def test_a_frozen_camera_is_a_finding_only_on_real_footage(simulated):
    """A freeze under moving actions requests review unless the footage is simulated."""

    episode = Episode(
        id="episode_0",
        streams=[
            freeze_frames(clean_frames(frames=100), start=25, length=25),
            _moving_actions(100),
        ],
    )

    graded, findings = grade_episode(
        episode,
        adapter="test",
        adapter_confidence=1.0,
        policy=load_default_policy(),
        dictionary=load_default_dictionary(),
        simulated=simulated,
    )

    camera = next(s for s in graded.streams if "frozen_frame_pct" in s.metrics)
    result = camera.metrics["frozen_frame_pct"]
    flagged = any(f.metric_id == "vision.frozen_frame_pct" for f in findings)
    assert flagged is not simulated
    if simulated:
        assert result.status == MetricStatus.REPORT_ONLY
        assert result.points is None
        assert "simulated" in result.evidence["ungraded_reason"]


# ░█▀▀░▀█▀░▀█▀░█░░░█░░░░░█▀▀░█▀▀░█▀▀░█▀█░█▀▀
# ░▀▀█░░█░░░█░░█░░░█░░░░░▀▀█░█░░░█▀▀░█░█░█▀▀
# ░▀▀▀░░▀░░▀▀▀░▀▀▀░▀▀▀░░░▀▀▀░▀▀▀░▀▀▀░▀░▀░▀▀▀


def _still_scene(
    still: tuple[int, int] | None,
    *,
    frames: int = 300,
    hz: float = 30.0,
    size: int = 256,
    sigma: float = 2.0,
    seed: int = 42,
) -> Stream:
    """A gradient scene with a disc crossing it, holding still in `[start, end)`.

    Each frame carries seeded Gaussian noise of `sigma` grey levels.
    With `still=None` the disc moves throughout.
    """

    rows, cols = numpy.mgrid[:size, :size]
    background = 60 + 100 * (rows + cols) / (2 * size)
    radius = size // 8
    shots = []
    for index in range(frames):
        moved = index
        if still is not None and still[0] <= index < still[1]:
            moved = still[0]
        x = (moved * 4) % size
        disc = (rows - size // 2) ** 2 + (cols - x) ** 2 < radius**2
        scene = numpy.where(disc, 220.0, background)
        noise = numpy.random.default_rng(seed + index).normal(0, sigma, (size, size))
        gray = numpy.clip(numpy.round(scene + noise), 0, 255).astype(numpy.uint8)
        shots.append(numpy.repeat(gray[:, :, None], 3, axis=2))
    base = clean_frames(frames=frames, hz=hz, height=size, width=size)
    return base.model_copy(update={"payload": SyntheticFrames(frames=shots)})


def _still_result(stream: Stream, **kwargs):
    """Grade `still_scene_pct` over every frame of `stream`."""

    return still_scene_pct(stream_context(stream, full_frame_scan=True, **kwargs))


def test_a_still_stretch_is_reported_with_its_time_range():
    """Seven seconds of a motionless scene is one stretch, placed in time."""

    result = _still_result(_still_scene((60, 270)))

    assert result.status == MetricStatus.REPORT_ONLY
    [(start_s, end_s)] = result.evidence["stretches_s"]
    assert start_s == pytest.approx(2.0, abs=0.5)
    assert end_s == pytest.approx(9.0, abs=0.5)
    [interval] = result.support.intervals
    # The first reading of a stretch looks back one lag,
    # and the rolling median lets the last one reach past the pause by up to as much.
    lag = result.evidence["lag"]
    assert 60 - lag <= interval.start
    assert interval.end_exclusive <= 270 + lag
    assert result.value == pytest.approx(
        100 * (interval.end_exclusive - interval.start) / 300
    )


def test_sensor_noise_in_a_still_scene_counts_as_still():
    """A scene that only flickers with sensor noise is one stretch, all of it still."""

    stream = _still_scene((0, 300), sigma=3.0)
    result = _still_result(stream)

    [(start_s, end_s)] = result.evidence["stretches_s"]
    assert end_s - start_s >= 9.0
    frames = vision._frames(stream_context(stream, full_frame_scan=True))
    assert isinstance(frames, vision._Frames)
    readings = [change for _index, change in frames.still_changes]
    assert readings
    assert max(readings) < vision._STILL_CHANGE


def test_a_moving_scene_has_no_still_stretch():
    """A disc crossing the scene throughout never reads as still."""

    result = _still_result(_still_scene(None))

    assert result.value == 0
    assert result.evidence["stretches_s"] == []
    assert result.evidence["first_stretch_index"] is None
    assert result.support.intervals == []


def test_a_pause_under_five_seconds_is_not_counted():
    """Four seconds of stillness is under the limit."""

    assert _still_result(_still_scene((60, 180))).value == 0


def test_blank_frames_are_never_still():
    """Every reading of an all-black stream is blank, so none is still."""

    black = [numpy.zeros((64, 64, 3), dtype=numpy.uint8)] * 300
    stream = clean_frames(frames=300, height=64, width=64).model_copy(
        update={"payload": SyntheticFrames(frames=black)}
    )

    result = _still_result(stream)

    assert result.value == 0
    assert result.evidence["n_readings"] > 0
    assert result.evidence["n_blank_readings"] == result.evidence["n_readings"]


def test_simulated_footage_reads_still_like_real():
    """A rendered scene that repeats exactly reads 0 change, and is a stretch."""

    ramp = numpy.repeat(
        numpy.linspace(30, 200, 64).astype(numpy.uint8)[None, :, None], 64, axis=0
    )
    frame = numpy.repeat(ramp, 3, axis=2)
    stream = clean_frames(frames=300, height=64, width=64).model_copy(
        update={"payload": SyntheticFrames(frames=[frame] * 300)}
    )

    real = _still_result(stream, simulated=False)
    simulated = _still_result(stream, simulated=True)

    assert simulated == real
    assert real.value is not None
    assert real.value > 90
    frames = vision._frames(stream_context(stream, full_frame_scan=True))
    assert isinstance(frames, vision._Frames)
    assert {change for _index, change in frames.still_changes} == {0.0}


def test_still_scene_needs_a_full_scan():
    """The sampled read's 1 s windows cannot hold a 5 s stretch."""

    result = still_scene_pct(stream_context(_still_scene((0, 300))))

    assert (
        _assert_not_applicable(result)
        == "needs every frame; grade with --full-frame-scan"
    )


def test_still_scene_decodes_nothing_after_the_shared_read(monkeypatch):
    """Reading stillness adds no decode to the full scan freezes already share."""

    calls = _count_decodes(monkeypatch)
    ctx = stream_context(
        _still_scene((0, 300)),
        episode_streams=[_moving_actions(300)],
        full_frame_scan=True,
    )

    frozen_frame_pct(ctx)
    still_scene_pct(ctx)

    assert len(calls) == 1
