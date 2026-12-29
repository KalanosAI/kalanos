# Deeper diagnostics

Deeper diagnostics measure cross-stream timing, command response, sampled visual quality, dimensionless motion, training-window validity and comparable-cohort statistics. It does not repair, align, remove or export data. A diagnostic measurement alone does not establish training success.

## What each diagnostic supports

This table describes implemented and tested scope, not a promise of detector accuracy or automatic training-data acceptance. Missing prerequisites remain explicit.

| Capability | Initial supported inputs | Evidence / limits | Control coverage |
|---|---|---|---|
| Stream-pair timing | Canonical streams from supported adapters | Exact pair/scope declarations; valid native axes; capture claim requires producer evidence | Offsets, integer epochs, unknown clocks/units, resets, explicit event drift |
| Paired tracking (default) | Eager numeric action channels with a same-named position state channel in the same table | Name pairing; row join on identical timestamps, nearest-time join on one declared clock domain; no lag, unit conversion or validation; absolute-position assumption | Effort/velocity name reuse, nearest-time join, no shared clock, missing and ambiguous counterparts, delta/rate commands, unit mismatch, threshold boundary, gripper offset, stuck and noise-only, pooling |
| Command response | Eager numeric channels, explicit absolute/delta/rate semantics | Validated units/frames/identity; declared response horizon; no fitted repair | Delay, delta baseline, property mismatch, review-only gate |
| Dimensionless motion | Validated continuous/angle position | Finite contiguous regular segments; explicit angle period; limit evidence | Time/amplitude scaling, quiet hold, invalid samples, local limit support |
| Visual audit | LeRobot `VideoPayload`, including shared file segments; compatible custom bounded payloads | Optional PyAV; sample and decoder budgets distinct; no eager fallback | Real encoded shared-file segment, budget/pixel limits, missing decoder, partial failure, static scene |
| Training windows | Eager numeric/Boolean modalities; bounded decoded video evidence | Declared grid, pairing, no interpolation/padding; missing media evidence unknown | Boundaries, null context, budgets, required decoded frames, sufficiency |
| Cohort analysis | Explicit compatible task/robot cohorts on one source grid | Fixed normalization/binning, finite-row disclosure, comparison budgets | Duplicates, dimensionality, raw/pass split, corruption, reviewed phases, session uncertainty, peer outlier rank, bound extension, action divergence |
| Validation summary | Externally labelled episode/session outcomes | Draft only, no accepted manifest or independence inference | Duplicate/split leakage, review versus blocking counts |

All new diagnostics are optional, except paired tracking. Default measurements are report-only. Explicit policy thresholds may request review; these diagnostics cannot automatically block. Existing calibrated core metrics keep their established behavior.

Generic embedded-image decoding, physical FK/Jacobian models, learned transition residuals, automatic timestamp/channel repair and automatic data removal are not implemented. Numerical diagnostics do not certify visual quality.

## Paired tracking (default)

Every grade that reads payloads measures how closely each action channel follows its command. No bundle or diagnostic plan is needed.

- **Pairing.** An action channel (taxonomy `action.*`) pairs with the one position state channel (taxonomy `proprio.*`, quantity `position`) that has the same channel name and comes from the same source table. The MCAP reader names a JointTrajectory's channels with a JointState's words, so a command `position.<joint>` pairs with the JointState reading `position.<joint>` of the same bag. Effort and velocity channels that reuse the name are not candidates.
- **Formula.** `mean |action - state|` over the samples where both values are finite, with no lag. How samples are matched depends on the two streams' timestamps:
  - identical timestamps: matched on source row;
  - different timestamps on one declared clock `domain`: each action sample is matched with the state sample nearest in time, within one median state sample interval, and the evidence states `alignment: nearest_time` and `tolerance_s`;
  - anything else: the pair is `unavailable`, since the two streams can't be lined up.

  The error is in the channels' native units: no unit is claimed or converted. Each result also gives the p95 and maximum absolute error, the mean signed error (action minus state), the Pearson `correlation` of action and state (`null` when either never changes), the matched samples, and the action samples with no finite state matched to them (`unmatched_samples`). Paired results count toward no required capability: `action_consistency` still needs explicit, validated tracking.
- **Threshold.** The default policy sets `diagnostic_reviews.paired_tracking_max_mean_abs_error: 0.05`, an uncalibrated candidate. An episode whose mean for any pair is above it goes to review, in the `consistency` family. A policy file without the key, or with it set to `null`, reports only. Paired tracking never blocks and changes no quality score. An episode it sends to review no longer counts as a pass, and, as with any review, `readiness.score` is then undefined.
- **Grippers.** Contact with an object or a calibration difference can hold a working gripper off its command. A pair whose state channel is a gripper therefore goes to review only when its mean is above the threshold and its `correlation` is below `diagnostic_reviews.paired_tracking_min_gripper_correlation`, 0.5 in the default policy and also an uncalibrated candidate. When the correlation is `null`, as for a gripper stuck at one value, the threshold alone decides. A policy file without the key, or with it set to `null`, judges grippers by the threshold alone. A gripper that sticks for part of an episode, or sits at a constant offset from its command, can pass; its error stays in the report.
- **Results.** Each episode gets one `kind: tracking` result per action channel, with id `paired:<feature>[<index>]`. The dataset gets one report-only result per pair: the mean pooled over matched rows, the episodes and those sent to review, the worst episode, and whether the pooled mean is over the threshold. A result asking for review and each dataset result carry up to 200 evenly strided samples, which the HTML draws as a command response preview.
- **Skipped pairs.** An action channel that can't be paired is skipped with its reason: no position state channel of that name in the table, more than one, a declared `delta`/`rate` command or a non-position quantity, or declared units that differ. A pair whose streams have different timestamps and no shared clock domain is unavailable.

The comparison assumes the action is an absolute position target. On a dataset whose actions are deltas or velocities under the state's names, with nothing declaring them so, it reports a large error. The metadata tier skips paired tracking, and a report on a dataset without action channels has no `diagnostics` section.

## Configuration and decisions

Add an optional `diagnostics` section to the existing bundle. Run it through the same library or CLI entry point:

```bash
pip install 'kalanos[numeric,video]'
kalanos profiles validate diagnostics.yaml
kalanos grade ./recording --profile diagnostics.yaml --report audit.json
kalanos inspect audit.json --episode 'recording::episode_000000'
kalanos compare previous.json audit.json --report comparison.json
```

`numeric` installs NumPy for motion/cohort analysis; `video` also installs PyAV. Missing optional dependencies produce unavailable evidence, never a successful check. They make an episode unknown when the affected capability is required, unless a blocking finding takes precedence. Requesting a report-only diagnostic alone does not add that capability to requirements. The metadata tier records requested payload diagnostics as skipped. Defaults remain the existing numeric audit when no diagnostic plan is supplied, plus paired tracking, the stated exception.

The four existing responsibilities remain separate:

- Bindings and scoped validations identify channels, units and command semantics.
- Requirements declare what evidence and minimum data quantities are needed.
- Decision policy holds review thresholds under `diagnostic_reviews`.
- Execution selects the diagnostic plan, tier and enforced work budgets.

The plan is included in the execution identity, and review thresholds in the policy identity. Changes therefore invalidate comparisons/calibration relying on the previous configuration. All analysis implementation changes also invalidate existing detector identities, including otherwise unchanged metrics.

There are **no universal new fault thresholds**, except the paired tracking threshold and gripper correlation limit in the default policy. All other diagnostic results default to report-only. An explicit diagnostic review policy can produce a review finding which enters the existing, single eligibility calculation without changing the quality score. Version 1 of these new diagnostics has no automatic statistical blocking path, including when a manifest exists for another detector. Existing core calibration and deterministic blocking continue to apply normally.

For example, construct a deployment policy from the default policy, then save it as YAML and reference it from the bundle's `policy.path`:

```python
import yaml
from pathlib import Path
from kalanos.assets.policy import load_default_policy
from kalanos.analysis.models.diagnostics import DiagnosticReviewPolicy

policy = load_default_policy()
policy.diagnostic_reviews = DiagnosticReviewPolicy(
    timing_max_unmatched_fraction={"camera_state": 0.05},
    tracking_max_abs_error={"arm_response": 0.1},
    vision_max_clipped_fraction=0.98,
    review_video_integrity=True,
    review_motion_limits=True,
)
Path("deployment-policy.yaml").write_text(
    yaml.safe_dump(policy.model_dump(mode="json"), sort_keys=False)
)
```

These numbers illustrate configuration only; they are not validated operating thresholds. Unknown policy keys are rejected. Missing required evidence produces unknown; operational errors are retained and CLI exit 2 takes precedence. A gate including review remains `--fail-on blocked,review,unknown`.

## Stream selection and clock evidence

A selector contains the original `feature` field, optional original channel `index`, exact `instance` (null means the uninstanced stream), and optional exact `source_path`. Ambiguous or missing selectors abstain. Do not infer channel identity from a display name or vector length. Paired tracking is the stated exception: it pairs channels by name, and reports a discrepancy candidate, never a validated comparison.

Resolved streams, including cameras without scalar channels, retain the adapter source's `source_identity`. This is the exact source scope to use in clock relations; it is also present on graded streams. Directly constructed streams without a resolved identity fall back to their channel scope or source path.

A clock relation declares left/right source scopes, a domain, external evidence, offset, drift and anchor. The transform maps right native seconds to left native seconds:

```text
mapped_right = anchor + (right - anchor) * (1 + drift_ppm / 1e6) + offset_s
```

The runner restores source order and subtracts native integer ticks before floating conversion. It never reorders or changes the source payload. Unknown units, invalid/reset time axes or absent order maps abstain. A capture-alignment claim additionally requires producer capture evidence on both streams. A recorded-alignment claim remains explicitly about the recorded timeline.

Scopes and evidence are trusted declarations, not authenticated external proof. Equal timestamp units or domains alone do not establish synchronized acquisition.

## Timing and synchronization

Each declared pair reports overlap, matched and unmatched left samples, signed median skew, absolute p95 skew and p95 causal sample age. Matching is nearest, with earlier-sample ties; many-to-one matches are explicitly permitted. These are correspondence diagnostics, **not measured transport latency**.

The tolerance is a matching parameter; policy can request review above an unmatched fraction. Reports retain matched source-row pairs and unmatched-row support. Different-rate cameras or action/state streams can use separate pairs.

Offset/drift fitting requires at least three explicit, one-to-one corresponding event row pairs. The fit reports remaining offset, drift, residual RMS and slope standard error after the configured transform. It is never applied to the input. Nearest-neighbour pairs are not silently promoted to synchronization events.

## Command response

Tracking requires validated identity, quantity, native unit, frame and continuous representation for both channels, plus validated command semantics for the action. Validation values and source scopes must match the current bindings. Both sides must share the same quantity/unit/frame.

- `absolute`: compare a position target with measured position.
- `rate`: compare a velocity target with measured velocity.
- `delta`: compare against state at command issue plus the declared delta, using a positive response horizon.

Both raw and declared-delay-adjusted RMSE are retained, with p95 absolute error, mean signed error, matched/unmatched counts and source-row correspondences. No best-fitting delay, sign change, unit conversion or channel remapping is applied. Wrapped angles must be provided as an explicitly validated continuous/unwrapped representation for this first tracking implementation.

A large discrepancy can mean contact, controller dynamics, mapping error or a recording fault. The configurable native-unit threshold requests review; it does not identify the cause. Forward-kinematics/model-residual checks remain outside this first implementation because no robot-model loader is supplied.

## Sampled video

The `vision` diagnostic decodes nothing of its own: it publishes the vision metrics' shared read of each camera, recorded on the graded stream as `GradedStream.frames`, so a diagnostic run and a normal run measure the same frames the same way. Set `diagnostics.vision: true` to publish it. How every camera is read is configured once, in the bundle's top-level `vision` section:

```yaml
vision:
  sample_frames: 10        # evenly spaced frames per camera
  full_frame_scan: false   # read every frame instead
  summary_ratio: 0.1       # under a full scan, share of frames sharpness, contrast and exposure level measure
  max_decode_frames: 20000
  footage: auto            # auto (dataset card tags), real or simulated
diagnostics:
  vision: true
```

`--vision-samples`, `--full-frame-scan` and `--vision-summary-ratio` override `KALANOS_VISION_SAMPLES`, `KALANOS_FULL_FRAME_SCAN` and `KALANOS_VISION_SUMMARY_RATIO`, which override the bundle; `--tier full` always reads every frame. The resolved settings, command line and environment included, are part of the execution identity when they differ from the defaults. Depth streams are not cameras and get no `vision` result.

A sampled read counts decoded frames, including seek preroll and `cut_count`'s windows, since each camera's vision metrics share one read, and stops at `max_decode_frames`; a full scan reads every frame. Frames measured at native resolution are measured whole, whatever their size. A stopped read keeps the frames it already measured: a cap leaves the result unavailable, and a decoder failure after the first frame makes it an operational error. A file that fails before any frame decodes leaves the result unavailable. A stream whose rows the adapter reordered is not decoded.

A full scan decodes every frame but lists as rows only its summary frames, the ones measured at native resolution: `summary_ratio` of the frames plus the ones a sample would take. Evidence records requested, examined and missing rows, the sample plan (`evenly_spaced_v1` or `full_scan_v1`), presentation time, native-luminance Laplacian-variance blur, the share of pixels at or below `dark_level` plus the share at or above `bright_level`, and the luminance `shape` as `[height, width]`. Frames the sample would examine, and frames `exposure_shift_pct` judged bad that are rows, carry `luma_sha256`, a SHA-256 of their native luminance. Identical adjacent pairs come from the frozen-frame read: a pair with no difference at all is recorded as a candidate; a static scene is not automatically a camera failure.

`segment_frames` is `frame_count_vs_timebase`'s count of the container's packets, on every read. It is reconciled against the declared frame count. Selected-frame PTS interval differences are compared with recorded intervals; this is not acquisition alignment. Shape/count anomalies can request review under `review_video_integrity`. Blur/exposure require explicit policy thresholds. `vision_min_blur_score` compares each frame's raw Laplacian variance with one fixed value, and that variance differs by two orders of magnitude between cameras (6 to 1821 on the calibration datasets in `docs/METRICS.md`), so one value rarely fits more than one camera.

`sampled_video_quality` requires all discovered cameras to finish their requested sampled audit. Existing `video_quality` requires **every declared frame** to have been examined, or, under a full scan, decoded. A small sample cannot satisfy the full-visual requirement. Unsupported embedded-image payloads report unavailable until their adapter implements the `SampledFrames` interface; built-in support is the video payload used for separate, shared and remote files.

## Motion shape and limits

`position_dimensionless_jerk_v1` is a new measurement; it does not redefine the existing report-only jerk metrics. On each sufficiently long, contiguous regular segment it computes:

```text
duration^5 * integral(jerk^2 dt) / peak_to_peak(position)^2
```

Uniform duration/amplitude scaling is covered by tests. Sampling, segmentation and derivative discretization still matter. The runner reports each segment, stationarity, maximum absolute step/velocity and velocity sign changes. Nulls, NaNs, infinities, missing source rows and excessive gaps split segments. No interpolation fills gaps. Stationary segments retain evidence with undefined smoothness rather than infinite or fabricated zero smoothness.

Position semantics and derivative prerequisites need scoped validation. Wrapped angles require a declared native-unit period. Existing binding limits are only used with matching scoped validation. Optional maximum velocity needs an external limit evidence reference. Limit observations become review only when the policy requests it. No universal smoothness or oscillation fault threshold is introduced.

## Training windows

A window declares an anchor stream, required modalities and any cross-clock relations, sample rate, history/prediction steps, stride, maximum age and maximum gap. History includes the anchor step; prediction begins at the next step. Nearest or causal-previous matching is explicit. The supported padding behavior is `reject`; interpolation is `none`. No mask or interpolation is manufactured.

Window matching uses rational arithmetic for native timestamps, declared clock scales/transforms, the grid rate, sample age and gap limits. Float inputs retain their recorded decimal values; no tolerance is added to causal comparisons. This avoids a converted 300,000,000 ns sample falling just after a 0.3 s grid step due to multiplication roundoff, while keeping a genuinely future sample ineligible for previous matching. JSON evidence still serializes relative times as numbers.

The grid remains within an episode. Each candidate records grid bounds, consumed source rows and pass/blocked/review/unknown reasons. Null/nonfinite required payloads, unmatchable samples and source gaps violate the window contract. Consequential source findings propagate to intersecting windows; whole-episode findings apply to the corresponding subject throughout. Subject matching includes the consumed channel: a fault on an unselected vector index does not propagate, while whole-vector selection still includes findings on every consumed channel. Required video frames not actually decoded remain unknown even when timestamps exist.

`max_windows` and `max_probes` bound work. Unevaluated candidates remain in the unknown denominator. Counts partition every candidate; zero candidates is not a claim of useful training volume. Window passes are input-contract observations, not an export selection or a claim that overlapping samples are independent.

When loading results, window records must be complete for the examined count, carry unique grid-start addresses and valid bounds/statuses, and reconcile with the summary. Unknown counts include both examined unknown windows and explicitly unexamined candidates. Contradictory reports are rejected rather than silently repairing or trusting a summary.

Declare minimums separately in requirements:

```yaml
requirements:
  id: training-input-v1
  min_pass_windows:
    train: 10000
```

Sufficiency counts contract-passing windows only from passing episodes. A known lower bound meeting the minimum is sufficient for that requirement; a possible unexamined shortfall is unknown. Known failures dominate unknown checks. These minimums do not change the CLI's episode-status gate into a sufficiency gate.

## Dataset execution

The dataset runner consumes named cohorts after episode decisions. A cohort explicitly identifies episodes, robot configuration, task, evidence and native feature ranges. Features must share one resolved source grid and validated identity/quantity/unit/continuous representation. Known task labels must match. It does not automatically establish that the declared physical robot was used.

Measurements include fixed-bin occupancy/entropy, constant features, effective dimensionality, normalized trajectory similarity with duration tolerance, exact selected-feature trajectory duplicates and robust distances of episode means. The trajectory digest covers the selected values/relative times, not source-file bytes. Similarity is descriptive, not semantic equivalence or permission to delete.

Raw finite and passing-only summaries remain separate. Nonfinite rows are excluded and counted; affected trajectories are excluded from interpolation-based similarity. Phase fractions require reviewed, nonoverlapping source-row labels; unlabelled samples remain counted. Low velocity does not imply contact.

At least three explicitly declared independent sessions enable a reproducible session-mean percentile bootstrap with recorded seed/resamples. Otherwise uncertainty is unavailable. These approximate descriptive intervals do not prove independence or validate detector false-positive rates. Pair-comparison budgets record the unexamined pair count and partial result status.

`peer_comparison` compares each episode with the rest of its cohort, in three measures:

- `outlier_rank`, out of `cohort_size`: 1 is the largest `robust_mean_distance`, in `MAD` (median absolute deviations of the episode means from the cohort median), with ties ordered by episode id. When no feature varies across the cohort, no episode is ranked and the distance gives the reason.
- `normalization_dimensions_affected`, in `dimensions`: the features and actions whose cohort-wide minimum or maximum, in native units, this episode alone sets. Each listed dimension names the channel, the side, the episode's value and the bound the other episodes reach. A tie with another episode extends nothing.
- `action_divergence`, in `range fraction` (fractions of each declared `lower`/`upper` range): for each of an episode's rows, the root mean square difference between its actions and the mean action of the `divergence_neighbors` nearest rows of other episodes by normalized features, averaged over the episode. Among equally near rows, the lower episode id and source row come first, so the order of `episode_ids` changes no value. Its `window` is the longest run of the episode's rows above the 95th percentile of every row's divergence in the cohort, as `start_s`, `end_s` and `source_rows`.

Four `CohortSpec` fields drive it:

| Field | Default | What it sets |
|---|---|---|
| `actions` | none | Action channels, as `CohortFeature` entries. They may sit in another stream than `features`, but must share its source rows and relative times, or the cohort is unavailable. Without them, `action_divergence` is unavailable: `cohort declares no action features`. |
| `min_peer_episodes` | 5 | The fewest episodes with a finite feature row for peer comparison and `cohort_outliers` distances. Below it, `peer_comparison` is unavailable with the count in its reason. A value set above the listed episodes is rejected. |
| `divergence_rows` | 256 | The most rows, evenly strided, each episode contributes to action divergence. |
| `divergence_neighbors` | 5 | The nearest peer rows each row's action is compared with. |

`divergence_neighbors` and the 95th-percentile window are uncalibrated candidates. A cohort whose episodes declare no task cannot be checked for a task mismatch. A measure that cannot run gives a reason in place of its value, never 0. The results are report-only: an unusual episode, such as one that reaches an alternate goal, is something to inspect, not a defect, and its decision, the score and readiness do not change.

The cohort below covers five episodes of `lerobot/svla_so101_pickplace` (revision `f641879e`), graded from a folder named `svla_so101_pickplace`. Its adapter puts joints 0-4 and the gripper in separate streams, so it compares the joints alone. Each `lower`/`upper` is the channel's minimum and maximum in the dataset's `meta/stats.json`, and each `unit` must equal the unit the channel's binding validates for `cohort`, since the dataset declares none.

```yaml
diagnostics:
  cohorts:
    - id: pickplace
      episode_ids:
        - svla_so101_pickplace::episode_000000
        - svla_so101_pickplace::episode_000001
        - svla_so101_pickplace::episode_000002
        - svla_so101_pickplace::episode_000003
        - svla_so101_pickplace::episode_000004
      robot_configuration: SO-101 follower
      task: pink lego brick into the transparent box
      evidence: one dataset revision, one task
      similarity_rmse: 0.02
      features:
        - {channel: {feature: observation.state, index: 0}, unit: percent, lower: -92.65, upper: 88.10}
        # ... indices 1-4
      actions:
        - {channel: {feature: action, index: 0}, unit: percent, lower: -93.46, upper: 88.01}
        # ... indices 1-4
```

This is a purpose-built cohort runner; general third-party dataset-metric plugin execution is not introduced. The legacy `behavioral_diversity` requirement is not silently interpreted as satisfied by descriptive cohort statistics. There is no universal sufficient-diversity threshold.

## Review and validation evidence

A vision result embeds one preview: its blurriest sampled frame, as a WebP image at most `preview_size` pixels on its longest side, in that frame's `thumbnail_webp_base64`. `measurements.preview_row` names the frame; set `preview_frames: 0` for no image. Any other frame is found by opening the result's `subject.source_path` at its `presentation_time_s` from `evidence.frames`. HTML shows the preview with its row and presentation time, and shows a bounded expected/observed command-response plot with source references. These are inspection aids, not interactive synchronized playback.

JSON/YAML retain the complete identified diagnostic report. HTML contains expandable evidence; terminal output summarizes states; `inspect` prints the selected diagnostic records. Comparison includes diagnostic differences and rejects changed/missing plan or implementation identities.

```bash
kalanos diagnostics summarize-study labelled-outcomes.json > study-draft.json
```

Input is a JSON array with `episode_id`, `session_id`, `split` (`tuning` or `validation`), `truth` (`valid` or `fault`), `decision`, an external `evidence` reference, and optional `real_fault`. Duplicate episode IDs and shared tuning / validation sessions are rejected. The summary counts held-out outcomes, treating only actual blocking decisions as detected blocking faults. It is always a draft and cannot authorize blocking. Human review must establish labels, independence, operating scope and final implementation/configuration identities.
