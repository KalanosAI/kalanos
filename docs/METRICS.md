# Metrics

The catalogue. This file is the source of truth for what Kalanos computes; `policy.yaml` holds the thresholds and weights that grade it.

The registered metric catalogue below includes implemented core metrics and older design proposals. The explicit **0.7.0 diagnostic plan** now supplies stream-pair timing, command response, sampled vision, dimensionless motion, training-window and cohort execution. Its definitions, prerequisites and policy behavior are authoritative in [DIAGNOSTICS.md](DIAGNOSTICS.md). Proposed thresholds and formulas in the historical tables do not configure that runner. FK/Jacobian and learned transition checks remain unimplemented.

Thresholds marked *to define* are undecided. They must be settled against real recordings rather than filled in with a plausible number: once written down, an invented threshold is indistinguishable from a decided one, and it will be implemented as though it were one.

A threshold marked *candidate* is a proposed value under validation. It may ship in `default.yaml` as the working default, provided the entry there carries a comment marking it unconfirmed; it is not decided until it has been confirmed against recordings. The marker exists so a value being tried out is never mistaken for one that was settled.

## Rules

- A metric declares its requirements and the registry filters. **Unmet requirements produce `not_applicable` with a reason.** Never a raise, never a zero. "This signal is bad" and "this metric could not run here" are different facts and stay different all the way to the report.
- Every result carries `value`, `unit`, `status` and `evidence`: whatever a reader needs to check the claim, such as sample counts, the window where it happened, or a fitted slope.
- `status` is one of `good` / `warning` / `critical` / `report_only` / `not_applicable`.
- Thresholds live in `policy.yaml`, keyed by taxonomy type. Never in code.
- Severity is assigned by scoring, from the policy. A metric returns a measurement.
- Metrics read the canonical seconds `loading` produced. No metric parses timestamps.
- **Rate-based metrics require regular sampling.** A series indexed by event rather than by a steady clock has no meaningful sampling rate, so any rate reported for it would be invented.
- **A metric that would mislead under some condition must detect that condition and return `not_applicable`**, rather than returning a number that happens to be large.

## Levels

| Level | Context |
|---|---|
| `CHANNEL` | one scalar series |
| `STREAM` | one taxonomy-typed signal, which may have several channels |
| `EPISODE` | one recording, including comparisons between its streams |
| `DATASET` | the analysed path |

## Families

A family names the question a metric asks. The taxonomy type already names the signal it reads, so a family named after the signal would say it twice, and a jerk metric applied to a commanded trajectory rather than a measured one would have nowhere to live.

| Family | Asks |
|---|---|
| `timing` | did the clock behave |
| `integrity` | is the signal itself sound |
| `motion` | is the motion physically plausible |
| `consistency` | do signals that should agree, agree |
| `vision` | are the frames usable |
| `coverage` | is the dataset varied enough |
| `calibration` | is what is needed to interpret the data present |
| `annotation` | are the labels sound |
| `schema` | did Kalanos understand the file |

Families are the weight keys in `policy.yaml`, and weights renormalise over the families a recording produced. A dataset with no cameras loses nothing for having no vision metrics.

Note the `coverage` **family** above asks about dataset variety. It is unrelated to the **graded fraction** described under Scoring, which measures how much of a recording was actually graded. The two share a word only.

---

## timing

From the clock alone. Broken timing invalidates everything computed downstream: a model learns that when the robot saw X it did Y from pairs that never co-occurred.

| Metric | Level | Requires | Unit | Definition | Threshold |
|---|---|---|---|---|---|
| `effective_hz` | STREAM | regular sampling + producer capture evidence | Hz | Capture samples per second, from the median gap between timestamps. Median so one long gap cannot move it. Evidence carries the rate it was graded against as `target`. | *candidate: within 10% of nominal good, 25% bad*; ungraded where the policy declares no nominal rate |
| `dt_jitter_ms` | STREAM | regular sampling + producer capture evidence | ms | Standard deviation of adjacent capture-time gaps. | *candidate: good < 5 ms at 100 Hz*; one-sided (no bad bound), so it stays report-only |
| `drop_rate` | STREAM | regular sampling + producer capture evidence | fraction | Missing-sample estimate against the observed cadence; expected count is duration ÷ median gap + 1. | good < 1%, bad > 5% |
| `sample_gaps` | STREAM | known units, five samples, a steady or declared rate | of review limit | Missing samples on the recorded timeline, on any clock, as a ratio to the nearest limit for review: 0 without a gap, 1 at a limit. Evidence carries the timestamp field, the observed, missing and expected counts, the first 100 gaps by time with their start, end, length and the times of the missing samples, the worst 10 s window, and up to 5 streams on the same clock that kept recording during the longest gap | *candidate:* any missing sample warns, 1 or more is critical · requests review |
| `monotonic_violations` | STREAM | | count | Adjacent steps whose timestamp is equal to (repeated) or below (backwards) the previous valid one, in source row order. A run of k equal timestamps counts k − 1. A clock that goes backwards means a reordered or merged log; one that repeats usually means a dropped simulation step. Evidence carries the fraction of steps, the repeated and backwards counts, the first offending sample and `sample_indices`, the offending row positions within the episode, at most 100. When a step goes backwards and the time units are known, `first_backwards` gives its row, the times before and after it, its size, and as `recorder_log_regular` whether the recorder's own log times stayed steady and never stepped back, `null` when there are none apart from the stream's | good = 0.5, bad = 1: the count is a whole number, so any repeated or backwards step is critical · requests review |

**Clock provenance.** `effective_hz`, `dt_jitter_ms` and `drop_rate` require `ClockInfo.origin=capture` and `origin_evidence=producer`. Unknown, inferred, generated, receive, publish, log, presentation and simulation clocks cannot certify acquisition timing. An evenly spaced producer-declared capture clock is measurable; uniformity alone is no longer used to veto it. LeRobot's match to `frame_index / fps` is explicitly inferred generation, including when indices are skipped or reordered; HDF5's adapter-created grid is known generation, and an existing damaged time column is preserved rather than repaired. MCAP uses a complete header time column with unknown origin where one exists, otherwise a distinguishable nonzero publish-time column, otherwise log time, never mixing these fields row by row; a header time column certifies capture time only for `sensor_msgs/Image`, `CompressedImage` and `PointCloud2`, and for a `JointState` topic whose `name` list is the same in every message, non-empty, and without a repeated or blank name, and other header-timed topics keep origin `unknown`, as does a protobuf or JSON topic timed by its messages' own timestamp. A `trajectory_msgs/msg/JointTrajectory` point is timed at its message's chosen time plus its `time_from_start`, and a later message drops the earlier plan's points from its own start. A camera stream backed by LeRobot metadata retains that metadata clock — decoded media PTS are not inspected.

| Recorded-axis metric | Meaning | Decision behavior |
| --- | --- | --- |
| `recorded_hz` | Reciprocal of the mean adjacent interval, over those within 30% of the median. Evidence carries the rate it was graded against as `target` | Graded against the declared rate, *candidate:* within 1% good, 3% or more critical · requests review; ungraded where none is declared, not applicable to an HDF5 time column that steps by 1 or would match the declared rate in another unit |
| `recorded_dt_spread_ms` | Sample standard deviation of recorded intervals | Report-only by default; not sensor jitter |
| `recorded_drop_estimate` | Estimated holes relative to recorded median cadence | Report-only by default; not verified sensor frame loss |

Recorded cadence requires a regular, strictly increasing axis with known units and no invalid timestamps. Spread needs five valid samples. `monotonic_violations` remains independent of clock origin and regularity. It counts adjacent repeated/backwards steps in source order and includes source row addresses. Null/NaN/Inf values break adjacency; they are never removed and bridged. Native integer ticks are subtracted before conversion to seconds, preserving small intervals at large epochs. These results establish neither cross-stream alignment nor calibration approval. A reordered third-party stream needs a source-row index map before any of these checks can run; without one they abstain.

`sample_gaps` counts missing samples against the stream's median interval, and requests review at any of these limits, each with a 2% tolerance for rounded timestamps:

- 3 or more samples missing in a row that together cover at least 100 ms;
- a gap of 1 s or longer;
- at least 3 samples, and 5% of those expected, missing within any 10 s, or within the whole recording when it is shorter.

A smaller loss is a warning. The limits are candidates: 5% is the bad bound `drop_rate` uses, a convention rather than a measured value. Samples that a stall only delays are not missing: they arrive right after it, less than a quarter of the median interval apart. A slower burst reads as missing samples, since its timestamps are the same as those of a loss followed by a faster rate. On a topic of about 1 Hz, one message half a second late already reaches the 1 s limit. A stream needs a known rate: at least 80% of its intervals within 30% of the median, or a rate the dataset declares that is within 30% of the measured one. With a declared rate, strong timestamp jitter can read as loss. Without a known rate, `sample_gaps` is not applicable, with the reason, and the episode can still pass. It is also not applicable to a `JointTrajectory` topic whose messages hold several points, since those timestamps are when the points are due, or to an HDF5 file whose guessed time unit `recorded_hz` rejects, so samples missing there raise no finding. Without a declared rate, an HDF5 row index is read as milliseconds, so its times are not seconds. The declared rate never replaces the median interval, so a stream recorded steadily at half its declared rate has no gap; `recorded_hz` reports it. `recording_during_longest_gap` is `null` when the stream's clock is not known to be shared with another stream's.

`recorded_hz` compares the recorded rate with the one the dataset declares, on any clock. It averages the intervals close to the median, since the median of timestamps rounded to 1 ms is itself rounded: 33 ms at 30 Hz. A difference above 1% is a warning, and 3% or more requests review. Both bounds are candidates. A mismatch doesn't say whether samples were lost, the device ran slower or the declared rate is wrong. An HDF5 time dataset doesn't name its unit, which is guessed from the size of the steps. The metric is not applicable there when the steps are 1, which can be a row number, or when another unit would match the declared rate to within 3%, unless the rates already agree to within 1%. Without a declared rate, as in every MCAP bag, the metric is ungraded. In a recording without one, evenly spread loss of about 1 sample in 3 to 1 in 5 makes the intervals unsteady and leaves `sample_gaps` not applicable.

When several streams of an episode share one timeline (the same clock `domain` and `source_field`, and the same timestamps) and measure the same violations, gaps or rate with the same severity and consequence, the report carries one finding for them, on the first such stream, with the others listed in its evidence under `shared_by`.

Reports carry `clock_info` and `source_order` for every stream, including metadata-only runs, so the origin, its evidence, the source field, native unit/dtype and any conversions are visible even where nothing was graded. A shared numeric epoch between two streams does not by itself establish clock synchronization.

---

## integrity

Universal. Computed for every numeric channel whether or not its type was identified, which is why nothing here gates on taxonomy. A mystery column that is flatlined still produces a diagnostic; automatic exclusion requires the appropriate authority.

| Metric | Level | Unit | Definition | Threshold |
|---|---|---|---|---|
| `missing_pct` | CHANNEL | % | Share of null or NaN values. Boolean-dtype channels count toward this check as well as numeric ones; Boolean data stays outside SNR regardless. | *candidate: good < 0.5%, bad > 5%* |
| `flatline_pct` | CHANNEL | % | Percentage of finite adjacent pairs that do not change. This alone does not establish a stuck sensor. Evidence carries source-row intervals and the longest run. | *candidate: good < 50%, bad > 90%* (revised against real 50 Hz teleoperation, where joints hold still for 20–45% of an episode; a stuck sensor is unchanged for nearly all of it). A channel that **never changes at all** in an episode grades as a **warning** at the middle of the band, never critical: it is an unused joint or a disconnected sensor, which the data cannot tell apart, and it does not show the episode is worse than the others (on `lerobot/berkeley_fanuc_manipulation` a state dimension constant in 158 of 415 episodes capped the dataset at D). A channel that moves and then **freezes partway** is the stuck sensor, and stays critical; reward signals exempt (they flatline legitimately until success), and action commands exempt (not sensors: a pause, an idle arm or an unused action dimension holds a command still legitimately — on real LeRobot datasets action channels hit this band in nearly every episode of five datasets out of six) |
| `spike_pct` | CHANNEL | % | Percentage of samples beyond 6σ of a local window. The window's spread is at least the channel's quantisation step, the smallest nonzero change between consecutive samples in the episode, so a one- or two-count flicker on a still channel is not a spike. On a still channel, a sample has to move more than 6 steps from its window to count as one. A window whose samples are all equal is scored against that floor, so it counts toward the percentage's denominator. Evidence names the floor as `spread_floor`. | *candidate: good < 0.1%, bad > 2%* (default and joint velocity); frame rewards exempt (a computed reward steps up and down as the task progresses, which reads as spikes) |
| `drift` | CHANNEL | unit/min | Slow trend where the signal should be stationary. Evidence carries the fitted slope and r². | motor and joint temperature: Δ < 15 °C over an episode; other types graded only where the policy marks the signal stationary |
| `snr_db` | CHANNEL | dB | Signal against the high-frequency noise floor: the variance of a 5-sample moving average against what it removes. **Not applicable below about 45 Hz**, where 5 samples span more than 0.1 s and smooth away real motion, which would then read as noise (on real 5-15 Hz LeRobot datasets the ratio tracked the sampling rate rather than the robot). At 50 Hz and above the window is unchanged. Not applicable on a channel that holds one constant value, which `flatline_pct` measures. | *candidate:* joint velocity good > 20 / bad < 10 dB; joint acceleration good > 12 / bad < 6 dB; other types good > 30 / bad < 15 dB |
| `rotation_snr_db` | STREAM | dB | Signal against noise for a unit-quaternion orientation, measured on the angle between rotations: the mean squared angle of the 5-sample smoothed rotation from its mean, against the mean squared angle between each sample and its smoothed rotation. The same 45 Hz limit as `snr_db`, and not applicable when the four components do not have unit length. | *candidate: good > 30 / bad < 15 dB* |
| `dead_taxel_pct` | STREAM | % | Share of a tactile array's cells that never respond. | good < 2%, *candidate bad > 10%* |
| `hysteresis` | STREAM | fraction | Difference between a tactile cell's loading and unloading response. | good < 5%, *candidate bad > 20%* |

`drift` is not graded by default. A rising temperature is a fault on a servo and expected behaviour on a heating element, and only the policy knows which. Grading it unconditionally produces warnings users learn to ignore. It ships `report_only` in `default.yaml`, so it is excluded from the graded fraction rather than counted as an ungraded gap. Grading it for a signal the policy marks stationary needs per-taxonomy report-only support, which is tracked separately.

The window `spike_pct` takes its 6σ over is *to define*: the threshold is settled but the window is not, and choosing one silently would make a free parameter look like a decision.

The shipped metric carries the window it actually used in `evidence`, as `window_samples`, so the undecided parameter stays visible in every report rather than buried in code.

**Switch channels.** A channel that takes exactly two values over an episode — a gripper open/close command, a done flag, a contact bit — is a switch, not a sampled signal. Holding one value for most of the episode is the switch doing its job, so `flatline_pct`, `spike_pct` and `snr_db` return `not_applicable` for it, with the reason in `evidence`. A channel stuck on a *single* value is still measured, since that can be a dead sensor, and a switch with a glitch on it (a third value) is measured again.

**Static transforms.** An MCAP topic is static when the last part of its name is `tf_static`, as in `/tf_static` or `/a200_0812/tf_static`, whatever its message type. Each transform on it holds until a later message replaces it, so neither the order of its timestamps nor its repeated values describe motion: `monotonic_violations` and `flatline_pct` return `not_applicable`, with the reason in `evidence`. The other checks still run, so a static transform holding NaN is still flagged by `missing_pct`.

**Quaternion orientation.** A stream with exactly one channel each whose name ends in `qx`, `qy`, `qz` and `qw` (split on `.`, `_` or a space) holds a unit quaternion. Its components are not graded for noise one by one: near the identity rotation qw = cos(θ/2) barely moves, so its smoothed spread is small next to its residual and it reads as noise while the rotation is clean. `snr_db` returns `not_applicable` on the four channels, and `rotation_snr_db` grades the rotation instead. It measures the angle between two rotations as `2·acos(|⟨q₁, q₂⟩|)`, which reads q and −q as the same rotation, and smooths by the sign-aligned, renormalised mean, which differs from the optimal average quaternion by a negligible amount at these spreads ([Markley et al. 2007](https://doi.org/10.2514/1.28949)). [Huynh (2009)](https://doi.org/10.1007/s10851-009-0161-2) compares this and other rotation distances. A quaternion whose channels are not named this way, such as an unnamed 4-wide orientation feature, stays per-component.

**Wrapped angles.** A channel a profile binds as `angle` wraps by one period at its bound, a jump that `snr_db` would read as noise, `drift` as a trend and `velocity_spike_pct` as a spike. `snr_db`, `spike_pct`, `drift`, `flatline_pct`, `velocity_spike_pct` and `log_dimensionless_jerk` unwrap it first, by 2π for `rad`, 360 for `deg` and 2000π for `mrad`, reading any step of more than half a period between consecutive finite samples as a wrap. Their evidence names the `angle_period` and the `n_unwrapped_steps` corrected. An `angle` channel with no unit, or with another unit, is not applicable to them, with the reason naming the unit. `mean_jerk_norm`, `max_abs_jerk` and `still_drift` unwrap each `angle` channel of the stream the same way, list its `n_unwrapped_steps_by_channel`, and leave out one whose unit has no known period, under `skipped_angle_channels`. `limit_proximity_pct`, the action steps the vision and continuity checks read, and the near-duplicate distance read an `angle` channel as recorded: a joint that turns past its bound has no limit to be near, and the action steps read a wrap as a single step nearly one period long. Inference never binds a channel as `angle`, so only a profile or mapping does.

**Noise-floor reference.** In addition to the switch-channel exemption above, `snr_db` excludes known reward, annotation and metadata signals and channels declared binary or discrete; its evidence retains the component signal and residual standard deviations, the smoothing window, and the valid and invalid sample counts. A channel's `ChannelBinding.noise_floor` can supply a residual standard-deviation reference in the channel's native scale, validated against the current binding's identity, quantity, unit and sample rate (see [noise reference evidence](PROFILES.md#noise-reference-evidence) for the binding shape and validation requirements). Within a validated reference, the result stays report-only with no SNR penalty: a quiet robot hold does not read as a noise fault when its measured residual sits inside the verified reference, while a trace with real corruption keeps its residual evidence visible — a within-reference result is not proof of sensor health, and other checks keep their own findings. Without a usable reference the ratio stays diagnostic; above the reference, a critical result stays at review until an accepted calibration manifest matches the detector, thresholds, binding and operating scope (see *Calibration* in [docs/DECISIONS.md](DECISIONS.md)) — a matching manifest alone cannot promote an unassessed ratio to a statistical block.

### Duplicate episodes

After every episode is graded, the numeric payloads of every pair of episodes are compared, so a dataset assembled from several sources is checked for holding the same episode twice. A copy carries its state and action data over, while a re-run of the same task never repeats them, which camera footage alone cannot tell apart: a re-encoded copy no longer hashes like its original, and a fixed camera over an unchanged scene makes different episodes look alike. The pass reads the payloads the channel metrics already fetched and decodes no video. Its rules are candidates, not calibrated:

- **Exact.** An episode is flagged `integrity.duplicate_episode` when every numeric stream it holds has the same channels, row count and SHA-256 over its values cast to float64 as another episode's. The finding is critical and requests review under every scope, since equal payloads are direct evidence of a copy.
- **Near.** An episode is flagged `integrity.near_duplicate_episode` when, at the same streams and channels, its trajectories lie within a normalized RMSE of 0.02 of another episode's, and its streams' row counts differ by at most 10%. Each channel is resampled to 32 points over its relative row position, scaled by its standard deviation over every row of the compared episodes, and the RMSE is taken over every point and channel. Since that standard deviation is pooled over the dataset, the same two episodes can measure a different distance in another dataset. The finding is a `report_only` warning.

An episode whose every channel is constant takes no part, since two such episodes pair whatever they recorded. Index columns (LeRobot's `index`, `frame_index`, `episode_index`, `task_index` and `timestamp`) are not channels, so a copy's payload is free of the indices that differ between copies; an adapter that exposes a per-episode index or absolute time as a channel breaks both rules for its data. Camera footage takes no part in the comparison, so a copy whose video was re-encoded is still found, and two recordings of one scripted motion under the same label are exact duplicates whatever their footage shows; which episodes also repeat a camera's footage exactly (`vision.repeated_footage_vs_camera`) is in `Report.cameras[].repeated_footage`. `Report.duplicates` holds each exact group and each near pair with its distance, naming episodes by their index in `Report.episodes`; whether a pair's footage also repeats is read from `Report.cameras[].repeated_footage`. Episodes that hash identically form a group, stored once, and every exact pair is against the group's first episode, so k copies give k - 1 exact pairs rather than one for every two of them. A near pair joins the first episodes of two groups (a lone episode is a group of one), and stands for every copy in either group. Every copy still carries both findings, and neither names a partner, since `Report.duplicates` holds the pairs: an exact finding's evidence states what was compared, `compared: numeric payloads, task instructions and labels` and `footage: not compared`, and a near finding gives the limit and the distance to its nearest partner in `max_nrmse` and `nearest_nrmse`. A finding's value counts every episode it duplicates, the copies a partner stands for included, and only a near finding gives a distance, since an exact partner is always 0 apart. The near tier needs numpy (the `numeric` or `video` extra); without it only exact duplicates are found.

**Labels and task instructions.** Both tiers compare only episodes recorded under the same non-blank task instructions and holding the same labels. A label is a string field that holds one value across an episode, such as `comm_target` in a dataset of scripted motions recorded once per target colour; an adapter reads it from the episode's data, never from metadata attributes. A label value tells episodes apart only when two or more episodes hold it. A value only one episode holds, such as a per-episode id or uuid, reads as no value, so copies given new ids are still found. A field that several episodes share for another reason, such as a session or operator name, does split copies recorded under different values of it. Task instructions are compared after trimming surrounding spaces, each counted once. A near pair left out because its episodes differ in instructions or labels gets no finding, and `Report.near_duplicates.pairs_across_labels` counts these pairs. Episodes whose payloads are identical under different labels or instructions are repeats of one scripted motion: none carries a finding for it, and the dataset gets one `identical_motion_across_labels` entry in `Report.dataset_warnings`, which names the streams and counts the largest such group's episodes per label, up to 10 labels, each value on one line and shortened to 80 characters, and says camera footage was not compared. With several groups it also gives their number and their episodes in total. The report has no field for labels: they reach it only as the values quoted in this warning. `dorianatschool/color_classification_observer` at `6f50efc3`, 1,000 episodes of one motion labelled blue, green or red, reads `1,000 episodes share identical action and observation.state sequences: 352 blue, 326 green, 322 red. Camera footage was not compared.`, and its exact groups are the 352, 326 and 322 episodes of each colour.

`Report.duplicates` stores each near pair once, under its earlier episode, as the partner's index and the distance to 4 significant digits, and lists every near pair up to 1.5 million. Past that, it keeps a near pair only when it is among the 5 nearest of either episode, so the list stops growing with the square of the episode count, and `Report.near_duplicates.pairs_listed` falls short of `pairs_near`. On `lerobot/usc_cloth_sim` below, its 487,458 near pairs take 6.2 MB, about 13 bytes a pair, so the limit holds about 20 MB.

**Saturation.** When more than half the pairs compared are near, and there are more near pairs than episodes compared, the near tier is saturated: the limit does not separate copies from re-runs in that dataset. The second condition keeps a dataset of two or three episodes holding one copy from qualifying. Episodes and pairs are counted among the first episodes of each exact group, which are what the near search compares. A pair counts only when both share task instructions and labels, and the comparison with near pairs counts only the episodes that share them with another. A saturated dataset gets no near finding, and `Report.near_duplicates` says so once, with the pair counts and the median distance from each episode to its nearest partner. It gets one `near_duplicates_saturated` entry in `Report.dataset_warnings` in their place, stating how many episodes have a near-identical partner and the share of compared pairs that are near, which `kalanos inspect` and the HTML report show. For that dataset, treat the near tier as uninformative: the exact tier still applies, and the near pairs in `Report.duplicates` show which episodes lie closest. `lerobot/usc_cloth_sim` at `6c4fb6acf8a6db8c4d0692b318023272c4967b5f`, retrieved 2026-10-22 and graded through `kalanos grade`, is saturated: of 497,503 pairs among 998 compared episodes, 487,458 (98.0%) are near, and the median nearest distance is 0.0000058. Its report still lists all 487,458 near pairs, and none of its 1,000 near findings.

Measured on five LeRobot datasets retrieved 2026-10-13: `lerobot/pusht` at `7628202a2180972f291ba1bc6723834921e72c19`, `lerobot/cmu_stretch` at `d84574233973ea9a292babd008256d2290a3f96e`, `lerobot/aloha_static_towel` at `13ad96f5ed0e219e48c72471626a2e3d0eb5aeff`, `lerobot/aloha_sim_transfer_cube_human` at `6a43d500f101255823a9d2b9dc244eeb01a2cd31` and `lerobot/berkeley_autolab_ur5` at `c4e26a697fc4c04776b0558f83e563d14be0109f`. Every non-index numeric column was read from the dataset's parquet and fingerprinted as one stream; on the first four datasets, a check through `kalanos grade` gave the same clean-pair minimum and median to five decimals. For 10 evenly spaced episodes per dataset, four copies were measured against their original: exact, re-saved as float32, Gaussian noise at 1% of each channel's standard deviation (seed 42), and the first 1% of rows trimmed.

| dataset | episodes | clean pairs | clean min / 1st pct / median | float32 copy, max | 1% noise copy, max | 1% trimmed copy, max |
|---|---|---|---|---|---|---|
| pusht | 206 | 21,115 | 0.273 / 0.573 / 1.086 | 0 | 0.0077 | 0.066 |
| cmu_stretch | 135 | 9,045 | 0.068 / 0.113 / 0.474 | 0 | 0.0069 | 0.105 |
| aloha_static_towel | 50 | 1,225 | 0.543 / 0.612 / 0.964 | 0 | 0.0084 | 0.367 |
| aloha_sim_transfer_cube_human | 50 | 1,225 | 0.406 / 0.486 / 0.914 | 0 | 0.0088 | 0.077 |
| berkeley_autolab_ur5 | 1,000 | 499,500 | 0.267 / 0.544 / 1.151 | 0 | 0.0085 | 0.257 |

Every exact copy hashed equal, and no two clean episodes of any dataset did. All five datasets store their values as float32, so a float32 copy hashed equal too. The near limit is twice the largest noise distance, 0.0088, rounded up to 0.02; no clean pair of any dataset lies within it, the closest (cmu_stretch episodes 90 and 101) at 0.068. Episodes that look alike on camera stay apart: aloha_sim_transfer_cube_human 8 and 10 at 0.455, cmu_stretch 9 and 79 at 0.131. Resampled points are kept as float32 less each channel's mean, so a small motion around a large offset is not rounded away; an exact copy is still found by its hash. From 10,000 episodes the near search projects every trajectory on its 8 main directions and compares only the episodes close on all of them; a projection never lengthens a distance, so it finds the same pairs as comparing every pair. On synthetic joint motions with 50 planted copies it confirmed only those 50 pairs and took 4.1 s at 100,000 episodes. Data with no main directions defeats the projections, and every pair is compared: on random 28-channel vectors the pass took 34 s at 100,000 episodes. Either way it holds about 7 KB per episode of 28 channels until it runs, growing with the channel count (4 KB at 14 channels, 12 KB at 56).

**Known limit.** A copy trimmed or shifted in time resamples onto different points, so it is found by neither rule: trimming 1% of rows moved copies 0.066 to 0.367 away, inside the clean range. The fingerprints live only for the run, so a report loaded from disk cannot be checked again.

---

### Motion variation

`Report.motion_variation` says how much episodes' trajectories differ from each other. Its `value` is the root mean square, over every pair of episodes, of the normalized RMSE the near tier measures, from the same resampled and scaled trajectories, so it reads no payload twice and decodes no video. It is computed from the per-point variance across episodes, so no pair is compared and it costs one pass over the trajectories at any episode count. Two episodes that move the same way read 0 apart, and a value grows as their motions part.

It covers one group of episodes, the largest that holds the same numeric streams and channels and could be resampled (every value finite, at least 2 rows), and `episodes` says how many. Of two groups of equal size, the one met first in episode order is covered. Exact copies are included, since each is an episode a policy trains on, so a dataset of identical episodes reads 0. Episodes whose every channel is constant take no part, as in the duplicate check.

The value follows trajectories, not scenes: episodes in one scene with varied motions read high, and episodes in several rooms that repeat one motion read low. It compares episodes within one dataset. Each channel is scaled by its spread over the covered episodes, so two datasets' values are not comparable. It is descriptive: no score, grade or threshold reads it. It is unavailable, with `value` null and the reason in `reason`, when numpy is missing (`episodes` is then 0) or fewer than two episodes are comparable.

## motion

Whether the recorded motion is physically plausible. These need the taxonomy: jerk is normalised by the motion's own scale so that two robots can be compared, and 90% of maximum only means something once a value is known to be a joint velocity.

| Metric | Level | Requires | Unit | Definition | Threshold |
|---|---|---|---|---|---|
| `mean_jerk_norm`, `max_abs_jerk` | STREAM | `proprio.joint_position` | normalised | Jerk is the third derivative of position: squared, averaged, and normalised by the motion's own scale. A joint with a NaN or infinite sample is left out and listed in the evidence. | **report-only** until dimensionless — see below; *candidate band kept on file: good < 0.1, bad > 0.5* |
| `velocity_spike_pct` | CHANNEL | `proprio.joint_position` | % | Share of step-to-step position changes more than 6σ from the channel's own mean change: a jump no smooth motion makes, such as an encoder slip or a re-homed joint. Needs at least 40 samples, since one jump among fewer changes cannot reach 6σ. Evidence carries the source rows. | **report-only**; no band decided, waits on the detector benchmark's benign rate |
| `log_dimensionless_jerk` | CHANNEL | `proprio.joint_position` | dimensionless | −ln(T⁵·∫jerk²dt / range²) over the whole channel. It does not change with playback speed or amplitude, and higher is smoother. Not applicable on a channel with nulls or one that never moves. Same estimator as the diagnostic `position_dimensionless_jerk_v1`, without its segmentation. | **report-only**; no band decided |
| `action_chatter` | STREAM | `proprio.joint_velocity` | normalised | Average step-to-step change in velocity, normalised by its spread. A joint with a NaN or infinite sample is left out and listed in the evidence. | *to define* |
| `vel_saturation_pct` | CHANNEL | `proprio.joint_velocity` + declared max | % | How often a joint ran above 90% of maximum velocity. A saturated joint clips, so the recording shows something other than what was commanded. | good < 1%; shipped metric measures against the channel's own observed maximum and stays report-only until a declared limit is supplied |
| `limit_proximity_pct` | CHANNEL | `proprio.joint_position` + declared limits | % | Percentage of time a joint spent above 95% of its allowed range. | range adherence 99.8%; shipped metric measures against the channel's own observed range and stays report-only until declared limits are supplied |
| `still_drift` | STREAM | `proprio.joint_position` | unit | How far joint readings wander when the recording ends with the robot holding still. Skipped automatically when it does not end static, because motion is not drift. | *to define* |
| `hf_vibration_ratio` | CHANNEL | `proprio.joint_torque` | fraction | Share of the torque signal's spectral energy above 20 Hz. Deliberate motion lives below about 5 Hz; spectral energy above that is mechanical. | **report-only**; *candidate: good < 0.1, bad > 0.3* |
| `p99_torque`, `max_torque`, `mean_torque` | CHANNEL | `proprio.joint_torque` | N·m | 99th percentile, peak and mean of absolute torque. | **report-only, always.** What counts as high depends entirely on the robot and the task |
| `energy_proxy` | EPISODE | torque + velocity | J (robot units) | Sum of \|torque × velocity\| over time, roughly the mechanical work done. Two runs of one task should land close; an outlier used the robot differently. | report-only |
| `idle_lead_s` | EPISODE | `proprio.joint_position` | s | How long every joint-position stream sits still from the start of the time they all cover, before the first motion. 0 when the recording moves from its start. Evidence carries the stretch as `window_s`. | report-only, no band |
| `longest_mid_pause_s` | EPISODE | `proprio.joint_position` | s | The longest still stretch, shared by every joint-position stream, that touches neither end of the recording. 0 when there is none. Evidence carries it as `window_s`, and the number of such pauses as `n_pauses`. | report-only, no band |
| `idle_tail_s` | EPISODE | `proprio.joint_position` | s | How long every joint-position stream sits still after the last motion, up to the end of the time they all cover. 0 when the recording moves up to its end. Evidence carries the stretch as `window_s`. | report-only, no band |
| `suggested_inspection_range_s` | EPISODE | `proprio.joint_position` | s | The length of the range from the end of the idle lead-in to the start of the idle tail, where the task happens. Evidence carries the range as `window_s`. **Not applicable** when the lead-in and the tail meet. | report-only, no band |
| `end_motion_ratio` | EPISODE | `proprio.joint_position` | ratio | For each joint-position stream, the median relative speed over the last 0.5 s divided by the median over its moving steps; the highest across streams. Near 1, the recording ends at its usual moving speed; near 0, it ends still. Evidence carries the end window as `window_s` and the stream as `stream`. **Not applicable** when the last 0.5 s holds no known step. | report-only, no band |
| `robot_idle_s` | EPISODE | `proprio.joint_position` | s | Total time every joint-position stream sits still at once. Evidence lists each stretch as `stretches_s`. Joints that never move read the whole time they cover. | report-only, no band |
| `arm_idle_s` | STREAM | `proprio.joint_position` | s | Total time one joint-position stream sits still. With one stream per arm, from a declared `device:` binding or a keyed adapter, it reads per arm; evidence carries the stream's `instance` and each stretch as `stretches_s`. | report-only, no band |
| `gripper_transitions` | EPISODE | `proprio.gripper_width` | count | Every open and every close, over all gripper channels. Evidence carries the count per gripper as `by_gripper` and each transition with its gripper, kind and `window_s` as `transitions`. A gripper that never moves reads 0. | report-only, no band |
| `gripper_transitions_per_s` | EPISODE | `proprio.gripper_width` | 1/s | `gripper_transitions` over the time the gripper streams cover. Evidence carries each gripper's own rate as `by_gripper`. | report-only, no band |
| `grasp_attempts` | EPISODE | `proprio.gripper_width` | count | Every close, over all gripper channels. Evidence carries the count per gripper as `by_gripper`, each close as `windows_s`, and the first as `window_s`. A partial close that never reaches the closed band is not an attempt. | report-only, no band |
| `regrasp_candidates` | EPISODE | `proprio.gripper_width` + `proprio.joint_position` | count | A close, a reopen and a close again on one gripper, with the arm at the same pose at both closes. Evidence carries the count per gripper as `by_gripper`, each candidate from the reopen's start to the reclose's end as `windows_s`, and the first as `window_s`. | report-only, no band |
| `suspected_empty_grasps` | EPISODE | `proprio.gripper_width` + declared limits + a contact or load signal | count | Closes that settle at the calibrated closed position with no contact or load signal rising. Evidence carries the count per gripper as `by_gripper`, each suspected close as `windows_s`, the first as `window_s`, and the grippers left out with their reason as `skipped`. | report-only, no band |
| `pick_place_stages` | EPISODE | `proprio.gripper_width`, with `action.gripper_command`, a contact signal or `proprio.ee_pose` where recorded | count | How many of the four stages of a tabletop pick and place the recording shows completed. Evidence carries each stage as `stages`, the last completed one as `last_completed`, and when progress stopped as `stopped_s`. **Not applicable** without a gripper channel, or with several. | report-only, no band |

### Jerk metrics are report-only

`mean_jerk_norm` and `max_abs_jerk` divide each channel by its own standard deviation before taking the third difference. That removes amplitude but not time: the result still carries units of 1/s³, so it grows with the cube of how fast the robot moves. A perfectly smooth joint following a sine at frequency *f* measures about √2·(2π*f*)³ — roughly 0.35 at 0.1 Hz, 44 at 0.5 Hz and 180 at 0.8 Hz — against a candidate *bad* bound of 0.5. Graded against that band, any ordinary manipulation motion scores 0.

The value also grows with the recording rate, because sensor noise is divided by the cube of the time step. In bag `11_0` of `Dongkkka/Task_000802_Pick_up_a_white_sanitary_pad_with_right_hand_MCAP` (revision `57eba2c`), `mean_jerk_norm` is 2,407,507 at the recorded 100 Hz, 308,403 with every second sample and 40,843 with every fourth, so compare it only between recordings with the same `median_dt_s` in the evidence.

So both metrics ship `report_only`: measured and shown in every report, not graded. The candidate band stays in `default.yaml` so the numbers are not lost. They return to grading once the measure is made dimensionless (normalised by the motion's duration as well as its amplitude, as log dimensionless jerk is) and a band is set against real recordings. `log_dimensionless_jerk` is that dimensionless measure, shipped as its own metric so these two keep their meaning. It is report-only for the same reason.

Any metric with a precondition should skip the way `still_drift` does, by detecting the condition itself instead of relying on the policy to exclude it.

### `hf_vibration_ratio` is report-only

The ratio divides a torque signal's spectral energy above 20 Hz by its total spectral energy. An arm that holds still has almost no low-frequency torque to divide by, so ordinary sensor noise reads as vibration. In `garmi_demo_021` of `danielkha/VLA_pick_and_place`, on the `measured_joint_states` effort channels, the moving left arm reads 0.00 to 0.01 and the still right arm 0.14 to 0.96, against a candidate *bad* bound of 0.3. Joint 1's torque above 20 Hz is larger on the moving arm: an RMS of 0.187 against 0.053.

So the ratio is measured and shown in every report without a grade. The candidate band stays in `default.yaml`.

### Idle metrics are an inspection aid

The seven idle metrics show where a recording's joints sit still. A still stretch can be an intentional hold, so none of them is a defect, and none grades, raises a finding or trims anything.

Stillness is relative to each channel's own motion, so a channel without a declared unit reads the same as a calibrated one:

- A step is still when every moving channel's speed is under 5% of that channel's 95th-percentile step speed. A channel whose 95th-percentile speed is 0 never moves and is left out.
- A still stretch is a run of still steps lasting 0.5 s or more.
- A step longer than twice the stream's median step, or missing a value at either end, is unknown: it breaks a stretch and counts as neither still nor moving.
- Angle channels are unwrapped first, as for the other motion metrics; one without a known wrap period is left out.
- The episode metrics intersect every joint-position stream's stretches over the time they all cover. Gripper streams are not read.

The 5% and 0.5 s are uncalibrated candidates: no recordings have been measured against them yet. What counts as a high `end_motion_ratio`, one that would suggest a truncated recording, is not decided either; the value is shown and nothing grades it.

A metric that can't run (no table payload, fewer than 3 samples, no channel to read, no known step, joints that never move, or, for the lead-in, tail and inspection range, a recording that starts or ends on an unknown step) is not applicable with its reason, never 0. `robot_idle_s` and `arm_idle_s` are the exception for joints that never move: still the whole time, they read the whole duration.


### Gripper metrics are an inspection aid

The five gripper metrics show how each gripper opens and closes. Moving the gripper, retrying a grasp and succeeding at the task are three separate things: a retry or an empty close is something to look at, and none of them grades, raises a finding or trims anything. Each channel of a `proprio.gripper_width` stream is one gripper, named by its channel, behind its stream's instance when it has one (`left:gripper`). `action.gripper_command` is not read.

How a gripper's motion is read:

- Each value is placed on the gripper's span: its declared `limits` when the binding has them, else the lowest and highest value it records.
- A gripper is closed at or below 25% of its span from the low end, and open at or above 50%. Between the two it keeps its last state, so a partial close (pre-shaping, or a release that only half opens) is no transition.
- The first sample in either band sets the state without counting. Entering the other band and holding it for 0.1 s is one transition, so a one-sample glitch is none. A missing value is skipped, and the state carries across it.
- Without declared limits, a gripper whose span is under 10 times its noise step never moves and reads 0. The noise step is the median of the non-zero steps smaller than half the span, so a gripper that reports only open or closed has none and moves.
- Two closes are at the same pose when every joint of the gripper's arm moved at most 10% of its own range over the recording between them. The arm is the joint-position stream with the gripper's instance, or the only joint-position stream. When one stream holds both arms' joints, the other arm's motion counts in that distance too.
- A close is suspected empty when the median value while it stays closed sits within 10% of the declared span from the lower limit, and no contact or load signal shows contact over that stretch.
- A contact or load signal is a `proprio.grasp_contact` flag, an `extero.taxel_pressure` or `proprio.ee_wrench` stream, or the gripper channels of a `proprio.joint_torque` or `proprio.motor_current` stream. A flag shows contact when it is true while closed. A numeric stream shows contact when the median of its magnitude while closed rises above its median over the open stretch before by more than 20% of its 5th-95th percentile range. Signals with the gripper's instance speak for it, else those with no instance.

Calibration comes from the `limits` on the gripper channel's binding, declared through a binding bundle, with the lower bound fully closed. A feature the dictionary does not type as one of the contact or load signals above is not read, so a dataset whose tactile sensor stays unmapped reads `suspected_empty_grasps` as not applicable.

Every threshold here (25%, 50%, 0.1 s, 10 noise steps, 10% for same pose, 10% for the closed position and 20% for the contact rise) is an uncalibrated candidate. A retry made with an open gripper, by moving the arm away and back before the only close, is not detected.

A metric that can't run is not applicable with its reason, never 0:

- `no gripper channel` when the recording has no `proprio.gripper_width` stream;
- the stream's reason when no gripper channel can be read (no table payload, fewer than 3 samples, every value missing);
- `the gripper streams cover no time` for the rate;
- `no arm pose for <gripper>` for `regrasp_candidates`, when a gripper closes twice or more and no arm stream can be matched to it;
- `no calibrated closed position` and `no contact or load signal` for `suspected_empty_grasps`. When only some grippers lack one, the others are read and `skipped` names those left out.

### `pick_place_stages` reads recorded signals alone

The metric follows one versioned profile, `tabletop_pick_place` version 1, and needs no configuration. It reads every recording with one gripper channel, whatever its task, so on a recording that isn't a pick and place the stages mean little. It never says whether the task succeeded, and a success label in the dataset is not read.

| Stage | `Completed` | `Not completed` | `Not reached` | `Unknown` |
|---|---|---|---|---|
| approach | the grasp is completed | never | never | otherwise |
| grasp | the gripper holds something for 0.5 s or more | every close is a suspected empty grasp | the gripper stays open, or at one position, throughout | otherwise |
| lift | the end effector rises 3 cm while holding | the hold, or the recording, ends before that | the grasp is not completed or not reached | otherwise |
| placement | never | never | the lift is not completed, an earlier stage is not reached, or the recording ends while holding | otherwise |

Each entry of `stages` carries `stage`, `status`, `signals`, `reason` and, when an event anchors it, `window_s` and `replay_s`, the time to replay from. The HTML report shows them as a table under the episode.

- The gripper holds something when, having closed by 10% of its span or more, it stays more open than its command by over 8% of the span, beyond the usual offset between the two while open. An object between the fingers stops them short of the command. A hold starts with both still for 0.25 s and lasts while the gap does. With declared limits, a gripper within 10% of the span from the lower limit holds nothing by this rule.
- It also holds something when a `proprio.grasp_contact` flag or an `extero.taxel_pressure` stream shows contact while it is closed. Torque and current don't count, because fingers closing on each other raise them too.
- A command whose usual offset while open is over 5% of the span, or that is never open when the gripper is, is on another scale and is not used.
- A close is an empty grasp only when every contact and load sample is there to say so.
- `stopped_s` is the end of the hold judged, or of the last close when every close was empty. It is absent when neither is known.
- A hold with samples missing next to it, or a stretch of over 0.3 s with no rows, can't rule a lift out, so a lift not seen there is unknown.
- The command, the contact signals and the height are used only when they share the gripper's timestamps.
- The height is the `z` channel of `proprio.ee_pose`, declared in metres and taken to point up. Joint angles alone leave the lift unknown.
- With several holds, the last one that lifts is judged, else the last one.
- No object position is read, so a release leaves the placement unknown.

A completed grasp says that something stopped the gripper from closing, or touched it. It doesn't say that it was the right object: a jammed gripper, or one closed on the table, reads the same.

A thin or soft object can be held with no gap between command and state, so no sign of a hold is unknown and not a failed grasp. A gripper without declared limits that stops over 8% short of its command with nothing in it reads as holding. Every threshold is an uncalibrated candidate.

---

## consistency

Whether signals describing the same physical thing agree with each other. These catch a class of fault nothing else here can see: a miscalibrated model, a mislabelled field, a unit error, a controller not doing what it was told.

Distinct from `cross_stream` sync, which asks whether two clocks agree. These ask whether two signals agree, given that the clocks already do.

| Metric | Level | Requires | Unit | Definition | Threshold |
|---|---|---|---|---|---|
| `fk_residual` | EPISODE | `proprio.ee_pose` + `proprio.joint_position` | m | Distance between the recorded end-effector pose and the one forward kinematics predicts from the joint angles. | good < 1 mm |
| `current_torque_r` | EPISODE | `proprio.motor_current` + `proprio.joint_torque` | correlation | Correlation between motor current and reported torque, which should track closely. | good > 0.9 |
| `command_tracking_error` | EPISODE | an `action.*` command + its measured counterpart | fraction | Error between what was commanded and what was achieved. | good < 5% |
| `jacobian_residual` | EPISODE | `proprio.ee_twist` + `proprio.joint_velocity` | fraction | Whether the end-effector twist matches what the joint velocities imply. | good < 5% |

---

## vision

Frame-level quality for camera streams. Every metric here reads a sample of frames by default and reports how many it looked at, because decoding everything to grade a dataset is not a plausible thing to do. `sharpness_score`, `exposure_shift_pct` and `exposure_level` measure 10 evenly spaced frames per camera stream by default, `blank_frame_pct`, `contrast_score`, `dark_frame_pct`, `bright_frame_pct` and `corrupt_frame_pct` read the statistics kept of those same frames without decoding any more, and `frozen_frame_pct` reads 10 evenly spaced windows of about 1 s of consecutive frames. The bundle's top-level `vision` section sets both counts (`sample_frames`) and whether every metric that reads frames reads all of them instead (`full_frame_scan`); `KALANOS_VISION_SAMPLES` and `KALANOS_FULL_FRAME_SCAN` override it, and `--vision-samples` and `--full-frame-scan` override both. `--tier full` always reads every frame. Under a full scan, `exposure_shift_pct`, `blank_frame_pct`, `dark_frame_pct`, `bright_frame_pct`, `corrupt_frame_pct` and `frozen_frame_pct` read every frame, while `sharpness_score`, `contrast_score` and `exposure_level` summarize the episode from `summary_ratio` of its frames (0.1 by default), evenly spaced, plus the frames a sample would take; `KALANOS_VISION_SUMMARY_RATIO` overrides the bundle's value and `--vision-summary-ratio` overrides both. No frame is decoded twice: when `frozen_frame_pct` runs, the sampled frames are taken from inside its windows, and otherwise only the sampled frames are decoded. The same decode reads `cut_count`'s windows and the frame `camera_stream_present` checks. Each frame is decoded as a 128x128 gray image for exposure and freezes, and each sampled frame also at native resolution, for blur and for `corrupt_frame_pct`; every frame is measured and dropped, so a full scan holds no frames in memory. `frame_count_vs_timebase` counts the container's packets, decoding nothing, under a full scan too, since a decode bounded by the timestamps could never find a frame past them. `camera_stream_present` and `video_format_consistency` share one read of the container header; presence also takes the segment's first frame from the same read, and decodes up to the first frame inside the segment by itself, wherever in the segment it sits, only when that read cannot tell.

These metrics grade only under a scope that requires `sampled_video_quality` or `video_quality`. Under the default `numeric-core-v1` scope they are measured and shown in every report but graded `report_only`, except the metrics the policy marks `graded_in_every_scope`: `frame_count_vs_timebase`, `camera_stream_present`, `frames_readable`, `corrupt_frame_pct` and `delivery_spec_met`. They grade in every scope and block through the contract route, and outside a scope that grades vision they carry weight 0 (`camera_stream_present`, `frames_readable`, `corrupt_frame_pct` and `delivery_spec_met` everywhere, `frame_count_vs_timebase` through an override), so they decide an episode without moving its score. They feed the coverage ledger: a camera stream whose `sharpness_score` and `exposure_shift_pct` computed counts as sampled, and one whose `exposure_shift_pct` measured every declared frame counts as fully read. `sampled_video_quality` needs every camera sampled; `video_quality`, which `vision-imitation-v1` requires, needs every camera fully read. Depth streams and radar images are not cameras here. A critical vision result requests review until a calibration manifest covers the metric, except `frame_count_vs_timebase`, `camera_stream_present`, `frames_readable`, `corrupt_frame_pct` and `delivery_spec_met`, which block through the contract route in every scope.

Without a decoder installed, all of these return `not_applicable` with a reason and the rest of the grade completes. A missing optional dependency must not turn a gradeable dataset into an error.

The section's `max_decode_frames` bounds the frames the one read each camera's vision metrics share decodes, `cut_count`'s windows and seek preroll included; a full scan reads every frame whatever its value. A read that reaches the cap is `unavailable`, and so is one the decoder fails after its first frame; neither is graded, and both keep the frames already read as evidence. That decode failure makes `frames_readable` read 0 and block the episode, and so does a segment whose packets fail to demux. A file that fails before any frame decodes, one that is missing, cannot be opened or has no frame rate, is `not_applicable` for every metric but `camera_stream_present`, which reads 0 and blocks the episode. A read that fails outside the file, such as a dropped connection or an HTTP error from a remote dataset, says nothing about the file: presence and `frames_readable` are `unavailable` there, a sampled read it stops is an `error`, the episode stays unknown, and the next read tries again. A stream whose rows the adapter reordered is not decoded, since frame positions would no longer name source rows.

Each camera stream's read is recorded once, as `GradedStream.frames`: the rows requested, examined and missing, the sample plan and its parameters, and per frame its presentation time, luminance shape, blur and clipped share. The frames a sample would examine, and those `exposure_shift_pct` judged bad, also carry `luma_sha256`, a SHA-256 of their native luminance. Each metric carries only its own bad frames, as `support` intervals of source rows: `exposure_shift_pct` its bad sampled frames, `frozen_frame_pct` its counted runs. A `sharpness_score` or `exposure_shift_pct` result names the frame to look at in `worst_index`, and a `frozen_frame_pct` result in `first_run_index`, its evidence also listing each counted run's time range in seconds of the stream's own timestamps, as `runs_s`. Under a full scan, a `sharpness_score` result lists its low-sharpness ranges as `runs_s` too, and no `support` intervals.

Depth streams (`extero.depth`, `extero.depth_confidence`, `extero.disparity`) and radar images (`extero.radar`) are not camera footage, and every metric here is `not_applicable` on them.

| Metric | Level | Requires | Unit | Definition | Threshold |
|---|---|---|---|---|---|
| `frozen_frame_pct` | STREAM | an image or video stream + an `action.*` stream | % | Share of frames, among those read, that repeat their predecessor inside a run of at least 0.5 s while an action stream in the same episode moves. A pair repeats when the mean absolute difference of its 64x64 gray thumbnails (2x2 averages of the shared 128x128 decode), scaled to a contrast of 255 by the lower P95 - P5 of the two frames, is below max(0.10, 0.25 x the 10th percentile of the stream's differences); a pair with a blank frame (P95 - P5 below 5) is never frozen. Reads `--vision-samples` evenly spaced windows (10 by default) of 1 s of consecutive frames, or every frame with `--full-frame-scan`. Evidence lists each counted run's time range in seconds of the stream's own timestamps (`runs_s`), from its first repeated frame to its last. **Not applicable** without an action stream (an idle robot in a static scene would read as frozen) or with under 1 s of frames. | *calibrated: good < 0.01%, bad > 10%* |
| `still_scene_pct` | STREAM | an image or video stream | % | Share of the stream's frames inside stretches where the picture does not move. Every `round(fps / 2)`th frame is compared with the frame `round(fps)` frames (1 s) before it, on 32x32 gray thumbnails (2x2 means of the 64x64 ones), after the median difference is removed; the change is the 98th percentile of what is left. Each reading is the median of those within 2 s either side, and needs at least 3 finite ones. A reading under 3 grey levels is still; a run of still readings is a stretch when it lasts 5 s or more, counting the second each reading looks back over. A reading with a blank frame is never still. Reads every frame, in the decode the other vision metrics share. Evidence lists each stretch's time range in seconds of the stream's own timestamps (`stretches_s`), with the longest and the count of blank readings. **Not applicable** without `--full-frame-scan`, without a frame rate, under 5 s of footage, or when the footage decodes to more frames than it has timestamps. | reported, no band |
| `sharpness_score` | STREAM | decode | fraction | Median, over the sampled frames, of the share of the 3x3 Laplacian variance of the frame's native-resolution luminance that a further 3x3 box blur removes. Higher is sharper. A frame whose native Laplacian variance is under 3.0 has too little detail to measure and reads 0, unless it is plain: averaged over 8x8 pixel blocks, its Laplacian variance is under 40 too (*candidate*), as when a wall fills the view. Plain frames, and frames `dark_frame_pct` or `blank_frame_pct` count, are left out; `n_skipped` in the evidence counts every frame left out, and `n_plain` the plain ones. `detail_ratios` holds, for up to `vision_samples` evenly spaced frames that are not dark or blank and have a block variance of 40 or more, the frame's Laplacian variance over its block variance, for the comparison across episodes. A camera that shows only plain frames is scored on them without the 3.0 floor, and one with only dark or blank frames on all of them. Under `--full-frame-scan`, evidence also lists as `runs_s` the time range, in seconds of the stream's own timestamps, of each stretch where every measured frame reads below 0.55 (`runs_below`) for at least 1 s (`runs_min_s`, *candidate*); a dark, blank or plain frame ends a stretch. The ranges do not change the value or its grade. | *calibrated: good > 0.73, bad < 0.55* |
| `exposure_shift_pct` | STREAM | decode | % | Share of sampled frames exposed unlike their camera's typical frame within the episode, or blank. The typical frame is the median, over the sampled frames, of the mean gray level and of the share of pixels at 250 or more. A frame is bad when it is darker or brighter (its mean moves by more than 35% of the typical mean, and at least 20 gray levels), clipped (its share of pixels at 250 or more exceeds the typical share by more than 20 points), or blank (P95 - P5 below 5, on any camera). | *calibrated: good < 10%, bad > 40%* |
| `exposure_level` | STREAM | decode | gray level | Median, over the sampled frames, of each frame's mean gray (0-255); evidence carries the median share of pixels at or below 5 and at or above 250. | reported, no band |
| `blank_frame_pct` | STREAM | decode | % | Share of sampled frames that are blank (P95 - P5 below 5). `exposure_shift_pct` counts these frames too; this metric counts them alone, so a camera blank throughout reads 100. | reported, no band |
| `corrupt_frame_pct` | STREAM | decode | % | Share of sampled frames that are blank or hold decoder noise. A frame is blank when its P95 - P5 on the 128x128 decode is below 5, at any gray level, so a camera black throughout reads 100. Any other frame is noise when its native-resolution P95 - P5 is at least 32 and the variance of its 3x3 Laplacian is at least 5 times the variance of its luminance, which pixel noise and grey streaks reach. Intact images that are mostly black can reach it too, as described under Calibration below. Frames under 32 px on their shorter side are **not applicable**: on frames that small, edges alone dominate the statistic. A frame is also noise when its native P95 - P5 is at least 32 and its statistic is at least 10 times the median of its camera across the dataset (the median over the camera's episodes of each episode's median over its non-blank frames) and at least 2, for a camera with at least 5 episodes. The dataset pass grades a stream again only when that rule adds frames, and its finding replaces the episode's own, so its value can exceed the stream's stored value. Reads every sampled frame at native resolution. Blocks through the contract route when 10% or more of a stream's examined frames are corrupt, and warns from 1%. The report lists the blocked episodes as runs of episode numbers in a `corrupt_footage` dataset warning. | *candidate: good < 1%, bad > 10%* |
| `contrast_score` | STREAM | decode | gray level | Median, over the sampled frames, of each frame's P95 - P5 spread (0-255). Lower is flatter. It follows what is in view as much as the camera. | reported, no band |
| `dark_frame_pct` | STREAM | decode | % | Share of sampled frames that are crushed (at least half their pixels at or below 5, `dark_level`) or dim (P95 at or below 40), each frame judged by itself. A camera dark or dim throughout reads 100 here, and clean on `exposure_shift_pct` unless its frames are blank. | reported, no band |
| `bright_frame_pct` | STREAM | decode | % | Share of sampled frames with at least half their pixels at or above 250 (`bright_level`), each frame judged by itself. A white simulator scene reads 100, as a camera blown out throughout does. | reported, no band |
| `frame_count_vs_timebase` | STREAM | a video file | fraction | `\|packets in the episode's segment - timestamps\| / timestamps`, with the segment's bounds taken half a frame early as tolerance. On a one-file-per-episode layout (LeRobot v2) the count runs to the file's end, so frames past the timestamps show. Blocks through the contract route. | *candidate: good < 1%, bad > 5%* |
| `camera_stream_present` | STREAM | a video file | flag | 1 when the camera's file opens and yields a frame inside the episode's segment, 0 when it is missing, cannot be opened, holds no video stream, or yields no frame there. Reads the container header, then takes the segment's first frame from the shared decode, or decodes up to it alone when that read cannot tell, discarding the seek preroll; a frame dropped at the segment's start does not count as missing. At 0, evidence gives the segment's `declared_window_s` and its `observed_frames` against its `expected_frames`; when the container states the file's bounds and the window lies wholly outside them, within half a frame, the reason is `Video window outside referenced file` and `file_bounds_s` gives those bounds. `window_check` says whether the window was found `outside` or `inside` the file, or is `unverified` when the header cannot be read or states no bounds, or the episode declares no frames or an empty window. Blocks through the contract route. | good = 1, bad = 0.5 |
| `frames_readable` | STREAM | a video file or other sampled frames, such as a bag image topic | flag | 1 when every frame the segment's reads asked for demuxed and decoded, 0 when the segment's packets fail to demux or one of its frames fails to decode after the first. Judges the packet probe the timing metrics share and the shared decode; a file that does not open or yields no frame of the segment is `camera_stream_present`'s to judge. The sampled read finds only failures in the frames it reads, and the full tier reads every frame. A failure outside the file, such as a dropped connection, is `unavailable`. On a bag image topic it is 0 when a frame in a supported encoding fails to decode, the first frame included; an unsupported encoding or a bag that cannot be read is `not_applicable` or `unavailable`. Blocks through the contract route. | good = 1, bad = 0.5 |
| `video_format_consistency` | STREAM | a video file | fields | How many of width, height, frame rate and pixel format in the container header differ from what the dataset declares; evidence names each differing field with its declared and found values. A field the dataset does not declare is listed under `undeclared` and skipped, and one the container header does not state under `unstated`, also skipped; with none declared, the metric is `not_applicable`. Two frame rates differ when further apart than 0.1% of the declared one, which absorbs 30000/1001 against a declared 29.97. Reads the container header only. LeRobot declares the rate and pixel format in the feature's `info` (`video_info` in v3.0 datasets), and the size there or through `shape` labelled by `names`. | reported, no band; *candidate* fps tolerance |
| `delivery_spec_met` | STREAM | a video file | flag | 1 when the stream meets every field of the bundle's `vision.delivery` spec (`min_width`, `min_height`, `min_fps`, `min_duration_s` and `codecs`), 0 when any is missed; evidence lists each miss with its field, the required value and the found one. Width, height, frame rate and codec come from the container header, and the duration is the episode segment's span, since one file can hold many episodes. A frame rate meets its minimum within 0.1%, which absorbs 30000/1001 against a minimum of 30. A value the header does not state is listed under `unstated` and is not a miss. Codecs are FFmpeg names, such as `h264`, `hevc` and `av1`. With no field declared, the metric is `not_applicable`. Blocks through the contract route. | good = 1, bad = 0.5 |
| `pts_defect_pct` | STREAM | a video file | % | Share of the steps between the segment's sorted packet presentation timestamps that are a duplicate (two equal timestamps) or a gap (a step longer than 1.5 declared frame periods, the period being the segment's span over its declared frame count, since the container's average rate falls with every dropped frame). The rule assumes the constant frame rate the format declares; LeRobot's own encoder places frame k at k/fps, so a recording it wrote reads 0. | reported, no band |
| `max_gap_s` | STREAM | a video file | s | Longest step between the segment's sorted packet presentation timestamps; evidence gives its start and end in segment seconds, the index of the packet before it, and its length in declared frame periods. Edges of the segment are not counted, so a stall whose later frames fall past the segment's end does not show here; `frame_count_vs_timebase` reads those frames as missing. | reported, no band |
| `camera_sync_skew_ms` | EPISODE | two or more cameras, each a one-file-per-episode video | ms | Per camera, the median over frames paired by index of (packet time - recorded timestamp); the value is the largest offset minus the smallest. It measures where each file's frames sit against the recorded timestamps; capture synchronisation is not measured, since LeRobot's recorder stamps every camera at k/fps, so a clean LeRobot episode reads 0. Three kinds of camera are listed under `skipped` evidence: a segment of a file holding several episodes (LeRobot v3), whose packets are chosen by its recorded start and so sit on its timestamps whatever happened; a camera whose paired frames hold a duplicate or a gap, which would shift every later pair by a frame period; and a camera whose paired frames hold a null or non-finite recorded timestamp. A LeRobot v3 dataset therefore reads not applicable. | reported, no band |
| `cut_count` | STREAM | decode + a state or `action.*` stream | cuts | Cuts in the footage: stretches removed from video and control alike, which leave both jumping at one step. The 3 largest robust z-scores (median and MAD) of the per-step mean \|delta\| of every state and action stream, where a stream that holds still on most steps takes the median of its nonzero deviations in place of a MAD of 0, are placed on the camera's clock by timestamp, each on the frames whose incoming step overlaps it in time (one frame when camera and control share a clock, more when their rates differ), and the 7 frames before each and its own frames with the 6 after them are read in the shared decode, whatever the tier. A candidate is a cut when the 64x64 gray mean absolute difference of the step into one of its frames exceeds 3.6 times the median of the window's other nonzero steps. Reports at most 3; each cut is a one-frame support interval at the first frame after it. State is every numeric series in the episode that is not an `action.*` or a `reward.*` stream: a reward jumps with the task, not with the robot. The same state serves `dropped_chunk_count` and `video_control_lag_ms`. **Not applicable** without a state or action stream, with fewer than 15 frames, or when no frame of the windows decodes. | reported, no band |
| `dropped_chunk_count` | STREAM | decode + a state stream | chunks | A chunk of footage lost while the timestamps stayed uniform, which makes the footage jump at a step where the state does not. Each step's 64x64 gray mean absolute difference is divided by the median of its 6 nonzero neighbours on each side, and that by the largest same ratio of any state stream's per-step mean \|delta\| at that step, floored at 1. The highest score more than 10 steps from either end is a drop when it exceeds 9.9. Reports at most one drop per episode, as a one-frame support interval at the first frame after it. A cut moves the state too and scores low here; a drop that leaves the footage short of its timestamps is `frame_count_vs_timebase`'s to find. Reads every frame, in the decode the other vision metrics share. **Not applicable** without `--full-frame-scan`, without a state stream, when the footage decodes to more frames than it has timestamps, with fewer than 14 moving steps, or with no step more than 10 steps from either end. | reported, no band |
| `video_control_lag_ms` | STREAM | decode + a state or `action.*` stream | ms | How far the footage runs ahead of the control signals; negative when it trails. The footage's motion per step (its 64x64 gray mean absolute difference, the largest of each step and its two neighbours, minus its 25-step moving average) is correlated with every control channel's step size, detrended the same way, at each lag within 10 frames. The lag is the peak of the mean curve of the 3 channels that correlate best, refined on a parabola, converted at the stream's frame rate. It is read against state when a state channel correlates with the footage, otherwise against action, and evidence names which as `reference`; evidence carries both lags, with the peak correlation and its margin over the best correlation 2 or more lags away. Every clean episode reads a lag, so the value describes the rig. One episode's value is noisy: on aloha the peak stands 0.01-0.06 above the rest of the curve. A dataset-level reading is not computed yet, and drift of the lag within an episode is not reported. Reads every frame, in the decode the other vision metrics share. **Not applicable** without `--full-frame-scan`, without a state or action stream, when the footage decodes to more frames than it has timestamps, without a frame rate, or when no control channel correlates with the footage. | reported, no band |

`frozen_frame_pct` counts only runs of at least 0.5 s, so isolated duplicates such as toto's every-4th-frame repeats never count. Its windows can miss a freeze that falls between them; `--full-frame-scan` finds it at the cost of time and, on a remote dataset, of downloading every video segment. The comparison, minimum run and moving-robot rules come from rda. Its *good* bound follows rda and Calibra: both flag any freeze, so any counted freeze leaves *good*; its *bad* bound is calibrated below. rda also excludes on three or more freezes or a single one of 3 s or more; neither is graded here, since `longest_run_s` and `n_runs` are evidence, not metrics.

A simulator renders a still view with no sensor noise, so a camera the arm has left repeats its frames exactly. On footage the dataset card marks as simulated (a tag starting with `robosuite`, `mujoco` or `isaac`), or that the bundle's `vision.footage: simulated` declares, `frozen_frame_pct` is reported and never graded, and its evidence carries `footage: simulated`. `vision.footage: real` turns the card's tag off.

Still scenes. `still_scene_pct` is read per camera and under a full frame scan only: the sampled read's windows of about 1 s can never hold a 5 s stretch. It does not read the footage setting, so a still simulated scene, which reads exactly 0 change, is a stretch like a still real one; the metric is report-only, so nothing is suppressed. The threshold is a candidate, calibrated on the datasets below, retrieved 2026-11-13 from the Hugging Face Hub, every frame of each episode:

- `lerobot/cmu_stretch` at revision `d8457423` (135 episodes): a still scene has a noise floor of 1.5-2.5 grey levels; 89% of the readings where the action is idle are under 3.0, and 31% under 2.0. 127 of 135 episodes hold a 5 s stretch (112 when the look-back second is not counted, 114 without the median over 2 s). Its streams run at 5 fps, so the grid is every 2nd frame (0.4 s) and the look-back is 5 frames. 12% of the readings where the action moves are also under 3.0, so a moving low-resolution camera can read still.
- `lerobot/aloha_static_towel` at `13ad96f5` (50 episodes, 4 cameras), `lerobot/berkeley_autolab_ur5` at `c4e26a69` (first 60 episodes) and `lerobot/aloha_sim_transfer_cube_human` at `6a43d500` (50 episodes): no stretch.
- `lerobot/pusht` at `7628202a` (206 episodes): 1 episode with a stretch.
- `lerobot/usc_cloth_sim` at `6c4fb6ac` (1000 episodes): none; its 10 s episodes pause for under 5 s.
- A simulated 500-episode LeRobot dataset: a still scene read exactly 0 on 9.6% of the exterior camera's readings.

`cut_count`, `dropped_chunk_count` and `video_control_lag_ms` check the footage against the robot's own signals. The two thresholds, and the readings below, were measured on `lerobot/aloha_static_towel` at revision `13ad96f5ed0e219e48c72471626a2e3d0eb5aeff`, retrieved 2026-10-14, on the cameras `cam_left_wrist` and `cam_high`, re-encoded as AV1 with a keyframe every 2 frames, with defects injected at known frames. Each threshold is 1.25 times the largest score on 20 clean calibration episodes (20-39), the larger of the two cameras; the counts below are on 20 evaluation episodes (0-19) per camera. Both thresholds are calibrated on that one dataset only.

- `cut_count`: no false positive on a clean episode; 20 of 20 cuts of 25 or 100 frames found during motion on both cameras, 14 of 20 cuts of 25 frames in the stillest stretch, and 20 of 20 of 100 frames there.
- `dropped_chunk_count`: no false positive on a clean episode; of 15 frames dropped during motion and padded at the end, 7 of 20 found on each camera; of 5 frames, none. The full read takes about 2 s of wall time per 500-frame episode, shared with the other vision metrics.
- `video_control_lag_ms` has no threshold. Against state, the clean median is -2.9 frames on `cam_left_wrist` and -2.7 on `cam_high`: the footage trails the state by about 3 frames at 50 fps. With the footage shifted 5 frames ahead, the median over the 20 episodes moves +5.2 and +4.8 frames from the clean median, and with 2 frames, +2.1 and +1.9. It takes about 2 s of wall time per 500-frame episode, the full read included.

### Calibration

The bands of `sharpness_score`, `exposure_shift_pct` and `frozen_frame_pct` are calibrated on three LeRobot datasets, retrieved from Hugging Face on 2026-10-01 and graded with kalanos 0.7.0, before its release, under a scope requiring `sampled_video_quality`, with the default 10 sampled frames:

| dataset | revision | episodes | cameras | camera streams |
|---|---|---|---|---|
| `lerobot/pusht` | `7628202a2180972f291ba1bc6723834921e72c19` | 206 | `observation.image` (96x96, 10 fps) | 206 |
| `lerobot/cmu_stretch` | `d84574233973ea9a292babd008256d2290a3f96e` | 135 | `observation.images.image` (128x128, 5 fps) | 135 |
| `lerobot/aloha_static_towel` | `13ad96f5ed0e219e48c72471626a2e3d0eb5aeff` | 50 | `cam_high`, `cam_low`, `cam_left_wrist`, `cam_right_wrist` (640x480, 50 fps) | 200 |

Every episode was graded as it is, 541 clean camera streams in all. Defects went into 10 evenly spaced episodes of each dataset, 60 camera streams, each decoded at native resolution and graded clean and then under each variant:

- `blur_5x5`: every frame replaced by its 5x5 box mean (`blur_frames`).
- `clip_40pct`: the middle 40% of frames replaced by the same frames multiplied by 4 and clipped at white (`clip_frames` applied to the whole stream, then spliced).
- `freeze_10pct`: 10% of the frames, from the 25% point on, replaced by the frame before them (`freeze_frames`), read with a full frame scan.

The band rule:

- *good* sits at the worst clean camera stream across all three datasets, its value rounded to two significant figures toward the defect, so that stream still grades good (a value on the bound is inside it).
- *bad* is the value the matching defect reaches on the median injected stream.
- Where *good* would reach or pass *bad*, the candidate band stays.

| metric | band | worst clean stream (n = 541) | median injected stream (n = 60) | benchmark benign rate | benchmark detection rate |
|---|---|---|---|---|---|
| `sharpness_score` | good 0.73, bad 0.55 | 0.739 (aloha `cam_right_wrist`) | 0.518 (`blur_5x5`) | 0 of 206, 135 and 50 episodes | blur: 30/30, 30/30, 120/120 |
| `exposure_shift_pct` | good 10%, bad 40% | 10% (aloha wrist cameras) | 40% (`clip_40pct`) | 0 of 206, 135 and 50 episodes | clipped: 30/30, 0/30, 0/120 |
| `frozen_frame_pct` | good 0.01%, bad 10% | 0% | 10% (`freeze_10pct`) | 0 of 206, 135 and 50 episodes | frozen frames: 30/30, 2/30, 120/120 |

The `sharpness_score` row was re-measured with kalanos 0.11 under the Laplacian variance floor, on the same datasets, revisions and episodes, with 10 sampled frames. The worst clean stream, aloha episode 42 `cam_right_wrist`, read 0.749 before the floor and 0.739 after it, because one of its 10 frames, a close-up of the towel, reads a Laplacian variance of 2.99. The band rule moved *good* from 0.74 to 0.73. *bad* was kept at 0.55: the median `blur_5x5` stream reads 0.518, where 0.549 was measured with 0.7.0, so it still falls under it. The benchmark rates in the row are from 0.7.0 and were not re-run.

Benchmark rates are per dataset, in the order pusht, cmu_stretch, aloha_static_towel, from `kalanos benchmark` with 30 sampled episodes under these bands. Four things limit them:

- The benign rates are in-sample: *good* was placed beyond the same clean streams they count, so 0% follows from the rule. They show that no clean stream fires, not how often an unseen dataset would.
- `exposure_shift_pct` compares each frame with its own episode's typical frame, so the benchmark's clip, which overexposes every frame alike, moves it only where the clip whitens frames unevenly, as on pusht's white background. A camera exposed one way throughout is the cross-episode comparison's to catch.
- The benchmark freezes a quarter of the frames from the 25% point, wherever the robot is. It catches every freeze on pusht and aloha_static_towel but 2 of 30 on cmu_stretch, and under a full scan 57 of 60 `freeze_10pct` streams fire, the 3 misses cmu_stretch's too. Each missed freeze is found and set aside as idle: in the three cmu_stretch episodes checked, the actions move on 42% to 62% of steps, and on 30% to 45% inside the frozen stretch, below the majority a run needs. A freeze while the robot stands still reads like a still scene, so no signal-derived metric can tell them apart.
- The 40% at which `exposure_shift_pct` reaches *bad* follows from the variant: 4 of the 10 sampled frames fall in the clipped stretch.

The time ranges `sharpness_score` lists under a full scan have limits of their own:

- 0.55 is calibrated on the median of a stream and applied here to single frames.
- A plain surface in focus, such as a wall or a cloth close to the camera, can read as low as a soft lens, so a range says where to look.
- A 9x9 box blur can read above 0.55 and leave no range.
- A full scan measures a tenth of the frames by default (`--vision-summary-ratio`), so each end of a range is accurate to one measured step: 0.2 s at 50 fps, 2 s at 5 fps. A range runs from the first to the last low frame measured, so a stretch up to two steps longer than 1 s can be left out. `--vision-summary-ratio 1` measures every frame.

*good* for `frozen_frame_pct` stays at 0.01% rather than 0: no clean stream froze, and the shortest counted run (0.5 s) already reads above 0.01% of any episode under 80 minutes.

Left as candidates:

- `frame_count_vs_timebase`: every clean stream read 0 and no variant models a frame-count fault, so rda's (liesliy/rda) working values stand, 1% for review and 5% for exclusion.
- `blur_vs_camera` and `exposure_vs_camera`: neither raised a finding on any of the 541 clean streams. "Across episodes" gives what each catches.
- `repeated_footage_vs_camera`: not yet run on a calibration dataset.
- `repeated_footage_across_cameras`: none of the 1541 clean camera streams (liftplace, aloha_static_towel, cmu_stretch, pusht) was flagged.
- `swapped_vs_camera`: its three values rest on two datasets (under "Across episodes"), with no real swap in either and no stereo dataset.
- `camera_viewpoint_change`: its values rest on four datasets with injected changes only (under "Across episodes"), with no real moved camera in any.
- `integrity.duplicate_episode` and `integrity.near_duplicate_episode`: measured on five datasets (under integrity, "Duplicate episodes"), with no clean pair flagged; no duplicate occurs in them to confirm the rules find one.

`blank_frame_pct`, `contrast_score`, `dark_frame_pct` and `bright_frame_pct` were measured on the same three datasets at the same revisions, retrieved from Hugging Face on 2026-10-09 and graded with kalanos 0.7.2 plus these metrics, with the default 10 sampled frames: all 541 clean camera streams, and 10 evenly spaced episodes of each dataset (60 camera streams) decoded at native resolution with the whole stream replaced by each variant:

- `black`: every frame zeroed.
- `dim_0p1`: every frame scaled by 0.1.
- `flat`: every frame mapped to `frame * 0.08 + 118`, a spread of about 20 gray levels on a frame that spans 0 to 255. pusht's frames span far less, so there it leaves a spread below 5 and reads blank.
- `white`: every frame at 255.

Clean camera streams, min / median / max:

| dataset | streams | `blank_frame_pct` | `contrast_score` | `dark_frame_pct` | `bright_frame_pct` |
|---|---|---|---|---|---|
| pusht | 206 | 0 / 0 / 0 | 16 / 40.5 / 53 | 0 / 0 / 0 | 100 / 100 / 100 |
| cmu_stretch | 135 | 0 / 0 / 0 | 120 / 148 / 184 | 0 / 0 / 0 | 0 / 0 / 0 |
| aloha_static_towel | 200 | 0 / 0 / 0 | 106.5 / 168 / 197.5 | 0 / 0 / 0 | 0 / 0 / 0 |

Median injected stream, per dataset in the order pusht, cmu_stretch, aloha_static_towel:

| variant | `blank_frame_pct` | `contrast_score` | `dark_frame_pct` | `bright_frame_pct` |
|---|---|---|---|---|
| `black` | 100, 100, 100 | 0, 0, 0 | 100, 100, 100 | 0, 0, 0 |
| `dim_0p1` | 40, 0, 0 | 5, 15, 16.75 | 100, 100, 100 | 0, 0, 0 |
| `flat` | 100, 0, 0 | 4, 12.5, 13.25 | 0, 0, 0 | 0, 0, 0 |
| `white` | 100, 100, 100 | 0, 0, 0 | 0, 0, 0 | 100, 100, 100 |

The band rule above, applied across all three datasets, proposes:

- `blank_frame_pct`: good 0%, bad 100% (`black`). No clean stream held a blank sampled frame.
- `contrast_score`: good 16, bad 13 (`flat`), higher is better. The worst clean stream is a pusht one, and 53 of the 60 `flat` streams fall below 16.
- `dark_frame_pct`: good 0%, bad 100% (`dim_0p1`). Every clean stream reads 0, and every `dim_0p1` and `black` stream reads 100.
- `bright_frame_pct`: no separation. Every clean pusht stream reads 100, as `white` does, because its simulator renders on a white background.

`dark_frame_pct` counts a frame as dim when its P95 is at or below 40. Its column above comes from a second run on the same datasets and revisions, retrieved on 2026-10-14 with the same sample, which kept each sampled frame's statistics. Over the 5,410 sampled frames of the 541 clean streams, the lowest P95 was 141 (aloha_static_towel; 155 on cmu_stretch, 255 on every pusht frame). Over the 600 `dim_0p1` frames, the highest was 25 (pusht). Crushed pixels alone did not separate them: a `dim_0p1` frame keeps few pixels at or below 5, and the median `dim_0p1` stream had no frame with half its pixels there. Dimmer copies sit between: scaled by 0.2, a stream reads 100 on cmu_stretch, a median of 70 on aloha_static_towel and 0 on pusht; scaled by 0.3, 0 on all three.

All four stay reported, with no band, until a band is decided.

`corrupt_frame_pct` separates decoder garbage from clean footage by the share of a frame's variance that is pixel-to-pixel noise: the variance of its 3x3 Laplacian over the variance of its luminance, both at native resolution (a fixed 128x128 decode would blur the noise away). Pixel noise reads about 20 in theory. It was measured on every frame of a 500-episode simulated LeRobot dataset with two cameras (55,248 frames, retrieved 2026-11-13), where 89 episodes hold decoder garbage, and on every 8th frame of `lerobot/aloha_static_towel`, `lerobot/cmu_stretch`, `lerobot/pusht`, `lerobot/aloha_sim_transfer_cube_human`, `lerobot/berkeley_autolab_ur5` and `lerobot/usc_cloth_sim`:

- corrupt frames read 6-18, at a native P95 - P5 of 41 or more;
- clean frames read 0.003-3.6 (pusht reaches 3.6);
- darkened real frames with Gaussian noise added read 5-12 at a P95 - P5 of 11-22, which is why a frame also needs a P95 - P5 of 32.

The camera-relative rule exists because some garbage reads like texture: in 3 episodes of the simulated dataset it reads below the absolute bound, but at least 32.8 times its camera's median. The clean maximum over the camera median is 1.55 on pusht, 3.0 on cmu_stretch and 4.8 on the simulated dataset, and 42 on `lerobot/berkeley_autolab_ur5`, whose every frame stays under 0.25, which the floor of 2 keeps out. The factor 10 and the floor 2 are candidates. A camera that is corrupt in most of its episodes sets its own median, so only the absolute rule catches its garbage.

The bounds 5 and 32 are candidates, set on one corrupt dataset, and garbage that looks different may be missed. A share of 10% blocks, where 1% would let one misread frame in a hundred block an episode.

Images that are mostly black by design can be flagged even when intact. Event-camera images and point clouds projected into a camera are scattered pixels on black: isolated pixels raise the Laplacian variance as noise does, and a frame with very few of them counts as blank. Kalanos doesn't tell these images from damaged ones, so an episode with such a camera can be blocked. Check the footage before discarding it.

A calibrated band sets the grade only. It claims nothing about whether a task succeeded, and blocking on a vision result still needs an accepted calibration manifest, except through the contract route of `frame_count_vs_timebase`, `camera_stream_present`, `frames_readable`, `corrupt_frame_pct` and `delivery_spec_met`, in every scope.

The measurements behind each metric's definition, on single datasets:

- **Sharpness band.** Measured on `lerobot/aloha_static_towel` at revision `13ad96f5ed0e219e48c72471626a2e3d0eb5aeff`, retrieved 2026-09-30: episode 0 (the first 500 frames of the AV1, 640x480, 50 fps clip) of `cam_high` and `cam_left_wrist`, as the median re-blur loss of 10 evenly spaced frames. A ratio, not a variance: the raw native Laplacian variance of the two sharp cameras of one robot differed 2.4x (128.5 and 53.3), so no fixed variance band fits every camera, while the ratio stayed within 0.78 to 0.83 for both.

  | | sharp | box 3x3 | box 5x5 | box 9x9 |
  |---|---|---|---|---|
  | cam_high | 0.816 | 0.533 | 0.462 | 0.572 |
  | cam_left_wrist | 0.781 | 0.516 | 0.473 | 0 |

  Re-measured under the Laplacian variance floor below, on frames decoded to RGB and read as BT.601 luma, which reads higher than the first measurement on blurred frames. Sharp footage grades good, and a 3x3 or 5x5 blur critical. A 9x9 blur reads 0 on `cam_left_wrist`, where its Laplacian variance falls under the floor, but 0.572 (warning) on `cam_high`, above its own 3x3 and 5x5 readings: past about 5x5, what detail is left is increasingly pixel noise, which a re-blur removes.
- **Laplacian variance floor.** A frame whose native Laplacian variance is under 3.0 scores 0, since past a heavy blur the re-blur loss reads the remaining pixel noise as sharp. A 300-frame camera bag of a moving disc, graded from MCAP, read:

  | encoding | box 5x5 | box 9x9 | box 15x15 | box 25x25 |
  |---|---|---|---|---|
  | `rgb8`, without the floor | 0.615 | 0.706 | 0.836 | 0.931 |
  | `rgb8`, with it | 0.615 | 0.702 | 0 | 0 |
  | JPEG, without the floor | 0.598 | 0.704 | 0.828 | 0.928 |
  | JPEG, with it | 0.598 | 0.704 | 0 | 0 |

  3.0 is a candidate. Out-of-focus real footage reads 1.94 and 2.51, textureless close-ups in focus 4.9 and up, and the disc blurred 15x15 needs a floor above 2.85. Its limits:
  - a 9x9 blur still reads higher than 5x5, and on aloha `cam_high` higher than 3x3, grading warning (0.572) where 3x3 and 5x5 grade critical;
  - sensor noise above about 3.0 hides a heavy blur;
  - a nearly plain view, with a soft shadow or a large faint edge in it, can pass the coarse-detail cut of 40, read under 3.0 and so read as blur, as does any frame of a camera that is dark throughout;
  - a view so blurred that its coarse detail is gone too reads as plain.
- **Dim footage.** Re-encoded with libx264 and read in full on the same `cam_high` episode, a copy darkened to 0.2x read 5.4% frozen under a fixed difference floor and reads 0% with the contrast scaling, while a 10% freeze injected into it reads 9.6% (9.8% on the undarkened clip).
- **Exposure follows each camera.** rda judges exposure by fixed gray levels: dark below a mean of 50, bright above 230, clipped at 20% of pixels at 250 or more, flat below a P95 - P5 of 20. Those rules marked every sampled frame of lerobot/pusht bad, because its simulator renders on a white background, and rda saw the same false blown-out results. No fixed level can separate the two: pusht frames average 249 to 250 with 74% to 84% of pixels at 255, where lerobot/cmu_stretch frames brightened 4x average 229 to 241 with 74% to 78%. So each frame is compared with its own camera instead, and pusht and cmu_stretch both read 0% on every episode. Overexposing, dimming to 0.4x or blacking out 4 of 10 sampled frames reads 40% on both. Contrast is not compared: it follows what is in view, and a third of clean pusht frames hold half the typical spread.
- **Known limit.** Within one episode, a camera exposed the same way in most sampled frames is its own typical frame, so `exposure_shift_pct` reads it clean unless its frames are blank. Across episodes, a camera exposed one way in every episode gets a descriptive trait, and a single episode unlike its camera is flagged once the camera has 5 episodes. Below that, the per-episode limit still holds. A camera dark or dim throughout shows in `dark_frame_pct`, which judges each frame by itself.

### Across episodes

After every episode is graded, each camera is compared with itself across the episodes it appears in, and its footage with the other cameras' footage. A camera is keyed by its source field (the LeRobot `video_key`) when it has one, and otherwise by its taxonomy type and instance; depth streams and radar images take no part. Blur and exposure are compared only when at least 5 of the camera's episodes have the value. The rules are candidates, not calibrated:

- **Blur.** An episode is flagged `vision.blur_vs_camera` when its detail ratio, on a log scale, lies below Q1 - 1.5 x IQR of the camera's episodes, and is also at most half the camera's median. A frame's detail ratio is its native Laplacian variance over that of its 8x8 pixel block averages, and an episode's is the median of its `detail_ratios` (from `sharpness_score` evidence), of which it needs at least 3. A lens out of focus removes fine detail and keeps coarse detail, so the ratio falls; a plain surface holds little of either, so it doesn't. Only the low side is flagged.
- **Partial blur.** An episode the blur rule leaves alone is flagged `vision.partial_blur_vs_camera` when at least 30% of its `detail_ratios` lie below 0.2 times the camera's median ratio, as when a camera loses focus partway through. It is always a `report_only` warning, and is not listed in the camera's `blur_outliers`.
- **Low detail.** An episode with no blur, partial blur or exposure finding for the camera is flagged `vision.low_detail_vs_camera` when its `laplacian_var`, on a log scale, lies below Q1 - 1.5 x IQR of the camera's episodes, and is also at most half the camera's median. Either its view is plainer than usual, or it is so blurred that its coarse detail is gone too, which leaves the detail ratio unchanged. The two can't be told apart, so it is always a `report_only` warning, and is not listed in `blur_outliers`.
- **Exposure.** An episode is flagged `vision.exposure_vs_camera` when its `exposure_level` lies outside [Q1 - 1.5 x IQR, Q3 + 1.5 x IQR] of the camera's episodes, and is also at least 20 gray levels from the camera's median.
- **Repeated footage.** An episode is flagged `vision.repeated_footage_vs_camera` when the SHA-256 sequence of its camera's hashed native-luminance frames equals another episode's. The match says the camera's footage repeats, not that the whole episode was copied: a video copied or linked to the wrong episode, and a camera replaying the same output, both match. Only complete reads take part, a sequence with fewer than two distinct hashes is ignored, and the rule needs no minimum episode count.
- **Same footage under two cameras.** An episode's camera is flagged `vision.repeated_footage_across_cameras` when its hash sequence equals a stream's under another camera key, in the same episode or another. The finding's `value` counts the matching streams under other camera keys (same-key copies are `vision.repeated_footage_vs_camera`'s), and `Report.shared_footage` holds each group of matching streams once, naming episodes by their index in `Report.episodes`, each group in episode order and the groups ordered by their first stream. The same completeness and constant-camera exclusions apply. Only identical decoded frames match, so a re-encoded or trimmed copy under another key does not.
- **Swapped cameras.** Two cameras are reported as swapped when, over 3 or more consecutive episodes, each holds the other's footage. Each episode's sampled frames are averaged into one 16x16 picture per camera. For each pair, over the episodes both cameras have a picture for (at least 5), an episode scores the larger of two ratios: its first camera's RMS distance to the second camera's per-pixel median picture over its distance to the first camera's own median, and the same for the second camera. The medians are taken twice, the second time with the episodes scoring below 1 exchanged back, so that a long swapped run does not pull a median toward the other camera. An episode scoring at most 0.8 is flagged. The pair is compared only when its median score is at least 2.0, and a run needs 3 consecutive flagged episodes in report order. An episode with no picture for either camera ends a run. A pair with a run raises a `camera_swap` dataset warning, shown under Coverage on the report card, and a `report_only` warning finding `vision.swapped_vs_camera` on both swapped streams of each episode in the run. All three values are uncalibrated candidates.
- **Viewpoint change.** A camera is reported when its view changes between two groups of consecutive episodes. Each episode's sampled frames are reduced to one 16x16 picture per camera, the per-pixel median over the frames. A camera is judged over the episodes in report order that have a picture, and only with at least 10 of them. Each split into a first and a second group of at least 5 episodes is fitted as two groups: the split chosen is the one with the least summed squared distance of each episode's picture to its own group's mean, the first on a tie, because the groups' median pictures hardly move for one episode on the wrong side, so a split chosen by the score alone can sit an episode off. Its score is the RMS distance between the two groups' per-pixel median pictures, over the median across all episodes of each episode's RMS distance to its own group's median picture, with that denominator floored at 0.001 so that a simulator rendering a camera identically does not turn any difference into a change. The change is reported when the score reaches 1.5. A camera gets at most one change, its best split. With more than 200 episodes with a picture, only every `n // 200`-th split is fitted first, then every split within one such step of the best. A camera whose picture mostly changes within an episode is not judged: a pooled pixel is still in an episode when its SD over the sampled frames is below 0.02, and a camera whose median share of still pixels over its episodes is below 0.4 is left out, whatever its name. A change raises a `camera_viewpoint_change` dataset warning, shown under Coverage on the report card, naming the camera, the episode the change follows and the episodes on each side. It adds no finding, since neither group is defective. Both values and the cut are uncalibrated candidates.

  The score cannot tell a moved camera from a lasting change of scene or lighting. It also misses changes on a camera whose scene varies a lot between episodes: on aloha's fixed cameras, even a 25% shift or a 1.5x zoom stayed under the cut, and a 16 px horizontal shift on liftplace's agentview scored 1.21. Liftplace's simulated wrist camera reads 0.65 still and is judged; its clean score is 0.98.

  Measured on `lerobot/aloha_static_towel` (50 episodes, 4 cameras, revision `13ad96f5ed0e219e48c72471626a2e3d0eb5aeff`), `lerobot/cmu_stretch` (135 episodes), `lerobot/pusht` (206 episodes, 200 evenly spaced) and a LeRobot lift-and-place dataset (500 episodes, 200 evenly spaced), graded with kalanos 0.9.2 on the engine's own sampled 128x128 gray frames, 10 per episode. The revisions of the last three were not recorded. A change was injected at the midpoint of each camera's episodes: a shift of the picture by 16 px along one axis, or a 1.25x zoom. The scores below are those of the split with the best score, the highest over all splits, with the share of still pixels; the shipped rule places the split by the fit above and scores that one, which can only score lower:

  | Camera | Still share | Clean | 16 px x | 16 px y | 1.25x zoom |
  |---|---|---|---|---|---|
  | aloha `cam_high` | 0.47 | 1.04 | 1.32 | 1.32 | 1.24 |
  | aloha `cam_low` | 0.60 | 1.21 | 1.18 | 1.10 | 1.00 |
  | aloha `cam_left_wrist` | 0.02 | 1.06 | 2.46 | 1.65 | 1.57 |
  | aloha `cam_right_wrist` | 0.00 | 0.67 | 2.44 | 2.16 | 1.73 |
  | cmu_stretch `image` | 0.80 | 0.72 | 0.74 | 0.72 | 0.66 |
  | pusht `image` | 0.83 | 0.44 | 1.64 | 1.63 | 0.59 |
  | lift-and-place `agentview` | 0.87 | 0.23 | 1.21 | 3.15 | 2.02 |
  | lift-and-place `wrist` | 0.65 | 0.98 | 1.16 | 1.61 | 1.14 |

  Clean fixed cameras scored at most 1.21, and the aloha wrist cameras, which read 0.02 and 0.00 still, are the two moving cameras that would otherwise be reported. The per-pixel median signature scored the clean lift-and-place agentview at 0.23, against 0.47 for the mean picture, and an edge signature caught less on pusht and aloha. A cut of 1.3 leaves 0.09 over aloha `cam_low` clean, and 2.0 catches only the largest changes.

Quartiles are linear interpolations over every episode of the camera, the one under test included. A finding is critical and requests review under a scope that grades vision (`video_quality` or `sampled_video_quality`), and is a `report_only` warning otherwise, as a partial blur is under every scope; it never moves the 0-100 score. The blur and exposure rules are independent, and contrast scales a frame's fine and coarse detail alike, so a dimmed or brightened episode carries only the exposure finding unless its pixels are crushed or clipped. No absolute blur floor is set, because none separates the calibration datasets: the clean detail ratio of a camera has a median between 0.013 and 0.73, and clean `laplacian_var` ranges from 6.0 on aloha's `cam_right_wrist` to 1821 on cmu_stretch, while a 5x5 blur reaches up to 52.8 on cmu_stretch and 11.3 on aloha, and every frame dimmed to 0.2x, measured on the same 60 injected streams, up to 97.2 on cmu_stretch.

A camera with at least half its pixels at or below 5 in every compared episode is described as `dark`, and one with at least half at or above 250 as `white`. The trait requests nothing: lerobot/pusht, whose simulator renders on white, is described, not flagged. `Report.cameras` holds one summary per camera: its key, the episodes it appears in, whether blur and exposure were compared and why not, its median `laplacian_var` and `exposure_level`, its trait, the episodes flagged by each rule, the groups of episodes with repeated footage, and its visual variation.

Measured on `lerobot/aloha_static_towel` at revision `13ad96f5ed0e219e48c72471626a2e3d0eb5aeff`, retrieved 2026-09-30: 50 episodes of 500 frames (AV1, 640x480, 50 fps) of `cam_high` and `cam_left_wrist`, each summarised from 10 evenly spaced frames as the median native-luminance Laplacian variance and the median frame mean. Variants were applied to the decoded luminance before measuring.

| camera | clean laplacian_var, min / median / max | clean mean gray, min / median / max | 3x3 blur, median var | 0.5x dim, median var / mean | 2x bright, median var / mean |
|---|---|---|---|---|---|
| cam_high | 88.7 / 100.8 / 119.9 | 83.0 / 92.4 / 101.9 | 20.3 | 26.4 / 46.2 | 266.9 / 163.5 |
| cam_left_wrist | 27.2 / 35.6 / 44.6 | 100.1 / 105.3 / 113.8 | 8.6 | 9.9 / 52.6 | 120.6 / 180.5 |

The rates below compare `laplacian_var` for blur, not the detail ratio. Over every run of 4 to 10 consecutive clean episodes, the fence alone held a false positive in 5 to 9 of every 41 to 47 windows, and with the two gaps it held none on either camera. With the gaps, every injected 3x3 blur, 0.5x dim and 2x brightening was flagged at 5, 6, 8 and 10 episodes, while at 4 episodes some were missed (7 of 188 blurs on `cam_left_wrist`, 21 of 188 dims on `cam_high`).

The detail ratio was measured on 2026-12-30 on three sets of LeRobot datasets, from 10 evenly spaced frames of each camera stream decoded to gray, with a box blur applied to the decoded frames of one episode at a time, in every stream that raised nothing as recorded. An uncompared stream has fewer than 3 frames with coarse detail in the light. The rule was set on the first set and changed once after the second, to leave out frames without coarse detail; the third was drawn at random afterwards.

| set | datasets | cameras | streams | not compared | blurred / partly blurred as recorded | 5x5 / 9x9 / 15x15 blur flagged | second half blurred 5x5 / 15x15, either finding |
|---|---|---|---|---|---|---|---|
| design | 9 | 23 | 1,085 | 74 | 11 / 4 | 99.8% / 99.6% / 99.1% | 94% / 92% |
| held out | 13 | 33 | 1,380 | 15 | 0 / 0 | 93.2% / 93.9% / 92.3% | 92% / 88% |
| random | 11 | 28 | 714 | 0 | 0 / 0 | 100% / 100% / 100% | 98% / 94% |

- The design set is `lerobot/aloha_static_towel` (`13ad96f`), `lerobot/cmu_stretch` (`d845742`), `lerobot/pusht` (`7628202`), `allenai/12122025-tool-08` (`3face09`), `acrampette/third_arm_01` (`e26b2bf`), `frk2/handsoutreal` (`aa06ab3`), `JennyWWW/small_engine_worker1` (`e4d72d4`), `kimyg119/umi_test_v0` (`8789e22`) and `sir30na/record-test-20250717-160815` (`431a899`).
- The held-out set, up to 60 evenly spaced episodes each, is `1g0rrr/summit_grab_pcb_from_pile_center` (`bb3d675`), `lerobot/aloha_static_coffee` (`b144896`), `RoboCOIN/AI2_Alphabot_2_tidy_countertop` (`e7eb86c`, 10 episodes), `RoboCOIN/Agilex_Cobot_Magic_fold_towel_pink_tray` (`1ff28b5`), `nurtayev-d/cabinetsearch-1000ep` (`2df99ee`), `frainer/Task1_15fps_20260516_001532` (`cdf8643`), `geonmin-kim/rollout_groot_so101_mdrift_crop_step5500_move_the_red_cube_from_t_sync_0903_1443_20260903_144403` (`7f1256c`), `prateeks-iu/pick_sugar_fixed` (`0d1c572`), `RickRain/eval_0_3125_PI3` (`74d7e1d`), `lerobot/unitreeh1_fold_clothes` (`a0926b4`), `vibeyvibey/duct_tape_to_hand_dataset_v1` (`e40ae5d`), `WetLabRoboData/lerobot-data-cap` (`042c043`) and a LeRobot lift-and-place dataset.
- The random set comes from 22 public datasets of 10 to 120 episodes drawn from Hugging Face with seed 67, of which the first 11 to finish downloading were measured, so it leans towards small ones: `HITHY/eval_act_so100_test` (`41a7a48`), `LegrandFrederic/Orange-brick-lower-resolution` (`9a30cb7`), `Mohamedal/eval_act_so100_peach_multi_` (`c96b976`), `apayan/so100_key4` (`ad1fb23`), `bdharva/so100_long_test` (`cec485a`), `ipa-intelligent-mobile-manipulators/gello_hand_sim` (`9b4c713`), `therarelab/eval_diff_med_dis_60E_120k_1` (`0224274`) and `villekuosmanen`'s `agilex_paper_on_second_layer` (`82d9db8`), `agilex_pour_water_dark_meeting_room` (`facb7e8`), `agilex_tian_put_red_book_top` (`f80dad9`) and `pick_2_snackbars` (`21b94f6`).
- All 11 streams flagged as blurred are out of focus by eye: nine episodes of `frk2/handsoutreal` `top` and episodes 3 and 5 of `sir30na/record-test-20250717-160815` `top`. Of the 4 partly blurred, 3 are out of focus for part of the episode, and episode 43 of `kimyg119/umi_test_v0` `wrist_right_cur`, a dark view, is unclear.
- Comparing `laplacian_var` instead flagged 3 streams in the held-out set and 3 in the random one, all in focus on a plain view.
- Replacing the variance comparison by the ratio alone left 115 of the blurs that it or `sharpness_score` had flagged without any finding, out of 20,250 over the full and second-half blurs of the three sets. The low detail warning brings them down to 56, 52 of them in `kimyg119/umi_test_v0`, whose wrist cameras face a blank box or the dark. It was raised for at most 8 of the 3,179 streams as recorded. Neither count holds the 30 blurs applied to lift-and-place episodes whose footage is corrupt as recorded, which other findings send to review.

Its limits:

- a camera out of focus in every episode is its own reference, so it is not flagged;
- a camera whose ratio varies widely between episodes hides a blurred one: on `frainer/Task1_15fps_20260516_001532` (revision `cdf8643`) `front`, whose clean ratio spans 0.019 to 1.98, no injected blur was flagged by the blur rule. Such an episode may raise only the partial blur warning, with a share of up to 100%;
- with 3 measured frames, a single soft one is enough for the partial blur warning, whose `n_measured` gives the count;
- a blur over part of an episode whose view is nearly plain can leave its frames with too little coarse detail to measure, and raise nothing;
- a nearly black view usually has too few frames to be compared;
- the ratio depends on the camera's resolution, so it compares a camera only with itself.

`cameras[].visual_variation` says how much a camera's footage changes between episodes. Each episode's sampled frames, the positions blur and exposure measure, decoded as 128x128 gray, are average-pooled to 16x16 and scaled to 0-1, so it decodes nothing more. Its `value` is the root mean square, over every pair of the camera's episodes, of the RMS difference between their pooled frames. It is computed from running per-pixel sums while episodes are graded, so no pair is compared and no episode's frames are kept. Two episodes that show the same footage read 0 apart.

Motion in view counts as change: an arm crossing a fixed scene makes the episodes read varied, as a change of room or objects does. The value compares episodes within one camera. Two cameras' or two datasets' values do not rank them, since resolution, framing and how much of the view moves all set the scale. It is descriptive: no score, grade or threshold reads it.

It covers the episodes whose read decoded every sampled frame, grouped by how many frames were sampled, and `episodes` says how many the largest group holds. Of two groups of equal size, the one met first in episode order is covered. A full frame scan pools the same frames a sample takes. Only a camera's first stream in an episode counts. It is unavailable, with `value` null and the reason in `reason`, when fewer than two episodes have a complete read with the same number of frames.

Measured on six LeRobot v3.0 datasets, retrieved 2026-10-27, 50 evenly spaced episodes each, 10 evenly spaced frames per episode, against a control per camera of 50 copies of one episode with Gaussian noise of SD 2.55 (1% of 255, `numpy.random.default_rng(42)`): every one of the 11 real cameras read above its control, from about 3x on usc_cloth_sim (0.0055 against 0.0018) to over 100x on cmu_stretch and aloha_static_towel. Pooling the frames cost about 0.19 ms per camera per episode.

| Dataset | Revision |
|---|---|
| lerobot/cmu_stretch | `d84574233973ea9a292babd008256d2290a3f96e` |
| lerobot/berkeley_autolab_ur5 | `c4e26a697fc4c04776b0558f83e563d14be0109f` |
| lerobot/pusht | `7628202a2180972f291ba1bc6723834921e72c19` |
| lerobot/aloha_sim_transfer_cube_human | `6a43d500f101255823a9d2b9dc244eeb01a2cd31` |
| lerobot/usc_cloth_sim | `6c4fb6acf8a6db8c4d0692b318023272c4967b5f` |
| lerobot/aloha_static_towel | `13ad96f5ed0e219e48c72471626a2e3d0eb5aeff` |

Two views of one scene, a stereo pair, look alike in most episodes, so their median score stays under 2.0 and the pair is not compared. The key names are not used for this: aloha's `cam_left_wrist` and `cam_right_wrist` are distinct cameras and are compared. Known limits: a swap covering more than about a quarter of a pair's episodes can pull the median pictures toward the other camera and be missed, and a close-range stereo pair whose two views differ a lot reads above 2.0 and is compared.

The swap values were set on probes that sampled 10 evenly spaced frames per episode, not the engine's exact decode, retrieved 2026-11-13. On `lerobot/aloha_static_towel` at `13ad96f5ed0e219e48c72471626a2e3d0eb5aeff` (50 episodes, 4 cameras, 6 pairs) and on a 500-episode LeRobot lift-and-place dataset (100 evenly spaced episodes, 2 cameras, 1 pair; its revision was not recorded), the 7 real pairs had median scores of 2.38 to 4.59, and emulated stereo pairs of static views 1.05 to 1.90. Injected runs of 1 to 5 swapped episodes scored at most 0.78, and clean episodes at least 1.20.

### Container hints

After every episode is graded, each camera's video files are compared across the dataset, and the container settings that hint at a re-compressed copy or at footage that loads wrongly are reported as dataset warnings. No hint changes a score, gate or eligibility decision, and the report card shows each under Coverage. A file counts once however many episodes it holds.

- **Bitrate.** Files of one camera with the same width, height and frame rate are compared when the group holds at least 5. A file is reported as `low_bitrate` when its bitrate is below 0.25x the median of the group's other files, and as `high_bitrate` when it is above 3x. Both thresholds are candidates. The low one is uncalibrated. The high one was measured on one simulated dataset, where the highest file outside a separately encoded batch sat at 1.69x its camera's median and the batch started at 3.2x. Cameras are not compared with each other: the same resolution carries bitrates from 194 to 5434 kbps across cameras of one dataset.
- **Rotation.** A file whose first frame carries a non-zero display rotation is reported as `rotation`, with the angle in degrees counterclockwise.
- **HDR.** A file whose transfer characteristic is `smpte2084` (PQ) or `arib-std-b67` (HLG) is reported as `hdr_transfer`. Wide primaries alone are not a hint.
- **Interlacing.** A file whose first frame is interlaced is reported as `interlaced`. The field order is not read.

---

## cross_stream

Whether streams recorded together agree about when things happened. This family only becomes possible with episodes. While each file was analysed independently there was nothing to compare.

| Metric | Level | Requires | Unit | Definition | Threshold |
|---|---|---|---|---|---|
| `sync_error_ms` | EPISODE | two streams with real clocks | ms | Mean time gap between each sample of one stream and the nearest sample of another. | good < 20 ms |
| `multi_camera_skew_ms` | EPISODE | two or more image streams | ms | Spread of capture times across cameras that should be simultaneous. | *to define* |
| `finger_sync_frames` | EPISODE | multi-finger joint streams | frames | Skew between fingers of one hand. | good < 1 frame |

A stream whose timestamps were synthesised from a declared rate rather than recorded cannot support a latency claim, since the answer would restate the rate. Such a finding is reported with reduced confidence.

---

## coverage

Whether the dataset is varied enough to train on. Five hundred near-identical demonstrations teach a model less than fifty varied ones. The only family that asks about the dataset rather than about a recording.

| Metric | Level | Unit | Definition | Threshold |
|---|---|---|---|---|
| `anomaly_spike_pct` | EPISODE | % | Compress the state signals and measure how badly each moment reconstructs; report the share that do not fit the recording's own dominant patterns. | *to define* |
| `coverage_entropy` | DATASET | nats | Project states onto their two most informative directions and take the entropy of the histogram. Low means the same motion repeated. | *to define*; report-only meanwhile |

`anomaly_spike_pct` finds candidate incidents without labels: collisions, sensor glitches, dropped objects. It is a cheap linear stand-in. A learned detector is a later question and would run as a background job rather than in the interactive path.

---

## schema

Whether Kalanos read the file the way its format declares it. The metrics run at every tier and grade in every scope. `feature_mismatch_count` compares the data file's schema with the format's own declaration, without reading any column's values. The two layout metrics compare an episode's metadata with the `episode_index` and `index` columns of its data, read on their own. `stats_mismatch_count` and `element_count_mismatch_count` are the exceptions: the first reads every numeric column's values and the second every List or Array column of numbers, so they run only at the tiers that read numeric payloads.

| Metric | Family | Level | Unit | Definition | Threshold |
|---|---|---|---|---|---|
| `feature_mismatch_count` | schema | EPISODE | features | The number of declared features the episode's data file disagrees with. A feature disagrees when its column is missing, when the column stores another dtype family than declared, or when it is a fixed-size array of another shape than declared. Families compare the innermost stored type, past List and Array wrappers, and ignore width: `float16`/`float32`/`float64` match any float, `int8` to `uint64` any integer, `bool` Boolean, `string` String, and `language` a Struct, String or Null (an annotation column of empty lists). A declared dtype outside these is checked for presence only. Video and image features are not compared, and a variable-length list carries no shape to compare. The evidence names each column, how it disagrees, both dtypes and the file. **Not applicable** when the format declares no column schema. Blocks through the contract route. | good = 0.5, bad = 1: the count is a whole number, so any mismatch is critical · contract |
| `episode_file_mismatch` | schema | EPISODE | episodes | 1 when the data file an episode's metadata names holds none of its rows, whether another data file holds them or none does, else 0. The LeRobot v3 adapter scans the other data files only when an episode is missing from the file its metadata names, reading the `episode_index` column, and `index` when the data has it. It scans once per grade and reuses the result for every later miss. The LeRobot v2 adapter compares the file `data_path` names for each episode `meta/episodes.jsonl` lists with the files on disk that match `data_path`. The evidence names the pointed file, the files that hold the rows and, on a mismatch, the `effect` the adapter states: what the format's own tooling does with the episode. For LeRobot v3, loading only that episode finds no rows, and `delete_episodes` and `split_dataset` raise `KeyError`. When the named file does not exist, the evidence carries `pointed_path_exists: false` and no `effect`. **Not applicable** when the format names no data file per episode, or when the episode has no metadata row naming one. Blocks through the contract route. | good = 0.5, bad = 1: the value is 0 or 1, so any mismatch is critical · contract |
| `episode_not_in_metadata` | schema | EPISODE | episodes | 1 when an episode has rows in the data and no row in the episode metadata, else 0. The LeRobot v3 adapter collects the episodes each data file holds from the files it reads for the metadata rows, and scans the data files no metadata row names for the `episode_index` column alone. It yields each episode found only in the data after the others, with no streams. The LeRobot v2 adapter reads the episodes `meta/episodes.jsonl` lists and those the files matching `data_path` name, and grades one with no line in that file from its own data file, in full; without `meta/episodes.jsonl`, every episode has no metadata row. The evidence names the files that hold its rows. For LeRobot v3, checked only on a full read, since a sampled read cannot see the whole inventory; the LeRobot v2 adapter lists the whole inventory on any read, so a sampled read includes such episodes in index order. **Not applicable** when the format names no data file per episode. Blocks through the contract route. | good = 0.5, bad = 1: the value is 0 or 1, so any such episode is critical · contract |
| `episode_index_repeated` | schema | EPISODE | episodes | 1 when the episode's `episode_index` appears in more than one row of the episode metadata, else 0. The LeRobot v3 adapter loads each such row with id `row<k>_episode_<idx>`, where k is the row's position across the metadata files in path order, and compares no stored statistics for it. The evidence gives the row count and the data file the row names. The LeRobot v2 adapter does not detect an `episode_index` repeated across lines of `meta/episodes.jsonl`: it reads one episode per index and reports 0. **Not applicable** when the format names no data file per episode, or for an episode with no metadata row. Blocks through the contract route. | good = 0.5, bad = 1: the value is 0 or 1, so any such episode is critical · contract |
| `camera_not_indexed_count` | schema | EPISODE | cameras | The number of video features the source declares that its episode index has none of the columns for: for LeRobot v3, `videos/<key>/chunk_index`, `file_index`, `from_timestamp` and `to_timestamp`. For LeRobot v2, the declared video features with no mp4 matching `video_path` filed under their name, counted when the folder `video_path` starts with exists. Such a camera names no video file, so it is not read as video, and no camera the index does name is matched to it. A camera with some of those columns but not all is refused. The evidence lists those cameras and the cameras the index names that the source does not declare, and the `camera_name_mismatch` dataset warning names both. **Not applicable** when the format names no file per camera, neither through its episode index nor through per-episode video folders, or for an episode with no index row. Blocks through the contract route. | good = 0.5, bad = 1: the count is a whole number, so any such camera is critical · contract |
| `index_range_mismatch_count` | schema | EPISODE | fields | The number of the episode's `dataset_from_index`, `dataset_to_index` and `length` that disagree with its rows in the data: the lowest `index`, one past the highest, and the difference of the two. `length` is compared with the range found, so a declared range that agrees with itself can still be reported. The evidence gives each field's declared and found values and the files that hold the rows. **Not applicable** when the format names no data file per episode, when the metadata lacks one of the three fields, when the data has no `index` column, or when the episode has rows in no data file. Blocks through the contract route. | good = 0.5, bad = 1: the count is a whole number, so any mismatch is critical · contract |
| `stats_mismatch_count` | schema | EPISODE | features | The number of features whose stored per-episode statistics disagree with the episode's data, the statistics training reads to normalise its inputs and outputs. `min`, `max`, `mean`, population `std` (ddof 0) and `count` are recomputed per element from the episode's rows, in float64. A statistic matches when every element satisfies `abs(found - stored) <= 1e-6 + 1e-3 * abs(stored)`, and a stored infinity or NaN matches only the same value; `count` must equal the row count exactly, and a stored value of another length than the recomputation, or one that holds anything other than numbers, is a mismatch. Every numeric or Boolean column of the data with stored stats is compared, index and clock columns included; video and image features, whose statistics LeRobot computes from sampled frames, are not, nor is a column whose rows hold different numbers of elements. LeRobot v2.1 stores the statistics in `meta/episodes_stats.jsonl` and v3.0 in the `stats/<feature>/<stat>` columns of `meta/episodes`. The evidence names the file the statistics were read from, the number of features compared, and each mismatched statistic with its stored and recomputed values. **Not applicable** for LeRobot v2.0, whose `meta/stats.json` holds dataset-wide statistics only, for an episode with no stored statistics, and at the metadata tier. Report-only: stale statistics make training normalise with wrong values, but the recorded data is sound and regenerating the statistics fixes it. | report-only |
| `element_count_mismatch_count` | schema | EPISODE | frames | The number of frames in which a feature holds another number of values than its declared shape, counted once per frame and feature. A feature declares one channel per value of its shape, read row-major, so `[1, 3]` gives 3 channels and `[2, 2]` gives 4, and each List or Array column of numbers is flattened the same way before its values are counted. A feature with any malformed frame is not graded: its channels are unassessed with a reason such as `action declares 7 values per frame, stores 12`, and a `channel_width_mismatch` dataset warning names the feature and both widths. A null row is a missing value and is not counted. The evidence names the data file and the number of features compared, and for each mismatched feature its expected count, how many frames disagree, and the first 10 of them in frame order with the count found and a line such as `ee.position frame 1: expected 3, found 2`. A frame is named by its `frame_index`, or by its row position when the data has none. **Not applicable** for a format that declares no shape per feature, and at the metadata tier. Blocks through the contract route. | good = 0.5, bad = 1: the count is a whole number, so any mismatch is critical · contract |

## calibration and annotation

Two families the taxonomy supports. `annotation` holds three metrics; `calibration` has none yet.

| Metric | Family | Level | Unit | Definition | Threshold |
|---|---|---|---|---|---|
| `task_instruction_missing` | annotation | EPISODE | flag | The episode carries no task instruction, or only an empty or whitespace one. **Not applicable** when no episode in the dataset carries one: a dataset never annotated with language is not missing anything. | Report-only under the default policy: the report lists the episodes without one in a `task_instruction_missing` dataset warning. `language_conditioned` blocks them. Whenever any episode carries an instruction, the report also adds a `task_label_not_assessed` dataset warning, since no metric checks that an instruction matches what the episode records. |
| `task_instruction_generic` | annotation | EPISODE | flag | Any non-blank instruction of the episode is too vague to tell a policy what to do. Each is normalised (lowercased, inner whitespace collapsed, trailing `.!?,;:` dropped) and is generic when it matches a placeholder (`do the task`, `default task`, `none`, `null`, `n/a`, `todo`) or is punctuation alone, or else is a single word: `Hold` is flagged, `Pick up the red cube` and `Fold towel` are not. The evidence lists each generic instruction as written with the rule it matched (`placeholder` or `one_word`). **Not applicable** when no episode in the dataset carries an instruction, or when this episode carries only blank ones, which `task_instruction_missing` reports. | Report-only, no band: a vague instruction is something to inspect, not a defect, and a one-word label can be specific. |
| `episode_end_not_done` | annotation | EPISODE | flag | The episode's last row, in source order, has `next.done=false`. **Not applicable** when the episode carries no Boolean `next.done` column, its data was not read, or its last row's `next.done` is null. | Report-only: a dataset step sends the episode to review, and only when at least one episode in the dataset ends with `next.done=true`. The finding names the last row's `frame_index`. |

Instructions are read by the adapters — LeRobot v2/v3 from each episode's task list in `meta/`, HDF5 from an episode group's `task`, `language_instruction`, `instruction`, `lang` or `language` attribute — and every episode's instructions are in the report (`tasks`), so a reader sees what each was told. The placeholder list and one-word rule of `task_instruction_generic` are uncalibrated candidates, and a blank instruction is left to `task_instruction_missing`.

`calibration` asks whether what is needed to interpret the data is present: frame conventions documented, camera intrinsics recorded, filter cutoffs stated, extrinsics available. The reference type catalogue names these repeatedly as quality concerns, and they are checks on metadata rather than on signals.

`annotation` asks whether labels are sound: inter-rater agreement, class balance, temporal boundary precision, leakage across train and test splits. Relevant only to datasets that carry labels at all.

Both are declared so that the family list is stable and the policy schema does not change when they are filled. `missing_family: skip` means a family with no graded metric costs nothing.

---

## Scoring

Each metric is graded against a **band**: the `good` and `bad` threshold pair for that metric, keyed by taxonomy type in `policy.yaml`, with a `default` band as the fallback for a type the policy does not name specifically. A value at or beyond `good` scores 100; at or beyond `bad`, 0; between them it interpolates linearly to a number from 0 to 100.

A band needs **both bounds** to grade. A band missing a bound, a metric with no band at any tier, and a metric the policy marks `report_only` all stay `report_only`: measured, not judged.

### Band values at a glance

The working defaults for the graded metrics, gathered in one place for orientation. **The authoritative, current values live in `src/kalanos/assets/policies/default.yaml` — where this table and that file disagree, the file wins.** Every *candidate* value is unconfirmed against real recordings (see the candidate note at the top of this file); only `drop_rate` is decided.

| Metric | Applies to | good | bad | Status |
|---|---|---|---|---|
| `drop_rate` | default | 1% | 5% | decided |
| `sample_gaps` | default | 0.001 | 1 | candidate · a ratio to the nearest review limit, so any missing sample warns |
| `effective_hz` | default (deviation from nominal) | 10% | 25% | candidate |
| `recorded_hz` | default (deviation from the declared rate) | 1% | 3% | candidate |
| `dt_jitter_ms` | default | 5 ms | — | candidate · one-sided, so report-only |
| `monotonic_violations` | default | 0.5 | 1 | decided · the count is a whole number, so any repeated or backwards step is critical |
| `missing_pct` | default | 0.5% | 5% | candidate |
| `flatline_pct` | default | 50% | 90% | candidate, revised against real 50 Hz teleoperation · reward signals and action commands exempt |
| `spike_pct` | default & joint_velocity | 0.1% | 2% | candidate · frame rewards exempt |
| `snr_db` | default | 30 dB | 15 dB | candidate |
| `snr_db` | joint_velocity | 20 dB | 10 dB | candidate |
| `snr_db` | joint_acceleration | 12 dB | 6 dB | candidate |
| `snr_db` | joint_torque | — | — | report-only: motor-current channels read 8–15 dB on real ALOHA arms in every episode |
| `rotation_snr_db` | default | 30 dB | 15 dB | candidate |
| `dead_taxel_pct` | default | 2% | 10% | candidate |
| `hysteresis` | default | 0.05 | 0.20 | candidate |
| `mean_jerk_norm` | default | 0.1 | 0.5 | candidate · low confidence · **report-only** (see *Jerk metrics are report-only*) |
| `max_abs_jerk` | default | 0.1 | 0.5 | candidate · low confidence · **report-only** (see *Jerk metrics are report-only*) |
| `hf_vibration_ratio` | default | 0.1 | 0.3 | candidate · low confidence · **report-only** (see *`hf_vibration_ratio` is report-only*) |
| `sharpness_score` | default | 0.73 | 0.55 | calibrated (see *Calibration*) · higher is better |
| `frame_count_vs_timebase` | default | 1% | 5% | candidate |
| `camera_stream_present` | default | 1 | 0.5 | contract · higher is better |
| `frames_readable` | default | 1 | 0.5 | contract · higher is better |
| `delivery_spec_met` | default | 1 | 0.5 | contract · higher is better |
| `corrupt_frame_pct` | default | 1% | 10% | candidate · contract |
| `feature_mismatch_count` | default | 0.5 | 1 | contract · lower is better |
| `episode_file_mismatch` | default | 0.5 | 1 | contract · lower is better |
| `episode_not_in_metadata` | default | 0.5 | 1 | contract · lower is better |
| `episode_index_repeated` | default | 0.5 | 1 | contract · lower is better |
| `camera_not_indexed_count` | default | 0.5 | 1 | contract · lower is better |
| `index_range_mismatch_count` | default | 0.5 | 1 | contract · lower is better |
| `frozen_frame_pct` | default | 0.01% | 10% | calibrated (see *Calibration*) |
| `exposure_shift_pct` | default | 10% | 40% | calibrated (see *Calibration*) |
| `exposure_level` | default | — | — | reported, no band |
| `blank_frame_pct` | default | — | — | reported, no band |
| `contrast_score` | default | — | — | reported, no band |
| `dark_frame_pct` | default | — | — | reported, no band |
| `bright_frame_pct` | default | — | — | reported, no band |

Metrics not listed are either `report_only` (`drift`, `p99_torque`, `max_torque`, `mean_torque`, `energy_proxy`, `idle_lead_s`, `longest_mid_pause_s`, `idle_tail_s`, `suggested_inspection_range_s`, `end_motion_ratio`, `robot_idle_s`, `arm_idle_s`, `hf_vibration_ratio`, `velocity_spike_pct`, `log_dimensionless_jerk`, `pts_defect_pct`, `max_gap_s`, `camera_sync_skew_ms`, `video_format_consistency`, `cut_count`, `dropped_chunk_count`, `video_control_lag_ms`, `still_scene_pct`, `task_instruction_missing`, `task_instruction_generic`, `episode_end_not_done`, `stats_mismatch_count`, and `vel_saturation_pct` / `limit_proximity_pct` until a declared limit is wired in) or still *to define* (`action_chatter`, `still_drift`) — none of them grade.

An episode counts each metric once, at its worst channel, stream or camera. Its family scores are weighted means of those metrics, and its score is a weighted mean of its family scores, renormalised over the families that scored, minus a capped penalty per distinct failing metric. The dataset averages its episodes.

### Readiness

The dataset's headline number is **readiness**, from 0 to 100, in the report's `readiness` section:

```text
Readiness is defined only when the declared inventory is complete,
all episodes are evaluated, and every episode is pass or blocked.
A blocked episode contributes 0; a passing episode contributes its quality.
Review or unknown episodes leave readiness undefined.

readiness = sum of contributions / expected episode count
```

Only an authorized blocking consequence blocks an episode. Critical severity alone does not supply that authorization. `passing_quality` describes passing episodes; when none pass it is null. Review and required missing evidence cannot be converted into a high readiness score by averaging the remaining episodes.

Readiness is an index of technical readiness under the evaluated checks, not a prediction of training success.

**Letter grades are deprecated** since 0.6.5. Reports still carry `score.grade` (from the bands A ≥ 90, B ≥ 80, C ≥ 70, D ≥ 60, F below, in `policy.yaml`'s `letters`), `gate.cap` and `gate.uncapped_grade` for compatibility; nothing presents them and they drive no decision. `gate.pruned_grade` and `gate.train_ready_after_pruning` were removed in 0.7.0.

Every score also carries a **graded fraction**: of the metrics that could have been graded at a node, how many actually were. A metric that resolved to a grade counts toward it; a metric left `report_only` for want of a band counts against it; `not_applicable` results and metrics that are `report_only` by design (`p99_torque`, `energy_proxy`, `drift`) are excluded from the denominator entirely, since a metric that was never meant to grade here is not a gap. An A over a graded fraction of 0.15 is a different claim from an A over 0.95, and the report carries the number so a reader can tell them apart. (Not to be confused with the `coverage` family; the policy key drafted as `min_coverage` is a candidate for renaming to `min_graded_fraction` to keep the two apart.)

**`train_ready` is a compatibility field** since schema 7. No score threshold sets it. At episode level it mirrors the episode's `eligibility` (`true` pass, `false` blocked, `null` review or unknown); at every other level it is `null`. Read the eligibility, not the boolean — see `docs/DECISIONS.md`.

### The dataset gate

A mean lets a minority of bad episodes hide: eight glitched episodes in fifty still average to 98. Since schema 7 the gate decides nothing: each episode carries one authoritative `eligibility`, decided once after every metric has run (`kalanos.analysis.scoring.eligibility`), and the gate lists the `blocked` ones in `failing_episodes`, why each blocks, and the mean quality of the rest (`pruned_score`, a description of a candidate selection, not a sufficiency claim).

**An episode is blocked** when a finding carries the consequence `block`. A finding's *severity* is the assessment its bands assigned; its *consequence* is what the policy says that does to eligibility, and the two are recorded separately. A `critical` statistical result is a candidate for blocking and resolves to review without accepted, matching calibration. Two routes justify a block: a **contract** violation (a declared invariant broken with direct evidence) needs no statistical calibration; a **statistical** rule needs a structured accepted manifest matching its detector, thresholds, binding and scope. Calibration enforcement is always on and cannot be disabled. An explicit `consequence: review` remains review.

**Prevalence exempts nothing.** A blocking finding on every episode of one task is reported in `gate.task_traits`, and one on (nearly) every episode of the dataset in `gate.dataset_traits`, so a reader sees the pattern — but the episodes stay blocked. The report cannot tell a recording convention from corruption in every episode; a scoped policy rule may exempt a finding explicitly, the gate never does on its own. (Before schema 7 both traits exempted; grading `lerobot/cmu_stretch` under the old rule turned 135 blocked episodes into 0, which a defect in every episode would also have done.)

**Gripper channels.** A channel the dataset names as a gripper inside a wider vector (ALOHA's `left_gripper` in `observation.state` or `action`) grades under the gripper type for its stream: `proprio.gripper_width` for state, `action.gripper_command` for actions. A gripper holds open or closed for most of an episode and then snaps, which the stuck-sensor check would call stuck and the noise check would call noise (ALOHA's grippers, carrying a battery or a towel, read 90–99% unchanged and −2 to 15 dB), so for grippers both are reported, not graded; the spike check still grades them, so a glitching gripper produces a finding that reviews by default and blocks only with accepted matching calibration. A gripper's motor current keeps its torque type. A channel named with `finger` (UR5e's `finger_joint.pos`) is a gripper too, unless it also names a digit (`index_finger_joint_0`). Names come from the dataset: LeRobot's `info.json` declares them as a list, nested under a label (`"names": {"motors": [...]}`), or as a list holding one list (`"names": [[...]]`), and all three are read. An unnamed gripper cannot be told from any other channel and grades as one. A JointState or JointTrajectory channel in an MCAP bag takes its type from the message field instead, so a joint named with `finger` or `gripper` stays a joint position or joint position command unless the topic is mapped to `proprio.gripper_width`.

**Hand channels.** A channel named with `hand` and a digit (`kLeftHandThumb`) in an untyped state vector grades as `proprio.finger_joint_state`. `flatline_pct` is reported for it, not graded, because a hand's digits hold a grasp for most of an episode. `spike_pct` and `snr_db` still grade it.

**Computed and annotation features.** A feature computed from the recorded state, such as RoboCOIN's end-effector direction and speed levels, gripper mode and activity flags, or its forward-kinematics end-effector pose, grades as `derived.computed_feature`. A per-frame subtask label grades as `annotation.phase_boundary`. Both hold or step by construction, so `flatline_pct`, `spike_pct` and `snr_db` are reported, not graded, for them. RoboCOIN's gripper open fraction grades as a gripper: `proprio.gripper_width` for state, `action.gripper_command` for actions. A LeRobot feature with a `goal_position` segment in its key (`skill.goal_position.joint`) grades as `task.goal_position`, a held target: `flatline_pct` and `snr_db` are reported, not graded.

*Historical diagnostic evidence*: the former blocking rule was tested on twelve datasets — six synthetic with planted defects, where it caught every planted glitched episode (41 of 41) and blocked no clean one, and six LeRobot hub datasets — then revised against real 50 Hz teleoperation (ALOHA, Unitree H1), but it is unconfirmed against labelled real-world failures.

*Deprecated*: the gate also still writes a letter cap by the share of blocking episodes (up to 5%: none; 15%: B; 30%: C; more: D), `gate.cap` and the capped `score.grade`, for 0.6 compatibility. The 5% allowance is what sets the dataset-trait share above; the cap itself is removed in 0.7.0.

**Every gated report states what readiness rests on** (`gate.coverage` and `gate.summary`): the families graded, the median checks per episode, and every metric that could not observe most of the data, with its reason. A readiness of 100 graded on integrity alone over 13 checks per episode, with timing not observable, says so beside the number. Required capabilities and metrics must be evaluated before an episode can pass. Optional missing capabilities do not invent a score penalty, but remain visible in the separate coverage ledger. Required acquisition timing, for example, stays unknown without usable producer capture evidence.

`language_conditioned`, selected with `KALANOS_POLICY_PATH=language_conditioned`, extends the default for datasets that train a vision-language-action model: there `task_instruction_missing` grades, so an episode without its instruction is blocking. Under the default policy, the report only lists those episodes in a dataset warning.

**Context and reference evidence.** `snr_db` is a smooth/residual diagnostic, not a sensor-health measurement; see *Noise-floor reference* above, under `integrity`, for exclusions, the reference contract and decision behavior.

Weights are relative integers set in `policy.yaml`: ~1 is supporting evidence, ~3 a standard core check, ~5 a defect that directly corrupts training.

A metric's `overrides` change its `weight` or `report_only` under some scopes. Each override names its scopes in `when`, by capabilities the scope requires none of, and no two overrides on one metric may set the same key:

```yaml
vision.frame_count_vs_timebase:
  weight: 4
  overrides:
    - when:
        capabilities_none: [video_quality, sampled_video_quality]
      weight: 0
```

A policy that `extends` another keeps each metric's `weight`, `core`, `route`, `graded_in_every_scope` and `overrides` from its base unless it sets them, so retuning a metric's bands keeps how it blocks and where it grades.

The episode score is built from its metrics directly:

- Each metric counts once per episode, at the points of its worst channel, stream or camera. One failing channel among twelve costs the metric's full share, as it would on a single-channel stream. Unmapped streams count like any other.
- A family's score is the weighted mean of those worst-subject points over its metrics that graded.
- A family scores in an episode only when at least one of its *core* metrics graded (`core: true` in `policy.yaml`, marked in the table below); its other graded metrics then renormalise around it. A family whose policy marks no metric core scores whenever any of its metrics graded.
- The episode score is the weighted mean of its family scores, by the family weights, renormalised over the families that scored.
- `fail_penalty`, when a policy sets one, subtracts once per metric whose worst subject scored 0, however many subjects failed it.

Channel and stream scores are for display. They fold only their own node's metrics the same way, and a stream averages its channels and its own metrics equally. The dataset score and the dataset's family scores are the mean over the episodes that scored them. For each family, the dataset also reports how many of those episodes scored below the policy's `low_episode_score` (70 by default) and the lowest of them (`score.family_tails`). Neither changes a score.

The report records, per metric, how many subjects it graded and how many it flagged (`score.metrics`). The dataset count is of distinct channels, streams or cameras, with the number of episodes the metric flagged; the card's *Flagged channels* section and `kalanos inspect` show it.

`report_only` and `not_applicable` results are excluded from the denominator, because a metric that could not run must not silently cost points. A report-only metric's weight takes effect once the metric grades.

| Family | Metric | Weight | Core |
|---|---|---|---|
| timing | `effective_hz` | 5 | true |
| timing | `drop_rate` | 4 | true |
| timing | `sample_gaps` | 0 | false |
| timing | `recorded_hz` | 0 | false |
| timing | `monotonic_violations` | 4 | false |
| timing | `dt_jitter_ms` | 3 | false |
| timing | `recorded_drop_estimate` | 2 | false |
| timing | `recorded_dt_spread_ms` | 1 | false |
| integrity | `missing_pct` | 4 | true |
| integrity | `flatline_pct` | 4 | true |
| integrity | `spike_pct` | 4 | true |
| integrity | `dead_taxel_pct` | 3 | true |
| integrity | `snr_db` | 2 | false |
| integrity | `rotation_snr_db` | 2 | false |
| integrity | `hysteresis` | 2 | true |
| integrity | `drift` | 1 | false |
| motion | `log_dimensionless_jerk` | 5 | false |
| motion | `velocity_spike_pct` | 4 | false |
| motion | `action_chatter` | 2 | false |
| motion | `vel_saturation_pct` | 2 | false |
| motion | `hf_vibration_ratio` | 2 | true |
| motion | `mean_jerk_norm` | 1 | false |
| motion | `max_abs_jerk` | 1 | false |
| motion | `still_drift` | 1 | false |
| motion | `limit_proximity_pct` | 1 | false |
| motion | `p99_torque` | 1 | false |
| motion | `max_torque`, `mean_torque`, `energy_proxy` | none, report-only | false |
| motion | `idle_lead_s`, `longest_mid_pause_s`, `idle_tail_s`, `suggested_inspection_range_s`, `end_motion_ratio`, `robot_idle_s`, `arm_idle_s` | none, report-only | false |
| motion | `gripper_transitions`, `gripper_transitions_per_s`, `grasp_attempts`, `regrasp_candidates`, `suspected_empty_grasps`, `pick_place_stages` | none, report-only | false |
| vision | `frozen_frame_pct` | 6 | true |
| vision | `sharpness_score` | 5 | true |
| vision | `blank_frame_pct` | 5 | false |
| vision | `frame_count_vs_timebase` | 4 | true |
| vision | `cut_count` | 4 | false |
| vision | `dropped_chunk_count` | 4 | false |
| vision | `exposure_shift_pct` | 3 | true |
| vision | `dark_frame_pct` | 3 | false |
| vision | `bright_frame_pct` | 3 | false |
| vision | `max_gap_s` | 3 | false |
| vision | `pts_defect_pct` | 2 | false |
| vision | `contrast_score` | 2 | false |
| vision | `camera_sync_skew_ms` | 2 | false |
| vision | `video_format_consistency` | 1 | false |
| vision | `camera_stream_present` | 0, a contract gate that never moves the score | false |
| vision | `frames_readable` | 0, a contract gate that never moves the score | false |
| vision | `delivery_spec_met` | 0, a contract gate that never moves the score | false |
| vision | `corrupt_frame_pct` | 0, a contract gate that never moves the score | false |
| vision | `exposure_level` | none, report-only | false |
| vision | `video_control_lag_ms` | none, report-only | false |
| vision | `still_scene_pct` | none, report-only | false |
| schema | `feature_mismatch_count` | 0, a contract gate that never moves the score | false |
| schema | `episode_file_mismatch` | 0, a contract gate that never moves the score | false |
| schema | `episode_not_in_metadata` | 0, a contract gate that never moves the score | false |
| schema | `episode_index_repeated` | 0, a contract gate that never moves the score | false |
| schema | `camera_not_indexed_count` | 0, a contract gate that never moves the score | false |
| schema | `index_range_mismatch_count` | 0, a contract gate that never moves the score | false |
| schema | `stats_mismatch_count` | none, report-only | false |
| schema | `element_count_mismatch_count` | 0, a contract gate that never moves the score | false |
| annotation | `task_instruction_missing` | 5 | true |
| annotation | `task_instruction_generic` | none, report-only | false |
| annotation | `episode_end_not_done` | none, report-only | false |

Family weights: integrity 3, timing 2, motion 2, vision 2, annotation 1.

## Benchmarking metrics

```bash
kalanos benchmark                                                    # the two pinned reference datasets, 30 sampled episodes each
kalanos benchmark ./recording --profile acquisition.yaml --sample 10 --out benchmark.json
```

Measures, per dataset, the benign rate (how often a metric fires on the data as recorded) and the detection rate (how often it fires once a `kalanos.testing` defect is injected into a sample of episodes). With no `paths` it grades the two pinned reference datasets (`lerobot/pusht`, `lerobot/libero_10`, each pinned to a fixed revision); `--sample` sets how many episodes per dataset receive an injected defect, 30 by default. `--out FILE.md` renders the result table; `--out FILE.json` dumps the model; without `--out` the table prints to stdout.

`benchmark` shares bundle loading, mapping precedence, binding resolution and configuration identities with `grade`, and accepts the same `--profile`, `--map`, `--map-file`, `--no-sidecar` and `--tier`. Metadata-tier benchmarking injects no payload defects. Camera defects (blur, clipping, frozen frames) go into a native-resolution copy of each sampled video stream, graded clean and then with the defect; a camera whose native frames would take more than 1 GiB is reported rather than injected. Vision metrics only grade in the benchmark when the scope requires `sampled_video_quality` or `video_quality`, as in `kalanos grade`; under any other scope no camera is decoded for injection.

See [Calibration](#calibration) above for how benchmark results on the three LeRobot datasets there set the vision metric bands.

## Adding a metric

1. Write the function with its `@metric` decorator — `level=` and `family=`, both required — in the family's module under `src/kalanos/analysis/metrics/`. A `family=` outside the nine above fails at import. `label=` names the condition a finding from this metric describes, in plain words, for the terminal summary; without it the metric's name is used.
2. Add its `good`, `bad` and weight to `src/kalanos/assets/policies/default.yaml`, keyed `family.metric_name`; that key's prefix is what makes it a member of the family. A metric that grades needs a weight: in a weighted family, grading fails and names any graded metric without one. A bound that is not yet settled stays *to define* here and absent there. A *candidate* bound may ship, but only with a comment marking it unconfirmed — never as though it were decided.
3. Add a contract test naming the defect it fires on, using an injector.
4. Add a row above.

Out of tree, the same function ships as a package declaring a `kalanos.metrics` entry point. That group names the *module*, not the function: importing it is what runs the decoration. `kalanos new metric` writes one.

A metric added without those four steps gives the tool an opinion nobody agreed to. If the catalogue looks like it is missing something, raise it and file an issue rather than closing the gap in a table.

## Computation coverage and consequences

Metric `availability` records computation separately from graded `status`. A report-only torque statistic is computed and belongs in its eligible torque denominator. Known taxonomy mismatch is not applicable; unresolved taxonomy, insufficient samples or missing prerequisites remain unavailable. Skipped payloads retain declared channels in the denominator. Unexpected computation errors are recorded and cause exit 2.

Flatline evaluation no longer bridges null, NaN or infinite values; this can change its measured fraction. Spike intervals identify scored source samples and their wider 51-sample support. Neither SNR nor spectrum measurements invent intervals.

Severity thresholds still describe measurements. Statistical critical findings require matching accepted calibration to block; otherwise their consequence is review. No new calibrated-performance claim accompanies these changes.
