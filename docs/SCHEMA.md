# Report schema

This page lists what changed from 6.5 to 7.0.0 (written by Kalanos 0.7.0), what a consumer must do, and what a legacy file can and cannot provide, the 7.1.0 and 7.2.0 additions, the 8.0.0 changes (written by Kalanos 0.9.0), the 8.1.0 additions, the 8.2.0 addition, the 8.3.0 additions, the 8.4.0 additions, the 8.5.0 additions and the 8.6.0 addition below.

Report loading rejects duplicate episode IDs and reconciles each status count against episode decisions, adding identified failures and unresolved inventory to unknown. A published eligible share must match those counts; an omitted share remains readable. Diagnostic window counts also reconcile with the recorded window statuses and explicit unexamined-budget unknowns. Valid report shapes are unchanged; contradictory summaries are rejected rather than silently repaired.

## Added in 8.6.0

| Field | Type | What it is |
|---|---|---|
| `episodes[].streams[].clock_info.recorder_regular` | `bool` or `null` | Whether the recorder's own log times are steady and never step back, for an MCAP topic timed by a message or publish timestamp. `null` for a topic timed by log time, one with fewer than two messages, and every other format. Feeds no score. |

An 8.5.0 report loads unchanged: its `recorder_regular` is `null`.

## Added in 8.5.0

| Field | Type | What it is |
|---|---|---|
| `DatasetWarning.code` | `"camera_not_checked"` | Takes a new value: a graded pixel check (`sharpness_score`, `exposure_shift_pct`, `corrupt_frame_pct` or `frozen_frame_pct`) was not applicable or unavailable on a camera. One warning per camera and reason. The message names the camera, the checks, how many of the graded episodes it affects and the metric's reason, as in `observation.images.up: not checked for freezes, in 2 of 2 episodes: no action stream to tell a frozen camera from an idle robot`. Feeds no score. |
| `DatasetWarning.code` | `"long_array_not_graded"` | Takes a new value: a feature holds numeric arrays with more values than its adapter reads as channels, and no joint name per value. The `mcap` adapter reads up to 256. The arrays were not graded, and the feature's other channels and timestamps were. One warning per feature across the run. The message names the feature, the limit, how many of the graded episodes it affects and each array with its longest length, as in `/scan: arrays over 256 values with no joint name per value were not graded, in 1 of 1 episodes: ranges (up to 1081 values)`. Feeds no score. |
| `skipped[].reason` | `"no_time_axis"` | Takes a new value: a `.json` file the `json` adapter found no time axis in, in a run that graded at least one episode through the `mcap` adapter and none through the `json` adapter. A file with one JSON object per line is read by the `jsonl` adapter, so it is never skipped this way and grading one doesn't change the rule. In any other run such a file stays in `unresolved` and `inventory.refused_sources`. |

`frames.parameters.max_pixels` is no longer written, since the `vision.max_pixels` setting is removed.

An 8.4.0 report loads unchanged: it holds no `camera_not_checked` or `long_array_not_graded` warning, and lists a JSON file with no time axis beside graded bags in `unresolved` and `inventory.refused_sources`.

## Added in 8.4.0

| Field | Type | What it is |
|---|---|---|
| `inventory.selection` | `str` or `null` | The `kalanos grade --episodes` value the run graded, normalised: items sorted and merged, `:10` written `0:10`. `null` for a run over every episode. Under a selection, `inventory.expected` counts the selected episodes graded plus the selected ids not found, and selected ids not found count toward `inventory.unresolved`. |
| `datasets[].selection` | `SourceSelection` or `null` | What a selected run graded from that source. `null` for a run over every episode. |
| `SourceSelection.graded` | `int` | Episodes the source yielded from the selection. |
| `SourceSelection.missing` | `list[str]` | Selected ids the source does not hold, as `N` or `A:B`. An open range `A:` with no episode found in it is listed as `A:`; it adds nothing to `inventory.unresolved` but leaves `inventory.complete` `false`. |
| `inventory.files` | `FileSelection` or `null` | The `kalanos grade --include`/`--exclude` patterns the run applied, with the files under the input they matched and left out. `null` for a run over every file. |
| `FileSelection.include` | `list[str]` | The `--include` patterns, as typed. Empty when only `--exclude` was given. |
| `FileSelection.exclude` | `list[str]` | The `--exclude` patterns, as typed. |
| `FileSelection.matched` | `int` | Files under the input the patterns kept. Includes hidden files the patterns keep, which discovery still skips as hidden. |
| `FileSelection.left_out` | `int` | Files under the input the patterns left out, hidden ones included. None of them was read, and none is listed in `skipped`. |
| `skipped[].reason` | `"symlink_not_filtered"` | Takes a new value: under `--include`/`--exclude`, a symlink to a directory outside any hidden folder, wherever the patterns point. Its files can't be listed, so they can't be matched against the patterns, and it is not graded. Without a filter it is graded as before. |
| `run.source.scope` | `"matched"` | Takes a new value: a `--hash-source` digest under `--include`/`--exclude`, covering every file the patterns kept, read or not. `kalanos compare` treats it as a different source from a `complete` digest of the same input. |
| `CohortSpec.actions` | `list[CohortFeature]` | Action channels compared between peers. They share the features' source rows and relative times. Defaults to none. |
| `CohortSpec.min_peer_episodes` | `int` | The fewest episodes with a finite row for peer comparison and for `cohort_outliers` distances, which used a fixed 5. Defaults to 5, at least 3. |
| `CohortSpec.divergence_rows` | `int` | The most evenly strided rows per episode in action divergence. Defaults to 256, from 8 to 4096. |
| `CohortSpec.divergence_neighbors` | `int` | The nearest peer rows each row's action is compared with. Defaults to 5, from 1 to 50. |
| `DiagnosticResult.measurements["peer_comparison"]` on a `cohort` result | object | `availability` (`computed` or `unavailable`), `reason`, `cohort_size`, and `episodes`, most unusual first, each with `episode_id`, `outlier_rank`, `robust_mean_distance` (`MAD`), `normalization_dimensions_affected` (`dimensions`, listing each extended `channel`, `side`, `value`, `peers_bound` and `unit`) and `action_divergence` (`range fraction`, with its `window`). Each value is `null` with a `reason` when it cannot be computed. Report-only. |
| `episodes[].metrics["task_instruction_generic"]` | `MetricResult` | Report-only: 1 when any non-blank task instruction of the episode is a placeholder such as `n/a` or a single word such as `Hold`, else 0, with `unit` `flag`. `evidence.n_tasks` counts the non-blank instructions and `evidence.generic` lists each generic one as `{instruction, rule}`, `rule` being `placeholder` or `one_word`. `not_applicable` with `evidence.reason` when the dataset carries no instruction or the episode only blank ones. Feeds no score. |
| `StreamEvaluation.payload` | `"shape_mismatch"` | Takes a new value: a feature stores another number of values per frame than its shape declares, in at least one frame. Its channels were not graded, and `reason` names both widths, as in `action declares 7 values per frame, stores 12`. |
| `DatasetWarning.code` | `"channel_width_mismatch"` | Takes a new value: a series feature stores another number of values per frame than its shape declares, in at least one frame. Its channels were not graded, and the message names the source, the feature, the declared width, the stored widths and the episode count. Feeds no score. |
| `DatasetWarning.code` | `"task_not_text"` | Takes a new value: some episodes store a task as a non-text value, such as an integer task id. It was not read as an instruction, and the message counts those episodes and gives one value. Feeds no score. |

A selected run does not raise `episode_count_mismatch`, and does not count the source's other declared episodes as unresolved.

Under `--include`/`--exclude`, `source.size_bytes` and `source.file_count` count the matched files only, and a `--hash-source` digest covers the matched files only, under the `matched` scope.

An 8.3.0 report loads unchanged: `inventory.selection`, `datasets[].selection` and `inventory.files` are `null`, its cohort specifications take the defaults, its cohort results have no `peer_comparison`, its episodes have no `task_instruction_generic`, and it holds no `channel_width_mismatch` or `task_not_text` warning and no `shape_mismatch` payload status. The new fields change a plan's identity, so `kalanos compare` rejects an 8.3.0 cohort report against an 8.4.0 one as a changed plan.

## Added in 8.3.0

| Field | Type | What it is |
|---|---|---|
| `DatasetWarning.code` | `"duplicate_channel_label"` | Takes a new value: a feature declares the same name for several of its members. Each member was graded separately as a channel named `feature[index]`, keeps the name as `channel.declared_name`, and has no meaning inferred from it. The message names the feature, the name and the indices. Feeds no score. |
| `DatasetWarning.code` | `"channel_count_undeclared"` | Takes a new value: a series feature declares a shape with no fixed width, such as `[-1]`, and no channel names, so its channel count is unknown. It was not graded, and the rest of the dataset was. The message names the source and the feature. Feeds no score. |
| `DatasetWarning.code` | `"camera_name_mismatch"` | Takes a new value: the source declares video cameras its episode index has no columns for or, for LeRobot v2, that have no folder under `videos/`. They were not graded as video, no camera was matched to another, and `camera_not_indexed_count` blocks each episode with an index row. The message names those cameras, and the cameras the index or folders name that the source does not declare. Feeds no score. |
| `DatasetWarning.code` | `"episode_count_mismatch"` | Its message now gives the declared, indexed and found episode counts, and names up to 3 episodes found in the data with no index entry, with their row counts. Repeated rows of one episode index count once. It is also raised when the index and the data disagree though the totals match, and then `inventory.complete` is `false` and `inventory.notes` holds `<path>: its episode index and data disagree on which episodes it holds`; a declared total below the episodes the index and data agree on leaves it complete, while declared episodes that never loaded leave it incomplete, as before. It is raised without a declared count too, as `no count declared`. |
| `DatasetWarning.code` | `"identical_motion_across_labels"` | Takes a new value: episodes recorded under different labels or task instructions hold identical numeric payloads, so none of them is a duplicate of another. The message names the streams, counts the largest such group's episodes per label, up to 10 labels, and says camera footage was not compared. Feeds no score. |
| `DatasetWarning.code` | `"task_label_not_assessed"` | Takes a new value: some episodes carry a task instruction and no check compares it with what the episode records. The message counts those episodes. Feeds no score. |
| `NearDuplicateSummary.pairs_compared` | `int` | Counts only the pairs whose episodes share task instructions and labels, since no other pair is searched. Unchanged for a dataset without labels or instructions. |
| `NearDuplicateSummary.pairs_across_labels` | `int` or `null` | The near pairs left out because their episodes differ in task instructions or labels, counted like `pairs_near`. These pairs get no finding. |
| `integrity.duplicate_episode` finding `evidence` | `{"compared": str, "footage": str}` | Was empty. `compared` is `numeric payloads, task instructions and labels` and `footage` is `not compared`. |
| `episodes[].metrics["episode_index_repeated"]` | `MetricResult` | 1 when the episode's `episode_index` appears in more than one row of the episode metadata, else 0, with the row count and the data file the row names as evidence. Each such row is listed in `episodes` with id `row<k>_episode_<idx>`, k being the row's position across the metadata files in path order. `not_applicable` where the format names no data file per episode, or for an episode with no metadata row. |
| `episodes[].metrics["camera_not_indexed_count"]` | `MetricResult` | The number of video features the source declares that its episode index has no columns for or, for LeRobot v2, that have no folder under `videos/`, with those cameras and the undeclared ones the index or folders name as evidence. Any such camera blocks the episode. `not_applicable` where the source names no file per camera, or for an episode with no index row. |
| `VideoFormat.start_s` | `float` or `null` | Where the video stream's first frame sits, in seconds, from the container's start time. `found` only, and `null` where the container states none. With `duration_s` it gives the file's bounds that `camera_stream_present` checks a segment's declared window against. |
| `episodes[].metrics["idle_lead_s"]`, `["longest_mid_pause_s"]`, `["idle_tail_s"]`, `["suggested_inspection_range_s"]`, `["end_motion_ratio"]`, `["robot_idle_s"]` | `MetricResult` | Report-only motion metrics on the episode's joint-position streams: the still lead-in, the longest pause mid-task and the still tail in seconds, the range between lead-in and tail, the speed at the end against the usual moving speed, and the total time every joint is still. `evidence.window_s` is `[start_s, end_s]` where a value has a time range; `robot_idle_s` lists its stretches in `evidence.stretches_s`. `not_applicable` with `evidence.reason` when the streams can't be read or never move. Feed no score. |
| `episodes[].streams[].metrics["arm_idle_s"]` | `MetricResult` | Report-only: the total time one joint-position stream is still, in seconds, with its stretches in `evidence.stretches_s` and its `instance` in `evidence.instance`, so each arm reads on its own. Feeds no score. |

An 8.2.0 report loads unchanged: it holds no `duplicate_channel_label`, `identical_motion_across_labels`, `task_label_not_assessed`, `channel_count_undeclared` or `camera_name_mismatch` warning, its `integrity.duplicate_episode` findings have empty evidence, its `NearDuplicateSummary.pairs_across_labels` is `null`, its episodes have no `episode_index_repeated`, no `camera_not_indexed_count` and none of the six idle metrics, its streams have no `arm_idle_s`, and its `VideoFormat.start_s` is `null`. Its `episode_count_mismatch` messages keep the older wording, and its `inventory.complete` can be `true` beside one.

## Added in 8.2.0

| Field | Type | What it is |
|---|---|---|
| `episodes[].eligibility.review_findings` | `int` | How many of the episode's findings have consequence `review`, counted from `reasons`, including those a `blocked` or `unknown` status outranks. Written on every episode. |

An 8.1.0 report loads unchanged: the count is derived from `reasons` on load.

## Added in 8.1.0

| Field | Type | What it is |
|---|---|---|
| `ChannelBinding.representation` | `str` | Takes a new value, `quaternion`: the channel is one of four whose names end in `qx`, `qy`, `qz` and `qw`, read together as a unit quaternion. Under `streams[].channels[].channel.binding`. |
| `streams[].metrics["rotation_snr_db"]` | `MetricResult` | The signal-to-noise ratio of a stream's unit-quaternion rotation, in dB, measured on the angle between rotations. Present on every series stream, `not_applicable` where the stream holds no quaternion. Its `snr_db` on each of the four channels is `not_applicable`. |
| `DatasetWarning.code` | `"task_instruction_missing"` | Takes a new value: some episodes have no task instruction and the policy does not grade that. The message gives the count and up to 10 episode ids. Feeds no score. |
| `DatasetWarning.code` | `"episode_count_mismatch"` | Takes a new value: a source declares an episode count that disagrees with its episode metadata or its data. The message gives the declared count and both counts found. Feeds no score. |
| `DatasetWarning.code` | `"camera_swap"` | Takes a new value: two cameras hold each other's footage over 3 or more consecutive episodes. The message names both cameras and gives the episodes as up to 20 runs of consecutive numbers. Feeds no score. |
| `DatasetWarning.code` | `"camera_viewpoint_change"` | Takes a new value: a camera's view changes between two groups of consecutive episodes. The message names the camera, the episode the change follows and the episodes on each side as up to 20 runs of consecutive numbers. Feeds no score. |
| `streams[].metrics["corrupt_frame_pct"]` | `MetricResult` | The share of a camera stream's sampled frames that are blank or hold decoder noise, with `blank`, `noise`, `median_score` and `candidates` as evidence. `not_applicable` where the frames are under 32 px on their shorter side. |
| `DatasetWarning.code` | `"corrupt_footage"` | Takes a new value: some episodes are blocked because a camera stream is mostly blank or decoder noise. The message gives the count and up to 20 runs of consecutive episode numbers. Feeds no score. |
| `VideoFormat.rotation_deg` | `float` or `null` | The display rotation the first frame carries, in degrees counterclockwise, read from its display matrix. `null` when no frame decodes. Under `streams[].video_format.found` only. |
| `VideoFormat.interlaced` | `bool` or `null` | Whether the first frame is interlaced. `null` when no frame decodes. Under `streams[].video_format.found` only. |
| `DatasetWarning.code` | `"low_bitrate"`, `"high_bitrate"`, `"rotation"`, `"hdr_transfer"`, `"interlaced"` | Take five new values: video files whose bitrate is far below or far above the median of the same camera's other files, that carry rotation metadata, that use an HDR transfer function, or that are interlaced. Each message names the camera, file and value of up to 10 files. Feed no score. |
| `episodes[].metrics["episode_not_in_metadata"]` | `MetricResult` | 1 when the episode has rows in the data and no row in the episode metadata, else 0, with the files holding its rows as evidence. Such an episode is listed in `episodes` with no streams. `not_applicable` where the format names no data file per episode. |
| `datasets[].simulator` | `str` or `null` | The simulator a LeRobot dataset card's tags name, lower-cased; `null` when it names none or the dataset has no card. |
| `streams[].metrics["frozen_frame_pct"].evidence["footage"]` | `"simulated"` | Present only on simulated footage, where the result stays `report_only` with an `ungraded_reason` and raises no finding. |
| `streams[].metrics["still_scene_pct"]` | `MetricResult` | The share of a camera stream's frames inside stretches of at least 5 s whose picture changes by under 3 grey levels over 1 s, with each stretch's time range in `stretches_s` in its evidence. Measured under a full frame scan only, `not_applicable` otherwise. Report-only. |
| `shared_footage` | `list[list[FootageStream]]` | Each group of camera streams whose sampled frames hash identically and that sit under two or more camera keys. A `FootageStream` is `{episode, camera}`: `episode` is an index into `episodes`, `camera` a `cameras[].camera`. Streams are in episode order, and groups are ordered by their first stream. Empty by default, so an older report loads unchanged. |
| `findings[]` with `metric_id` `vision.repeated_footage_across_cameras` | `Finding` | One per stream in a `shared_footage` group. `value` counts the streams in the group under other camera keys, `evidence` holds `camera` and `n_frames`. |

`GradedStream.frames.parameters` also gains `footage`, the bundle's `vision.footage` setting.

An 8.0.0 report loads unchanged: no channel in it carries `quaternion`, its streams have no `rotation_snr_db`, `corrupt_frame_pct` or `still_scene_pct`, its episodes have no `episode_not_in_metadata`, it has no `shared_footage`, it holds no `task_instruction_missing`, `episode_count_mismatch`, `corrupt_footage`, `camera_swap`, `camera_viewpoint_change`, `low_bitrate`, `high_bitrate`, `rotation`, `hdr_transfer` or `interlaced` warning, its datasets have no `simulator`, and its `frozen_frame_pct` evidence has no `footage`. Its `video_format.found` has neither `rotation_deg` nor `interlaced`.

## Changed in 8.0.0

- `reason_codes`, the report's first key, lists each distinct reason text once.
- Every value under a key named `reason`, `reasons` or `detail`, at any depth, holds an index into `reason_codes`: a string becomes an integer, a list of strings a list of integers, and the keys of a `reasons` map (the coverage rows) become integers written as strings. `null` stays `null`.
- Codes are per report. The same text can have a different code in another report.
- Every top-level field of the report is written, holding `null`, `[]` or `{}` when that is its value. Reports written by kalanos 0.9.0 and 0.9.1 may lack top-level keys; a missing one reads as its default.
- Below the top level, a field whose value is `null`, `[]` or `{}` is left out when its default is that same value. A field that is nullable but has no default is still written as `null`, and a value inside a free-form `evidence` or `calibration` object is written as it is.
- `streams[].coverage` lists only the rows where at least one subject was computed, skipped or errored.
- When an episode has a `coverage` ledger, a stream- or channel-level key in `episodes[].coverage.metrics` that is missing from a stream's `coverage` neither computed, skipped nor errored on that stream. The episode row gives its counts and reasons. An episode with no `coverage` ledger recorded none, as before.
- Episode and dataset ledgers are unchanged.
- `motion_variation` is new: how much the episodes' trajectories differ from each other, from the trajectories the duplicate check resamples. It is descriptive and feeds no score.
- `cameras[].visual_variation` is new: how much each camera's footage changes between episodes, from the frames the vision metrics sample. It is descriptive and feeds no score.
- `GradedEpisode.diagnostics` is removed. Each diagnostic result is stored once, in `Report.diagnostics.results`, addressed by `episode_id`, `kind` and `id`.
- `thumbnail_png_base64` is no longer written, neither in a vision diagnostic's `evidence.frames[]` nor in a metric's `evidence`. A vision result embeds one WebP preview of its blurriest sampled frame, in that frame's `thumbnail_webp_base64`, and names the frame in `measurements.preview_row` (`null` with `preview_frames: 0` or when the frame cannot be encoded). Each frame keeps its `source_row` and `presentation_time_s`, and the video file is the result's `subject.source_path`.
- `duplicates` is no longer a list of pair objects. It is a `DuplicateEpisodes` object that names episodes by their index in `episodes`: `exact` holds each group of identical episodes, and `near` stores each near pair once, under its earlier episode, with its distance to 4 significant digits. A pair no longer carries `footage_identical` or `cameras`; read shared footage from `cameras[].repeated_footage`. A 7.0.0 to 7.3.0 report that lists pair objects is converted on load, its distances rounded to 4 significant digits.
- `duplicates` lists every near pair up to 1.5 million. Past that, it keeps a near pair only when it is among the 5 nearest of either episode, and `near_duplicates.pairs_listed` falls short of `pairs_near`.
- An `integrity.near_duplicate_episode` finding no longer lists partners: its evidence is `max_nrmse`, the limit, and `nearest_nrmse`, the distance to its nearest partner to 4 significant digits. `partners`, `nrmse`, `footage_identical` and `partners_omitted` are gone from it, and `value` still counts every episode it is near. Its pairs are in `duplicates.near`.
- An `integrity.duplicate_episode` finding's evidence is empty: `partners` and `footage_identical` are gone, since `duplicates.exact` holds the group and `cameras[].repeated_footage` the repeated footage. `value` still counts the other copies.
- When the near tier is saturated (see `NearDuplicateSummary.saturated`), no `integrity.near_duplicate_episode` finding is written.
- `dataset_warnings` is new. When the near tier is saturated, it holds one `near_duplicates_saturated` warning stating how many episodes have a near-identical partner and the share of compared pairs that are near. It feeds no score.

| Field | Type | What it is |
|---|---|---|
| `motion_variation` | `Variation` or `null` | How much the episodes' trajectories differ from each other, as their normalized RMSE. It covers, exact copies included, the largest group that holds the same numeric streams and channels and could be resampled; `episodes` is 0 when numpy is missing, and `reason` says numpy is missing or fewer than two episodes are comparable. `null` in a report written before the field existed. |
| `Variation.value` | `float` or `null` | The root mean square, over every pair of covered episodes, of their distance, to 4 significant digits. It compares episodes within one dataset. `null` when unavailable, and left out of a written report. |
| `Variation.episodes` | `int` | The episodes covered. |
| `Variation.reason` | `str` or `null` | Why `value` is `null`. Written as an index into `reason_codes`, and left out when `null`. |
| `cameras[].visual_variation` | `Variation` or `null` | How much the camera's footage changes between episodes, as the RMS difference of their sampled gray frames pooled to 16x16 on a 0-1 scale. Motion in view counts as change, and it compares episodes within this camera. It covers the largest group of episodes whose read decoded every sampled frame, with the same number of frames; `reason` says when fewer than two qualify. `null` in a report written before the field existed. |
| `near_duplicates` | `NearDuplicateSummary` or `null` | How many pairs the near-duplicate search found, over the whole dataset. `null` when the search did not run: numpy is missing, or no group of comparable episodes holds two that differ in their payloads and could be resampled (every value finite, at least 2 rows). |
| `NearDuplicateSummary.limit` | `float` | The largest normalized RMSE at which a pair counts as near. |
| `NearDuplicateSummary.max_partners` | `int` | The most near partners each episode keeps in `duplicates` when `pairs_listed` is less than `pairs_near`. A near finding lists no partner. |
| `NearDuplicateSummary.episodes_compared` | `int` | The episodes the near search compared: the first of each group of exact copies. |
| `NearDuplicateSummary.pairs_compared` | `int` | The pairs among them, summed over the groups of episodes that hold the same streams and channels. |
| `NearDuplicateSummary.pairs_near` | `int` | Of those, the pairs within `limit` whose row counts also agree. |
| `NearDuplicateSummary.pairs_listed` | `int` | The near pairs in `duplicates`: every one of `pairs_near`, or, when there are too many to list, those among the nearest `max_partners` of either episode. |
| `NearDuplicateSummary.episodes_with_partner` | `int` | The episodes, exact copies included, with at least one near partner. |
| `NearDuplicateSummary.median_nearest_nrmse` | `float` or `null` | The median, over compared episodes with a near partner, of the distance to their nearest one. `null` when `pairs_near` is 0. |
| `NearDuplicateSummary.saturated` | `bool` | Whether more than half the compared pairs are near and there are more near pairs than compared episodes. The near tier then does not separate copies from re-runs in this dataset; the exact tier still applies. |
| `dataset_warnings` | `list[DatasetWarning]` | Warnings about the dataset as a whole, which belong to no episode. Descriptive: they have no effect on any score. Written as `[]` when empty. |
| `DatasetWarning.code` | `"near_duplicates_saturated"` | What the warning is about. `near_duplicates_saturated`: the near tier is saturated, so no episode carries a near-duplicate finding; the counts are in `near_duplicates`. |
| `DatasetWarning.message` | `str` | The warning, stated for a reader. |

`kalanos inspect`, `kalanos compare` and `kalanos.load_report` read an 8.0.0 report and every 7.x report from 7.0.0 to 7.3.0, and refuse a newer one. No release wrote 7.3.0. A 7.x report keeps the `schema_version` it was written with and is converted as it loads: pair-object `duplicates` as above, `episodes[].diagnostics` ignored, any `thumbnail_png_base64` left in `evidence` as written, reason texts read as they are, `near_duplicates`, `motion_variation` and every `visual_variation` null, and `dataset_warnings` empty.

## Compact encoding (version 1)

`kalanos grade --compact` writes the same report with every object key replaced by a short alias. The encoding is independent of the schema version: decoding a compact file gives the full report of whatever schema it holds.

- The first key is always `_compact`, holding `{"version": 1, "keys": [...]}`.
- `keys[i]` is the key whose alias is the bijective base-62 numeral of `i`, over the alphabet `0-9a-zA-Z`: `0` to `Z` for the first 62 keys, then `00` to `ZZ` for the next 3,844, then three characters.
- Keys are ordered by how often they occur in the report, most frequent first, ties by key. Every key at every depth is aliased, including metric ids and evidence keys, so aliases differ from report to report.
- Values are never touched, and each object keeps its key order. `_` is outside the alias alphabet, so `_compact` is never an alias.
- A reader that meets another `version` must refuse the file.

```json
{"schema_version": "8.0.0", "source": {"repo_id": "lerobot/pusht"}}
```

becomes

```json
{"_compact": {"version": 1, "keys": ["repo_id", "schema_version", "source"]}, "1": "8.0.0", "2": {"0": "lerobot/pusht"}}
```

To decode, read the table, then replace each key `k` with `keys[i]` where `alias(i) == k`. Since the table comes first, a streaming reader can translate keys as they arrive.

## Added in 7.2.0

| Field | Type | What it is |
|---|---|---|
| `GradedStream.video_format` | `CameraFormat` or `null` | The camera's declared and container format, stated whether or not they agree. `null` when the stream is not camera footage backed by a video file. |
| `CameraFormat.declared` | `VideoFormat` | What the dataset's own metadata declares for the camera. |
| `CameraFormat.found` | `VideoFormat` | What the video file's container header and tags state for its first video stream, covering the whole file. Every field `null` at the metadata tier, which opens no media, or when the header cannot be read. |
| `VideoFormat.width`, `VideoFormat.height` | `int` or `null` | The frame size in pixels. `null` where the source states none. |
| `VideoFormat.fps` | `float` or `null` | The frame rate. `null` where the source states none. |
| `VideoFormat.pix_fmt` | `str` or `null` | The pixel format, as FFmpeg names it (`yuv420p`). `null` where the source states none. |
| `VideoFormat.codec` | `str` or `null` | The video codec: FFmpeg's name on `found` (`h264`), a LeRobot feature's `video.codec` on `declared`. `null` where the source states none. |
| `VideoFormat.profile` | `str` or `null` | The codec profile (`High`). `found` only. |
| `VideoFormat.bit_rate` | `int` or `null` | The video stream's bitrate in bits per second. `found` only. |
| `VideoFormat.frame_count` | `int` or `null` | How many frames the video stream holds. `found` only. |
| `VideoFormat.duration_s` | `float` or `null` | The video stream's duration in seconds. `found` only. |
| `VideoFormat.color_range`, `VideoFormat.color_primaries`, `VideoFormat.color_transfer`, `VideoFormat.color_space` | `str` or `null` | The colour range, primaries, transfer characteristic and colour space, as FFmpeg names them (`tv`, `bt709`). `null` when the container leaves a code unspecified. `found` only. |
| `VideoFormat.channels` | `int` or `null` | How many channels each frame holds, from a LeRobot feature's `video.channels`. `declared` only. |
| `VideoFormat.is_depth_map`, `VideoFormat.has_audio` | `bool` or `null` | Whether the camera records depth, and whether its files carry audio, from a LeRobot feature's `video.is_depth_map` and `has_audio`. `null` unless the feature states a JSON boolean. `declared` only. |
| `VideoFormat.camera_make`, `VideoFormat.camera_model` | `str` or `null` | The camera maker and model a container tag names, such as `com.apple.quicktime.make` or `com.android.model`. `found` only. |
| `VideoFormat.encoder` | `str` or `null` | The software that wrote the file, from its `encoder` tag (`Lavf62.12.102`). `found` only. |
| `GradedEpisode.split` | `str` or `null` | The dataset split the source assigns the episode, such as `train`. Read from a LeRobot `info.json`'s `splits` ranges; `null` when the source assigns none, or when the episode falls in no range or in more than one. |
| `Channel.source_dtype` | `str` or `null` | The dtype the source format declares for the channel's values: a LeRobot feature's `dtype`, an HDF5 dataset's dtype, or an MCAP message field's ROS or protobuf type. `null` for CSV, delimited, JSON, JSONL and tabular sources and for JSON messages in an MCAP file, whose types are inferred, and wherever the format states none. Under `streams[].channels[].channel` and `streams[].declared_channels`. |

`found`'s `bit_rate`, `frame_count` and `duration_s` describe the whole video file. A LeRobot v3.0 dataset stores several episodes in one file, so each of those episodes reports the same values. Of the container's tags, only the camera make, model and encoder are read, and no location is recorded. A field one side can never state stays `null` on that side.

A 7.1.0 report loads with `video_format`, `split` and every `source_dtype` null, and a `video_format` that lacks the codec, encoding and source fields loads with them null.

## Added in 7.1.0

| Field | Type | What it is |
|---|---|---|
| `family_weights` | `dict[str, float]` | The policy's family weights the run graded with, keyed by family id. Empty when the policy weights no family. |
| `MetricResult.points` | `float` or `null` | The 0-100 the policy graded the result to, on every channel, stream and episode metric. `null` when the result stayed `not_applicable` or `report_only`. |
| `ScoreResult.metrics` | `dict[str, MetricRollup]` | One rollup per metric that graded, keyed `family.metric`. Filled on `episodes[].score` and the dataset `score`; empty on channel and stream scores. |
| `MetricRollup.level` | `channel`, `stream` or `episode` | Where the metric ran. |
| `MetricRollup.points` | `float` or `null` | In an episode, the points of the worst channel, stream or camera it graded. `null` at dataset level. |
| `MetricRollup.n_graded` | `int` | How many subjects it graded. At dataset level, distinct channels, streams or cameras across every episode. |
| `MetricRollup.n_flagged` | `int` | Of those, how many graded `warning` or `critical`. |
| `MetricRollup.n_episodes_flagged` | `int` or `null` | At dataset level, how many episodes it flagged a subject in. `null` in an episode. |
| `ScoreResult.family_tails` | `dict[str, FamilyTail]` | Per family, how many episodes scored it below the policy's cutoff and the lowest of them. Filled on the dataset `score`; empty on every other score. |
| `FamilyTail.below` | `float` | The policy's `low_episode_score` the count compared against, 70 by default. |
| `FamilyTail.n_below` | `int` | How many episodes scored the family strictly below `below`. |
| `FamilyTail.n_scored` | `int` | How many episodes scored the family. An episode with nothing to score in it is left out. |
| `FamilyTail.lowest` | `float` | The lowest episode score in the family. |
| `duplicates` | `DuplicateEpisodes` | The episodes whose numeric payloads are identical or nearly so, as indices into `episodes`. Which pairs also repeat their footage is read from `cameras[].repeated_footage`. |
| `DuplicateEpisodes.exact` | `list[list[int]]` | Each group of episodes whose payloads hash identically, earliest first, the groups ordered by their earliest episode. The earliest stands for its group in `near`. |
| `DuplicateEpisodes.near` | `NearPairs` | Every listed near pair, each stored once. |
| `NearPairs.episode` | `list[int]` | The earlier episode of each entry's pairs, ascending. Only episodes with a later near partner have an entry. |
| `NearPairs.partners` | `list[list[int]]` | The later episodes near `episode[k]`, ascending. |
| `NearPairs.nrmse` | `list[list[float]]` | The normalized RMSE of each pair, aligned with `partners`, to 4 significant digits. |

An episode's `score` and `families` now come from its metrics, each counted once at its worst subject and weighted within its family. A family scores only when one of its `core` metrics (a new `MetricPolicy.core` flag) graded in the episode. Channel and stream scores keep their own fold and are for display.

A 7.0.0 report loads with `family_weights`, `duplicates`, every `metrics` and every `family_tails` empty, and every `points` null.

## New top-level fields

| Field | Type | What it is |
|---|---|---|
| `producer` | `Producer` | Package name and version, build revision when the environment supplies `KALANOS_BUILD_REVISION`, adapter and metric implementation versions (populated by later work packages). |
| `run` | `RunInfo` | Run id, start/finish, completion (`partial` when the inventory is incomplete), execution tier, `source` evidence, and configuration identities each with a content digest: `requirements`, `policy`, `binding` (the *effective* mapping after precedence — an argument override changes it), `bundle` (the declared bundle file), `dictionary` (full content, not key list), `execution` (tier and limits, plus the diagnostic plan and the resolved vision settings when they differ from the defaults). |
| `scope` | `EvaluationScope` | `requirements_id`, `policy_id`, `binding_id`, `tier`. Every decision is relative to this. |
| `inventory` | `Inventory` | Episodes expected (when the source declares a count), loaded, failed with reasons, and `unresolved` (declared but never enumerated — no identities are invented). `refused_sources` lists sources an adapter refused before or during enumeration — a refused source is not one failed episode; it holds an unknown number unless it declared a count, so the inventory is incomplete. From 8.5.0, files skipped as `no_time_axis` don't count as refused. Episodes an adapter yielded before refusing are kept and graded. An episode whose id repeats an earlier one is dropped and listed in `failed` with its source. `complete` is `false` whenever `unresolved > 0`, any source was refused, any episode failed, or (from 8.3.0) a source's episode index and data disagree on which episodes it holds; finishing a directory walk proves nothing. `notes` records oddities such as more loaded than declared. |
| `eligibility_counts` | `EligibilityCounts` | `total`, `pass_count`, `blocked`, `review`, `unknown`, `inventory_complete`, `confirmed_eligible_share`. The counts partition `total`. |
| `readiness` | `Readiness` | `formula_id`, `score` or `null`, `reasons`, `passing_quality`. Replaces the 6.x shape. |
| `sufficiency` | `Sufficiency` | `status` and per-requirement `checks`. |
| `binding_conflicts` | `list[BindingConflict]` | Every feature where a lower-precedence mapping source disagreed with the winner. |
| `cameras` | `list[CameraSummary]` | One summary per camera compared across its episodes: key, episodes, whether blur and exposure were compared and why not, median `laplacian_var` and `exposure_level`, its trait, the episodes flagged by each rule, and the groups of episodes with repeated footage. See `docs/METRICS.md`. |

## New per-episode and per-finding fields

| Field | What it is |
|---|---|
| `episodes[].eligibility` | `status`, `scope_id`, `policy_id`, `reasons[]` (each with `id`, `kind`, `status`, `consequence`, `route`, `detail`), `review_findings`. Required on every episode. |
| `episodes[].streams[].evaluation` | `payload` (`computed`, `not_required`, `missing_input`, `skipped`, `error`, `shape_mismatch`), `reason`, `n_channels_declared`, `n_channels_graded`. Under `numeric-core` a stream with channels whose payload is `missing_input`, `skipped`, `error` or `shape_mismatch` makes the episode `unknown` — one stream's pass never covers another stream that was not read. |
| `episodes[].streams[].frames` | A camera stream's shared read: rows requested, examined and missing, the sample plan and its parameters, and per frame its presentation time, shape, blur, clipped share and, for evidence frames, `luma_sha256`. `null` for a stream not read as camera footage. |
| `findings[].consequence` | `block`, `review` or `report_only`. |
| `findings[].route` | `contract` or `statistical` when `consequence` is `block`. |
| `findings[].support` | `kind` (`whole_episode` or `intervals`), `index_space`, `intervals[]` with zero-based half-open `start`/`end_exclusive` and optional wider `support_start`/`support_end_exclusive`. Metrics that measure the whole episode carry `whole_episode`; no interval is ever invented. Flatline and spike evidence is localised in source rows; SNR/spectral results retain `whole_episode`. |

## Changed semantics

- Episode ids are `source::episode` for every recording in a container (LeRobot, HDF5), however many of its siblings loaded; the short `source` form is kept only when the adapter names the episode after the file itself (single-recording CSV, JSON, JSONL, MCAP, delimited). A one-episode LeRobot export is now `root::episode_000000`, where 0.6 wrote `root`.

- `episodes[].score.train_ready` mirrors `eligibility` (`true`/`false`/`null`). No score threshold sets it. Dataset `score.train_ready` is a compatibility summary. Validation rejects a contradiction.
- `gate.failing_episodes` is exactly the set of `blocked` episodes; validation rejects any other set.
- Dataset `score.train_ready` is a function of `eligibility_counts` and nothing else: `false` if any blocked, `true` only if the inventory is complete, non-empty and all pass, `null` otherwise — with or without a letter gate. Validation rejects a value that disagrees.
- `eligibility_counts.total = loaded + failed + unresolved`; failed and unresolved episodes count as `unknown`. `confirmed_eligible_share` and `readiness.score` are `null` while the inventory is incomplete.
- `--tier metadata` reads no numeric payloads. The tier is enforced at the storage boundary for the LeRobot v2/v3 adapters: they read the parquet schema and project only `episode_index`, `timestamp` and `frame_index`; observation/action vectors never leave the file, and streams are yielded with their channel declarations and no payload. Camera video is not decoded or demuxed either: every vision metric reports `not_applicable` at this tier. Grading records `payload: skipped`, required numeric checks are `unknown`, and the default gate fails. A tier never lowers the requirements. Other adapters (HDF5, MCAP, tabular) do not yet project at the source; their payloads are read and then skipped at grading.
- `gate.task_traits` and `gate.dataset_traits` are descriptive; they no longer exempt episodes from blocking.
- `gate.pruned_score` is the mean quality of non-blocked episodes: a candidate description, not a sufficiency claim.
- Letter fields remain and drive nothing.

## Removed

- `gate.pruned_grade`
- `gate.train_ready_after_pruning`
- `readiness.evaluated_episodes`, `readiness.passing_episodes`, `readiness.blocking_episodes` (use `eligibility_counts`)

## Domain model additions (not serialised in the report yet)

- `Stream.clock_info: ClockInfo` — `origin` (`capture`, `receive`, `publish`, `log`, `presentation`, `generated`, `simulation`, `unknown`), `origin_evidence` (`producer`, `adapter`, `inferred`, `none`), native unit/dtype, transforms. `ClockInfo.from_legacy(Clock.RECONSTRUCTED)` yields inferred generation, never certified capture. Adapters populate it and expose `clock`, `clock_info` and `source_order` on each graded stream. `tick_period_s` optionally expresses an adapter-generated grid. Legacy capture labels migrate with inferred evidence; they do not supply a producer declaration. Native ticks remain in `Stream.native_timestamps` during analysis and are omitted from the report JSON.
- `Stream.source_order: SourceOrder` — whether rows are in source order and the index map back when not. LeRobot sample order is preserved; no sample timestamp sort remains.
- `ChannelBinding` — `actuator`, `quantity`, `representation` (`continuous`, `discrete`, `angle`, `quaternion`, `unknown`), `unit`, `command`, `device`, `origin`, `status`, `validations[]`. Metrics are routed through typed views built from these.

## Policy additions

- `MetricPolicy.consequence` (`block`/`review`/`report_only`, default block for critical) and `MetricPolicy.route` (`contract`/`statistical`, default statistical).
- `Policy.enforce_calibration` is now `true` and cannot be disabled. `calibration_manifests` contains structured accepted evidence; `calibrated_metrics` remains readable for migration but grants no authority. Unmatched statistical blockers resolve to review.

## Bundle file (`--profile`)

```yaml
schema_version: 1
binding:
  id: my-robot-v1
  features:                      # whole-feature assertions, the legacy shape
    observation.state: proprio.joint_position
  channels: []                   # per-channel semantics, consumed by typed-view metrics
requirements:
  id: numeric-core-v1
  required_families: [integrity]
  require_resolved_bindings: false
  min_pass_episodes: null
policy:
  id: default-decisions-v1
  path: null                     # a policy file (relative to this bundle's directory), or the packaged default
execution:
  tier: standard                 # metadata | standard | full
```

Every section is optional; the defaults are the built-in scope. A duplicate key anywhere in a bundle or mapping file is a configuration error (exit 2), as is the same feature mapped to two types at one precedence level — even when a higher level would have overridden it. A missing or malformed `policy.path` is exit 2, never a traceback.

## Consumers: what to change

1. Read `eligibility_counts` and `readiness.score` (which may be `null`; show `readiness.reasons`), not `score.train_ready` or a letter.
2. Gate CI on the exit code of `kalanos grade --fail-on ...`, or on `eligibility_counts` from `--json`.
3. Show `scope.requirements_id` beside any number: a readiness is meaningless without its scope.
4. To read a 6.x file, use `kalanos.analysis.models.legacy.load_any`; it returns a `LegacyReport` with the original data, its SHA-256, contradictions and the fields it cannot supply. Do not convert legacy values into current decisions.
5. Keep showing `scope`, `eligibility_counts`, `readiness`, `sufficiency` and `coverage` together wherever readiness appears: a `readiness.score` of `null` means undefined.
6. Decode every `reason`, `reasons` and `detail` value through `reason_codes` before showing or comparing it.
7. Read a missing key as `null`, or as an empty list or map when the field is a list or map.
8. Read per-metric coverage totals from the episode or dataset ledger, since stream rows no longer add up to them.

## Fixtures

- `tests/legacy_reports/lerobot_v3_tiny-6.5.0.json` — produced by the release branch at `18cf9b6` before this change; real branch output.
- `tests/legacy_reports/aloha_static_towel-048fef2-6.4.0-trimmed.json` — four episodes from the 048fef2 towel report (original SHA-256 `8001d3ce…`), two of them carrying the `train_ready: true` + gate-failing contradiction. Dataset-level fields are the original 50-episode values and intentionally do not reconcile with the four episodes; the fixture tests loading, not arithmetic.
- `tests/legacy_reports/aloha_static_towel-43e0cb1-6.3.0-trimmed.json` — first episode from the supplied schema-6.3 report. See the adjacent README for source digest and trimming boundaries.
- `tests/legacy_reports/lerobot_v3_tiny-7.1.0.json` — real `kalanos grade` output of 0.8.1 from PyPI on `tests/fixtures/lerobot_v3_tiny`, untrimmed.
- `tests/legacy_reports/lerobot_v3_tiny-7.2.0.json` — real `kalanos grade` output of 0.8.2 from PyPI on `tests/fixtures/lerobot_v3_tiny`, untrimmed.

## Coverage, findings and calibration additions

- Top-level and episode `coverage` ledgers; stream `coverage` rows. Earlier schema-7 files may omit these and must show missing coverage, not zero coverage. `gate.coverage` remains a legacy grading summary.
- The ledger distinguishes `computed`, `not_applicable`, `unavailable`, `skipped`, `error` and `not_required`; a computed report-only metric still counts as evaluated. Eligible counts include unavailable, skipped and errored subjects but exclude genuinely inapplicable ones and optional capabilities — 700 computed torque channel-episodes out of 700 eligible is complete coverage even when the values are report-only. An unknown binding keeps that uncertainty rather than shrinking the denominator.
- Semantic mapping, capture-origin evidence, visual analysis and behavioural diversity each keep their own coverage count. Capture-origin evidence alone does not establish a usable clock, and visual frame totals or training-window coverage stay unknown where nothing measured them. These counts describe loaded subjects only: a failed episode or a refused source stays explicit. Coverage is not a readiness percentage.
- Metric `availability` is independent of graded `status`; `support` propagates to findings as evidence locations for a reader to check, never as instructions to delete the samples they name.
- Finding `id`, `source_path`, `source_field`, `source_index`, `subject_level`, `evidence_strength` and `calibration` make subjects and promotion decisions inspectable. IDs identify a metric at a source subject; they are not waveform hashes.
- `operational_errors` records computation/payload exceptions. Such a run is partial and exits 2.
- `producer.metrics` and `producer.adapters` identify built-in code and numerical runtime. Third-party implementation identity remains unknown and cannot authorize statistical promotion.
- Additive fields stayed under schema 7 until 8.0.0. `kalanos inspect`, `kalanos compare` and `kalanos.load_report` read every 7.x report up to 7.3.0. Historical files are not rewritten.


## Optional deeper diagnostics in 0.7.0

`Report.diagnostics` is an optional version-1 diagnostic envelope with the plan, plan digest, implementation digest and addressed results. Each result identifies its kind, configured id, episode/source subject, availability, measurements, evidence, support and report-only/review consequence. Window and visual counts reconcile; partial work is not silently complete. Existing schema-7 reports without these fields remain readable.

The optional plan is part of execution identity; diagnostic review thresholds are part of policy identity. `Stream.source_identity` and its graded counterpart carry the adapter source scope even for cameras with no scalar channel bindings. `requirements.min_pass_windows` adds named dataset minimums. Diagnostic comparison changes appear separately in `Comparison.diagnostic_changes`.
