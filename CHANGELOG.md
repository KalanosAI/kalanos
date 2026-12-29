# Changelog

All notable changes to Kalanos are listed here, newest first.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and Kalanos uses [Semantic Versioning](https://semver.org/).
Before 1.0, a minor version can break the report schema or the CLI.

## [Unreleased]

### Breaking

- The `vision.max_pixels` setting is removed, and a bundle that still sets it is rejected. Cameras are now checked at any resolution, so remove the key. The report no longer holds `frames.parameters.max_pixels`.
- `kalanos[mcap]` now also needs `mcap-protobuf-support`, so upgrade with `pip install --upgrade "kalanos[mcap]"`. After a plain `pip install --upgrade kalanos`, MCAP files are listed under Not analysed as `no adapter` and not graded, and the exit code is still 0.
- MCAP `sensor_msgs/msg/JointState` channels are now named after their joints, from the message's `name` field, as `<field>.<joint>`. In `io-intelligence/FoldingTShirt_DualArxR5a_Samples` (revision `8b69c5b`), `io_teleop/joint_states` had `position_0` … `position_13` and now has `position.left_joint1` … `position.right_joint7`, with `velocity.` and `effort.` channels named the same way. A topic whose `name` is empty, repeats or leaves a name blank, or changes between messages keeps the index names. Comparing a report graded before this change with one graded after shows these channels as removed and added.

### Added

- MCAP bags now decode camera frames for the camera checks when `kalanos[video]` is installed: `sensor_msgs/msg/CompressedImage` topics as JPEG or PNG, told apart by the image bytes whatever `format` says, and `sensor_msgs/msg/Image` topics in `rgb8`, `bgr8` and `mono8`. Frames are decoded only when a camera check reads them, so `--tier metadata` decodes none. Depth topics (`16UC1`, `32FC1`, `compressedDepth`) are recognised by their encoding and left out of the camera checks. Before, every pixel check on a bag was `not_applicable` with `the stream carries no frames`, so a camera bag graded under `vision-imitation-v1` ended `unknown`. Now `--profile vision-imitation-v1 --tier full` computes `video_quality` on it. A topic in another encoding keeps its pixel checks `not_applicable`, with a reason naming the encoding.
- A camera frame in an MCAP bag that fails to decode in a supported encoding now blocks the episode through `frames_readable`, naming the topic and the frame, as a frame that fails to decode in a video file does. The full tier finds a broken frame anywhere in the topic, the default tier only in the frames it samples, the first frame included. A 300-frame JPEG camera bag whose frame 30 holds a JPEG marker and no image graded `Evidence missing` with no finding under `--profile vision-imitation-v1 --tier full`, and is now blocked with the reason `/camera/wrist/image_raw/compressed: frame 30: JPEG data could not be decoded`. A compressed frame whose `format` names JPEG or PNG but whose bytes are neither counts as a broken frame. A topic in an encoding Kalanos doesn't decode, a bag that can't be read, and a depth topic block nothing. `frames_readable` now also returns a result for frames from `kalanos.testing.injectors.SyntheticFrames`, where it was `not_applicable`.
- A graded camera check that didn't run is now named per camera, with its reason, as a `camera_not_checked` dataset warning, shown under Coverage on the report card and under Dataset warnings in the HTML report (report schema 8.5.0). It covers `sharpness_score`, `exposure_shift_pct`, `corrupt_frame_pct` and `frozen_frame_pct`, with one line per camera and reason across the episodes. A LeRobot dataset without an action stream graded under `vision-imitation-v1` now shows `observation.images.up: not checked for freezes, in 2 of 2 episodes: no action stream to tell a frozen camera from an idle robot`, where the card said nothing about it. The card's Findings row for repeated frames now names the frame the freeze starts at, the first one that repeats the frame before it, as `repeated frames from frame <n>`, or `repeated frames, first from frame <n>` when several episodes freeze.
- `frozen_frame_pct` evidence now lists each counted freeze's time range as `runs_s`, from its first repeated frame to its last, in seconds of the stream's own timestamps; for an MCAP bag, that is seconds since the bag's first message. A 30 Hz camera whose frames 101 to 130 repeat frame 100 gives `runs_s` `[[3.367, 4.333]]`. The card's Findings row adds the first freeze's range, as `repeated frames from frame 101 at 3.37-4.33 s`, and leaves it out when the row would otherwise cut off the consequence.
- MCAP `trajectory_msgs/msg/JointTrajectory` topics are now graded as commands, with one channel per joint and point field, named after `joint_names` in a JointState's words and typed by field: `positions` as `position.<joint>`, typed `action.joint_position_command`, `velocities` as `velocity.<joint>`, typed `action.joint_velocity_command`, `accelerations` as `acceleration.<joint>`, typed as the new `action.joint_acceleration_command`, and `effort` as `effort.<joint>`, typed `action.joint_torque_command`. Each point is timed at its message's time plus its `time_from_start`, and a later message replaces the earlier plan's points from its own start. A topic whose `time_from_start` is negative or doesn't increase within a message is skipped with a warning. In `Dongkkka/Task_000802_Pick_up_a_white_sanitary_pad_with_right_hand_MCAP` (revision `57eba2c`), the six leader command topics were skipped with `flattened to nothing, skipping` and now grade, as in `position.arm_l_joint1` … `position.arm_l_joint7`. On three of its bags, `low signal-to-noise` now grades 135 channels where it graded 98, and `sudden changes` 240 where it graded 190, while the episode scores stay the same. Grades of other bags carrying these topics can change.
- MCAP command topics are now compared with the joint state they drive, joint by joint and by time. A `JointTrajectory` channel `position.<joint>`, or a JointState topic `--map`ped as `action.joint_position_command`, pairs with the `position.<joint>` channel of the bag's JointState topic, and each command sample is compared with the state sample nearest in time. In `Dongkkka/Task_000802_Pick_up_a_white_sanitary_pad_with_right_hand_MCAP` (revision `57eba2c`), the 57 leader command position channels of each bag were skipped, as in `no position state channel named 'positions.arm_l_joint1' in the same table`, and are now computed in all 161 bags. In bag `11_0` their mean errors run from 0 to 0.087 rad, 2 of them over the 0.05 review threshold. Tracking sends 160 of the 161 episodes to review, all of them already under review for other findings. Grades of bags with JointTrajectory or `--map`ped command topics can go to review.
- MCAP files with protobuf or JSON messages are now graded, on their own or beside ROS 2 topics. Protobuf needs its schema in the file, and JSON a `jsonschema` one. Numeric fields and arrays become channels named by their path, such as `pose.position.x`, and constant strings become labels. A topic whose every message holds its own timestamp, as a `google.protobuf.Timestamp` or a JSON object of `sec` and `nsec`, is timed by it with origin `unknown`. `kalanos[mcap]` now also installs `mcap-protobuf-support`.
- MCAP arrays of messages whose elements have names are now graded, in ROS 2 and protobuf: `tf2_msgs/msg/TFMessage` and `foxglove.FrameTransforms` transforms, `control_msgs/msg/DynamicJointState` interface values and `mocap4r2_msgs/msg/RigidBodies` bodies, and any other type that names its elements the same ways. The schema decides the name: a frame pair `<parent>-><child>`, the element's one `name` or `*_name` string field, or the one other string array beside the array. Channels are named after the element, as in `transforms.odom->base_link.transform.translation.x` or `interface_values.arm_l_joint1.position`. The elements one publisher sends together form one stream, `<topic>:<array>.<element>` after its first element in sorted order, timed by the elements' shared `header.stamp` when its message has none; elements in every message join the topic's own stream. An array whose elements have no name, or whose names repeat, are blank, collide, come and go or don't match the array's length, such as tracked detections, is left out with a warning naming it, and so is a message missing one of its publisher's elements. In `Dongkkka/Task_001060_BGF_left_hand_tape_MCAP` (revision `c90960f`), bag `12_0` skipped `/tf` and `/dynamic_joint_states` with `flattened to nothing, skipping`, and now gives five `/tf` streams and 579 joint channels. With the `uint8` change below, the bag has 17 streams and 1,586 channels where it had 9 and 343. It still grades `Review required` at Integrity 29, with `repeated values` on 1,214 of 1,387 channels where it was 221 of 265. In `alvgaona/lidarodom` (revision `1d988bf`), `/mocap/rigid_bodies` now carries body `91`'s pose beside `frame_number`, 8 channels where it had 1, and its blank marker names are left out with a warning. Static transforms, on a topic named `tf_static` with or without a namespace, are left out of `monotonic_violations` and `flatline_pct`, since each one holds until it is replaced. Grades of bags with `/tf` or other named element arrays can change.
- MCAP `uint8[]` and `byte[]` arrays in ROS 2 messages are now graded as numbers when the message holds one string array of the same length to name their values, a channel per value up to 256 values. The ROS 2 decoder hands them over as raw bytes, which were left out. Unnamed byte arrays, such as ids and encoded media, stay left out. In the same Dongkkka bag, `/left_hand/finger_pressures` and `/right_hand/finger_pressures` were skipped with `flattened to nothing, skipping` and now give 45 `uint8` channels each, as in `sensors.finger_l_sensor1.Present Pressure 1`.
- MCAP JSON topics whose schema names the elements of an array are now graded like the ROS 2 and protobuf ones: one channel per element and field, such as `joints.wrist.confidence`, or one stream per publisher when messages carry different elements, such as `/diagnostics:status.Steering Angle`. The schema must describe the array's items, directly or through a `$ref` inside the same schema. An array of objects without names is left out with a warning naming it, where it was dropped without one. Files with such topics gain channels, so their scores can change: in `LIDAR-GT/ego-clinical-task` (revision `716a3eb`), `raw/Vanillasky/session_001/wuji/right/right_glove.mcap` had 8 channels and graded `Ready` at 100, and now has 176 and grades `Ready` at 81.
- MCAP topics of Foxglove images are now cameras, checked as `sensor_msgs` ones are: `foxglove.CompressedImage` and `foxglove.RawImage` in protobuf and JSON, and `foxglove_msgs/msg/CompressedImage` and `foxglove_msgs/msg/RawImage` in ROS 2 bags. Compressed frames decode as JPEG or PNG and raw ones in `rgb8`, `bgr8` and `mono8`; another format, such as `h264`, leaves the camera checks `not_applicable` with a reason naming it. Raw `16UC1` and `32FC1` topics are depth. Frames are timed by the message's `timestamp`, with origin `unknown`. Before, these topics were skipped, or graded by their width, height and step.
- An MCAP file with topics in an encoding Kalanos doesn't decode, such as ROS 1, now logs a warning naming each one, and a file with no other topic is refused with the encodings found, as in `no channel this adapter can decode; encodings found: ros1 with ros1msg schema`.
- `mean_jerk_norm`, `max_abs_jerk` and `action_chatter` now compute on MCAP `sensor_msgs/msg/JointState` topics, where they were `not_applicable` with `binding prerequisites for 'derivatives' are unavailable`. The message definition says which field is a position and which a velocity, and the unit it leaves out cancels, since each joint is divided by its own standard deviation. In `Dongkkka/Task_000802_Pick_up_a_white_sanitary_pad_with_right_hand_MCAP` (revision `57eba2c`), `/joint_states` in bag `11_0` now reads 2.41 million, 93.2 million and 0.235. All three are report-only, so scores stay the same. Each channel's `binding.capabilities` gains a `normalised_derivatives` readiness entry, which the three metrics now require and name in their reason, and evidence that validates `derivatives` satisfies it too.
- A recording with one gripper now reports how far a tabletop pick and place got, as the report-only `pick_place_stages`: approach, grasp, lift and placement, each `Completed`, `Not completed`, `Not reached` or `Unknown`, with its time window, the time to replay from, the signals read and the reason, in the JSON and as a table in the HTML report. A grasp shows as the gripper staying more open than its command, or as a contact signal. A lift needs the end effector's height in metres, and a placement stays unknown because no object position is read. Missing or unsynchronised signals read `Unknown`, and no score or decision changes.

### Changed

- An MCAP compressed image topic is now typed as depth and left out of the camera checks when its first message has a `format` that starts with `16UC1` or `32FC1`, as in `16UC1; jpeg compressed mono8`, or holds a 16-bit grayscale PNG, in `sensor_msgs/msg/CompressedImage` topics too. Such a topic was checked as a camera unless its `format` named `compressedDepth` or its name was a known depth one, so grades of bags with one can change.
- An image or video field typed `extero.radar`, as with `--map /navtech/image_polar=extero.radar`, is now left out of the camera checks, as depth is. A radar or sonar image in `mono8` looks like a grayscale camera, so it is checked as one until it is mapped.
- MCAP `Image`, `CompressedImage` and `PointCloud2` topics timed by their header, and `JointState` topics with a stable `name` list, are now on capture time, so `effective_hz`, `dt_jitter_ms` and `drop_rate` compute on them, where they were `not_applicable` with `capture timing is not observable`. In `io-intelligence/FoldingTShirt_DualArxR5a_Samples` (revision `8b69c5b`), the four cameras read 14.93 Hz with a `drop_rate` of 0. Since `drop_rate` grades, the timing family now counts in the episode score: bag `251107_100905` went from 71.4 to 82.9, and grades of bags with these topics can change. Other header-stamped types, such as `sensor_msgs/msg/Imu`, keep origin `unknown`.
- `spike_pct` now floors each window's spread at the channel's quantisation step, the smallest nonzero change between consecutive samples in the episode, and reports it in the evidence as `spread_floor`. A one-count encoder flicker on a still joint is no longer flagged as a spike, and a large spike inside a window that doesn't move at all is now scored, where that window was skipped. Windows that never change now count toward `n_scored`, so the percentage shifts on channels with long holds even where nothing is flagged. On `lerobot/aloha_static_coffee` (revision `b144896`) the channel-episodes graded warning or worse fall from 568 to 182.
- `hf_vibration_ratio` is now reported and no longer graded. It divides a torque signal's spectral energy above 20 Hz by its total spectral energy, and an arm that holds still has almost no low-frequency torque to divide by, so its sensor noise scored as a fault. It was the only graded motion metric in the default policy, so reports no longer have a Motion score, and datasets with a torque stream sampled above 40 Hz can score higher or lower.
- `--map` on an MCAP JointState topic now replaces the type of its position channels only, and velocity and effort keep theirs. Before, all three took the mapped type, so `--map /joint_cmd=action.joint_position_command` graded velocity and effort as position commands.
- Cameras of any resolution are now checked. A frame over 2,097,152 pixels stopped the camera's sharpness, brightness-change, corrupt-frame and freeze checks, which then read as not checked, and frames are now measured whole at native resolution whatever their size. `lightly-ai/grand_tour_mcap_clips` (revision `134c5d5`) `grand_tour_2024-11-02-17-43-10.mcap` graded `Evidence missing` under `--profile vision-imitation-v1 --tier full`, with its three 1920x1280 `hdr` cameras under Coverage as `not checked for sharpness, brightness changes, corrupt frames, in 1 of 1 episodes: frame exceeds max_pixels`, and now grades `Ready`. Measuring a frame at native resolution is also faster: on one frame, 224 ms at 7680x4320 where it took 1,344 ms, and 51 ms at 3840x2160 where it took 250 ms, with the same results. Sharpness grades of datasets with such cameras can change.
- A tracked command and state pair whose streams have different timestamps is now compared by nearest time when both are on one declared clock, within one state sample interval, and is unavailable with `action and state have different timestamps and no shared clock domain` otherwise. Before, it was compared row for row: an MCAP JointState topic `--map`ped as `action.joint_position_command` was paired with `/joint_states` by name, and a 50 Hz command against 100 Hz state compared samples further apart with every row. MCAP topics timed by `log_time`, and topics timed by `header.stamp` or `publish_time` whose median offset from `log_time` is at least zero and under one sample interval, now share one clock domain per bag.
- On an MCAP bag, one topic's `monotonic_violations` findings now merge across its typed views, such as the position, velocity and effort of a JointState topic, as a LeRobot stream's views do. Findings merge only between streams with the same timestamps.
- A gripper that follows its command no longer goes to review for its tracking error. A gripper pair whose mean `|action - state|` is above the threshold now goes to review only when its command and state correlate below 0.5, or when either never changes, as with a gripper stuck for the whole episode. One stuck for part of an episode can now pass, with its error still in the report. The limit is the new policy key `diagnostic_reviews.paired_tracking_min_gripper_correlation`, and each paired tracking result now gives its `correlation`. On `lerobot/aloha_static_coffee` (revision `b144896`), 46 of 50 episodes went to review for the left gripper alone, which reads about 0.09 above its command when open, and now all 50 pass. Other channels keep the error threshold alone.
- `kalanos[mcap]` now needs `mcap` 1.7.0 and `mcap-ros2-support` 0.7.0 or later, which grade large ROS 2 bags faster and in less memory. In `Adyansh/grove-g1-lab-bags` (revision `1719ec9`), `canopy_lab_2026-11-13_2021_explore4_0.mcap` took 15 min 52 s and now takes 2 min 14 s, with the same report card. In `cortexdatalabs/MCAP-Housing`, `Lighting a stove.mcap` was stopped at 12.7 GB of memory and is now graded with a peak of 247 MB.
- Some ROS 2 fields read differently with `mcap-ros2-support` 0.7.0, so grades of bags with them can change. A `char[]` array gives channels only when the message holds one string array of the same length to name its values, as `uint8[]` and `byte[]` do, where it gave one channel per value. A `char` above 127 reads as positive, where it was negative. A topic whose messages end partway through a `uint8[]`, `byte[]` or string in their last field is skipped with a warning, where the data came back cut short. Negative seconds in a time or duration read as negative when the bag's schema leaves out the type's definition, where they read as a large positive number.

### Fixed

- The position of a pose, as in MCAP channels named `pose.position_0` or `pose.position.x`, was typed as `proprio.joint_position` and graded as an angle in radians. A `position` right under a segment named `pose` or ending in `_pose` now stays unmapped, as the pose's orientation does. A dictionary entry declares such segments for an alias in the new `excluded_parents`.
- `snr_db` read some constant channels as critical noise, which sent the episode to review. The 5-sample mean of a constant can differ from it by a rounding error, and the ratio of two such errors was reported as a signal-to-noise ratio: a channel holding `0.01389794` read 1.2 dB, while one holding `0.1` was `not_applicable`. Every constant channel is now `not_applicable`. `flatline_pct` still measures it.
- A NaN or infinite sample in one joint no longer makes `mean_jerk_norm`, `max_abs_jerk` or `action_chatter` fail and the episode `unknown` with `analysis encountered an operational error`. The joint is left out of the metric and listed in its evidence under `skipped_non_finite_channels`.
- `sharpness_score` read heavily blurred footage as sharp: past a 5x5 blur almost no detail is left, and the 3x3 re-blur removed what pixel noise remained, so the score rose with the blur. A frame whose native Laplacian variance is under 3.0 now scores 0. A 300-frame camera bag of a moving disc blurred 15x15 read 0.836 (good) and 25x25 read 0.931 (good), and both now read 0 (critical). Dark and blank frames, which `dark_frame_pct` and `blank_frame_pct` already report, no longer count towards `sharpness_score`, unless every summary frame is one, and the evidence counts them as `n_skipped`. A camera that shows only a plain surface or an empty view now also reads low, since it has no edges to measure. The sharpness band's *good* bound moves from 0.74 to 0.73, where the band's calibration rule now puts it. Sharpness grades of datasets graded before can change.
- An HDF5 recording that keeps its streams in sibling groups such as `action` and `state` was graded as one episode per group, and a group holding only scalars or strings, such as `additional_info/frequency`, was graded as an extra unknown episode that left the inventory incomplete. A file with `action/joint_position`, `state/joint_position` and a scalar `additional_info/frequency` graded as 3 episodes, 1 eligible and 2 unknown, and now grades as 1 episode with the id `root` and a complete inventory, its same-name datasets named by their path, as in `action/joint_position` and `state/joint_position`. Groups named `action`, `actions`, `state`, `states`, `obs`, `observation` or `observations`, in any case, are never episodes, and a group holding one of them beside fewer than two other episode groups is read as one recording.
- Groups holding only scalars or strings never count as episodes, so adding one leaves the episode count unchanged.
- Episode groups that hold their datasets only in subgroups, as in `data/ep0/action`, are now one episode each, where the first was split into one episode per subgroup and the others were not read.
- A robomimic HDF5 demo without its own timestamps was timed at the 1 Hz fallback rate, so its duration came out too long by a factor of its real rate. robomimic declares its rate inside the JSON `env_args` attribute, at `env_kwargs.control_freq`, which Kalanos now reads. `demo_0` of robomimic's Lift `low_dim_v15.hdf5`, 59 samples at 20 Hz, reported a duration of 58.0 seconds and now reports 2.9. Its timestamps are still generated from the rate, so the capture-timing metrics such as `effective_hz` still need a recorded time dataset. A demo's own time dataset still sets its timing, whatever `env_args` declares. The report's dataset summary now states the declared rate, as in `nominal_rate_hz: 20.0`.
- An MCAP bag's ROS 2 log, parameter-event, clock and recording-split topics are no longer graded as data, so their fields no longer raise `repeated values` findings. They are matched by message type (`rcl_interfaces/msg/Log`, `rcl_interfaces/msg/ParameterEvent`, `rosgraph_msgs/msg/Clock`, `rosbag2_interfaces/msg/WriteSplitEvent`), whatever the topic is named. A bag where only those topics held messages is now refused, and the card's Not analysed section shows `no topic yielded a stream apart from ROS 2 system topics, which are not graded: <topics>`, naming the ones that held messages. rosbag2's `talker.mcap` test bag got `repeated values` findings on `/rosout/level`, `/rosout/line` and `/rosout/stamp.sec`, and is now refused with `... which are not graded: /rosout`.
- MCAP image and point cloud topics that name their type without the `msg` folder, as in `sensor_msgs/CompressedImage`, were not read as images or point clouds. `sensor_msgs/CompressedImage` topics were skipped with `flattened to nothing, skipping`, and `sensor_msgs/Image` and `sensor_msgs/PointCloud2` topics had layout fields such as `height` and `width` graded as signals. `sensor_msgs/Image`, `sensor_msgs/CompressedImage` and `sensor_msgs/PointCloud2` are now read like their `sensor_msgs/msg/...` spelling. One bag of `io-intelligence/FoldingTShirt_DualArxR5a_Samples` (revision `8b69c5b`) graded `Evidence missing` with no camera under `--profile vision-imitation-v1 --tier full`, and now has 3,736 frames examined on four cameras.
- A folder of MCAP bags with a small JSON file beside each, such as an `episode.json` describing the recording, graded as `Incomplete - inventory not fully read` and exited 1, because each JSON file was refused for having no time axis. Those files are now listed under Not analysed as `no time axis`, as `skipped` entries with the reason `no_time_axis` in the report (report schema 8.5.0), and the inventory is complete when everything else was read. This applies when the run graded at least one episode from a bag and none from a JSON document; files with one JSON object per line keep their behaviour. The inventory stays incomplete for a bag that can't be read, a JSON file that doesn't parse, a CSV file with no time column, and an untimed JSON file in a run that graded no bag or also graded a JSON recording.
- Velocity and effort in an MCAP `sensor_msgs/msg/JointState` topic were typed as joint position, so they were graded against the position bands. Each channel now takes its type from its message field: `position` as `proprio.joint_position`, `velocity` as `proprio.joint_velocity` and `effort` as `proprio.joint_torque`. In `danielkha/VLA_pick_and_place` (revision `1610810`), `effort_0` was listed as `proprio.joint_position/effort_0` and is now `proprio.joint_torque/effort_0`.
- MCAP topics that name their type without the `msg` folder, as in `sensor_msgs/Imu`, were typed by their topic name, or not at all when the name matched nothing. `sensor_msgs/JointState`, `sensor_msgs/Imu`, `sensor_msgs/BatteryState`, `nav_msgs/Odometry` and `geometry_msgs/WrenchStamped` are now typed like their `msg/` spelling, whatever the topic is called.
- A JSONL file whose first 8 KiB ended partway through a multi-byte UTF-8 character was not detected as JSONL and was listed as skipped. A recording whose third record holds `"note":"aaa…é"` with the `é` starting at byte 8191 is now graded. Bytes that aren't valid UTF-8 still stop detection. ([#196](https://github.com/KalanosAI/kalanos/pull/196))
- An MCAP bag with one topic whose schema or messages could not be decoded was refused whole, listed under Not analysed with that topic's decoder error, such as `Parsing for type time is not implemented` for a ROS 1 `time` field or `'val_occ' is an invalid constant name` for a lowercase constant. That topic is now skipped with the warning `topic '<topic>' could not be decoded (<error>), skipping`, and the bag's other topics are graded. A topic that fails partway is dropped whole. A bag where no topic decodes is still refused, and the card's Not analysed section shows `no topic could be decoded: <topic>: <error>; ...`. `Voxel51/treescope-vat0723-multimodal` (revision `0b6d2a9`) and `SimonWSY/ur7e-punch-needle-bags` (revision `f8e8ee4`) were refused and now grade `Review required`, skipping 2 and 5 topics. `jlblancoc/ual-husky-campus` (revision `6988516`) `ual_husky_campus_03_stereo_2.mcap` was refused and now reads its two camera image topics with a complete inventory.
- An MCAP bag with a long numeric array, such as an occupancy grid or a laser scan, got one channel per value, so a grade could run for hours or exhaust memory. An array of more than 256 values is now left out unless the message names a joint for each value, as `JointState` and `JointTrajectory` do. The topic's other fields and its timing are still graded, and a `long_array_not_graded` dataset warning names the topic, the array and its length, shown as `long arrays` under Coverage on the report card (report schema 8.5.0). Laser scans no longer have a channel per beam, so scores of bags that hold them can change. `BABTUNA/data-engine-corpus-fixtures` (revision `0f00741`) `hundreds-of-channels.mcap`, 20 MB, ran past 2 hours without finishing and now grades in 12 seconds.

## [0.11.2] - 2026-12-24

### Changed

- Clarified the local LeRobot v3 quickstart, per-camera video coverage, synchronization limitations, ROS 2 MCAP support, and CI gate example in the README and PyPI package description. Added direct links to the validator guide and public audit Hub.
- Added a WetLab camera review notebook for recording-level findings, reviewer decisions, and optional separate-copy command previews. Linked the company page from the README.
- No grader implementation, dependencies, or report-schema changes.

## [0.11.1] - 2026-12-15

### Changed

- Clarified the PyPI summary and keywords for robotics dataset validation.
- Updated the README quickstart, sample audit report, and adapter and profile documentation.

## [0.11.0] - 2026-12-08

Report schema 8.4.0.
Command tracking in the default grade, `--episodes`, `--include` and `--exclude` to grade part of a dataset, same-task peer comparison for cohorts, a flag for generic task instructions, and fixes for HDF5 files with repeated dataset names, width-mismatched LeRobot features, numeric tasks and freezes across sampled windows.

### Breaking

- Two HDF5 datasets in one episode that share a name, such as `left/joint_pos` and `right/joint_pos`, are now named by their path in the episode group, where both were named `joint_pos`. A file whose clashing datasets raised no finding graded before under the short name, so a `--map` entry for one of them now takes its path, as in `left/joint_pos`. Datasets with a unique name keep their name. ([#183](https://github.com/KalanosAI/kalanos/pull/183))

### Added

- A default grade now measures how closely each action channel follows its command, with no bundle or diagnostic plan. An action channel pairs with the position state channel of the same name in the same source table, so a LeRobot `action` pairs with `observation.state` and not with `observation.effort` or `observation.velocity`. Each episode gets a `tracking` diagnostic per pair, `paired:<feature>[<index>]`, with `mean |action - state|` over rows where both are finite, matched on source row with no lag, in the channels' native units, and the dataset gets the mean pooled over matched rows, the worst episode and the episodes sent to review. Above `diagnostic_reviews.paired_tracking_max_mean_abs_error`, 0.05 in the default policy and an uncalibrated candidate, the episode goes to review in the `consistency` family; it never blocks and changes no quality score, but like any review it leaves `readiness.score` undefined. An action channel that can't be paired is skipped with its reason, such as `no position state channel named 'gripper' in the same table`, a `delta` or `rate` command, or units that differ. On `lerobot/aloha_static_coffee` (revision `b144896`) the left gripper's dataset mean is 0.073 and the right's 0.0231, so 46 of 50 episodes go to review for the left gripper, its dataset score stays 82.2 (B), and readiness goes from 82.2 to undefined. The HTML diagnostics section previews the commanded and measured values of each result sent to review and of each dataset result. A report on a dataset without action channels is unchanged and has no `diagnostics` section; one with them now does, so `kalanos compare` against an earlier report gives `diagnostic plan_digest differs or is missing`. The new policy key changes the default policy's identity (report schema 8.4.0). ([#182](https://github.com/KalanosAI/kalanos/pull/182))
- `kalanos grade --episodes` grades only the LeRobot v2 or v3 episodes whose `episode_index` it lists, as ids and inclusive ranges: `0,5:10`, `100:` to the last episode, `:20` from the first. The card shows a `selection` row with the episodes graded out of those declared, and the report records it as `inventory.selection` and, per source, `datasets[].selection` (report schema 8.4.0). A listed id the dataset lacks is named, counts as unknown and leaves the inventory incomplete, so the default `--fail-on` exits 1. A selection raises no `episode_count_mismatch`. Unselected episodes are not downloaded: their files for LeRobot v2, their parts of each video for v3. `--max-remote-gb` and `--max-remote-files` are not applied to a selection on either version, since what a LeRobot v3 selection downloads can't be told from its episode index. Read-ahead is off for a selection other than one range of two or more episodes, unless `KALANOS_REMOTE_READAHEAD_BLOCKS` is set. `--episodes` can't be combined with `--publish`, and on any other format it exits 2. ([#179](https://github.com/KalanosAI/kalanos/pull/179))
- A cohort declared under `diagnostics.cohorts` now compares each episode with its same-task peers in `peer_comparison`: an `outlier_rank` out of the cohort size by `robust_mean_distance` in `MAD`, `normalization_dimensions_affected` in `dimensions`, counting the feature and action bounds the episode alone extends, and `action_divergence` in `range fraction`, how far its actions differ from those of the nearest peer rows at similar states, with the time window to inspect. Actions are declared in the new `actions` field and must share the features' source rows and times. A cohort below `min_peer_episodes` (5) episodes with finite rows gets `peer_comparison` unavailable with the count, and a cohort with no actions gets `action_divergence` unavailable with `cohort declares no action features`, never 0. The neighbour count (`divergence_neighbors`, 5) and the 95th-percentile window are uncalibrated candidates. The HTML diagnostics section shows a peer table per cohort. None of it changes a score, readiness or an episode decision, or trims anything. The new fields change the plan identity, so `kalanos compare` rejects an earlier cohort report against a new one as a changed plan (report schema 8.4.0). ([#178](https://github.com/KalanosAI/kalanos/pull/178))
- `kalanos grade --include` and `--exclude` grade only the files whose path under the input matches an include and no exclude. Both take a glob and repeat: `*` and `?` stay within one folder, `**` spans folders, matching is case-sensitive, `*` and `**` don't match a name starting with `.`, and a pattern without `/` matches the file name at any depth, so `--include "*_a.csv"` keeps `run_a.csv` and `day1/x_a.csv`, and `--exclude "**/calib/*"` drops the files directly inside any `calib` folder. Files left out are not opened or downloaded, locally or on `hf://`, and are not listed as skipped. The card shows a `files` row with the files matched out of all files and the patterns, and the report records them as `inventory.files` (report schema 8.4.0). `source.size_bytes` and `source.file_count`, and with them `--max-remote-gb` and `--max-remote-files`, count the matched files only. Patterns that match no file exit 2 before anything is read. A LeRobot dataset folder is filtered only whole: it is graded when all its files match and not read when none does, and a pattern that leaves out some of its files exits 2. The options combine with `--episodes`, as in `--include "ds/**" --episodes 1`, and can't be combined with `--publish`. `--hash-source` hashes the matched files only, under a new `matched` scope. A symlink to a directory is listed as skipped with `symlink_not_filtered`, even inside a folder the patterns leave out, since its files can't be matched. A pattern starting with `/` or `./` exits 2. `wcmatch` is a new direct dependency, used for the glob matching. ([#181](https://github.com/KalanosAI/kalanos/pull/181))
- A report-only annotation metric, `annotation.task_instruction_generic`, flags an episode whose task instruction is too vague to tell a policy what to do. After lowercasing, collapsing whitespace and dropping trailing punctuation, an instruction is generic when it matches a placeholder (`do the task`, `default task`, `none`, `null`, `n/a`, `todo`) or is a single word; both rules are uncalibrated candidates. `Hold` is flagged, `Pick up the red cube` is not, and a blank instruction is left to `task_instruction_missing`, so this metric reports it unavailable. The JSON report lists each generic instruction with the rule it matched, and the HTML shows the flag on each episode. It changes no score, readiness or episode decision (report schema 8.4.0). ([#180](https://github.com/KalanosAI/kalanos/pull/180))

### Fixed

- A LeRobot feature that stores another number of values per frame than its shape declares, such as `action` declared `[7]` and stored with 12 values, was reported as 100% missing values on every declared channel. Its channels are now unassessed with the reason `action declares 7 values per frame, stores 12`, and a `channel_width_mismatch` dataset warning shows both widths on the card's `channel width` row. A feature with only some malformed frames is now unassessed as a whole, where its other frames used to grade. `schema.element_count_mismatch_count` still blocks the episode (report schema 8.4.0). ([#185](https://github.com/KalanosAI/kalanos/pull/185))
- A LeRobot or HDF5 task stored as a number, such as `"tasks": [0]` in `meta/episodes.jsonl`, was graded as the instruction `"0"`, which `task_instruction_generic` then flagged as one word. Values that are not text are no longer read as instructions, and a `task_not_text` dataset warning counts the episodes and shows one value on the card's `instructions` row. A dataset whose only tasks are numbers now has no instructions, so the task metrics are not applicable (report schema 8.4.0). ([#185](https://github.com/KalanosAI/kalanos/pull/185))
- An HDF5 file with `obs` and `next_obs` groups, as every robomimic dataset has, no longer stops the grade with `duplicate finding ids`. `next_obs` groups are not read, since they repeat `obs` one step later. Two datasets in one episode that share a name, such as `left/joint_pos` and `right/joint_pos`, are now graded as separate streams named by their path in the episode group; datasets with a unique name keep their name. ([#183](https://github.com/KalanosAI/kalanos/pull/183))
- `vision.frozen_frame_pct` now reads sampled windows that touch as one window, so a freeze crossing the edge between them counts as one run. Before, the pair of frames across that edge was never compared, so the freeze was split in two, or missed when each half was under 0.5 s. On 301 frames at 30 fps, a freeze of frames 18-41 read 0% sampled and now reads 8.0%, one run over the same frames the full scan finds. A frame between two windows that don't touch is still never read, so it still ends a run. `n_windows` in the evidence now counts the merged windows. The frames read and the full scan are unchanged. ([#184](https://github.com/KalanosAI/kalanos/pull/184))

## [0.10.4] - 2026-12-02

Report schema 8.3.0.
Report-only motion metrics for idle stretches and gripper grasps, a review finding for LeRobot episodes whose last row isn't marked done, ten notebooks on camera defects, and fixes for LeRobot and JSON datasets that stopped the grade or graded the wrong episodes.

### Added

- Ten Colab notebooks, each on one camera defect Kalanos finds in a public LeRobot dataset graded with the `vision-imitation-v1` profile at the full tier: a broken phone camera (`kalanos_so100_test5_broken_camera.ipynb`), dropped and stalled frames (`kalanos_task1_15fps_dropped_frames.ipynb`), an out-of-focus camera (`kalanos_handsoutreal_out_of_focus.ipynb`), video that runs past its data (`kalanos_groot_rollout_video_past_data.ipynb`), an overexposed wrist camera (`kalanos_small_engine_overexposed_wrist.ipynb`), black wrist cameras (`kalanos_umi_test_black_wrist_cameras.ipynb`), an underexposed wrist camera (`kalanos_eval_pi3_underexposed_wrist.ipynb`), a camera that loses focus (`kalanos_record_test_focus_loss.ipynb`), a camera that breaks down and goes black (`kalanos_duct_tape_camera_blackout.ipynb`), and a frozen wrist camera with video past its data (`kalanos_data_cap_frozen_wrist.ipynb`). From the parts of a saved grade they need, each charts what Kalanos flagged against its bounds, lists the findings it covers with links to the LeRobot visualizer, and shows the frames and video of chosen episodes. The scripts that produced the saved grades are in `notebooks/reports/`, and an optional cell regrades the dataset and compares the result. They pin Kalanos 0.10.3. ([#161](https://github.com/KalanosAI/kalanos/pull/161))
- A LeRobot episode whose last row has `next.done=false` now goes to review with `annotation.episode_end_not_done`, when at least one other episode in the dataset ends with `next.done=true`. The finding names the last row's `frame_index`. Datasets without a Boolean `next.done` column, or where no episode ends with it set, grade as before. ([#162](https://github.com/KalanosAI/kalanos/pull/162))
- A dataset whose episodes carry task instructions now gets a `task_label_not_assessed` dataset warning, shown on the card as a `task labels` row under Coverage, stating that no check compares the instructions with what the episodes record. Verdicts and scores don't change (report schema 8.3.0). The two-episode LeRobot v2.1 test fixture, whose episodes both carry `pick up the cube`, gets `Task-label correctness not assessed: no check compares the task labels of 2 of 2 episodes with what they record.` ([#164](https://github.com/KalanosAI/kalanos/pull/164))
- Seven report-only motion metrics show where a recording's joints sit still: `idle_lead_s`, `longest_mid_pause_s`, `idle_tail_s`, `suggested_inspection_range_s` and `robot_idle_s` in seconds, `end_motion_ratio` comparing the speed in the last 0.5 s with the usual moving speed, and `arm_idle_s` per joint-position stream, so per arm where a `device:` binding or a keyed adapter splits them. Stillness is relative to each channel's own speed (under 5% of its 95th percentile for 0.5 s or more, both uncalibrated candidates). Each result gives its time window, and a check that can't run says why. An idle stretch can be an intentional hold, so none of them grades, raises a finding or trims anything, and scores and decisions don't change (report schema 8.3.0). ([#165](https://github.com/KalanosAI/kalanos/pull/165))
- Five report-only motion metrics show how each gripper opens and closes: `gripper_transitions` and `gripper_transitions_per_s` count every open and close, `grasp_attempts` counts the closes, `regrasp_candidates` counts a reopen followed by a close with the arm at the same pose, and `suspected_empty_grasps` counts closes that settle at the calibrated closed position with no contact or load signal. Each result gives the count per gripper and the time window to inspect, and a check that can't run says why, such as `no gripper channel`, `no calibrated closed position` or `no contact or load signal`. The bands (closed at 25% of the span, open at 50%, held for 0.1 s), the same-pose distance and the contact rise are uncalibrated candidates, and a retry made with an open gripper is not detected. None of them grades, raises a finding or trims anything, and scores and decisions don't change. ([#168](https://github.com/KalanosAI/kalanos/pull/168))

### Changed

- A camera whose declared video window lies wholly outside its video file now says `Video window outside referenced file` in its blocking `vision.camera_stream_present` finding, in place of the read failure it named before. The finding's evidence gives the declared window (`declared_window_s`), the file's bounds as its container states them (`file_bounds_s`), and the frames found in the window against those expected (`observed_frames`, `expected_frames`), and the HTML finding row shows them. Without bounds stated in the container, the read failure stays the reason and the window and frame counts are still given. The container format gains `start_s`, where the file's first frame sits (report schema 8.3.0). Episode 2142 of `lerobot/taco_play` (revision `15f69c93`) points its `observation.images.rgb_static` camera at 9424.8-9429.2 s of `file-000.mp4`, which ends at 9424.8 s, and finds 0 of 66 frames there. The evidence's `window_check` states whether the window was found `outside` or `inside` the file, or is `unverified` when the container states no bounds or cannot be opened, or the episode declares no frames or an empty window, and the HTML row then says `file bounds unverified`. ([#156](https://github.com/KalanosAI/kalanos/pull/156), [#158](https://github.com/KalanosAI/kalanos/pull/158))
- An HTML metric chip now shows why an unavailable metric could not run, as `— (reason)`, and a result's time window, as `7 s (2-9 s)`, where its evidence gives one. ([#165](https://github.com/KalanosAI/kalanos/pull/165))

### Fixed

- A LeRobot feature declared with a shape of no fixed width, such as `[-1]`, now grades one channel per declared name, where it got no channels and stopped the grade with `payload has 0 rows but timestamps has 448`. `USC-PSI-Lab/SIMPLE-decoupled-wbc-Teleop` (revision `db1e1835`) declares `states` and `action` as `[-1]` with 32 and 36 names, and they now grade 32 and 36 channels. A feature with no fixed width that declares no names is left out of grading, the rest of the dataset still grades, and a `channel_count_undeclared` dataset warning names it, as in `<path>: observation.velocity declares no fixed width and no channel names; it was not graded.` (report schema 8.3.0). ([#170](https://github.com/KalanosAI/kalanos/pull/170))
- A LeRobot parquet file whose footer can't be read is now named in its own `unresolved` entry with the reason `invalid Parquet footer`, where the whole dataset got one entry naming its root and the full polars error. In a v3.0 dataset with an unreadable episode index file, every unreadable index and data file is named. In a v2.0 or v2.1 dataset, the episodes whose files can be read are graded and the dataset still counts as one refused source. `edmos7/eval_act-trajectory-pickplace_v1_00`, whose `meta/episodes/chunk-000/file-000.parquet` and `data/chunk-000/file-000.parquet` are both cut short, now lists those two files, and the HTML report's NO SCHEMA tile reads 2. The card's Not analysed section lists refused files before skipped ones and hidden entries last, shows each path in full with `/` separators on every OS, and puts each reason on its own line under its path when a row doesn't fit the width. ([#169](https://github.com/KalanosAI/kalanos/pull/169))
- A LeRobot v3.0 dataset whose episode index names its cameras differently from `info.json` no longer stops with `the episode index lacks the LeRobot v3 columns ...`. The declared cameras the index has no columns for are not graded as video, no camera is matched to another, each episode with an index row is blocked by the new `schema.camera_not_indexed_count`, and a `camera_name_mismatch` dataset warning names both sets (report schema 8.3.0). A camera with only some of its index columns is still refused. `mlcf-robot/eval_so100_2` (revision `c3863e07`) declares the cameras `top`, `wrist` and `belly` while its index names `camera1`, `camera2` and `camera3`. It loaded 0 episodes before and loads 2 now, both blocked: episode 0 for its 3 unindexed cameras and episode 1 as absent from the episode metadata. ([#166](https://github.com/KalanosAI/kalanos/pull/166))
- The `episode_count_mismatch` warning on a LeRobot v3.0 dataset now gives the declared, indexed and found counts, counting repeated index rows once, and names up to 3 episodes found in the data with no index entry. It leaves the inventory incomplete when the index and the data disagree, and is raised then even when the totals match or no count is declared. A declared total below the episodes the index and data agree on leaves the inventory complete, and declared episodes that never loaded still leave it incomplete, as before. For `mlcf-robot/eval_so100_2` it reads `Inventory mismatch: 0 declared, 1 indexed, 2 found in frame data. Episode 1 has 823 rows but no index entry.` ([#166](https://github.com/KalanosAI/kalanos/pull/166))
- A LeRobot v2.0 or v2.1 dataset is now read from the episodes `meta/episodes.jsonl` lists and the data files matching `data_path`, where it read as many episodes as `total_episodes` declared. The two-episode v2.1 test fixture with `total_episodes` set to 1 graded 1 episode with no warning, and now grades 2 with `Inventory mismatch: 1 declared, 2 indexed, 2 found in frame data.` An episode file with no line in `meta/episodes.jsonl` is graded and blocked by `schema.episode_not_in_metadata`, and a dataset without that file has every episode blocked so. A listed episode whose data file is missing no longer stops the dataset: it is listed with no streams and blocked by `schema.episode_file_mismatch`. A dataset without `total_episodes`, which stopped with `KeyError`, now grades. When `videos/` exists, a declared camera with no folder there is not graded as video, each listed episode is blocked by `schema.camera_not_indexed_count`, and the `camera_name_mismatch` warning names the folders that differ from `info.json`. v2 episodes now report `episode_file_mismatch`, `episode_not_in_metadata` and `episode_index_repeated`, where they were not applicable; an `episode_index` repeated across lines of `meta/episodes.jsonl` is not detected, and `episode_index_repeated` reports 0. ([#167](https://github.com/KalanosAI/kalanos/pull/167))
- Episodes with identical numeric payloads but different labels or task instructions are no longer duplicates of each other. Every adapter now reads each episode's labels, the string fields that hold one value across it, and the duplicate check pairs only episodes with the same task instructions and the same value of every label, where a value only one episode holds reads as none, so copies given new ids are still found. Identical motion across several labels gets one `identical_motion_across_labels` dataset warning with a count per label, an `integrity.duplicate_episode` finding's evidence states that numeric payloads, task instructions and labels were compared and camera footage was not, and `near_duplicates.pairs_across_labels` counts the near pairs left out for differing labels (report schema 8.3.0). In `dorianatschool/color_classification_observer` (revision `6f50efc3`), whose 1,000 episodes repeat one motion labelled blue, green or red in `comm_target`, the exact tier found one group of 1,000 and now finds three, of 352, 326 and 322 episodes, beside the warning `1,000 episodes share identical action and observation.state sequences: 352 blue, 326 green, 322 red. Camera footage was not compared.` Each colour's episodes still match each other on payload and label, so all 1,000 stay in review. Copies of one motion under paraphrased instructions leave review and get the warning instead. ([#163](https://github.com/KalanosAI/kalanos/pull/163))
- A LeRobot feature declared with a multi-dimensional shape, as `obs.state.manipulator.eef_pos` (`[1, 3]`) and `eef_quat` (`[1, 4]`) in `sleepyshaman123/stack_ur5_allegro` (revision `f1a1ed6b`), now grades one channel per value, read row-major, where it graded as one list-valued channel that every integrity metric called not numeric. `missing_pct`, `flatline_pct`, `spike_pct` and `drift` are computed on each of its 7 channels, and numeric coverage goes from 0 of 100 episodes to 100 of 100. No quaternion order is inferred for `eef_quat`. A frame whose feature holds another number of values than its shape declares is null in every channel of that feature and blocked by the new `schema.element_count_mismatch_count`, which names the field, the frame and `expected 3, found 2`. A short row in a variable-length list column used to stop the dataset with `get index is out of bounds`. ([#160](https://github.com/KalanosAI/kalanos/pull/160))
- A LeRobot feature that declares the same name for two of its members, as LIBERO's `observation.state` names indices 6 and 7 `gripper`, no longer stops the dataset with `projections contained duplicate output name`. Each member grades separately as `observation.state[6]` and `observation.state[7]`, keeps `gripper` as its declared name, and gets no meaning inferred from it, and a `duplicate_channel_label` dataset warning names the feature, the name and the indices (report schema 8.3.0). Episode 0 of `continuallearning/libero_goal_image_task_0_er_new` (revision `da126e11`) loaded 0 of 1 episodes before and loads 1 of 1 now. ([#153](https://github.com/KalanosAI/kalanos/pull/153))
- A JSON file whose top-level object holds a list of records, as the `metadata.json` of `xenorobotics/towel-fold-trimmed-v5` holds its `episodes`, no longer stops the grade with `cannot cast List type to String`. List, array and struct columns are no longer candidates for the entity key, and the file is refused for having no time axis, as other metadata files are. ([#154](https://github.com/KalanosAI/kalanos/pull/154))
- A LeRobot v3.0 dataset whose episode index files hold the same columns in different orders no longer stops with `unable to vstack, column names don't match`. Columns are matched by name, and `adityabhaskara/batch_encoding_test` loads 5 of 5 episodes where it loaded 0. Files that disagree on a column or its type are refused with a message naming both files and the column. ([#157](https://github.com/KalanosAI/kalanos/pull/157))
- A LeRobot v3.0 dataset copied from macOS, with a `._*` AppleDouble file beside each parquet, no longer fails on those files. Files and directories whose names start with `.` are skipped under `meta/episodes/` and the data directory. ([#154](https://github.com/KalanosAI/kalanos/pull/154))
- A LeRobot v3.0 dataset whose episode metadata gives the same `episode_index` to more than one row no longer stops the grade with `1 validation error for NearPairs`. Each such row is loaded as its own episode, `row<k>_episode_<idx>`, k being its position across the metadata files in path order, and blocked by the new `schema.episode_index_repeated` metric, and the dataset's other episodes grade as before (report schema 8.3.0). `continuallearning/eval_dit_posttrainv2_clare_dit_0_2_real_2_on_real_2_seed1000`, whose `meta/episodes/chunk-000/file-001.parquet` reuses indices 6 to 9 for four other recordings, now grades 15 episodes and blocks the 8 that share an index. ([#154](https://github.com/KalanosAI/kalanos/pull/154))
- An adapter that yields two episodes with the same id no longer stops the grade with `1 validation error for NearPairs`. The first is graded, and each later one is dropped and listed in `inventory.failed` with the source it came from. A dropped episode counts as unknown and leaves the inventory incomplete, so the default `--fail-on blocked,unknown` exits 1, and `--fail-on blocked` exits 0 with a warning that names the episodes not graded. ([#155](https://github.com/KalanosAI/kalanos/pull/155))

## [0.10.3] - 2026-11-25

Report schema 8.2.0.
LeRobot per-episode statistics that disagree with the episode data are reported, LeRobot depth cameras named by their mount grade as depth images, and the notebooks are rewritten around saved reports.

### Added

- A Colab notebook for coursework, `notebooks/kalanos_assignment_dataset_check.ipynb`, with decision, evidence and report-only warning charts and a review-queue CSV for three saved worked examples, or for your own dataset or saved report. An optional cell regrades the worked examples from their pinned sources and compares them with the saved ones. It pins Kalanos 0.10.2. ([#139](https://github.com/KalanosAI/kalanos/pull/139), [#144](https://github.com/KalanosAI/kalanos/pull/144))
- A Colab notebook, `notebooks/kalanos_liftplace_corrupt_footage.ipynb`, on the 91 episodes of `zima-robot/liftplace-ee-xyz-500-v2` that Kalanos 0.10.2 blocks: 89 for corrupt camera frames and 2 whose video runs past their data. From the parts of a saved grade it needs, it charts the corrupt frames and the video lengths against Kalanos's block bounds, lists every affected episode with links to the LeRobot visualizer, and shows the frames Kalanos flagged and the video of chosen episodes. Its last section gives the commands that produced the grade, and an optional cell runs them again and compares the result. It pins Kalanos 0.10.2. ([#150](https://github.com/KalanosAI/kalanos/pull/150))
- `schema.stats_mismatch_count` reports the features whose stored per-episode statistics (`min`, `max`, `mean`, `std`, `count`), which training reads to normalise its inputs and outputs, no longer match the episode's data, for instance after the data was edited and the statistics were not regenerated. It covers LeRobot v2.1 (`meta/episodes_stats.jsonl`) and v3.0 (the `stats/*` columns of `meta/episodes`), compares every numeric feature except video and image features, and counts a statistic as stale when an element differs by more than `1e-6 + 1e-3 * abs(stored)`, or when `count` differs from the row count at all. It is report-only under the default policy, so it never moves the score or blocks an episode, and not applicable for LeRobot v2.0 and at the metadata tier. ([#140](https://github.com/KalanosAI/kalanos/pull/140))

### Changed

- The Compare notebook, `notebooks/kalanos_compare_dataset_audits.ipynb`, loads two saved Kalanos 0.10.2 reports instead of inline extracts, charts every episode against its camera's normal range, and has an optional cell that regrades both datasets and checks them against the saved reports. It pins Kalanos 0.10.2. ([#146](https://github.com/KalanosAI/kalanos/pull/146))
- The MimicGen notebook, `notebooks/kalanos_mimicgen_preflight.ipynb`, grades the pinned file with the Kalanos CLI instead of `subprocess`, and charts where in each demo the held-still channels that send 9 of 10 demos to review stop moving, in place of raw action traces. It drops the D0/D1 comparison mode and the extra SHA-256 check. It pins Kalanos 0.10.2. ([#149](https://github.com/KalanosAI/kalanos/pull/149))
- The Cube to Bowl notebook, `notebooks/kalanos_cube_to_bowl.ipynb`, shows gripper-camera frames from episode 000008 beside a typical episode's, and plays episode 000008's clip, in place of the sharpness scatter. It pins Kalanos 0.10.2. ([#149](https://github.com/KalanosAI/kalanos/pull/149))
- The quickstart writes the HTML report in a shell cell of its own, and zips and downloads the reports in a separate Python cell. ([#149](https://github.com/KalanosAI/kalanos/pull/149))
- The notebook charts use the Kalanos palette and type: a warm paper background, green for pass, ochre for review, red for blocked and grey for unknown, set in IBM Plex Sans with IBM Plex Mono for metric names and axis tags where those fonts are installed, and Arial and the system monospace font otherwise. In the dot charts, review and blocked episodes also have their own symbol, and in the decision bars blocked and unknown segments carry a pattern, so these charts don't rely on colour alone to tell statuses apart, and the assignment notebook marks each camera median with a grey tick instead of a diamond. The quickstart chart's title gives the episode total, and the Cube to Bowl frames name their dataset. ([#149](https://github.com/KalanosAI/kalanos/pull/149))

### Removed

- The pick-and-place notebook, `notebooks/kalanos_pick_and_place_audit.ipynb`. It graded the same dataset as the Cube to Bowl notebook, and the assignment notebook grades your own dataset. ([#149](https://github.com/KalanosAI/kalanos/pull/149))

### Fixed

- LeRobot camera features named `wrist_depth`, `top_depth`, `left_depth`, `right_depth` or `overhead_depth` grade as depth images instead of unmapped, so the camera checks (exposure, brightness, contrast, sharpness and the rest) no longer run on them, and they no longer count as camera footage in coverage or the camera score, as `observation.images.depth` already did not. Some datasets store these streams as 3-channel `yuv420p` video with `video.is_depth_map` false, so the name is what marks them. Graded with `vision-imitation-v1` at the full tier, `prateeks-iu/pick_sugar_fixed` (revision `0d1c5720`) had 62 of its 100 episodes in review, each for an exposure shift on its wrist depth camera, and now has all 100 eligible. ([#136](https://github.com/KalanosAI/kalanos/pull/136))

## [0.10.2] - 2026-11-22

Documentation and notebooks only; no code or report schema changes.

### Added

- Three Colab notebooks, `kalanos_pick_and_place_audit.ipynb`, `kalanos_mimicgen_preflight.ipynb` and `kalanos_compare_dataset_audits.ipynb`, and a notebooks index with Open in Colab links. ([#129](https://github.com/KalanosAI/kalanos/pull/129))

### Changed

- The README is shorter: a one-line description, a runnable install and grade example, and a chart of the 11 ALOHA episodes the quickstart sends to review. ([#131](https://github.com/KalanosAI/kalanos/pull/131))
- The Cube to Bowl notebook installs Kalanos into the notebook kernel like the quickstart, and its sharpness chart labels each camera reading by its blur flag. ([#129](https://github.com/KalanosAI/kalanos/pull/129), [#130](https://github.com/KalanosAI/kalanos/pull/130))

## [0.10.1] - 2026-11-19

Report schema 8.2.0.
Unknown episodes count their review findings, LeRobot channels are typed by their declared names, remote LeRobot v2 grades download upcoming episodes' video in the background, and grades with video no longer fail under PyAV 19.

### Added

- Each episode's eligibility gains `review_findings`, the number of its findings that request review, kept when a missing requirement makes the episode unknown or a block outranks them, and the report card's "Needs attention" row for an unknown episode shows it (report schema 8.2.0). Before, an unknown episode's review findings showed only in its reasons, so a dataset could list sources needing review while 0 episodes were in review. ([#115](https://github.com/KalanosAI/kalanos/pull/115))
- `dictionary.yaml` entries can list `channel_patterns` (`features`, `names` and `exclude` globs) to type the channels of a feature no alias resolved, by their declared names. A `--map`, `--map-file`, bundle or sidecar mapping of the feature replaces them. ([#120](https://github.com/KalanosAI/kalanos/pull/120))
- Grading a remote LeRobot v2 dataset downloads the video files of the episodes after the one being graded, whole and in episode order, in the background, and drops each episode's files once it is graded. `KALANOS_REMOTE_PREFETCH_BYTES` caps the bytes held (default 200 MB, `0` turns it off); a file larger than the cap streams as before. `RoboCOIN/Agilex_Cobot_Magic_fold_towel_pink_tray` (50 episodes, 150 video files), graded from `hf://` on 4 cores, took 1 min 50 s instead of 4 min, and its peak memory rose from 329 MiB to 641 MiB, of which about 125 MiB is memory the allocator keeps for the download threads rather than downloaded files. `RoboCOIN/AI2_Alphabot_2_tidy_countertop` (406 episodes, 1,624 video files, 18 GB) took 22 min 30 s instead of 67 min 30 s, and its peak memory rose from 851 MiB to 1,237 MiB. Metric values are unchanged. ([#126](https://github.com/KalanosAI/kalanos/pull/126))
- A second Colab notebook, `notebooks/kalanos_cube_to_bowl.ipynb`, grades a pinned commit of the public `triton7777/cube_to_bowl_so100` SO-100 dataset with the `vision-imitation-v1` profile at the full tier, shows the episode it sends to review, and offers the JSON report, the HTML report and a provenance file as downloads. ([#125](https://github.com/KalanosAI/kalanos/pull/125))

### Changed

- `kalanos[video]` requires `av>=13,<19`, since PyAV 19 changed how a frame's side data iterates. ([#123](https://github.com/KalanosAI/kalanos/pull/123))
- The Colab quickstart notebook is rewritten: it installs Kalanos into the notebook kernel, grades `lerobot/aloha_sim_transfer_cube_human` with the CLI, reads the saved report in Python, charts the signal-to-noise finding that sends 11 of its 50 episodes to review, and offers the JSON and HTML reports as a download. ([#124](https://github.com/KalanosAI/kalanos/pull/124))

### Fixed

- The HTML report's header shows "Readiness not established" and its reasons when the readiness index is undefined, instead of the word "undefined" at full score size, and the page no longer carries the whitespace-only lines its template's block tags left behind. ([#127](https://github.com/KalanosAI/kalanos/pull/127))
- LeRobot state channels named `<motor>.pos`, or with the joint names SO-100, Unitree G1, AgileX and ALOHA arms declare (`main_shoulder_pan`, `kLeftShoulderPitch`, `left_arm_joint_1_rad`, `left_waist`), now grade as joint positions instead of unmapped, and end-effector channels in `observation.state` as end-effector pose. In an `action.*` feature no alias typed, `<motor>.pos` channels grade as joint position commands and `gripper.pos` as a gripper command. A joint name followed by another quantity, such as `shoulder_pan.load`, stays unmapped. `gripper_binary` and `progress` grade as computed features, and an `ee_pos` namespace as end-effector pose. The `semantic_mapping` coverage row lists each unmapped channel in its `reasons`. ([#120](https://github.com/KalanosAI/kalanos/pull/120))
- A LeRobot v3 episode whose metadata names a data file that does not exist is now loaded and blocked by `schema.episode_file_mismatch`, with `pointed_path_exists: false` and the files that hold its rows in the evidence. Before, the adapter refused the whole dataset at that episode, and every later episode went unresolved. ([#121](https://github.com/KalanosAI/kalanos/pull/121))
- Reading a video no longer fails with `AttributeError: 'Type' object has no attribute 'type'` under PyAV 19, which stopped every grade with video from writing a report. ([#123](https://github.com/KalanosAI/kalanos/pull/123))
- The verdict words in the HTML report's header use lighter colours on its navy background. Before, they used the colours tuned for the page background, which fall below a 3:1 contrast ratio on navy. ([#117](https://github.com/KalanosAI/kalanos/pull/117))

## [0.10.0] - 2026-11-14

Report schema 8.1.0.
Camera footage is checked for corruption, still scenes, footage shared or swapped between cameras, viewpoint changes and a declared delivery spec, LeRobot episodes whose data disagrees with their metadata are blocked, and full-tier grades and remote video run several times faster.

### Added

- `vision.repeated_footage_across_cameras` flags camera streams whose sampled frames hash identically to a stream under another camera key, in the same episode or another. It requests review under a vision scope and is report-only otherwise; its `value` counts the matching streams under other camera keys, and the new `shared_footage` holds each group of matching streams once, by episode index and camera (report schema 8.1.0). ([#110](https://github.com/KalanosAI/kalanos/pull/110))
- Two cameras that hold each other's footage over 3 or more consecutive episodes are reported as a `camera_swap` dataset warning, shown under Coverage on the report card, and as report-only `vision.swapped_vs_camera` findings on both streams of each episode in the run. Cameras that look alike in most episodes, such as a stereo pair, are not compared. The thresholds are candidates, not calibrated. ([#111](https://github.com/KalanosAI/kalanos/pull/111))
- A bundle's `vision.delivery` section (`min_width`, `min_height`, `min_fps`, `min_duration_s` and `codecs`, each optional) declares the least footage each camera stream may offer. Under every scope and tier, an episode is blocked when a stream misses a declared field, and the metric's evidence gives each missed field, the required value and the found one. The check carries no weight in the score, and nothing changes without a spec. ([#112](https://github.com/KalanosAI/kalanos/pull/112))
- A camera whose view changes between two groups of consecutive episodes is reported as a `camera_viewpoint_change` dataset warning, shown under Coverage, naming the episodes on each side. A camera whose picture mostly changes within an episode, such as a wrist camera, is not judged. The thresholds are candidates, not calibrated. ([#113](https://github.com/KalanosAI/kalanos/pull/113))
- Under a full frame scan, `vision.still_scene_pct` reports each stretch of at least 5 s in which a camera's picture changes by under 3 grey levels over 1 s, with its time range and the share of the stream it covers. It is report-only, and not applicable without a full scan. ([#109](https://github.com/KalanosAI/kalanos/pull/109))
- A policy metric can set `overrides`, which change its `weight` or `report_only` under scopes that require none of the capabilities its `when` lists, and `graded_in_every_scope`, which keeps a vision metric grading under a scope that grades no video quality. ([#90](https://github.com/KalanosAI/kalanos/pull/90))
- `KALANOS_REMOTE_BLOCK_BYTES` (default 4 MiB) sets the size of each range request for remote video, and `KALANOS_REMOTE_READAHEAD_BLOCKS` (default 5, `0` turns readahead off) sets how many blocks are fetched ahead of the reader. Each open remote video holds at most `readahead + 5` blocks (the blocks fetched ahead, the block being read and the 4 before it), 40 MiB with the defaults, or up to `2 * readahead + 5` for about one round trip after a seek. Up to four idle files stay open, plus the one being read, so remote video holds at most 200 MiB with the defaults. ([#92](https://github.com/KalanosAI/kalanos/pull/92))
- Under every scope and tier, a LeRobot episode is blocked when its data file lacks a feature `meta/info.json` declares, stores it as another kind of value, or stores a fixed-size array of another shape than declared, with a finding that names the column, the declared and found dtypes, and the file. Video and image features are not checked, and the check carries no weight in the score. ([#93](https://github.com/KalanosAI/kalanos/pull/93))
- Under every scope and tier, a LeRobot v3 episode is blocked when its metadata names a data file that holds none of its rows, with a finding that names that file, the file that holds the rows, and what lerobot does with the episode. It is also blocked when its `dataset_from_index`, `dataset_to_index` or `length` disagrees with the data's `index` column, with a finding that gives the declared and found values. The other data files are scanned only when an episode is missing from the file its metadata names, reading two columns, and the files no metadata row names are scanned for `episode_index` alone. The checks carry no weight in the score. ([#94](https://github.com/KalanosAI/kalanos/pull/94), [#102](https://github.com/KalanosAI/kalanos/pull/102))
- Under every scope and tier, the LeRobot v3 episode inventory is reconciled across the data and `meta/episodes`. An episode in `meta/episodes` with no rows in any data file is blocked, with a finding that names the file its metadata points at. An episode with rows in the data and no row in `meta/episodes` is listed in the report and blocked, with a finding that names its data files. A `total_episodes` in `meta/info.json` that disagrees with either is an `episode_count_mismatch` dataset warning that gives the counts, shown under Coverage on the report card. The checks carry no weight in the score. ([#102](https://github.com/KalanosAI/kalanos/pull/102))
- `vision.summary_ratio` in a bundle (default 0.1), `KALANOS_VISION_SUMMARY_RATIO` and `kalanos grade --vision-summary-ratio` set the share of each episode's frames that `sharpness_score`, `contrast_score` and `exposure_level` measure under a full frame scan. ([#96](https://github.com/KalanosAI/kalanos/pull/96))
- `vision.footage` in a bundle (`auto`, `real` or `simulated`, default `auto`) says whether camera footage is rendered by a simulator, and `DatasetInfo.simulator` holds the simulator a LeRobot dataset card's tags name (a tag starting with `robosuite`, `mujoco` or `isaac`), which `auto` follows (report schema 8.1.0). ([#105](https://github.com/KalanosAI/kalanos/pull/105))
- When some episodes have no task instruction and the policy does not grade that, the report lists them in a `task_instruction_missing` dataset warning, and the report card shows it under Coverage. The default policy keeps `annotation.task_instruction_missing` report-only; `language_conditioned` still blocks those episodes. ([#100](https://github.com/KalanosAI/kalanos/pull/100))
- Under every scope and tier, an episode is blocked when 10% or more of a camera's examined frames are blank or decoder noise (pixel noise or grey streaks, found by how much of a frame's variance is pixel-to-pixel), with a finding that names the camera. The report lists the blocked episodes as runs of episode numbers in a `corrupt_footage` dataset warning, shown under Coverage on the report card. The check carries no weight in the score, and is not applicable to frames under 32 px on their shorter side. A frame is also corrupt when its noise statistic is ten times its camera's median across the dataset, so garbage that reads like texture is caught without blocking a simulator whose frames all have crisp edges. ([#108](https://github.com/KalanosAI/kalanos/pull/108))
- A video file is reported in a dataset warning when its container hints at a problem: `low_bitrate` below 0.25x and `high_bitrate` above 3x the median bitrate of the same camera's other files at the same size and frame rate (compared at 5 files or more; both thresholds are candidates), `rotation` for a file whose first frame carries rotation metadata, `hdr_transfer` for a PQ or HLG transfer function, and `interlaced` for an interlaced first frame. Each message names the camera, file and value of up to 10 files, the report card shows them under Coverage, and none changes a score. `video_format.found` gains `rotation_deg` and `interlaced`. ([#107](https://github.com/KalanosAI/kalanos/pull/107))

### Changed

- Under the default scope and the packaged policies, an episode is blocked when a camera video holds a different number of frames than its timestamps imply, or when a camera file is missing, unreadable or holds no frame. Before, these two checks blocked only under a scope that grades video quality. Image-quality metrics stay report-only in the default scope, and the two checks carry no weight in its score. ([#90](https://github.com/KalanosAI/kalanos/pull/90))
- Under every scope and the packaged policies, an episode is blocked when a camera segment's packets can't be read or one of its frames fails to decode after the first, with a finding that names the camera and its file. Before, a decode failure left the episode unknown as an operational error, and a packet read failure let it pass. The check carries no weight in the score, and a failure outside the file, such as a dropped connection, still leaves the episode unknown. ([#91](https://github.com/KalanosAI/kalanos/pull/91))
- Grading a remote dataset fetches video in 4 MiB blocks, several ahead of the reader in parallel, and keeps the blocks a segment's second pass rewinds to. Before, it waited on one round trip per 1 MiB block. A 1,000-episode LeRobot v3 dataset with 15.5 GB of video, graded from `hf://`, took 11 to 13 minutes on a steady connection instead of 2 hours 20 minutes. Metric values are unchanged. ([#92](https://github.com/KalanosAI/kalanos/pull/92))
- Under a full frame scan, and so under `--tier full`, `sharpness_score`, `contrast_score` and `exposure_level` measure 10% of each episode's frames, evenly spaced, plus the frames a sampled read takes, and only those frames are decoded at native resolution. Every frame is still decoded, and `exposure_shift_pct`, `blank_frame_pct`, `dark_frame_pct`, `bright_frame_pct`, `frozen_frame_pct`, `dropped_chunk_count` and `video_control_lag_ms` still read all of them. The vision evidence of a full scan lists only the summary frames, and its `examined_frames` counts them; `video_quality` is met when every frame was decoded. A full-tier grade of `RoboCOIN/Agilex_Cobot_Magic_pour_drink_bottle_cup` took 609 s instead of 2,022 s, and of `HY-LiYihan/astribot_scene_replay_120eps` 665 s instead of 3,812 s. Event metric values are unchanged. `sharpness_score` moved by 0.03% to 0.09% at the median and 4.6% at most, `exposure_level` by 0.03% at the median and 15% at most, and `contrast_score` by 0% at the median and 14% at most; one episode in each dataset changed grade. ([#96](https://github.com/KalanosAI/kalanos/pull/96))
- The `video` extra installs `opencv-python-headless`, and `sharpness_score` and the per-frame Laplacian variance are computed with OpenCV in float32, about 3x faster per frame. `sharpness_score` moves by less than 1e-12, and the Laplacian variance by less than one part in 10^12. Without OpenCV, the vision metrics that sample frames are not applicable. ([#99](https://github.com/KalanosAI/kalanos/pull/99))

### Fixed

- A gripper joint named with `finger` (`finger_joint.pos`), the digits of a dexterous hand named with `hand` and a digit (`kLeftHandThumb`), and a LeRobot feature with a `goal_position` segment (`skill.goal_position.joint`) no longer send episodes to review as stuck sensors. A finger joint grades as a gripper, a hand digit as `proprio.finger_joint_state`, and a goal position as the new `task.goal_position`; `flatline_pct` is reported for each, not graded. Before, a 275-episode UR5e dataset with a two-finger gripper had every episode in review, and a 100-episode SO-101 skill dataset had all of its goal-position channels critical. A 193-episode dexterous-hand dataset went from 187 episodes in review to none. ([#106](https://github.com/KalanosAI/kalanos/pull/106))
- LeRobot channel names declared as a list holding one list, as Unitree datasets do, are read, so those channels carry their names instead of `observation.state_0`, `observation.state_1`. Finding ids for these channels change. ([#106](https://github.com/KalanosAI/kalanos/pull/106))
- On simulated footage, `frozen_frame_pct` no longer requests review for a camera whose scene is still: it is reported with its value and not graded. Before, a simulator's noise-free still view counted as a freeze whenever an action stream moved over it. ([#105](https://github.com/KalanosAI/kalanos/pull/105))
- A camera whose name ends in `agentview`, such as the LeRobot `observation.images.agentview`, is graded as the exterior camera (`extero.exterior_rgb`). Before, it was left unmapped. ([#104](https://github.com/KalanosAI/kalanos/pull/104))
- An episode whose timestamps repeat or run backwards requests review, with a `timing.monotonic_violations` finding that gives the count and the rows. Before, the metric was measured with no band, so such an episode passed without a finding. The metric's label reads "repeated or backwards timestamps" instead of "out-of-order timestamps". Streams that share one timestamp column raise this finding once per episode, with the other streams listed under `shared_by` in its evidence. ([#101](https://github.com/KalanosAI/kalanos/pull/101))
- A unit-quaternion orientation whose channels are named `qx`, `qy`, `qz` and `qw` is graded for noise as one rotation, by `integrity.rotation_snr_db`, and `integrity.snr_db` stands down on its four channels. Before, `snr_db` graded each component on its own and read qw, which barely moves near the identity rotation, as noise (report schema 8.1.0). ([#97](https://github.com/KalanosAI/kalanos/pull/97))
- A channel a profile binds as `angle` in `rad`, `deg` or `mrad` is unwrapped before `integrity.snr_db`, `integrity.spike_pct`, `integrity.drift`, `integrity.flatline_pct`, `motion.velocity_spike_pct` and `motion.log_dimensionless_jerk` read it, and before `motion.mean_jerk_norm`, `motion.max_abs_jerk` and `motion.still_drift` read its stream, so crossing its bound no longer reads as noise, a trend or a spike. Their evidence names the `angle_period` and `n_unwrapped_steps`. An `angle` channel with no unit or another unit is not applicable to the channel metrics, and the stream metrics leave it out and list it under `skipped_angle_channels`; the stream metrics list `n_unwrapped_steps_by_channel`. Before, a clean angle that wrapped read tens of dB too low on `snr_db`, distorted its `drift`, and showed a velocity spike at each wrap. ([#98](https://github.com/KalanosAI/kalanos/pull/98))
- A policy that `extends` another and retunes a metric keeps that metric's `route` from its base. Before, it kept only `weight` and `core`, so a retuned contract check fell back to the statistical route and could request review instead of blocking. ([#90](https://github.com/KalanosAI/kalanos/pull/90))
- A LeRobot dataset with language annotations or other features that hold no numbers is graded on its numeric features. Before, a feature stored as lists of text or as empty lists refused the whole dataset with "get index is out of bounds", and a text feature marked every episode unknown. ([#89](https://github.com/KalanosAI/kalanos/pull/89))
- Computed LeRobot features (end-effector direction, speed and acceleration levels, gripper mode and activity, a simulated end-effector pose), a subtask label and a gripper open fraction, as RoboCOIN datasets carry them, no longer send episodes to review for repeated values or sudden changes. Before, they were graded as sensors, and every episode of such a dataset needed review. ([#95](https://github.com/KalanosAI/kalanos/pull/95))
- Under a full frame scan, `dropped_chunk_count` and `video_control_lag_ms` are not applicable on a camera segment that decodes to more frames than it has timestamps, with a reason that gives both counts. Before, they raised and the run ended with operational errors. An operational error's reason gives only that error's cause. Before, it began with the skip reasons of the episode's other streams, such as "not a camera stream". A metric that raises an exception with no message gives the exception's type as the reason. ([#103](https://github.com/KalanosAI/kalanos/pull/103))

## [0.9.3] - 2026-11-03

Report schema 8.0.0.
LeRobot datasets with 2-D features read under polars 2, malformed ones are refused with a reason that names the problem, grading spends less time reading video and writing reports, and every runtime dependency declares a lower bound.

### Fixed

- The LeRobot reader reads 2-D features (Hugging Face Array2D columns) under polars 2, which loads them as extension types. Before, such a dataset was refused with "too many values to unpack". ([#85](https://github.com/KalanosAI/kalanos/pull/85))
- A LeRobot dataset whose path templates, episode index or index columns don't follow the format is refused with a reason that names the problem, instead of the raw Python error. ([#85](https://github.com/KalanosAI/kalanos/pull/85))
- A LeRobot v3 dataset whose episode index files store a statistics column with different types is read. Before, it was refused with "failed to vstack column". The reader now loads only the episode index columns it uses. ([#85](https://github.com/KalanosAI/kalanos/pull/85))
- A LeRobot v3 dataset whose episode index has no `episode_index` column is refused with a reason that names the column, instead of polars' raw "unable to find column" error. ([#86](https://github.com/KalanosAI/kalanos/pull/86))

### Changed

- kalanos now requires polars 1.44.2 or later. ([#85](https://github.com/KalanosAI/kalanos/pull/85))
- kalanos now requires pydantic 2.10.4, pydantic-settings 2.0.0, PyYAML 6.0 and typer 0.16.0 or later, and the video extra numpy 2.2.6 or later. ([#87](https://github.com/KalanosAI/kalanos/pull/87))
- Grading measures each decoded camera frame with one gray-level histogram and integer block sums, so vision metrics spend less time per frame. Metric values are unchanged. ([#80](https://github.com/KalanosAI/kalanos/pull/80))
- Grading keeps up to four video files open and reuses each across the episodes and reads that share it, closing them when grading ends, so a dataset whose episodes share video files opens each far fewer times. Metric values are unchanged. ([#81](https://github.com/KalanosAI/kalanos/pull/81))
- Grading decodes each camera segment once for the vision metrics, `cut_count` and `camera_stream_present`, instead of three times, so a grade spends less time reading video. Metric values are unchanged. `max_decode_frames` now also counts the frames `cut_count` reads. ([#82](https://github.com/KalanosAI/kalanos/pull/82))
- Grading converts decoded camera frames with one reusable converter per video read instead of building one per frame, so reading video takes less time. Metric values are unchanged. ([#83](https://github.com/KalanosAI/kalanos/pull/83))
- Writing a JSON report builds each episode's JSON once instead of twice, so the write takes about half as long. The written file is unchanged. ([#84](https://github.com/KalanosAI/kalanos/pull/84))

## [0.9.2] - 2026-10-29

Report schema 8.0.0.
Written reports hold every top-level key again.

### Fixed

- A written report again holds every top-level key in JSON, compact JSON and YAML. Nested objects still leave out empty defaults. ([#78](https://github.com/KalanosAI/kalanos/pull/78))

## [0.9.1] - 2026-10-28

Report schema 8.0.0.
Grading reads, grades and lets go of one episode at a time, so peak memory stays flat on large datasets, with or without a diagnostics plan, and `kalanos --version` prints the installed version.

### Added

- `kalanos --version` prints the installed kalanos version and exits. ([#76](https://github.com/KalanosAI/kalanos/pull/76))

### Changed

- `kalanos grade` grades each episode as soon as it is read and lets go of it before reading the next, so peak memory on a dataset read from one source no longer grows with its number of episodes. `duration_s` and `run.finished_at` now include the time spent grading. A mapping override that matches no stream still fails the run, now once every episode is graded. ([#73](https://github.com/KalanosAI/kalanos/pull/73))
- With a diagnostics plan, `kalanos grade` writing a `.json` report also lets go of each episode once it is graded: each episode's diagnostics run as it is graded, and a cohort keeps only the normalized values it compares of each episode it lists. Diagnostic results still stay in memory until the report is written. ([#74](https://github.com/KalanosAI/kalanos/pull/74))

## [0.9.0] - 2026-10-28

Report schema 8.0.0.
Reports store reason texts, duplicate episodes and diagnostics once, leave out empty defaults, can be written with short keys, and grading keeps memory flat on large datasets.

### Breaking

- Reports are written under report schema 8.0.0, which moves and renames fields that readers look up by path; see `docs/SCHEMA.md`. `kalanos inspect`, `kalanos compare` and `kalanos.load_report` read 8.0.0 and every 7.x report up to 7.3.0, converting it on load, and keep the version it was written with. ([#68](https://github.com/KalanosAI/kalanos/pull/68))

### Added

- `kalanos grade --compact` writes the report JSON with every key replaced by a short alias and one key table first, under `_compact`. `kalanos.load_report`, `kalanos inspect`, `kalanos compare` and `kalanos publish` read both formats. Full JSON stays the default. ([#65](https://github.com/KalanosAI/kalanos/pull/65))
- The report states how much episodes' trajectories differ from each other in `motion_variation`: the root mean square, over every pair of episodes, of the distance the near-duplicate check measures, from the trajectories it already resamples, with the number of episodes covered. It is descriptive, feeds no score, and compares episodes within one dataset (report schema 8.0.0). ([#67](https://github.com/KalanosAI/kalanos/pull/67))
- Each camera states how much its footage changes between episodes in `cameras[].visual_variation`: the root mean square, over every pair of episodes, of the difference between their sampled gray frames pooled to 16x16, from the frames the vision metrics already sample, with the number of episodes covered. It is descriptive, feeds no score, and compares episodes within one camera (report schema 8.0.0). ([#67](https://github.com/KalanosAI/kalanos/pull/67))
- When the near-duplicate tier is saturated, the report writes one dataset warning to the new `dataset_warnings`, stating how many episodes have a near-identical partner and the share of compared pairs that are near. `kalanos inspect` and the HTML report show it (report schema 8.0.0). ([#64](https://github.com/KalanosAI/kalanos/pull/64))

### Changed

- `kalanos.load_report`, `kalanos inspect` and `kalanos compare` validate a full report from the JSON they already parsed, so loading takes 22–29% less time and 33–46% less peak memory on reports of 9 to 118 MB. ([#66](https://github.com/KalanosAI/kalanos/pull/66))
- A vision diagnostic embeds one preview per camera and episode, a WebP of its blurriest sampled frame in `thumbnail_webp_base64`, named by `measurements.preview_row`, in place of up to `preview_frames` PNG previews. A vision metric graded warning or critical no longer embeds a preview; its `worst_index` or `first_run_index` names the frame (report schema 8.0.0). ([#57](https://github.com/KalanosAI/kalanos/pull/57))
- Each episode's diagnostic results are stored once, in `diagnostics.results`; `episodes[].diagnostics` is gone (report schema 8.0.0). ([#57](https://github.com/KalanosAI/kalanos/pull/57))
- `duplicates` names episodes by their index in `episodes`: `duplicates.exact` holds each group of identical episodes, and `duplicates.near` stores each near pair once, with its distance to 4 significant digits. A pair no longer carries `footage_identical` or `cameras`, which `cameras[].repeated_footage` already holds. On `lerobot/usc_cloth_sim`, its 487,458 near pairs take 6.2 MB. An older 7.x report that lists pair objects is converted on load (report schema 8.0.0). ([#63](https://github.com/KalanosAI/kalanos/pull/63))
- A near finding lists no partner: its evidence is `max_nrmse` and `nearest_nrmse`, the distance to its nearest partner, and its `value` counts every episode it is near. `duplicates` lists every near pair up to 1.5 million, and past that each episode's 5 nearest, as `near_duplicates.pairs_listed` reports. When most episode pairs are near, the new `near_duplicates` summary says so once and no near finding is written. An exact finding's evidence is empty: its group is in `duplicates.exact`, and its repeated footage in `cameras[].repeated_footage` (report schema 8.0.0). ([#58](https://github.com/KalanosAI/kalanos/pull/58), [#63](https://github.com/KalanosAI/kalanos/pull/63))
- Every reason text is written once, in the new first key `reason_codes`, and each `reason`, `reasons` and `detail` value holds its index there (report schema 8.0.0). `kalanos inspect`, `kalanos compare` and `kalanos.load_report` read the codes back as text. ([#60](https://github.com/KalanosAI/kalanos/pull/60))
- A 7.2.0 report's per-episode diagnostics are ignored on load. ([#57](https://github.com/KalanosAI/kalanos/pull/57))
- A written report leaves out a field whose value is null, an empty list or an empty map when that is the field's default, and loading the report restores it. This affects `--json`, `--report` and the publish payload; `Report.model_dump` is unchanged (report schema 8.0.0). ([#61](https://github.com/KalanosAI/kalanos/pull/61))
- Each stream's `coverage` lists only the metrics that computed, skipped or errored on it. The episode and dataset coverage ledgers keep every metric with the same counts (report schema 8.0.0). ([#62](https://github.com/KalanosAI/kalanos/pull/62))

### Fixed

- A LeRobot dataset whose `info.json` declares an `fps` that is not a finite positive number, such as `0`, `-30`, `"thirty"` or `true`, reports `datasets[].nominal_rate_hz` as null, as when no `fps` is declared. A non-numeric `fps` used to raise an error, and zero or a negative value was reported as the declared rate. ([#69](https://github.com/KalanosAI/kalanos/pull/69))
- `kalanos grade` no longer runs out of memory on large datasets: graded episodes are held as compressed JSON and the report is written episode by episode, so memory stays near the report's size. ([#70](https://github.com/KalanosAI/kalanos/pull/70))

## [0.8.2] - 2026-10-21

Report schema 7.2.0.
The report records each camera's format, codec and source metadata, each episode's split and each channel's source dtype.

### Added

- The report records each camera's width, height, frame rate and pixel format, both as the dataset declares it and as the video file's container states it, whether or not they agree, in `streams[].video_format` (report schema 7.2.0). A value the source does not state is null, and the metadata tier, which opens no media, leaves the container's side null. ([#53](https://github.com/KalanosAI/kalanos/pull/53))
- The report records each camera's codec, profile, bitrate, frame count, duration and colour range, primaries, transfer and space as the video file's container states them, the codec, channel count and depth-map and audio flags a LeRobot feature declares, and the camera make, model and encoder the container's tags name, in `streams[].video_format` (report schema 7.2.0). The container's bitrate, frame count and duration describe the whole file, which in a LeRobot v3.0 dataset holds several episodes. Only those three tags are read, so no location is recorded. A value the source does not state is null. ([#54](https://github.com/KalanosAI/kalanos/pull/54))
- The report records each episode's split, read from a LeRobot dataset's `info.json`, in `episodes[].split`, and each channel's dtype as a LeRobot feature, an HDF5 dataset or an MCAP message field declares it, in `source_dtype` (report schema 7.2.0). Both are null where the source states none; a CSV, JSON or tabular column's inferred type is not recorded. ([#53](https://github.com/KalanosAI/kalanos/pull/53))

### Changed

- `kalanos inspect`, `kalanos compare` and `kalanos.load_report` read any 7.x report up to the current schema, 7.2.0, so a report saved by 0.7.x, 0.8.0 or 0.8.1 still loads. A report of a newer schema is refused. ([#53](https://github.com/KalanosAI/kalanos/pull/53))

## [0.8.1] - 2026-10-19

Report schema 7.1.0.
Policy errors and policy names are reported correctly, frame rewards no longer grade as spikes, and the packaged `legacy_0_5` policy is removed.

### Changed

- `spike_pct` no longer grades `reward.frame_reward` channels: a computed reward rises and falls in steps that read as spikes. The value is still reported, as `flatline_pct` already does for rewards. ([#45](https://github.com/KalanosAI/kalanos/pull/45))

### Fixed

- `kalanos grade` and `kalanos benchmark` report a policy that weights some metrics or families and leaves another without a weight as one `kalanos:` line naming it, and exit 2 instead of printing a traceback and exiting 1. The Python API raises `MixedWeights`, which is still a `ValueError`. ([#44](https://github.com/KalanosAI/kalanos/pull/44))
- With `KALANOS_POLICY_PATH` set, the report's `run.policy` and `scope.policy_id` name the policy that graded: a packaged policy by its name, from `builtin`, and a policy file by its file name without the extension, with its path as origin. They named the built-in default before. ([#46](https://github.com/KalanosAI/kalanos/pull/46))

### Removed

- The packaged `legacy_0_5` policy. Its numbers no longer matched 0.5's once the bands changed; `KALANOS_POLICY_PATH=legacy_0_5` now fails like any missing policy file. A policy file with `extends: default` and `gate: null` grades without the dataset gate. ([#50](https://github.com/KalanosAI/kalanos/pull/50))

## [0.8.0] - 2026-10-15

Report schema 7.1.0.
Each metric family gets its own score from shipped default weights, and camera footage gets checks for missing files, cuts, lag and duplicate episodes.

### Added

- `kalanos grade`, the HTML report and `kalanos inspect` show the dataset's 0-100 score for each metric family that scored, under a display name (`timing` as Temporal, `integrity` as Integrity, `motion` as Motion, `vision` as Vision, `annotation` as Annotations); any other family shows under its id. ([#38](https://github.com/KalanosAI/kalanos/pull/38))
- The report records the family weights it graded with in `family_weights` (report schema 7.1.0), and `kalanos grade` shows each family's weight beside its score. ([#39](https://github.com/KalanosAI/kalanos/pull/39))
- `kalanos grade`, the HTML report and `kalanos inspect` show, for each family, how many episodes scored below 70 and the lowest episode score. The report records both in `score.family_tails` (report schema 7.1.0), and the policy's `low_episode_score` sets the cutoff.
- The report records, for each metric in each episode and across the dataset, how many channels, streams or cameras it graded and how many it flagged, and each graded metric's points (report schema 7.1.0). The card's new "Flagged channels" section and `kalanos inspect` show the counts. ([#40](https://github.com/KalanosAI/kalanos/pull/40))
- A `core` flag on a policy's metric entries marks the metrics a family needs graded before it scores in an episode. The default policy marks the core timing, integrity, motion, vision and annotation metrics (listed in `docs/METRICS.md`), and an `extends` override keeps the base's flag unless it sets one. ([#40](https://github.com/KalanosAI/kalanos/pull/40))
- Two report-only vision metrics read from video packet timestamps, decoding nothing: `max_gap_s`, the longest gap between a camera's frames and where it sits, and `camera_sync_skew_ms`, the spread of an episode's cameras' offsets against their recorded timestamps, on one-file-per-episode videos. ([#42](https://github.com/KalanosAI/kalanos/pull/42))
- Report-only vision metrics `blank_frame_pct`, `contrast_score`, `dark_frame_pct` and `bright_frame_pct`, read from the frames the vision metrics already sample. `dark_frame_pct` counts both crushed frames and dim ones, so a camera dimmed throughout reads 100. ([#42](https://github.com/KalanosAI/kalanos/pull/42))
- `camera_stream_present` checks that each declared camera's video file opens and yields a frame inside the episode's segment. ([#42](https://github.com/KalanosAI/kalanos/pull/42))
- `video_format_consistency` reports which of width, height, frame rate and pixel format in a camera's video file differ from what the dataset declares. ([#42](https://github.com/KalanosAI/kalanos/pull/42))
- `integrity.duplicate_episode` flags episodes whose numeric payloads (state, action and any other graded series) are identical to another episode's, and requests review under every scope; `integrity.near_duplicate_episode` reports, without consequence, episodes whose resampled trajectories are nearly identical, such as a copy re-saved as float32. `Report.duplicates` (report schema 7.1.0) lists the pairs, each copy against the first of the episodes it copies, and whether each pair also repeats its camera footage exactly. ([#42](https://github.com/KalanosAI/kalanos/pull/42))
- `cut_count` reports where camera footage was cut: a stretch removed from video and control alike, found at the largest jumps in the state and action streams, reward streams left out, and confirmed in a few decoded frames. It is report-only. ([#42](https://github.com/KalanosAI/kalanos/pull/42))
- `dropped_chunk_count` reports a chunk of camera footage lost while its timestamps stayed uniform: a jump in the footage that the state does not share. It reads every frame, so it runs only with `--full-frame-scan`, and it is report-only. ([#42](https://github.com/KalanosAI/kalanos/pull/42))
- `video_control_lag_ms` reports how far camera footage runs ahead of the state stream, or of the action stream when there is no state or the state does not move with the footage, by correlating the motion of both. It reads every frame, so it runs only with `--full-frame-scan`, and it is report-only. ([#42](https://github.com/KalanosAI/kalanos/pull/42))

### Changed

- The default policy weights each metric and each family (integrity 3, timing 2, motion 2, vision 2, annotation 1; metric weights are listed in `docs/METRICS.md`), so a family, episode or dataset score changes wherever metrics of different weight grade differently. A policy that grades a metric without a `weight` beside weighted ones, such as one of the unweighted report-only metrics given a band, now fails and names it. ([#39](https://github.com/KalanosAI/kalanos/pull/39))
- A policy that `extends` another keeps the base's weight for a metric it overrides without setting `weight`, and merges `family_weights` family by family. ([#39](https://github.com/KalanosAI/kalanos/pull/39))
- An episode's family scores count each metric once, at its worst channel, stream or camera, and a family scores only when one of its core metrics graded. The episode score is the family-weighted mean of those family scores, so family, episode and dataset scores drop where one channel fails among many. Channel and stream scores are shown as before and no longer feed the episode score. ([#40](https://github.com/KalanosAI/kalanos/pull/40))
- Under a scope requiring `sampled_video_quality` or `video_quality`, a camera whose file is missing, unreadable or frameless now blocks its episode; it left the episode unknown before.
  A network error reading a remote camera file still leaves the episode unknown.
  `camera_stream_present` carries weight 0 in the default policy and is not a core metric, so it gates without moving the vision score.
  A custom policy without a `vision.camera_stream_present` entry keeps the metric report-only. ([#42](https://github.com/KalanosAI/kalanos/pull/42))

### Fixed

- A video segment is placed by its own rate, its frame count over its recorded span, instead of the file's average rate. A stall that brought a shared file's average rate to half the real one or below pulled every segment of the file at least one frame early. ([#42](https://github.com/KalanosAI/kalanos/pull/42))

## [0.7.2] - 2026-10-08

Report schema 7.0.0.
Reports can be published to hub.kalanos.ai, from a saved file or straight after grading.

### Added

- `kalanos publish` sends a saved report to your private space on hub.kalanos.ai, and `kalanos grade --publish` sends it straight after grading; both authenticate with `KALANOS_API_KEY` or `--api-key`, and `KALANOS_HUB_URL` sets the hub. ([#36](https://github.com/KalanosAI/kalanos/pull/36))

### Changed

- `certifi` is a direct dependency, and TLS to the hub trusts its CAs alongside the system's. ([#36](https://github.com/KalanosAI/kalanos/pull/36))

## [0.7.1] - 2026-10-07

Report schema 7.0.0.
`kalanos grade` prints a shorter card, and camera footage gets integrity checks read from the video container.

### Added

- `--color/--no-color` on `kalanos grade`; a non-empty `NO_COLOR` acts as `--no-color`, and a spinner shows on stderr in a terminal. ([#33](https://github.com/KalanosAI/kalanos/pull/33))
- `label=` on `@metric`, naming the condition a finding describes on the card; every built-in metric has one. ([#33](https://github.com/KalanosAI/kalanos/pull/33))
- `vision.repeated_footage_vs_camera` flags episodes whose camera's sampled frames hash identically to another episode's, requesting review under a vision scope; `Report.cameras[].repeated_footage` lists the groups. ([#34](https://github.com/KalanosAI/kalanos/pull/34))
- `vision.pts_defect_pct`, the share of a video's packet timestamps that are duplicated or leave a gap longer than 1.5 frame periods, report-only. ([#34](https://github.com/KalanosAI/kalanos/pull/34))

### Changed

- `kalanos grade` prints a shorter card with the same sections for every format: verdict, episodes needing attention, findings by source, coverage and files not analysed; `--json` stays the interface for scripts. ([#33](https://github.com/KalanosAI/kalanos/pull/33))
- The card is plain ASCII when stdout is not a terminal. ([#33](https://github.com/KalanosAI/kalanos/pull/33))
- Skipped or unresolved files, unmapped streams and rows with no instance key log at `info` instead of `warning`, and the card gains a `mapping` row; `warning` now means trouble with the run itself. ([#33](https://github.com/KalanosAI/kalanos/pull/33))
- `vision.frame_count_vs_timebase` blocks through the contract route under a scope that grades vision, instead of requesting review. ([#34](https://github.com/KalanosAI/kalanos/pull/34))
- An episode's `unknown` reason for an unevaluated video capability names each unsampled camera and why. ([#34](https://github.com/KalanosAI/kalanos/pull/34))
- `VideoPayload.packet_times()` replaces `count_frames()`, and both packet metrics share one cached read per segment. ([#34](https://github.com/KalanosAI/kalanos/pull/34))

### Fixed

- LeRobot v2 videos are counted to the end of the episode's file, so frames past its last timestamp are no longer missed. ([#34](https://github.com/KalanosAI/kalanos/pull/34))

## [0.7.0] - 2026-10-03

Report schema 7.0.0.
Every episode now gets one decision, and the readiness score, the gate and the exit code all follow from it.

### Breaking

- Each episode carries one `eligibility` (`pass`, `blocked`, `review` or `unknown`), decided after every metric runs; `train_ready`, the counts, the gate and the exit code derive from it, and `score >= 70` no longer decides anything. ([#17](https://github.com/KalanosAI/kalanos/pull/17), [#19](https://github.com/KalanosAI/kalanos/pull/19))
- `readiness` is `null`, with reasons, whenever an episode is `review` or `unknown` or the inventory is incomplete. ([#17](https://github.com/KalanosAI/kalanos/pull/17))
- An uncalibrated critical statistical finding sends its episode to `review` instead of blocking it; blocking requires a structured calibration manifest, and `enforce_calibration: false` is rejected. ([#24](https://github.com/KalanosAI/kalanos/pull/24))
- Capture timing metrics (`effective_hz`, `dt_jitter_ms`, `drop_rate`) abstain unless the producer proves its timestamps are capture times, which no built-in reader does yet; rows keep their source order and are never sorted. ([#23](https://github.com/KalanosAI/kalanos/pull/23))
- Episodes inside a container are always named `source::episode`, so a single-episode LeRobot export changes id from `root` to `root::episode_000000`. ([#21](https://github.com/KalanosAI/kalanos/pull/21))
- An incomplete inventory (a refused source, or declared episodes that never load) fails the default gate. ([#19](https://github.com/KalanosAI/kalanos/pull/19), [#21](https://github.com/KalanosAI/kalanos/pull/21))
- `kalanos grade` exits `0` for a clean audit, `1` when `--fail-on` trips and `2` for a configuration or operational error. ([#17](https://github.com/KalanosAI/kalanos/pull/17))

### Added

- Vision metrics for camera streams: `sharpness_score`, `exposure_shift_pct`, `exposure_level`, `frozen_frame_pct` and `frame_count_vs_timebase`, with `--vision-samples` and `--full-frame-scan`. ([#29](https://github.com/KalanosAI/kalanos/pull/29))
- `velocity_spike_pct` and `log_dimensionless_jerk` motion metrics on joint positions, report-only. ([#30](https://github.com/KalanosAI/kalanos/pull/30))
- `kalanos benchmark`, which measures how often each metric fires on reference datasets and how often it catches an injected defect. ([#15](https://github.com/KalanosAI/kalanos/pull/15))
- `--map`, `--map-file` and a `kalanos-map.yaml` sidecar to type a source field for one run, recorded on `report.mapping_overrides`. ([#16](https://github.com/KalanosAI/kalanos/pull/16))
- `--profile` bundles with separate binding, requirements, policy and execution sections, per-channel bindings, and `--tier metadata|standard|full`. ([#17](https://github.com/KalanosAI/kalanos/pull/17), [#22](https://github.com/KalanosAI/kalanos/pull/22))
- `kalanos inspect`, `kalanos compare` and `kalanos profiles list|show|validate`, with `kalanos.compare` and `kalanos.load_report` in the library; `inspect` and `compare` also read 6.3, 6.4 and 6.5 reports. ([#24](https://github.com/KalanosAI/kalanos/pull/24))
- `--hash-source` records the byte identity of local sources and refuses a source that changes during the run. ([#24](https://github.com/KalanosAI/kalanos/pull/24))
- Clock provenance (`clock_info`, `source_order`) on every stream, and report-only `recorded_hz`, `recorded_dt_spread_ms` and `recorded_drop_estimate`. ([#23](https://github.com/KalanosAI/kalanos/pull/23))
- A coverage ledger per episode and dataset, and findings localized to source-row intervals. ([#24](https://github.com/KalanosAI/kalanos/pull/24))
- Contextual SNR that separates the smooth signal from the residual and accepts a validated `noise_floor` reference. ([#25](https://github.com/KalanosAI/kalanos/pull/25))
- Optional deeper diagnostics, configured in the bundle: stream-pair timing, command response, sampled video, motion shape, training windows and dataset cohorts, with the new `numeric` extra and `kalanos diagnostics summarize-study`. ([#26](https://github.com/KalanosAI/kalanos/pull/26))
- Dictionary categories: each stream carries its category, and `report.categories` maps every category to its group. ([#28](https://github.com/KalanosAI/kalanos/pull/28))
- `Bundle` and `ExecutionTier` exported from `kalanos`, and `--profile` accepts the preset names that `profiles list` prints.

### Changed

- JSON reports are written compactly. ([#31](https://github.com/KalanosAI/kalanos/pull/31))
- Boolean channels count toward `missing_pct`. ([#25](https://github.com/KalanosAI/kalanos/pull/25))
- Task and dataset traits are descriptive only; a finding on every episode still blocks. ([#17](https://github.com/KalanosAI/kalanos/pull/17))

### Fixed

- Float32 frame-number timestamps are read as a reconstructed clock, so timing metrics no longer grade rounding noise. ([#14](https://github.com/KalanosAI/kalanos/pull/14))
- Training windows ignore defects on channels they do not consume, and match native clocks exactly. ([#27](https://github.com/KalanosAI/kalanos/pull/27))
- Episode counts reconcile with recorded decisions and with failed or unresolved inventory. ([#27](https://github.com/KalanosAI/kalanos/pull/27))

### Removed

- `gate.pruned_grade` and `gate.train_ready_after_pruning`. ([#17](https://github.com/KalanosAI/kalanos/pull/17))

## [0.6.5] - 2026-09-28

### Changed

- `report.readiness` replaces letter grades on the card, the CLI and the README; the letter fields are deprecated. ([#13](https://github.com/KalanosAI/kalanos/pull/13))
- Publishing needs no manual approval; the PyPI environment accepts only `v*` tags. ([#12](https://github.com/KalanosAI/kalanos/pull/12))

## [0.6.4] - 2026-09-28

### Fixed

- LeRobot's nested channel names are read, and channels named as grippers grade as grippers. ([#11](https://github.com/KalanosAI/kalanos/pull/11))

## [0.6.3] - 2026-09-28

### Changed

- A channel that never changes in an episode is a warning (unused or disconnected) instead of a stuck sensor. ([#10](https://github.com/KalanosAI/kalanos/pull/10))

## [0.6.2] - 2026-09-27

### Changed

- Flatline is critical only above 90%, since joints hold still in real teleoperation; torque SNR is report-only. ([#9](https://github.com/KalanosAI/kalanos/pull/9))

## [0.6.1] - 2026-09-27

### Fixed

- A finding on nearly every episode is a dataset trait instead of a failure on each one, which removes false D grades. ([#8](https://github.com/KalanosAI/kalanos/pull/8))

## [0.6.0] - 2026-09-26

### Added

- A dataset grade gate: the share of failing episodes caps the letter, with task traits, pruning and coverage. ([#7](https://github.com/KalanosAI/kalanos/pull/7))
- `language_conditioned` and `legacy_0_5` policies. ([#7](https://github.com/KalanosAI/kalanos/pull/7))

## [0.5.0] - 2026-09-26

### Changed

- Action commands are exempt from flatline, SNR is not applicable below about 45 Hz, and reconstructed clocks report timing as not observable. ([#6](https://github.com/KalanosAI/kalanos/pull/6))

## [0.4.0] - 2026-09-26

### Added

- Task instructions are read per episode, with a report-only `annotation.task_instruction_missing`. ([#5](https://github.com/KalanosAI/kalanos/pull/5))

## [0.3.0] - 2026-09-26

### Added

- `monotonic_violations`, report-only until a band is settled, and a repeated-timestamp test fault. ([#4](https://github.com/KalanosAI/kalanos/pull/4))

## [0.2.1] - 2026-09-26

### Added

- Citation metadata, and a GitHub Release for every tag. ([#2](https://github.com/KalanosAI/kalanos/pull/2))

### Fixed

- Common robot-learning field names are recognised, false switch and jerk criticals are gone, and HDF5 timestamps are read. ([#3](https://github.com/KalanosAI/kalanos/pull/3))

## [0.2.0] - 2026-09-24

### Added

- Published on PyPI with trusted publishing. ([#1](https://github.com/KalanosAI/kalanos/pull/1))

## 0.1.0 - 2026-09-24

Initial public release.

[0.11.2]: https://github.com/KalanosAI/kalanos/compare/v0.11.1...v0.11.2
[0.11.1]: https://github.com/KalanosAI/kalanos/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/KalanosAI/kalanos/compare/v0.10.4...v0.11.0
[0.10.4]: https://github.com/KalanosAI/kalanos/compare/v0.10.3...v0.10.4
[0.10.3]: https://github.com/KalanosAI/kalanos/compare/v0.10.2...v0.10.3
[0.10.2]: https://github.com/KalanosAI/kalanos/compare/v0.10.1...v0.10.2
[0.10.1]: https://github.com/KalanosAI/kalanos/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/KalanosAI/kalanos/compare/v0.9.3...v0.10.0
[0.9.3]: https://github.com/KalanosAI/kalanos/compare/v0.9.2...v0.9.3
[0.9.2]: https://github.com/KalanosAI/kalanos/compare/v0.9.1...v0.9.2
[0.9.1]: https://github.com/KalanosAI/kalanos/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/KalanosAI/kalanos/compare/v0.8.2...v0.9.0
[0.8.2]: https://github.com/KalanosAI/kalanos/compare/v0.8.1...v0.8.2
[0.8.1]: https://github.com/KalanosAI/kalanos/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/KalanosAI/kalanos/compare/v0.7.2...v0.8.0
[0.7.2]: https://github.com/KalanosAI/kalanos/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/KalanosAI/kalanos/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/KalanosAI/kalanos/compare/v0.6.5...v0.7.0
[0.6.5]: https://github.com/KalanosAI/kalanos/compare/v0.6.4...v0.6.5
[0.6.4]: https://github.com/KalanosAI/kalanos/compare/v0.6.3...v0.6.4
[0.6.3]: https://github.com/KalanosAI/kalanos/compare/v0.6.2...v0.6.3
[0.6.2]: https://github.com/KalanosAI/kalanos/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/KalanosAI/kalanos/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/KalanosAI/kalanos/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/KalanosAI/kalanos/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/KalanosAI/kalanos/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/KalanosAI/kalanos/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/KalanosAI/kalanos/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/KalanosAI/kalanos/releases/tag/v0.2.0
