# Robotics dataset adapters for LeRobot, HDF5, and MCAP/ROS 2

The `Adapter` protocol, plugin discovery, selection by confidence, the contract suite, the `kalanos new adapter` scaffold, and eight built-in adapters all exist: `csv`, `delimited`, `json` and `jsonl` (text tables, all via `TabularAdapter`); `lerobot_v2` and `lerobot_v3` (LeRobot dataset directories); and `hdf5` and `mcap` (each behind its own extra). A third-party format installs as a package through the same entry points, with no privileged path. What is *not* yet wired is loading a single-file adapter from `--plugin` or the plugin directory — that remains the target shape, noted where it appears below.

An adapter teaches Kalanos to read a format. It is the main extension point, and writing one requires no change to Kalanos itself.

## What an adapter does

**An adapter reads files and produces episodes.** It does not apply thresholds, decide whether the data is good, or drop a field it fails to recognise. A column it cannot resolve becomes a stream typed `unmapped.<name>`, which reaches the report and tells the user a sensor was there. Drop it silently and the user loses a sensor without noticing. The `source_field` an adapter sets is what a user's `--map` override matches, so make it the name the source file uses.

**Task instructions are optional, and exactly two states count.** If the format stores the natural-language instruction each episode was recorded under, set `Episode.tasks` to that episode's list of strings, blank ones included. Leave it `None` when the dataset carries no instruction for *any* episode, so the annotation metric reads it as not applicable rather than as every episode missing one. `kalanos.analysis.inference.tasks` holds the shared rule: `as_task_list` normalises what a source stored and keeps text only, `non_text_tasks` lists the values it left out, and `dataset_tasks` returns `None` unless at least one episode has a non-blank instruction. Set `Episode.non_text_tasks` from `non_text_tasks`, so the pipeline can warn about the values that were not read as instructions. Decide it from the whole dataset, not the sampled episodes.

**Labels come from the data.** Set `Episode.labels` to each string field that holds one non-blank value across the episode, keyed by the field's name in the source, such as the target a scripted motion was recorded for. Read them from the episode's own data: a format's metadata attributes hold configuration, and stay out. Grading reads labels to tell episodes apart. The report has no field for them, but the `identical_motion_across_labels` warning quotes up to 10 shared values, each shortened to 80 characters, so don't emit a secret as a label. `kalanos.analysis.inference.labels` holds the shared rule: `constant_label` takes a field's values, and `frame_labels` reads the string columns of a polars frame.

**A declared column schema is compared, when the format has one.** If the format declares which columns each data file holds and their dtypes, set `Episode.schema_check` to a `SchemaCheck` naming the file compared, the features checked and a `SchemaMismatch` for each column that is missing or disagrees with its declaration. The schema metric counts them, and the episode is blocked on any. Leave it `None` when the format declares nothing to compare against, so the metric reads as not applicable.

**Per-episode file pointers are checked, when the format has them.** If the format's metadata names the data file that holds each episode, set `Episode.layout_check` to a `LayoutCheck` naming that file, the files the episode's rows were found in, the index range fields that disagree with those rows and, in `pointer_effect`, what the format's own tooling does with an episode whose pointer misses, when you know it. The schema metrics report a pointer that misses and each range field that disagrees, and the episode is blocked on either. An episode whose rows are in no data file has empty `holding_paths`, and its pointer misses. A named data file that does not exist is a miss too: set `pointed_exists=False`, leave `pointer_effect` unset unless you know what the tooling does with a missing file, and yield the episode rather than refusing the source. When a full read finds an episode in the data with no metadata row, yield it as an `Episode` with no streams and a `LayoutCheck` whose `pointed_path` is `None`, whose `holding_paths` are the files holding its rows and whose `found_rows` counts them; it is blocked too. Leave `Episode.layout_check` `None` when the format has no such pointer.

**Per-episode camera files are checked, when the index or the video folders name them.** If the format's episode metadata names a video file for each camera, set `Episode.camera_index_check` on every episode with a metadata row to a `CameraIndexCheck` listing the declared cameras the metadata names no file for and the cameras it names that the source does not declare. If the format instead files each camera's videos in a folder of its own, as LeRobot v2 does under `videos/`, compare the declared cameras with those folders and set `source="video_folders"`. Don't read the first list as video. The camera metric blocks the episode on any, and a `camera_name_mismatch` dataset warning names both lists. Leave it `None` when the format names no file per camera.

**A feature of unknown width goes in `Episode.unsized_features`.** When the format declares a feature whose width is unknown, such as a LeRobot shape of `[-1]`, and which names no channels, leave it out of the streams and list it in `Episode.unsized_features`. The pipeline then raises a `channel_count_undeclared` dataset warning naming it.

**An array too long to grade per value goes in `Episode.long_arrays`.** Each channel is graded on its own, so an array such as a laser scan or an occupancy grid would add thousands of channels. Leave its values out of the streams, keep the feature's other channels and its timestamps, and add a `LongArray` with the feature, the array's path in it, its longest length and your limit. Keep an array whose values are named joints, whatever its length. The pipeline then raises a `long_array_not_graded` dataset warning naming it. The MCAP adapter's limit is 256 values.

**The MCAP adapter reads three message encodings:** ROS 2 CDR with a `ros2msg` schema, protobuf, and JSON with a `jsonschema` schema. Numbers and numeric arrays become channels, and constant strings become labels. Protobuf enums, maps and bytes give no channel; a ROS 2 `uint8[]`, `byte[]` or `char[]` array gives channels only when the message holds one string array of the same length to name its values. An array of messages gives channels when its schema names each element, in any of the three encodings: as a frame pair `<parent>-><child>` from a `header.frame_id` or `parent_frame_id` beside a `child_frame_id`, by the element's one `name` or `*_name` string field, or by the one other string array beside it, index by index. A JSON schema names elements when it describes them under `items`, directly or through a `$ref` inside the same schema; an array it describes only as `{"type": "array"}` is left out without a warning. The elements one publisher sends together form a stream `<topic>:<array>.<element>`, or join the topic's own stream when they are in every message. An array is left out with a warning when its elements have no name, or their names repeat, are blank, don't match the array's length, collide as channel names, or span under half the topic's messages at the median; so are a topic's element fields when it holds over 16 groups or two groups would share a stream name, and so is a message missing an element its publisher sends, when that publisher's full set comes in at least 20 times as many messages. Topics in another encoding are skipped with a warning naming them, and a file with nothing else is refused with a reason naming the encodings found. Rules tied to a ROS 2 message type, such as joint names, apply to CDR topics.

**The MCAP adapter reads ROS 2 and Foxglove images as cameras:** `sensor_msgs/msg/Image` and `CompressedImage` and `foxglove_msgs/msg/RawImage` and `CompressedImage` in CDR, and `foxglove.RawImage` and `foxglove.CompressedImage` in protobuf and JSON. A compressed frame decodes as JPEG or PNG, and a raw one in `rgb8`, `bgr8` or `mono8`; the camera checks name any other format in their reason. A topic is typed as depth, and kept out of the camera checks, when its first message is a raw `16UC1` or `32FC1` image, a compressed one whose `format` starts with either, a `compressedDepth` one or a 16-bit grayscale PNG. A radar or sonar image in `mono8` has nothing that tells it from a grayscale camera, so map its topic: `--map /navtech/image_polar=extero.radar` takes it out of the camera checks. In the same way, a camera that writes 16-bit grayscale PNGs, such as a thermal one, is checked once it is mapped to a camera type such as `extero.thermal`.

## Clock and row-order contract

Preserve recorded row order and timestamp/payload alignment. Use `clock_info` to state origin, source field, native unit/dtype, known epoch/domain and transforms; leave unknown facts unset. `native_timestamps` retains numeric source ticks for precise differencing. For frame counters with a known rate, `tick_period_s` states seconds per native tick. These raw arrays stay inside the analysis stream.

Use `origin=capture` with `origin_evidence=producer` only when the producer's schema or acquisition contract establishes capture semantics. A timestamp-like field name, jitter, a populated ROS header or a legacy `Clock.CAPTURE` label is insufficient. The MCAP reader certifies `header.stamp` only where the message's ROS 2 definition declares it the acquisition time: `sensor_msgs/Image`, `CompressedImage` and `PointCloud2`, and `JointState` on a topic whose `name` list is the same in every message, non-empty, and without a repeated or blank name. A protobuf or JSON topic is timed by its messages' own timestamp when every message has one, with origin `unknown`: a `timestamp`, `header.timestamp` or `header.stamp` field holding a `google.protobuf.Timestamp`, or a JSON object of `sec` and `nsec` or `nanosec`. A `foxglove_msgs` image in CDR is timed by its `timestamp` in the same way. A bare number states no unit, so it is read as a channel. An element group without such a timestamp of its own message is timed by its elements' `header.stamp`, or in protobuf and JSON their `timestamp`, with origin `unknown`, when every element in each message carries the same non-zero one. The reader sets `domain` to the bag's recorder clock on every topic timed by `log_time`, and on a topic timed by its messages' own timestamp or `publish_time` whose median offset from `log_time` is at least zero and under one median sample interval; a topic whose own clock is further off `log_time` gets none. For example, an adapter for a documented capture-time field can set:

```python
ClockInfo(
    origin=ClockOrigin.CAPTURE,
    origin_evidence=OriginEvidence.PRODUCER,
    source_field="capture_time_ns",
    native_unit="ns",
    native_dtype="int64",
)
```

This is an adapter declaration, not authentication of external evidence. Generic built-in readers remain conservative where their source format provides no such contract. Do not assign a shared physical clock domain solely because streams have equal timestamp values or units.

A clock the adapter builds itself, such as a grid derived from index and a declared rate, carries `origin=generated` with `origin_evidence=adapter`; one the adapter only pattern-matches, such as a recorded column that lines up with `frame_index / fps`, is `origin_evidence=inferred` instead. Neither authorizes acquisition-timing metrics, which need `origin=capture` with `origin_evidence=producer`.

If a downstream view reorders rows, set `source_order.preserved=False` and provide `original_index` as the source row index of each current row. Without that map, source-order timing checks abstain. Validate source fidelity with format-specific fixtures: the generic contract helper cannot know which ordering existed in a file it does not parse independently.

## The protocol

```python
from upath import UPath


class Adapter(Protocol):
    name: str

    def detect(self, path: UPath) -> float:
        """How confident this adapter is that it can read the path, from 0 to 1."""

    def describe(self, path: UPath) -> DatasetInfo:
        """Facts available before reading: episode count, declared rate, robot type."""

    def episodes(self, path: UPath, sample: int | None = None) -> Iterator[Episode]:
        """Yield episodes, lazily, stopping early when sample is given."""
```

`describe` exists so `kalanos inspect` can say what is in a dataset without paying to read it, and so facts the format declares reach the policy without being inferred. A declared frame rate is a better target for a rate metric than one derived from the timestamps being checked.

`episodes` yields rather than returns, because a dataset can be larger than memory and `--sample` has to be able to stop early.

### Grading a selection of episodes

`kalanos grade --episodes` needs an optional `select` keyword on `episodes`: `episodes(path, sample=None, select=None)`. It is not part of the protocol, so an adapter without it still conforms, and `--episodes` on a path it reads exits 2 naming the adapter.

Under `select`, an `EpisodeSelection`, yield only the episodes whose `episode_index` it holds, and skip reading the others' files. Each yielded id ends in its `episode_index` (`episode_000005`), since the run names the selected ids it never saw from those trailing digits.

## Confidence

Every adapter bids on a path and the highest bid wins. A tie is an error naming the tied adapters and the path, because reading a dataset with the wrong reader produces a report that is wrong in a way nothing downstream can detect.

What the bids mean:

| Situation | Bid |
|---|---|
| The format announces itself: a magic number, a required metadata file | 0.9 and up |
| The extension matches and the header parses as expected | 0.6 to 0.8 |
| It is readable as a table and nothing contradicts that | around 0.3 |
| Anything else | 0.0 |

A generic adapter that bids high will win paths that belong to a specific reader, and the dataset then gets graded on the wrong fields. If your adapter reads a broad container that other formats also use, bid low.

## Writing one

Start with the scaffold:

```bash
kalanos new adapter myformat
```

It writes a publishable package: the source layout, the entry-point declaration, an adapter, and a test that calls the contract suite. That test is green before you edit anything — the generated `parse` reads the generated CSV fixture, so the package installs and passes on the first run. Replacing those two, `parse` and the fixture, is the work.

For a table-shaped format, subclass `TabularAdapter` and write only the parse step. Everything after parsing (time axis, subject splitting, sampling regularity, and resolving field names to taxonomy types) is shared:

```python
class MyFormatAdapter(TabularAdapter):
    name = "myformat"

    def detect(self, path):
        return 0.9 if path.suffix == ".myf" else 0.0

    def parse(self, path):
        return ParsedTable(frame=pl.read_something(path))
```

`array_stems` defaults to empty; set it only when `parse` expanded a positional array into indexed columns, so `TabularAdapter` knows those indices — and only those — are eligible to be promoted to axis letters.

For a format that declares its own schema, implement `episodes` directly. Set the timestamps, the instance and the payload from what the format tells you, and still call `inference.roles()` for the field names: knowing a field is called `observation.state` is not the same as knowing it means joint position, and only `dictionary.yaml` knows that.

## Contract tests

```python
from kalanos.testing import check_adapter


def test_contract():
    check_adapter(
        MyFormatAdapter(),
        "fixtures/sample.myf",
        "fixtures/decoy.csv",
    )
```

Both sides are required: a fixture the adapter reads, and a fixture it must decline. That asserts the properties every adapter has to have: confidence stays in range and is positive on a path you claim; `describe` names this adapter and this path, and a declared `episode_count` agrees with a full read; `episodes` returns an iterator rather than a materialised list, and iterating twice yields the same episodes in the same order; `sample=n` yields at most n; every stream has a canonical float timestamp axis, aligned native ticks/source-row indices where supplied, and a payload whose length matches it; source nulls, nonfinite values and backwards steps remain auditable rather than being repaired; every stream has a taxonomy type or an explicit `unmapped.*`; and a path you do not support bids zero and either yields nothing or raises `AdapterRefusal` when read anyway.

When the contract changes, every plugin finds out at once by failing this test.

## Registration

Declare an entry point:

```toml
[project.entry-points."kalanos.adapters"]
myformat = "kalanos_myformat:MyFormatAdapter"
```

Installing the package is enough. Kalanos finds it, and `kalanos adapters` lists it with the distribution it came from and whether it loaded:

```
$ kalanos adapters
NAME       FROM                      STATUS
csv        kalanos 0.1.0             ok
delimited  kalanos 0.1.0             ok
json       kalanos 0.1.0             ok
jsonl      kalanos 0.1.0             ok
lerobot_v2 kalanos 0.1.0             ok
lerobot_v3 kalanos 0.1.0             ok
hdf5       kalanos 0.1.0             FAILED: not installed — add kalanos[hdf5]
mcap       kalanos 0.1.0             FAILED: not installed — add kalanos[mcap]
myformat   kalanos-myformat 0.2.1    ok
zed        kalanos-zed 0.1.0         FAILED: ModuleNotFoundError: No module named 'pyzed'
```

`kalanos plugins` gives the same picture across adapters, metrics and reporters at once.

### Optional dependencies

`kalanos-zed` above is the ordinary case: the package declares `pyzed` as a dependency, so a missing one means a broken install, and the import error is what leads the reader to the fix.

An optional dependency is a different state: absent by design, one install away. The row can say that instead. Guard the import and name what provides it:

```python
from kalanos.analysis.entry_points import MissingDependency

try:
    import pyzed
except ImportError as exc:
    raise MissingDependency("kalanos-zed", "zed") from exc
```

```
zed        kalanos-zed 0.1.0         FAILED: not installed — add kalanos-zed[zed]
```

Usually what to install is an extra of your own distribution, as above. When you gate on a separate package instead, one you deliberately do not require, name that package alone:

```python
raise MissingDependency("rosbags") from exc
```

```
bag        kalanos-ros 0.3.0         FAILED: not installed — add rosbags
```

It is named at the import it guards because nowhere else can know it: resolving a module name back to the distribution that provides it needs that distribution's metadata, which an uninstalled one does not have. Kalanos' own optional adapters raise `MissingDependency("kalanos", …)` through the same path.

During development, before there is a package, a single file will load — this is the target shape; `--plugin` and plugin-directory loading are not yet wired into a run:

```bash
kalanos grade data/ --plugin ./my_adapter.py
```

or drop it in the user plugin directory: `platformdirs`' user config directory for `kalanos`, plus a `plugins` subdirectory. On Linux that's `$XDG_CONFIG_HOME/kalanos/plugins`, falling back to `~/.config/kalanos/plugins` when `XDG_CONFIG_HOME` is unset; other platforms use their own convention. Overridable with `KALANOS_PLUGIN_DIR`.

Loading a plugin file executes Python from a path you named, as the user running `kalanos`. A plugin file is trusted code, like anything you'd `pip install`: do not point `--plugin` or the plugin directory at a file you would not install.

A plugin that fails to import is reported and skipped. One broken third-party package does not take down a run that did not need it.