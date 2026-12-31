"""Verifies the generic HDF5 adapter: structural episode detection,
the cycle-guarded walk, the declared/synthesised rate, and the dictionary lookup —
including that a robomimic-shaped file reads correctly with no code path of its own.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import hashlib
import json

# External
import h5py
import numpy as np
import pytest
from upath import UPath

# Internal
from kalanos.analysis.adapters.hdf5 import Hdf5Adapter
from kalanos.analysis.models.adapters import AdapterRefusal
from kalanos.analysis.models.domain import Clock, TimestampDtype
from kalanos.testing import check_adapter

# Local
from helpers import CSV_FIXTURE, HDF5_FIXTURE


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

# robomimic Lift's `data.attrs["env_args"]`, trimmed to its top-level keys and the rate.
_LIFT_ENV_ARGS = {"env_name": "Lift", "type": 1, "env_kwargs": {"control_freq": 20}}


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _ms_ticks(hz: int) -> np.ndarray:
    """240 samples at `hz` Hz, rounded to whole milliseconds."""

    return np.round(np.arange(240) * 1000 / hz).astype(np.int64)


def _write_demos(
    path,
    timestamps,
    *,
    key="timestamps",
    rate=None,
    dtype: type[np.number] = np.float64,
):
    """Write a two-demo robomimic-shaped file, each demo carrying `timestamps`."""

    with h5py.File(str(path), "w") as store:
        data = store.create_group("data")
        if rate is not None:
            data.attrs["fps"] = rate
        for name in ("demo_0", "demo_1"):
            group = data.create_group(name)
            n = len(timestamps)
            group.create_dataset("actions", data=np.zeros((n, 2), dtype=np.float32))
            group.create_dataset(key, data=np.asarray(timestamps, dtype=dtype))


def _write_env_args_demos(path, env_args, *, timestamps=None):
    """Write two 59-step robomimic-shaped demos, with `env_args` on `data` when given.

    A dict is stored as its JSON string; a `str` or `bytes` is stored as-is.
    """

    with h5py.File(str(path), "w") as store:
        data = store.create_group("data")
        if env_args is not None:
            data.attrs["env_args"] = (
                json.dumps(env_args) if isinstance(env_args, dict) else env_args
            )
        for name in ("demo_0", "demo_1"):
            group = data.create_group(name)
            group.create_dataset("actions", data=np.zeros((59, 7), dtype=np.float32))
            if timestamps is not None:
                group.create_dataset("timestamps", data=np.asarray(timestamps))


def _write_flat_object_demos(path, groups):
    """Write three 20 Hz demos, each group in `groups` holding an all-zero `object`."""

    t = np.arange(100) * 0.05
    sines = np.stack(
        [np.sin(2 * np.pi * 0.5 * t + phase) for phase in range(7)], axis=1
    )
    with h5py.File(str(path), "w") as store:
        data = store.create_group("data")
        data.attrs["control_freq"] = 20.0
        for index in range(3):
            group = data.create_group(f"demo_{index}")
            group.create_dataset("actions", data=sines)
            for name in groups:
                sub = group.create_group(name)
                sub.create_dataset("robot0_joint_pos", data=sines)
                sub.create_dataset("object", data=np.zeros((100, 10)))


def _write_stream_groups(path):
    """Write one recording whose streams sit in sibling `action` and `state` groups.

    A scalar `additional_info/frequency` sits beside them, as RoboTwin stores it.
    """

    rows = np.arange(48, dtype=np.float32).reshape(24, 2)
    with h5py.File(str(path), "w") as store:
        store["action/joint_position"] = rows
        store["state/joint_position"] = rows
        store["additional_info/frequency"] = 10


def _write_two_demos(path):
    """Write a two-demo `data/demo_N` file, each demo holding `actions`."""

    with h5py.File(str(path), "w") as store:
        data = store.create_group("data")
        for name in ("demo_0", "demo_1"):
            data.create_dataset(
                f"{name}/actions", data=np.zeros((5, 2), dtype=np.float32)
            )


def _add_metadata_group(path, name):
    """Add a group `name` holding only a string array and a rank-0 integer."""

    with h5py.File(str(path), "a") as store:
        group = store.require_group(name)
        group.create_dataset(
            "labels", data=["pick", "place"], dtype=h5py.string_dtype("utf-8")
        )
        group.create_dataset("seed", data=7)


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


def test_contract(tmp_path):
    """Verify the adapter holds every property `check_adapter` requires."""

    decoy_path = tmp_path / "empty.hdf5"
    with h5py.File(str(decoy_path), "w") as store:
        store.create_group("nothing")

    check_adapter(Hdf5Adapter(), HDF5_FIXTURE, [CSV_FIXTURE, decoy_path])


def test_two_sibling_groups_are_read_as_two_episodes():
    """Verify the fixture's two sibling groups yield two episodes."""

    episodes = list(Hdf5Adapter().episodes(HDF5_FIXTURE))

    assert [e.id for e in episodes] == ["runs_session_a", "runs_session_b"]
    lengths = [len(episode.streams[0].timestamps) for episode in episodes]
    assert lengths == [5, 4]


def test_a_robomimic_shaped_file_is_read_without_a_special_case(tmp_path):
    """Verify a robomimic-shaped tree reads correctly through generic detection.

    `data/demo_N` with `actions`/`rewards`/`obs` is robomimic's own layout,
    but nothing in the adapter names it — this proves the sibling-group
    heuristic reads it correctly anyway.
    """

    path = tmp_path / "robomimic.hdf5"
    with h5py.File(str(path), "w") as store:
        data = store.create_group("data")
        data.attrs["control_freq"] = 20.0
        for name, length in (("demo_0", 5), ("demo_1", 4)):
            demo = data.create_group(name)
            demo.create_dataset("actions", data=np.zeros((length, 3), dtype=np.float32))
            demo.create_dataset("rewards", data=np.zeros((length,), dtype=np.float32))
            demo.create_group("obs")

    adapter = Hdf5Adapter()
    upath = UPath(path)

    assert adapter.detect(upath) == 0.3
    info = adapter.describe(upath)
    assert info.nominal_rate_hz == pytest.approx(20.0)
    assert info.episode_count == 2

    episodes = list(adapter.episodes(upath))
    assert [e.id for e in episodes] == ["data_demo_0", "data_demo_1"]


def test_a_single_episode_group_is_read_as_one_episode(tmp_path):
    """Verify a lone episode group with no sibling split reads as one episode."""

    path = tmp_path / "single.hdf5"
    with h5py.File(str(path), "w") as store:
        data = store.create_group("data")
        demo = data.create_group("demo_0")
        demo.create_dataset("actions", data=np.zeros((5, 2), dtype=np.float32))

    adapter = Hdf5Adapter()
    upath = UPath(path)

    assert adapter.describe(upath).episode_count == 1
    [episode] = list(adapter.episodes(upath))
    assert episode.id == "root"
    assert any(s.source_field == "actions" for s in episode.streams)


def test_a_flat_file_with_no_grouping_is_one_episode(tmp_path):
    """Verify datasets sitting directly at the root read as one episode."""

    path = tmp_path / "flat.hdf5"
    with h5py.File(str(path), "w") as store:
        store.create_dataset("actions", data=np.zeros((5, 2), dtype=np.float32))

    adapter = Hdf5Adapter()
    upath = UPath(path)

    assert adapter.describe(upath).episode_count == 1
    [episode] = list(adapter.episodes(upath))
    assert episode.id == "root"


def test_a_file_with_no_dataset_anywhere_is_declined(tmp_path):
    """Verify a file with no dataset at any depth is declined rather than misread."""

    path = tmp_path / "empty.hdf5"
    with h5py.File(str(path), "w") as store:
        store.create_group("nothing")

    adapter = Hdf5Adapter()
    upath = UPath(path)

    assert adapter.detect(upath) == 0.0
    with pytest.raises(AdapterRefusal):
        adapter.describe(upath)


def test_a_cyclic_group_graph_terminates(tmp_path):
    """Verify a hard-linked cycle does not hang the whole-file recursive walk.

    A single group with no sibling split forces `_find_episodes` to descend
    into the whole-file fallback, so `a/loop`'s self-link is actually
    traversed. Without the cycle guard the walk never returns, which is
    itself the failure signal here — there is no timeout machinery.
    """

    path = tmp_path / "cyclic.hdf5"
    with h5py.File(str(path), "w") as store:
        a = store.create_group("a")
        a.create_dataset("x", data=np.zeros((3,), dtype=np.float32))
        store["a/loop"] = store["a"]

    info = Hdf5Adapter().describe(UPath(path))

    assert info.episode_count == 1
    [episode] = list(Hdf5Adapter().episodes(UPath(path)))
    assert any(s.source_field == "x" for s in episode.streams)


def test_the_declared_rate_is_read_and_used_for_timestamps():
    """Verify the container's declared fps is read and used to synthesise timestamps."""

    info = Hdf5Adapter().describe(HDF5_FIXTURE)
    assert info.nominal_rate_hz == pytest.approx(20.0)

    [first, _] = list(Hdf5Adapter().episodes(HDF5_FIXTURE))
    assert first.streams[0].timestamps.to_list() == [i / 20.0 for i in range(5)]


def test_a_rate_attribute_on_the_root_is_found(tmp_path):
    """Verify a rate declared on the file root, not the container, is still read."""

    path = tmp_path / "root_rate.hdf5"
    with h5py.File(str(path), "w") as store:
        store.attrs["rate_hz"] = 10.0
        data = store.create_group("data")
        for name, length in (("a", 3), ("b", 4)):
            group = data.create_group(name)
            group.create_dataset(
                "actions", data=np.zeros((length, 2), dtype=np.float32)
            )

    info = Hdf5Adapter().describe(UPath(path))
    assert info.nominal_rate_hz == pytest.approx(10.0)


def test_an_undeclared_rate_falls_back_to_a_synthesised_timebase(tmp_path):
    """Verify no rate anywhere leaves nominal_rate_hz unset and timestamps at 1 Hz."""

    path = tmp_path / "no_rate.hdf5"
    with h5py.File(str(path), "w") as store:
        data = store.create_group("data")
        for name, length in (("a", 3), ("b", 4)):
            group = data.create_group(name)
            group.create_dataset(
                "actions", data=np.zeros((length, 2), dtype=np.float32)
            )

    adapter = Hdf5Adapter()
    upath = UPath(path)

    assert adapter.describe(upath).nominal_rate_hz is None
    episodes = list(adapter.episodes(upath))
    first_timestamps = (
        next(e for e in episodes if e.id == "data_a").streams[0].timestamps
    )
    assert first_timestamps.to_list() == [0.0, 1.0, 2.0]


def test_robomimic_env_args_control_freq_times_untimed_demos(tmp_path):
    """Verify untimed demos get a 20 Hz generated timebase from env_args."""

    path = tmp_path / "lift.hdf5"
    _write_env_args_demos(path, _LIFT_ENV_ARGS)
    before = hashlib.sha256(path.read_bytes()).hexdigest()

    adapter = Hdf5Adapter()
    info = adapter.describe(UPath(path))
    [first, _] = list(adapter.episodes(UPath(path)))

    assert info.nominal_rate_hz == pytest.approx(20.0)
    stream = first.streams[0]
    assert stream.timestamps.to_list()[-1] == pytest.approx(2.9)
    assert stream.clock is Clock.RECONSTRUCTED
    assert not stream.clock_info.certifies_acquisition
    assert stream.clock_info.transforms == ["sample_index / 20.0 -> s"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_recorded_timestamps_win_over_env_args(tmp_path):
    """Verify a demo's own time dataset times it, whatever env_args declares."""

    path = tmp_path / "timed.hdf5"
    _write_env_args_demos(path, _LIFT_ENV_ARGS, timestamps=np.arange(59) * 0.1)

    [first, _] = list(Hdf5Adapter().episodes(UPath(path)))

    assert first.streams[0].timestamps.to_list()[-1] == pytest.approx(5.8)
    assert first.streams[0].clock is Clock.UNKNOWN
    assert all(s.source_field != "timestamps" for s in first.streams)


def test_a_flat_rate_attribute_wins_over_env_args(tmp_path):
    """Verify a flat rate attribute on the same group outranks env_args."""

    path = tmp_path / "both.hdf5"
    _write_env_args_demos(path, _LIFT_ENV_ARGS)
    with h5py.File(str(path), "r+") as store:
        store["data"].attrs["fps"] = 50.0

    assert Hdf5Adapter().describe(UPath(path)).nominal_rate_hz == pytest.approx(50.0)


def test_env_args_on_the_container_wins_over_a_root_rate(tmp_path):
    """Verify the episodes' parent group is searched in full before the file root."""

    path = tmp_path / "root_fps.hdf5"
    _write_env_args_demos(path, _LIFT_ENV_ARGS)
    with h5py.File(str(path), "r+") as store:
        store.attrs["fps"] = 50.0

    assert Hdf5Adapter().describe(UPath(path)).nominal_rate_hz == pytest.approx(20.0)


@pytest.mark.parametrize(
    "env_args",
    [
        "not json",
        json.dumps({"env_kwargs": {}}),
        json.dumps({"env_kwargs": {"control_freq": 0}}),
        json.dumps({"env_kwargs": {"control_freq": -20}}),
        json.dumps({"env_kwargs": {"control_freq": True}}),
        json.dumps({"env_kwargs": {"control_freq": "fast"}}),
        json.dumps({"env_kwargs": {"control_freq": 10**400}}),
        json.dumps([1, 2]),
        np.bytes_(b"\xff"),
        "[" * 10_000 + "]" * 10_000,
    ],
    ids=[
        "not-json",
        "no-key",
        "zero",
        "negative",
        "bool",
        "string",
        "overflow",
        "list",
        "bad-utf8",
        "deep",
    ],
)
def test_unusable_env_args_falls_back(tmp_path, env_args):
    """Verify an env_args without a usable rate leaves the 1 Hz fallback in place."""

    path = tmp_path / "bad.hdf5"
    _write_env_args_demos(path, env_args)

    adapter = Hdf5Adapter()
    assert adapter.describe(UPath(path)).nominal_rate_hz is None
    [first, _] = list(adapter.episodes(UPath(path)))
    assert first.streams[0].timestamps.to_list() == [float(i) for i in range(59)]


def test_env_args_stored_as_bytes_is_read(tmp_path):
    """Verify an env_args stored as a fixed-length byte string is read."""

    path = tmp_path / "bytes.hdf5"
    _write_env_args_demos(path, np.bytes_(json.dumps(_LIFT_ENV_ARGS)))

    assert Hdf5Adapter().describe(UPath(path)).nominal_rate_hz == pytest.approx(20.0)


def test_dataset_keys_resolve_through_the_dictionary():
    """Verify each fixture dataset key resolves to its expected taxonomy type."""

    [first, _] = list(Hdf5Adapter().episodes(HDF5_FIXTURE))
    by_field = {s.source_field: s for s in first.streams}

    assert by_field["actions"].taxonomy_type == "action.action_vector"
    assert by_field["rewards"].taxonomy_type == "reward.frame_reward"
    assert by_field["eef_pose"].taxonomy_type == "proprio.ee_pose"
    assert by_field["probe_raw"].taxonomy_type == "unmapped.probe_raw"
    assert [c.name for c in by_field["probe_raw"].channels] == [
        "probe_raw_0",
        "probe_raw_1",
    ]


def test_an_image_shaped_dataset_is_skipped(tmp_path):
    """Verify a rank-3+ dataset is skipped rather than read as a channel."""

    path = tmp_path / "with_image.hdf5"
    with h5py.File(str(path), "w") as store:
        data = store.create_group("data")
        for name, length in (("a", 3), ("b", 4)):
            group = data.create_group(name)
            group.create_dataset(
                "actions", data=np.zeros((length, 2), dtype=np.float32)
            )
            group.create_dataset(
                "camera", data=np.zeros((length, 4, 4, 3), dtype=np.uint8)
            )

    [episode] = [e for e in Hdf5Adapter().episodes(UPath(path)) if e.id == "data_a"]

    assert all(s.source_field != "camera" for s in episode.streams)


def test_a_group_with_no_channel_shaped_dataset_is_refused(tmp_path):
    """Verify an episode group holding only an image-shaped dataset is refused."""

    path = tmp_path / "no_channel.hdf5"
    with h5py.File(str(path), "w") as store:
        data = store.create_group("data")
        good = data.create_group("a")
        good.create_dataset("actions", data=np.zeros((3, 2), dtype=np.float32))
        bad = data.create_group("b")
        bad.create_dataset("camera", data=np.zeros((3, 4, 4, 3), dtype=np.uint8))

    with pytest.raises(AdapterRefusal):
        list(Hdf5Adapter().episodes(UPath(path)))


def test_describe_does_not_read_dataset_values(monkeypatch):
    """Verify describe() never reads a dataset's values, only group structure."""

    monkeypatch.setattr(
        h5py.Dataset,
        "__getitem__",
        lambda self, key: pytest.fail("Dataset.__getitem__ was called by describe()"),
    )

    info = Hdf5Adapter().describe(HDF5_FIXTURE)
    assert info.episode_count == 2


def test_stream_groups_of_one_recording_are_one_episode(tmp_path):
    """Verify sibling `action` and `state` groups read as the streams of one episode."""

    path = tmp_path / "one-episode.hdf5"
    _write_stream_groups(path)
    adapter = Hdf5Adapter()
    upath = UPath(path)

    assert adapter.describe(upath).episode_count == 1
    [episode] = list(adapter.episodes(upath))
    assert episode.id == "root"
    assert {s.source_field for s in episode.streams} == {
        "action/joint_position",
        "state/joint_position",
    }


def test_the_repro_grades_one_complete_episode(tmp_path):
    """Verify a metadata group adds no episode and leaves the inventory complete."""

    from kalanos.api import grade  # local: keeps the adapter tests import-light

    path = tmp_path / "one-episode.hdf5"
    _write_stream_groups(path)

    report = grade(path)

    assert report.inventory is not None
    assert report.inventory.expected == 1
    assert report.inventory.loaded == 1
    assert report.inventory.unresolved == 0
    assert report.inventory.complete is True


@pytest.mark.parametrize(
    ("write", "metadata_group", "count"),
    [
        (_write_stream_groups, "info", 1),
        (_write_two_demos, "data/meta", 2),
    ],
    ids=["stream-groups", "demos"],
)
def test_metadata_groups_leave_the_episode_count_unchanged(
    tmp_path, write, metadata_group, count
):
    """Verify a group of only strings and scalars leaves the episode count unchanged."""

    path = tmp_path / "recording.hdf5"
    write(path)
    without = Hdf5Adapter().describe(UPath(path)).episode_count
    _add_metadata_group(path, metadata_group)
    with_metadata = Hdf5Adapter().describe(UPath(path)).episode_count

    assert without == with_metadata == count


def test_a_robomimic_layout_counts_one_episode_per_demo(tmp_path):
    """Verify robomimic's demos are the episodes, and its `mask` splits are not."""

    path = tmp_path / "lift_ph_low_dim.hdf5"
    names = [f"demo_{index}" for index in range(3)]
    with h5py.File(str(path), "w") as store:
        data = store.create_group("data")
        data.attrs["total"] = 3 * 10
        for name in names:
            demo = data.create_group(name)
            demo.create_dataset("actions", data=np.zeros((10, 7), dtype=np.float32))
            demo.create_dataset("rewards", data=np.zeros((10,), dtype=np.float32))
            demo.create_dataset("dones", data=np.zeros((10,), dtype=np.int64))
            demo.create_dataset("states", data=np.zeros((10, 32), dtype=np.float64))
            for group in ("obs", "next_obs"):
                sub = demo.create_group(group)
                sub.create_dataset("robot0_eef_pos", data=np.zeros((10, 3)))
                sub.create_dataset("object", data=np.zeros((10, 10)))
        mask = store.create_group("mask")
        mask.create_dataset("train", data=np.array(names[:2], dtype="S8"))
        mask.create_dataset("valid", data=np.array(names[2:], dtype="S8"))

    adapter = Hdf5Adapter()
    upath = UPath(path)

    assert adapter.describe(upath).episode_count == 3
    assert [e.id for e in adapter.episodes(upath)] == [
        "data_demo_0",
        "data_demo_1",
        "data_demo_2",
    ]


def test_an_act_layout_is_one_episode(tmp_path):
    """Verify an ACT episode file is one episode, its observations streams of it."""

    path = tmp_path / "episode_0.hdf5"
    length = 8
    with h5py.File(str(path), "w") as store:
        store.attrs["sim"] = True
        store.create_dataset("action", data=np.zeros((length, 14)))
        observations = store.create_group("observations")
        for name in ("qpos", "qvel", "effort"):
            observations.create_dataset(name, data=np.zeros((length, 14)))
        images = observations.create_group("images")
        for name in ("cam_high", "cam_low"):
            images.create_dataset(
                name, data=np.zeros((length, 4, 4, 3), dtype=np.uint8)
            )

    adapter = Hdf5Adapter()
    upath = UPath(path)

    assert adapter.describe(upath).episode_count == 1
    [episode] = list(adapter.episodes(upath))
    assert episode.id == "root"
    fields = {s.source_field for s in episode.streams}
    assert fields == {"action", "qpos", "qvel", "effort"}


def test_nested_stream_groups_are_read_per_episode_group(tmp_path):
    """Verify episode groups holding only stream subgroups are one episode each."""

    path = tmp_path / "nested.hdf5"
    rows = np.zeros((6, 2), dtype=np.float32)
    with h5py.File(str(path), "w") as store:
        for name in ("ep0", "ep1"):
            store[f"data/{name}/action/joint_position"] = rows
            store[f"data/{name}/state/joint_position"] = rows

    episodes = list(Hdf5Adapter().episodes(UPath(path)))

    assert [e.id for e in episodes] == ["data_ep0", "data_ep1"]
    for episode in episodes:
        assert {s.source_field for s in episode.streams} == {
            "action/joint_position",
            "state/joint_position",
        }


def test_a_file_holding_only_metadata_is_refused(tmp_path):
    """Verify a file of only scalars and strings is still refused when read."""

    path = tmp_path / "metadata.hdf5"
    with h5py.File(str(path), "w") as store:
        store["additional_info/frequency"] = 10
        store.create_dataset(
            "additional_info/robot", data="aloha", dtype=h5py.string_dtype("utf-8")
        )

    adapter = Hdf5Adapter()
    upath = UPath(path)

    assert adapter.describe(upath).episode_count == 1
    with pytest.raises(AdapterRefusal):
        list(adapter.episodes(upath))


def test_stream_groups_inside_demos_do_not_merge_them(tmp_path):
    """Verify stream groups inside or beside the demos leave them separate episodes.

    `data/obs` sits beside the demos, so `data` has both enough candidates
    and a stream group: the split must win.
    """

    path = tmp_path / "demos.hdf5"
    with h5py.File(str(path), "w") as store:
        store.create_dataset("data/obs/x", data=np.zeros((5, 1), dtype=np.float32))
        for name in ("demo_0", "demo_1"):
            demo = store.create_group(f"data/{name}")
            demo.create_dataset("actions", data=np.zeros((5, 2), dtype=np.float32))
            demo.create_dataset(
                "obs/robot0_joint_pos", data=np.zeros((5, 7), dtype=np.float32)
            )

    adapter = Hdf5Adapter()
    upath = UPath(path)

    assert adapter.describe(upath).episode_count == 2
    assert [e.id for e in adapter.episodes(upath)] == ["data_demo_0", "data_demo_1"]


def test_an_episodes_own_timestamps_become_its_timebase(tmp_path):
    """Verify a recorded time dataset times the episode and isn't graded as a channel.

    Recorded timestamps describe the capture, so the streams are marked regular
    when their gaps are; a declared rate alone never could.
    """

    path = tmp_path / "timed.hdf5"
    recorded = [0.0, 0.02, 0.0401, 0.06, 0.0799, 0.1]
    _write_demos(path, recorded, rate=5.0)  # the declared rate is deliberately wrong

    [first, _] = list(Hdf5Adapter().episodes(UPath(path)))

    assert [s.source_field for s in first.streams] == ["actions"]
    stream = first.streams[0]
    assert stream.timestamps.to_list() == pytest.approx(recorded)
    assert stream.is_regular is True


def test_millisecond_timestamps_are_read_in_seconds(tmp_path):
    """Verify a time dataset recorded in milliseconds is scaled to seconds."""

    path = tmp_path / "ms.hdf5"
    _write_demos(path, [0.0, 20.0, 40.0, 60.0, 80.0], key="time")

    [first, _] = list(Hdf5Adapter().episodes(UPath(path)))

    assert first.streams[0].timestamps.to_list() == pytest.approx(
        [0.0, 0.02, 0.04, 0.06, 0.08]
    )


def test_a_repeated_timestamp_is_kept_for_the_timing_metrics_to_find(tmp_path):
    """Verify a dropped physics step (a repeated timestamp) still reads as a clock.

    The repeat is a defect for timing metrics to grade, not a reason to throw
    the recorded clock away and fall back to a synthesised one.
    """

    path = tmp_path / "dropout.hdf5"
    recorded = [index * 0.02 for index in range(40)]
    recorded[10] = recorded[9]
    _write_demos(path, recorded)

    [first, _] = list(Hdf5Adapter().episodes(UPath(path)))

    stream = first.streams[0]
    assert stream.timestamps.to_list() == pytest.approx(recorded)
    assert stream.is_regular is True


def test_a_backwards_named_clock_is_preserved_instead_of_regenerated(tmp_path):
    """A broken recorded time axis must remain available for ordering diagnostics."""

    path = tmp_path / "not_a_clock.hdf5"
    _write_demos(path, [3.0, 1.0, 2.0, 0.0, 5.0, 4.0], key="t", rate=10.0)

    [first, _] = list(Hdf5Adapter().episodes(UPath(path)))

    assert sorted(s.source_field for s in first.streams) == ["actions"]
    assert first.streams[0].native_timestamps.to_list() == [
        3.0,
        1.0,
        2.0,
        0.0,
        5.0,
        4.0,
    ]
    assert first.streams[0].clock is Clock.UNKNOWN
    assert all(s.is_regular is False for s in first.streams)


def test_without_a_time_dataset_the_regular_grid_is_labelled_synthesised(tmp_path):
    """A regular generated grid does not certify measured acquisition timing."""

    path = tmp_path / "untimed.hdf5"
    with h5py.File(str(path), "w") as store:
        data = store.create_group("data")
        data.attrs["fps"] = 50.0
        for name in ("demo_0", "demo_1"):
            data.create_group(name).create_dataset(
                "actions", data=np.zeros((4, 2), dtype=np.float32)
            )

    [first, _] = list(Hdf5Adapter().episodes(UPath(path)))

    assert first.streams[0].timestamps.to_list() == pytest.approx(
        [0.0, 0.02, 0.04, 0.06]
    )
    assert first.streams[0].is_regular is True
    assert not first.streams[0].clock_info.certifies_acquisition
    assert first.streams[0].clock is Clock.RECONSTRUCTED
    assert first.streams[0].timestamp_dtype is TimestampDtype.FLOAT64


def test_a_float32_time_dataset_is_recorded_as_float32_on_an_unknown_clock(tmp_path):
    """The stored format is what bounds the stamps' rounding, whatever the cast."""

    path = tmp_path / "float32.hdf5"
    _write_demos(path, [0.0, 0.02, 0.0401, 0.06, 0.0799, 0.1], dtype=np.float32)

    [first, _] = list(Hdf5Adapter().episodes(UPath(path)))

    assert all(s.timestamp_dtype is TimestampDtype.FLOAT32 for s in first.streams)
    assert all(s.clock is Clock.UNKNOWN for s in first.streams)


def test_robomimic_keys_resolve_to_their_types(tmp_path):
    """Verify robomimic's `robot0_*` observations and `dones` get taxonomy types."""

    path = tmp_path / "robomimic_keys.hdf5"
    with h5py.File(str(path), "w") as store:
        data = store.create_group("data")
        for name in ("demo_0", "demo_1"):
            group = data.create_group(name)
            group.create_dataset("actions", data=np.zeros((5, 7), dtype=np.float32))
            group.create_dataset("dones", data=np.zeros(5, dtype=np.uint8))
            obs = group.create_group("obs")
            obs.create_dataset("robot0_joint_pos", data=np.zeros((5, 7)))
            obs.create_dataset("robot0_eef_pos", data=np.zeros((5, 3)))
            obs.create_dataset("robot0_eef_quat", data=np.zeros((5, 4)))
            obs.create_dataset("robot0_gripper_qpos", data=np.zeros((5, 2)))

    [first, _] = list(Hdf5Adapter().episodes(UPath(path)))
    types = {s.source_field.rsplit("/", 1)[-1]: s.taxonomy_type for s in first.streams}

    assert types == {
        "actions": "action.action_vector",
        "dones": "reward.discount_flag",
        "robot0_joint_pos": "proprio.joint_position",
        "robot0_eef_pos": "proprio.ee_pose",
        "robot0_eef_quat": "proprio.ee_pose",
        "robot0_gripper_qpos": "proprio.gripper_width",
    }


def test_next_obs_groups_are_not_read(tmp_path):
    """Verify `next_obs` is skipped and `obs` datasets keep their own names."""

    path = tmp_path / "next_obs.hdf5"
    with h5py.File(str(path), "w") as store:
        data = store.create_group("data")
        for name in ("demo_0", "demo_1"):
            group = data.create_group(name)
            group.create_dataset("actions", data=np.zeros((5, 7)))
            for obs_name in ("obs", "next_obs"):
                obs = group.create_group(obs_name)
                obs.create_dataset("robot0_joint_pos", data=np.zeros((5, 7)))
                obs.create_dataset("object", data=np.zeros((5, 10)))

    episodes = list(Hdf5Adapter().episodes(UPath(path)))

    assert len(episodes) == 2
    for episode in episodes:
        fields = sorted(s.source_field for s in episode.streams)
        assert fields == ["actions", "object", "robot0_joint_pos"]


def test_a_whole_file_with_obs_and_next_obs_is_one_episode(tmp_path):
    """Verify a whole file's `obs` and `next_obs` groups are not two episodes."""

    path = tmp_path / "whole_file.hdf5"
    with h5py.File(str(path), "w") as store:
        store.create_dataset("actions", data=np.zeros((5, 2)))
        store.create_group("obs").create_dataset("x", data=np.zeros(5))
        store.create_group("next_obs").create_dataset("x", data=np.zeros(5))

    [episode] = list(Hdf5Adapter().episodes(UPath(path)))

    assert episode.id == "root"
    assert sorted(s.source_field for s in episode.streams) == ["actions", "x"]


def test_repeated_dataset_names_are_named_by_their_group_path(tmp_path):
    """Verify same-name datasets in one episode are named by their group path."""

    path = tmp_path / "two_arms.hdf5"
    with h5py.File(str(path), "w") as store:
        data = store.create_group("data")
        for name in ("demo_0", "demo_1"):
            group = data.create_group(name)
            group.create_dataset("actions", data=np.zeros((5, 7)))
            group.create_group("left").create_dataset(
                "robot0_joint_pos", data=np.zeros((5, 7))
            )
            group.create_group("right").create_dataset(
                "robot0_joint_pos", data=np.zeros((5, 7))
            )

    episodes = list(Hdf5Adapter().episodes(UPath(path)))

    assert len(episodes) == 2
    for episode in episodes:
        types = {s.source_field: s.taxonomy_type for s in episode.streams}
        assert set(types) == {
            "actions",
            "left/robot0_joint_pos",
            "right/robot0_joint_pos",
        }
        assert types["left/robot0_joint_pos"] == "proprio.joint_position"
        assert types["right/robot0_joint_pos"] == "proprio.joint_position"


def test_obs_and_next_obs_pairs_grade_without_duplicate_finding_ids(tmp_path):
    """Verify `obs` and `next_obs` pairs grade with unique finding ids."""

    from kalanos.api import grade  # local: keeps the adapter tests import-light

    path = tmp_path / "pairs.hdf5"
    _write_flat_object_demos(path, ("obs", "next_obs"))

    report = grade(path)

    assert [f for f in report.findings if f.source_field == "object"]
    ids = [f.id for f in report.findings]
    assert len(ids) == len(set(ids))


def test_same_name_datasets_in_two_groups_raise_separate_findings(tmp_path):
    """Verify same-name datasets in two groups each raise their own findings."""

    from kalanos.api import grade  # local: keeps the adapter tests import-light

    path = tmp_path / "left_right.hdf5"
    _write_flat_object_demos(path, ("left", "right"))

    report = grade(path)

    fields: dict[str, set[str | None]] = {}
    for finding in report.findings:
        fields.setdefault(finding.episode_id, set()).add(finding.source_field)
    assert len(fields) == 3
    assert all({"left/object", "right/object"} <= found for found in fields.values())
    ids = [f.id for f in report.findings]
    assert len(ids) == len(set(ids))


def test_smooth_joint_motion_raises_no_motion_finding(tmp_path):
    """Verify clean, smooth robot motion in a robomimic file raises no false alarm.

    Joint positions resolve now, so the motion family runs on them. Ordinary
    motion (here 0.5 Hz sines) must not come back as critical jerk, and the two
    values of a gripper command must not come back as a stuck channel.
    """

    from kalanos.api import grade  # local: keeps the adapter tests import-light

    path = tmp_path / "smooth.hdf5"
    t = np.arange(200) * 0.02
    with h5py.File(str(path), "w") as store:
        data = store.create_group("data")
        data.attrs["fps"] = 50.0
        for index in range(3):
            group = data.create_group(f"demo_{index}")
            joints = np.stack(
                [0.2 * np.sin(2 * np.pi * 0.5 * t + phase) for phase in range(6)],
                axis=1,
            )
            gripper = np.where(t > t[100], 1.0, -1.0)[:, None]
            group.create_dataset("actions", data=np.hstack([joints, gripper]))
            group.create_dataset("timestamps", data=t)
            group.create_group("obs").create_dataset("robot0_joint_pos", data=joints)

    report = grade(path)

    findings = [f for f in report.findings if f.severity is not None]
    assert not [f for f in findings if f.family == "motion"]
    assert not [f for f in findings if f.metric_id == "integrity.flatline_pct"]
    assert report.score.grade == "A"


def test_channels_carry_the_dataset_dtype():
    """Verify each channel carries the dtype of the dataset it was read from."""

    [first, _] = list(Hdf5Adapter().episodes(HDF5_FIXTURE))
    actions = next(s for s in first.streams if s.source_field == "actions")
    with h5py.File(str(HDF5_FIXTURE)) as handle:
        dataset = handle["runs/session_a/actions"]
        assert isinstance(dataset, h5py.Dataset)
        expected = str(dataset.dtype)

    assert actions.channels
    assert {c.source_dtype for c in actions.channels} == {expected}


def test_a_constant_string_dataset_is_a_label_and_an_attribute_is_not(tmp_path):
    """Verify string datasets with one value become labels, and attributes never do."""

    path = tmp_path / "labelled.hdf5"
    with h5py.File(str(path), "w") as store:
        data = store.create_group("data")
        for name, target in (("demo_0", "blue"), ("demo_1", "red")):
            demo = data.create_group(name)
            demo.attrs["model_file"] = "<mujoco/>"
            demo.create_dataset("actions", data=np.zeros((4, 2), dtype=np.float32))
            demo.create_dataset(
                "target", data=[target] * 4, dtype=h5py.string_dtype("utf-8")
            )
            demo.create_dataset("note", data=np.bytes_("calm"))
            demo.create_dataset(
                "phase",
                data=["reach", "grasp", "lift", "lift"],
                dtype=h5py.string_dtype("utf-8"),
            )

    episodes = list(Hdf5Adapter().episodes(UPath(path)))

    assert [e.labels for e in episodes] == [
        {"target": "blue", "note": "calm"},
        {"target": "red", "note": "calm"},
    ]


def test_an_empty_string_dataset_gives_no_label_and_the_file_still_reads(tmp_path):
    """Verify a string dataset with no dataspace is skipped as a label."""

    path = tmp_path / "empty.hdf5"
    with h5py.File(str(path), "w") as store:
        data = store.create_group("data")
        for name in ("demo_0", "demo_1"):
            demo = data.create_group(name)
            demo.create_dataset("actions", data=np.zeros((4, 2), dtype=np.float32))
            demo.create_dataset("note", data=h5py.Empty("S10"))

    episodes = list(Hdf5Adapter().episodes(UPath(path)))

    assert [e.labels for e in episodes] == [{}, {}]


def test_an_unreadable_string_dataset_gives_no_label_and_the_file_still_reads(
    tmp_path,
):
    """Verify a string dataset with a corrupt chunk is skipped as a label."""

    path = tmp_path / "corrupt.hdf5"
    with h5py.File(str(path), "w") as store:
        data = store.create_group("data")
        for name in ("demo_0", "demo_1"):
            demo = data.create_group(name)
            demo.create_dataset("actions", data=np.zeros((4, 2), dtype=np.float32))
            note = demo.create_dataset(
                "note",
                data=[b"calm"] * 64,
                dtype="S64",
                chunks=(64,),
                compression="gzip",
            )
            chunk = note.id.get_chunk_info(0)
            offset, size = chunk.byte_offset, chunk.size
    with open(path, "r+b") as raw:
        raw.seek(offset)
        raw.write(b"\xff" * size)

    episodes = list(Hdf5Adapter().episodes(UPath(path)))

    assert [e.labels for e in episodes] == [{"note": "calm"}, {}]


@pytest.mark.parametrize("rate", [float("nan"), -1.0, 0.0])
def test_a_rate_that_is_not_finite_and_positive_is_skipped(tmp_path, rate):
    """Verify the next usable rate is read instead, here the root's."""

    path = tmp_path / "rate.hdf5"
    _write_demos(path, [0.0, 0.1, 0.2], rate=rate)
    assert Hdf5Adapter().describe(UPath(path)).nominal_rate_hz is None

    with h5py.File(str(path), "a") as store:
        store.attrs["fps"] = 10.0
    assert Hdf5Adapter().describe(UPath(path)).nominal_rate_hz == 10.0


@pytest.mark.parametrize(
    ("ticks", "rate", "verdict"),
    [
        (np.arange(60), 20, None),
        (np.arange(60) * 1.0, 1, None),
        (np.arange(60) * 2.0, 0.5, None),
        (np.arange(60) * 1.02, 1, None),
        (np.arange(60), 1000, "good"),
        (np.arange(60) / 20, 20, "good"),
        (np.arange(60) / 19.6, 20, "warning"),
        (np.arange(60) / 10, 20, "critical"),
        *((_ms_ticks(hz), hz, "good") for hz in (30, 60, 120)),
        *((_ms_ticks(hz)[::2], hz, "critical") for hz in (30, 60, 120)),
    ],
    ids=[
        "a step index",
        "1 Hz in seconds",
        "0.5 Hz in seconds",
        "a slow 1 Hz in seconds",
        "1 kHz in milliseconds",
        "20 Hz in seconds",
        "19.6 Hz against 20 Hz",
        "10 Hz against 20 Hz",
        *(f"{hz} Hz in milliseconds" for hz in (30, 60, 120)),
        *(f"{hz} Hz without every other sample" for hz in (30, 60, 120)),
    ],
)
def test_a_guessed_time_unit_is_not_reported_as_a_wrong_rate(
    tmp_path, ticks, rate, verdict
):
    """Verify the rate is graded only when the guessed unit can be relied on."""

    from kalanos.api import grade  # local: keeps the adapter tests import-light

    path = tmp_path / "ticks.hdf5"
    _write_demos(path, ticks, rate=rate, dtype=ticks.dtype.type)

    report = grade(path)

    findings = [f for f in report.findings if f.metric_id == "timing.recorded_hz"]
    results = [
        s.metrics["recorded_hz"] for episode in report.episodes for s in episode.streams
    ]
    assert len(results) == 2
    if verdict is None:
        assert all(r.status == "not_applicable" for r in results)
        assert all("time unit is a guess" in r.evidence["reason"] for r in results)
    else:
        assert all(r.status == verdict for r in results)
    consequences = {"warning": "report_only", "critical": "review"}
    expected = [consequences[verdict]] * 2 if verdict in consequences else []
    assert [f.consequence for f in findings] == expected


def test_a_guessed_time_unit_without_a_declared_rate_still_gives_a_rate(tmp_path):
    from kalanos.api import grade  # local: keeps the adapter tests import-light

    path = tmp_path / "undeclared.hdf5"
    _write_demos(path, np.arange(60))

    stream = grade(path).episodes[0].streams[0]

    assert stream.metrics["recorded_hz"].value == pytest.approx(1000)
    assert stream.metrics["recorded_hz"].status == "report_only"


@pytest.mark.parametrize(
    ("ticks", "rate", "counted"),
    [
        (np.arange(400), 20, False),
        (np.arange(400) * 1.0, 1, False),
        (np.arange(400) / 20, 20, True),
        (np.arange(400), 1000, True),
    ],
    ids=["a step index", "1 Hz in seconds", "20 Hz in seconds", "1 kHz"],
)
def test_missing_samples_are_not_counted_on_a_doubted_time_unit(
    tmp_path, ticks, rate, counted
):
    """Verify the unit `recorded_hz` rejects times no gap either."""

    from kalanos.api import grade  # local: keeps the adapter tests import-light

    path = tmp_path / "ticks.hdf5"
    lost = np.delete(ticks, np.arange(100, 110))
    _write_demos(path, lost, rate=rate, dtype=ticks.dtype.type)

    report = grade(path)

    findings = [f for f in report.findings if f.metric_id == "timing.sample_gaps"]
    metrics = report.episodes[0].streams[0].metrics
    assert len(findings) == (2 if counted else 0)
    if counted:
        assert metrics["sample_gaps"].evidence["missing_samples"] == 10
    else:
        assert metrics["sample_gaps"].status == "not_applicable"
        reason = metrics["sample_gaps"].evidence["reason"]
        assert reason == metrics["recorded_hz"].evidence["reason"]


def test_a_clean_step_index_raises_no_timing_finding(tmp_path):
    from kalanos.api import grade  # local: keeps the adapter tests import-light

    path = tmp_path / "index.hdf5"
    _write_demos(path, np.arange(400), rate=20, dtype=np.int64)

    assert [f for f in grade(path).findings if f.family == "timing"] == []
