"""Verifies task instructions end to end: how adapters read them, the dataset
rule that decides whether they apply, and the `task_instruction_missing` and
`task_instruction_generic` metrics.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import json
import shutil
from pathlib import Path

# External
import h5py
import numpy as np
import polars as pl
import pytest
from upath import UPath

# Internal
from kalanos.analysis.adapters.hdf5 import Hdf5Adapter
from kalanos.analysis.adapters.lerobot.v2 import LeRobotV2Adapter
from kalanos.analysis.adapters.lerobot.v3 import LeRobotV3Adapter
from kalanos.analysis.inference.tasks import (
    as_task_list,
    dataset_tasks,
    non_text_tasks,
)
from kalanos.analysis.metrics.annotation import (
    task_instruction_generic,
    task_instruction_missing,
)
from kalanos.analysis.models.coverage import Availability
from kalanos.analysis.models.domain import Episode
from kalanos.analysis.models.eligibility import Consequence, EligibilityStatus
from kalanos.analysis.models.metrics import EpisodeContext, MetricStatus
from kalanos.analysis.reporting.render import render_html
from kalanos.assets.policy import load_policy


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

_FIXTURES = Path(__file__).parent / "fixtures"

_PARTLY_ANNOTATED = [None, None, "open the drawer", "close the drawer"]


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _flag(tasks):
    """Run the metric on an episode carrying `tasks`."""

    return task_instruction_missing(
        EpisodeContext(episode=Episode(id="e", tasks=tasks))
    )


def _generic(tasks):
    """Run the generic-instruction metric on an episode carrying `tasks`."""

    return task_instruction_generic(
        EpisodeContext(episode=Episode(id="e", tasks=tasks))
    )


def _write_hdf5(path, tasks):
    """Write one demo group per entry of `tasks`, setting its `task` attr if given."""

    with h5py.File(str(path), "w") as store:
        data = store.create_group("data")
        for index, task in enumerate(tasks):
            group = data.create_group(f"demo_{index}")
            group.create_dataset("actions", data=np.zeros((5, 2)))
            if task is not None:
                group.attrs["task"] = task


def _grade_hdf5(tmp_path, tasks, **kwargs):
    """Grade an HDF5 file with one demo group per entry of `tasks`."""

    from kalanos.api import grade  # local: keeps these tests import-light

    path = tmp_path / "demos.hdf5"
    _write_hdf5(path, tasks)
    return grade(path, **kwargs)


def _instruction_warnings(report):
    """The report's `task_instruction_missing` dataset warnings."""

    return [w for w in report.dataset_warnings if w.code == "task_instruction_missing"]


def _label_warnings(report):
    """The report's `task_label_not_assessed` dataset warnings."""

    return [w for w in report.dataset_warnings if w.code == "task_label_not_assessed"]


def _missing_and_present(report):
    """The ids of episodes flagged as missing an instruction, and of the rest."""

    flags = {e.id: e.metrics["task_instruction_missing"].value for e in report.episodes}
    missing = sorted(i for i, flag in flags.items() if flag == 1.0)
    present = sorted(i for i, flag in flags.items() if flag == 0.0)
    return missing, present


def _not_text_warning(report):
    """The report's one `task_not_text` dataset warning."""

    [warning] = [w for w in report.dataset_warnings if w.code == "task_not_text"]
    return warning


def _assert_numeric_tasks_are_not_instructions(root):
    """Grade `root`, whose 2 episodes store the task `0`, and check what it reports."""

    from kalanos.api import grade  # local: keeps these tests import-light

    report = grade(UPath(root))

    assert len(report.episodes) == 2
    assert _not_text_warning(report).message.endswith(
        "2 episodes store a task as a non-text value, such as 0; "
        "it was not read as an instruction."
    )
    for episode in report.episodes:
        assert episode.tasks is None
        generic = episode.metrics.get("task_instruction_generic")
        assert generic is None or generic.availability is not Availability.COMPUTED


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


def test_an_episode_with_an_instruction_is_not_flagged():
    """One non-blank instruction is enough."""

    result = _flag(["pick up the red cube"])

    assert result.status == MetricStatus.REPORT_ONLY
    assert result.value == 0.0
    assert result.unit == "flag"


@pytest.mark.parametrize("tasks", [[], [""], ["   "], ["", "\t\n"]])
def test_no_or_blank_instructions_are_flagged(tasks):
    """No instruction, or only empty or whitespace ones, counts as missing."""

    result = _flag(tasks)

    assert result.value == 1.0
    assert result.evidence == {"n_tasks": len(tasks), "n_blank": len(tasks)}


def test_a_dataset_without_instructions_is_not_applicable():
    """`None` means the dataset never carried instructions: nothing is missing."""

    result = _flag(None)

    assert result.status == MetricStatus.NOT_APPLICABLE
    assert "no task instruction for any episode" in result.evidence["reason"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, []),
        ("stack the cups", ["stack the cups"]),
        (b"stack the cups", ["stack the cups"]),
        (["a", "b"], ["a", "b"]),
        (np.array([b"a", b"b"]), ["a", "b"]),
        ([], []),
    ],
)
def test_stored_instructions_normalise_to_strings(raw, expected):
    """Strings, bytes and lists or arrays of either all become a list of str."""

    assert as_task_list(raw) == expected


@pytest.mark.parametrize(
    ("raw", "text", "non_text"),
    [
        ([0], [], ["0"]),
        (["a", 1], ["a"], ["1"]),
        (b"x", ["x"], []),
        (np.array(["a"]), ["a"], []),
        (np.int64(3), [], ["3"]),
        (np.array("stack the cups"), ["stack the cups"], []),
    ],
)
def test_as_task_list_keeps_text_only(raw, text, non_text):
    """A value that is not text is left out of the instructions and listed apart."""

    assert as_task_list(raw) == text
    assert non_text_tasks(raw) == non_text


def test_a_lerobot_v2_numeric_task_is_not_an_instruction(tmp_path):
    """A v2 episode whose `tasks` is `[0]` has no instruction and raises a warning."""

    root = tmp_path / "v2"
    shutil.copytree(_FIXTURES / "lerobot_v2_1_tiny", root)
    path = root / "meta" / "episodes.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines() if line]
    for record in records:
        record["tasks"] = [0]
    path.write_text("".join(json.dumps(record) + "\n" for record in records))

    episodes = list(LeRobotV2Adapter().episodes(UPath(root)))

    assert [(e.tasks, e.non_text_tasks) for e in episodes] == [(None, ["0"])] * 2
    _assert_numeric_tasks_are_not_instructions(root)


def test_a_lerobot_v3_numeric_task_is_not_an_instruction(tmp_path):
    """A v3 episode whose `tasks` column holds `[0]` has no instruction."""

    root = tmp_path / "v3"
    shutil.copytree(_FIXTURES / "lerobot_v3_tiny", root)
    [meta] = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    frame = pl.read_parquet(meta)
    frame.with_columns(
        pl.Series("tasks", [[0]] * frame.height, dtype=pl.List(pl.Int64))
    ).write_parquet(meta)

    episodes = list(LeRobotV3Adapter().episodes(UPath(root)))

    assert [(e.tasks, e.non_text_tasks) for e in episodes] == [(None, ["0"])] * 2
    _assert_numeric_tasks_are_not_instructions(root)


def test_hdf5_lists_an_integer_task_attribute_apart(tmp_path):
    """An integer `task` attribute is not an instruction; the text ones still are."""

    path = tmp_path / "demos.hdf5"
    _write_hdf5(path, ["open the drawer", 7])

    episodes = list(Hdf5Adapter().episodes(UPath(path)))

    assert [(e.tasks, e.non_text_tasks) for e in episodes] == [
        (["open the drawer"], []),
        ([], ["7"]),
    ]


def test_the_dataset_rule_keeps_instructions_only_when_some_are_non_blank():
    """A dataset with at least one real instruction keeps every episode's list."""

    assert dataset_tasks({0: ["go"], 1: []}) == {0: ["go"], 1: []}
    assert dataset_tasks({0: [], 1: ["  "]}) is None
    assert dataset_tasks({}) is None


@pytest.mark.parametrize(
    ("fixture", "adapter"),
    [
        ("lerobot_v2_0_tiny", LeRobotV2Adapter),
        ("lerobot_v2_1_tiny", LeRobotV2Adapter),
        ("lerobot_v3_tiny", LeRobotV3Adapter),
    ],
)
def test_lerobot_fixtures_carry_their_instructions(fixture, adapter):
    """Every LeRobot fixture reads its per-episode task list."""

    episodes = list(adapter().episodes(UPath(_FIXTURES / fixture)))

    assert [episode.tasks for episode in episodes] == [["pick up the cube"]] * 2


def test_a_lerobot_v2_episode_with_an_empty_task_list_reads_as_empty(tmp_path):
    """One episode losing its instruction becomes `[]`, the rest keep theirs."""

    root = tmp_path / "v2"
    shutil.copytree(_FIXTURES / "lerobot_v2_1_tiny", root)
    path = root / "meta" / "episodes.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines() if line]
    records[1]["tasks"] = []
    path.write_text("".join(json.dumps(record) + "\n" for record in records))

    episodes = list(LeRobotV2Adapter().episodes(UPath(root)))

    assert [episode.tasks for episode in episodes] == [["pick up the cube"], []]


def test_a_lerobot_v3_dataset_with_no_instructions_reads_as_none(tmp_path):
    """Blanking every episode's tasks makes the check not apply, not flag all."""

    root = tmp_path / "v3"
    shutil.copytree(_FIXTURES / "lerobot_v3_tiny", root)
    [meta] = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    frame = pl.read_parquet(meta)
    frame.with_columns(
        pl.Series("tasks", [[""]] * frame.height, dtype=pl.List(pl.String))
    ).write_parquet(meta)

    episodes = list(LeRobotV3Adapter().episodes(UPath(root)))

    assert [episode.tasks for episode in episodes] == [None, None]


def test_hdf5_reads_the_task_attribute_and_flags_the_gap(tmp_path):
    """An episode group without the attribute reads as `[]` when others have one."""

    path = tmp_path / "demos.hdf5"
    _write_hdf5(path, ["open the drawer", None, "close the drawer"])

    episodes = list(Hdf5Adapter().episodes(UPath(path)))

    assert [episode.tasks for episode in episodes] == [
        ["open the drawer"],
        [],
        ["close the drawer"],
    ]


def test_hdf5_without_any_task_attribute_reads_as_none(tmp_path):
    """No group carries an instruction: the dataset is not language-annotated."""

    path = tmp_path / "plain.hdf5"
    _write_hdf5(path, [None, None])

    assert [e.tasks for e in Hdf5Adapter().episodes(UPath(path))] == [None, None]


def test_sampling_still_judges_the_whole_dataset(tmp_path):
    """Grading one episode must not decide the rule from that episode alone.

    Only the second group has an instruction; sampling the first alone must
    still report it missing (`[]`), not declare the dataset un-annotated.
    """

    path = tmp_path / "sampled.hdf5"
    _write_hdf5(path, [None, "wipe the table"])

    [first] = list(Hdf5Adapter().episodes(UPath(path), sample=1))

    assert first.tasks == []


def test_the_report_carries_each_episodes_instructions(tmp_path):
    """The graded report shows what each episode was told, and the flag."""

    from kalanos.api import grade  # local: keeps these tests import-light

    path = tmp_path / "graded.hdf5"
    _write_hdf5(path, ["open the drawer", None])

    report = grade(path)

    by_id = {episode.id: episode for episode in report.episodes}
    tasks = [e.tasks for e in by_id.values() if e.tasks is not None]
    assert sorted(tasks, key=len) == [[], ["open the drawer"]]
    flags = [e.metrics["task_instruction_missing"].value for e in by_id.values()]
    assert sorted(flag for flag in flags if flag is not None) == [0.0, 1.0]
    assert report.score.score is not None


def test_missing_instructions_are_coverage_only_by_default(tmp_path):
    """The default policy measures the gap, and grades, finds and blocks nothing."""

    report = _grade_hdf5(tmp_path, _PARTLY_ANNOTATED)

    missing, present = _missing_and_present(report)
    assert len(missing) == 2
    assert len(present) == 2
    for episode in report.episodes:
        result = episode.metrics["task_instruction_missing"]
        assert result.status is MetricStatus.REPORT_ONLY
        assert result.evidence["ungraded_reason"] == "report_only by policy design"
    assert not any(
        f.metric_id == "annotation.task_instruction_missing" for f in report.findings
    )
    for episode in report.episodes:
        assert episode.eligibility is not None
        assert not any(
            "task_instruction_missing" in reason.id
            or "task_instruction_missing" in reason.detail
            for reason in episode.eligibility.reasons
        )
    assert not any("task_instruction_missing" in key for key in report.score.metrics)
    assert report.coverage is not None
    [row] = [
        r
        for r in report.coverage.metrics
        if r.key == "annotation.task_instruction_missing"
    ]
    assert (row.computed, row.eligible) == (4, 4)


def test_missing_instructions_raise_one_deterministic_warning(tmp_path):
    """The warning counts the gap against the episodes checked and names them."""

    report = _grade_hdf5(tmp_path, _PARTLY_ANNOTATED)
    again = _grade_hdf5(tmp_path, _PARTLY_ANNOTATED)

    missing, present = _missing_and_present(report)
    [warning] = _instruction_warnings(report)
    assert warning.message.startswith(
        "2 of 4 episodes checked carry no task instruction"
    )
    assert warning.message.endswith(f": {missing[0]}, {missing[1]}")
    assert not any(episode_id in warning.message for episode_id in present)
    assert [w.message for w in _instruction_warnings(again)] == [warning.message]


def test_complete_instructions_raise_no_warning(tmp_path):
    """Every episode carries one: nothing is missing, so no warning and no finding."""

    report = _grade_hdf5(tmp_path, ["a", "b", "c"])

    assert {e.metrics["task_instruction_missing"].value for e in report.episodes} == {
        0.0
    }
    assert _instruction_warnings(report) == []
    assert not any(
        f.metric_id == "annotation.task_instruction_missing" for f in report.findings
    )


def test_a_dataset_without_instructions_raises_no_warning(tmp_path):
    """A dataset never annotated with language is not missing anything."""

    report = _grade_hdf5(tmp_path, [None, None])

    for episode in report.episodes:
        status = episode.metrics["task_instruction_missing"].status
        assert status is MetricStatus.NOT_APPLICABLE
    assert _instruction_warnings(report) == []


def test_a_grading_policy_blocks_exactly_the_measured_episodes(tmp_path):
    """Under language_conditioned, findings match the measurement; no warning."""

    report = _grade_hdf5(
        tmp_path, _PARTLY_ANNOTATED, policy=load_policy(Path("language_conditioned"))
    )

    missing, present = _missing_and_present(report)
    findings = [
        f
        for f in report.findings
        if f.metric_id == "annotation.task_instruction_missing"
    ]
    assert sorted(f.episode_id for f in findings) == missing
    assert len(missing) == 2
    by_id = {e.id: e for e in report.episodes}
    for finding in findings:
        assert finding.consequence is Consequence.BLOCK
        assert (
            finding.value
            == by_id[finding.episode_id].metrics["task_instruction_missing"].value
        )
    assert not any(f.episode_id in present for f in findings)
    assert _instruction_warnings(report) == []


def test_unknown_episodes_keep_the_measurement_and_the_warning(tmp_path):
    """An unsatisfiable scope leaves every episode unknown, the gap still reported."""

    default = _grade_hdf5(tmp_path, _PARTLY_ANNOTATED)
    report = _grade_hdf5(
        tmp_path, _PARTLY_ANNOTATED, bundle=Path("vision-imitation-v1")
    )

    for episode in report.episodes:
        assert episode.eligibility is not None
        assert episode.eligibility.status is EligibilityStatus.UNKNOWN
    assert _missing_and_present(report) == _missing_and_present(default)
    assert [w.message for w in _instruction_warnings(report)] == [
        w.message for w in _instruction_warnings(default)
    ]


def test_the_warning_names_ten_episodes_and_counts_the_rest(tmp_path):
    """Past ten missing episodes, the warning counts the rest instead of naming them."""

    report = _grade_hdf5(tmp_path, [None] * 12 + ["wipe the table"])

    missing, _present = _missing_and_present(report)
    [warning] = _instruction_warnings(report)
    assert warning.message.startswith("12 of 13 episodes checked")
    assert warning.message.endswith(f": {', '.join(missing[:10])}, and 2 more")
    assert not any(episode_id in warning.message for episode_id in missing[10:])


def test_instructions_raise_a_not_assessed_warning(tmp_path):
    """Labelled episodes get one warning that counts them against every graded one."""

    report = _grade_hdf5(tmp_path, _PARTLY_ANNOTATED)

    [warning] = _label_warnings(report)
    assert warning.message.startswith("Task-label correctness not assessed")
    assert "2 of 4 episodes" in warning.message


def test_the_not_assessed_warning_changes_no_verdict(tmp_path):
    """The warning is descriptive: every labelled episode stays eligible, unflagged."""

    report = _grade_hdf5(tmp_path, ["a", "b", "c"])

    assert len(_label_warnings(report)) == 1
    for episode in report.episodes:
        assert episode.eligibility is not None
        assert episode.eligibility.status is EligibilityStatus.PASS
    assert report.findings == []


@pytest.mark.parametrize("tasks", [[None, None], ["", " "]])
def test_no_instructions_raise_no_not_assessed_warning(tmp_path, tasks):
    """Without a non-blank instruction there is no label to assess."""

    report = _grade_hdf5(tmp_path, tasks)

    assert _label_warnings(report) == []


def test_generic_instruction_flags_hold():
    """A one-word instruction such as `Hold` tells a policy too little."""

    result = _generic(["Hold"])

    assert result.value == 1.0
    assert result.unit == "flag"
    assert result.status == MetricStatus.REPORT_ONLY
    assert result.evidence["generic"] == [{"instruction": "Hold", "rule": "one_word"}]
    assert "window_s" not in result.evidence


def test_specific_instruction_is_not_generic():
    """An instruction naming an action and an object is not flagged."""

    result = _generic(["Pick up the red cube"])

    assert result.value == 0.0
    assert result.evidence["generic"] == []


@pytest.mark.parametrize(
    ("task", "rule"),
    [
        ("  Do the   task. ", "placeholder"),
        ("Do the task .", "placeholder"),
        ("...", "placeholder"),
        ("N/A", "placeholder"),
        ("none", "placeholder"),
        ("pick.", "one_word"),
        ("Fold towel", None),
        ("Open the drawer", None),
    ],
)
def test_generic_rule(task, rule):
    """Placeholders match after normalising; one word is generic, two are not."""

    result = _generic([task])

    if rule is None:
        assert result.value == 0.0
        assert result.evidence["generic"] == []
    else:
        assert result.value == 1.0
        assert result.evidence["generic"] == [{"instruction": task, "rule": rule}]


def test_any_generic_instruction_flags_the_episode():
    """One generic instruction among several flags the episode and is listed alone."""

    result = _generic(["Pick up the red cube", "Hold"])

    assert result.value == 1.0
    assert result.evidence["n_tasks"] == 2
    assert result.evidence["generic"] == [{"instruction": "Hold", "rule": "one_word"}]


@pytest.mark.parametrize("tasks", [None, [], ["", "   "]])
def test_generic_unavailable_never_zero(tasks):
    """With no non-blank instruction there is nothing to judge, so no value."""

    result = _generic(tasks)

    assert result.value is None
    assert result.availability is Availability.UNAVAILABLE
    assert result.evidence["reason"]


def test_generic_instruction_report_only_end_to_end(tmp_path):
    """The default grade shows the flag per episode and decides nothing on it."""

    report = _grade_hdf5(tmp_path, ["Hold", "Pick up the red cube", ""])

    by_task = {tuple(e.tasks or ()): e for e in report.episodes}
    hold = by_task[("Hold",)]
    specific = by_task[("Pick up the red cube",)]
    [blank] = [e for e in report.episodes if e not in (hold, specific)]
    assert hold.metrics["task_instruction_generic"].value == 1.0
    assert specific.metrics["task_instruction_generic"].value == 0.0
    assert blank.metrics["task_instruction_generic"].value is None
    assert blank.metrics["task_instruction_missing"].value == 1.0

    assert not any(
        f.metric_id == "annotation.task_instruction_generic" for f in report.findings
    )
    assert not any("task_instruction_generic" in key for key in report.score.metrics)
    for episode in report.episodes:
        assert episode.eligibility is not None
        assert not any(
            "task_instruction_generic" in reason.id
            or "task_instruction_generic" in reason.detail
            for reason in episode.eligibility.reasons
        )

    dumped = {e["id"]: e for e in report.model_dump(mode="json")["episodes"]}
    for episode, value, unit in [
        (hold, 1.0, "flag"),
        (specific, 0.0, "flag"),
        (blank, None, None),
    ]:
        result = dumped[episode.id]["metrics"]["task_instruction_generic"]
        assert (result["value"], result["unit"]) == (value, unit)

    html = render_html(report)
    assert "task_instruction_generic: 1 flag" in html
    assert "task_instruction_generic: — (" in html
