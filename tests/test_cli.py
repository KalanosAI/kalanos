"""Verifies the CLI's shape and `grade`'s wiring through the whole pipeline.

`grade` is the first subcommand and not the only one. Typer collapses a
one-command app into a bare `kalanos <args>`, which would silently rename
every documented invocation the moment a second command lands, so the group
form is pinned here rather than left to a default.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import csv
import importlib.metadata
import json
import shutil
from importlib import resources
from pathlib import Path

# External
import pytest
import yaml
from typer.testing import CliRunner

# Since schema 7, `grade` exits 1 when the decision gate (default
# `--fail-on blocked,unknown`) trips; the fixture corpus has blocked episodes,
# so a rendering test accepts either completed-audit exit. Exit 2 stays an error.
# Internal
from kalanos import api
from kalanos.analysis.metrics import vision
from kalanos.analysis.models.compact_keys import TABLE_KEY, decode_keys
from kalanos.analysis.models.report import DatasetWarning, Report
from kalanos.analysis.reporting.card import render_terminal
from kalanos.analysis.reporting.families import (
    family_scores,
    format_family_score,
    format_low_episodes,
    format_lowest,
)
from kalanos.analysis.reporting.write import write_report
from kalanos.api import grade
from kalanos.cli import app

# Local
from helpers import (
    CSV_FIXTURE,
    FIXTURES_DIR,
    LEROBOT_FIXTURE,
    ScoreAttributeCollector,
    score_attr,
)


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀▀░█░█░█▀▄░█▀█░▀█▀░▀█▀░█▀█░█▀█
# ░█░░░█░█░█░█░█▀▀░░█░░█░█░█░█░█▀▄░█▀█░░█░░░█░░█░█░█░█
# ░▀▀▀░▀▀▀░▀░▀░▀░░░▀▀▀░▀▀▀░▀▀▀░▀░▀░▀░▀░░▀░░▀▀▀░▀▀▀░▀░▀


runner = CliRunner()


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _write_collision_csv(path: Path) -> None:
    """Write a CSV that resolves a time axis but that `CsvAdapter` must refuse.

    `t_ms` is a clean, regularly sampled time column, so it wins the time-axis
    score outright. The file also carries an unrelated column already named
    `time_s` — the canonical name the adapter renames the time axis to.
    `time_s` is deliberately non-monotonic here, so it cannot tie or beat
    `t_ms` on the same score and flip which column gets picked. Normalising
    `t_ms` into `time_s` would silently overwrite that column's real data,
    so `episodes` raises `AdapterRefusal` instead of reading the file; see
    `kalanos.analysis.adapters.tabular._normalise_time`.

    Parameters
    ----------
    path : Path
        Where to write the file.
    """

    rows = [["t_ms", "time_s", "val"]]
    rows += [[str(i * 10), str(100 - (i % 7)), str(i * 1.5)] for i in range(30)]
    with path.open("w", newline="") as handle:
        csv.writer(handle).writerows(rows)


def _is_plain(text: str) -> bool:
    """Whether `text` is ASCII with no terminal escape codes."""

    return text.isascii() and "\x1b[" not in text


def _default_policy_payload() -> dict:
    """The packaged default policy as a dict, to edit into a full policy."""

    text = (
        resources.files("kalanos.assets")
        .joinpath("policies", "default.yaml")
        .read_text(encoding="utf-8")
    )
    return yaml.safe_load(text)


def _half_weighted_metric_policy() -> dict:
    """A policy that leaves `integrity.flatline_pct` unweighted among weighted peers."""

    flatline = _default_policy_payload()["metrics"]["integrity.flatline_pct"]
    return {
        "extends": "default",
        "metrics": {"integrity.flatline_pct": {**flatline, "weight": None}},
    }


def _half_weighted_family_policy() -> dict:
    """A full policy that moves `flatline_pct` into a family without a family weight."""

    payload = _default_policy_payload()
    payload["metrics"]["extra.flatline_pct"] = payload["metrics"].pop(
        "integrity.flatline_pct"
    )
    return payload


def _recordings(root: Path) -> Path:
    """Lay out `run_a.csv`, `run_b.csv` and `day1/x_a.csv` under `root`."""

    for name in ("run_a.csv", "run_b.csv", "day1/x_a.csv"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(CSV_FIXTURE.read_bytes())
    return root


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


def test_help_lists_grade_as_a_subcommand():
    """Verify `kalanos --help` presents a command group containing grade."""

    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "COMMAND [ARGS]" in result.output
    assert "grade" in result.output


def test_version_flag_prints_the_installed_version_and_exits_zero():
    """Verify `kalanos --version` prints the version and runs no subcommand."""

    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.output.strip() == f"kalanos {importlib.metadata.version('kalanos')}"


def test_grade_is_invoked_as_a_subcommand_not_as_the_bare_command():
    """Verify `kalanos <path>` is not accepted: the path belongs after `grade`."""

    result = runner.invoke(app, [str(CSV_FIXTURE)])

    assert result.exit_code != 0


def test_grade_refuses_a_path_that_does_not_exist():
    """Verify a nonexistent path is rejected before any analysis is attempted."""

    result = runner.invoke(app, ["grade", "/nonexistent/recording.csv"])

    assert result.exit_code != 0
    assert result.stdout == ""
    assert result.stderr != ""


def test_grade_a_file_prints_a_card_and_exits_zero():
    """Verify grading a single file runs the whole pipeline and reports it."""

    result = runner.invoke(app, ["grade", str(CSV_FIXTURE)])

    assert result.exit_code in (0, 1)
    assert "Assessment" in result.stdout


def test_grade_a_folder_prints_a_card_and_exits_zero():
    """Verify grading a folder goes through the same code path as a single file."""

    result = runner.invoke(app, ["grade", str(FIXTURES_DIR)])

    assert result.exit_code in (0, 1)
    assert "Assessment" in result.stdout
    # README.md and the fixtures with no CSV pathology are real, explained
    # refusals — the card names each one rather than dropping it silently.
    assert "Not analysed" in result.stdout


def test_grade_refuses_a_folder_with_nothing_to_grade(tmp_path):
    """Verify an empty folder is refused rather than reported as a clean run.

    A folder where every file was skipped with a reason is still a real
    report; an empty folder has no reason to give, so it is unusable input
    instead.
    """

    result = runner.invoke(app, ["grade", str(tmp_path)])

    assert result.exit_code != 0
    assert result.stdout == ""
    assert "nothing to grade" in result.stderr


def test_json_flag_prints_the_model_with_no_card():
    """Verify --json opts out of the card and onto the parseable Report."""

    result = runner.invoke(app, ["grade", str(CSV_FIXTURE), "--json"])

    assert result.exit_code in (0, 1)
    assert "Assessment" not in result.stdout
    assert len(result.stdout.splitlines()) == 1
    report = Report.model_validate_json(result.stdout)
    assert report.episodes


def test_grade_prints_plain_ascii_when_stdout_is_not_a_terminal():
    """CliRunner is not a TTY, so the default card is plain."""

    assert _is_plain(runner.invoke(app, ["grade", str(CSV_FIXTURE)]).stdout)


def test_grade_color_styles_the_card_even_when_piped():
    """--color forces the styled card onto a non-terminal stdout."""

    result = runner.invoke(app, ["grade", str(CSV_FIXTURE), "--color"])

    assert "\x1b[" in result.stdout


def test_grade_card_points_at_the_written_report(tmp_path):
    """--report adds a Report row naming where the file went."""

    destination = tmp_path / "r.json"

    result = runner.invoke(
        app, ["grade", str(CSV_FIXTURE), "--report", str(destination)]
    )

    assert any(
        line.startswith("  Report") and str(destination) in line
        for line in result.stdout.splitlines()
    )


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], (10, False)),
        (["--vision-samples", "3"], (3, False)),
        (["--full-frame-scan"], (10, True)),
    ],
    ids=["defaults", "vision_samples", "full_frame_scan"],
)
def test_frame_flags_reach_every_camera_stream(monkeypatch, flags, expected):
    """Verify --vision-samples and --full-frame-scan reach the vision metrics' read."""

    seen = []
    layout = vision._layout

    def recording(ctx, full_frame_scan):
        seen.append((ctx.vision_samples, ctx.full_frame_scan))
        return layout(ctx, full_frame_scan)

    monkeypatch.setattr(vision, "_layout", recording)
    vision.clear_cache()

    result = runner.invoke(app, ["grade", str(LEROBOT_FIXTURE), "--json", *flags])

    assert result.exit_code == 0
    assert seen
    assert set(seen) == {expected}


def test_the_summary_ratio_flag_reaches_every_camera_stream(monkeypatch):
    """Verify --vision-summary-ratio reaches the vision metrics' read."""

    seen = []
    summary = vision._summary_positions

    def recording(ctx, sampled, evidence):
        seen.append(ctx.vision.summary_ratio)
        return summary(ctx, sampled, evidence)

    monkeypatch.setattr(vision, "_summary_positions", recording)
    vision.clear_cache()

    result = runner.invoke(
        app,
        ["grade", str(LEROBOT_FIXTURE), "--json", "--vision-summary-ratio", "0.5"],
    )

    assert result.exit_code == 0
    assert set(seen) == {0.5}


def test_a_summary_ratio_of_zero_is_refused(monkeypatch):
    """Verify --vision-summary-ratio 0 exits with a usage error before grading."""

    graded = []
    monkeypatch.setattr(api, "_grade", lambda *args, **kwargs: graded.append(1))

    result = runner.invoke(
        app, ["grade", str(LEROBOT_FIXTURE), "--vision-summary-ratio", "0"]
    )

    assert result.exit_code == 2
    assert not graded


def test_report_json_writes_a_file_that_parses_back_into_the_model(tmp_path):
    """Verify --report x.json writes the same model render_json produces."""

    destination = tmp_path / "report.json"

    result = runner.invoke(
        app, ["grade", str(CSV_FIXTURE), "--report", str(destination)]
    )

    assert result.exit_code in (0, 1)
    assert "\n" not in destination.read_text()
    report = Report.model_validate_json(destination.read_text())
    assert report.episodes
    assert runner.invoke(app, ["inspect", str(destination)]).exit_code == 0


def test_report_json_is_full_without_compact(tmp_path):
    """Verify --report x.json alone writes the full format, without a key table."""

    destination = tmp_path / "report.json"

    runner.invoke(app, ["grade", str(CSV_FIXTURE), "--report", str(destination)])

    assert TABLE_KEY not in json.loads(destination.read_text())


def test_report_compact_writes_only_the_compact_file(tmp_path):
    """Verify --compact writes the --report path as compact JSON, and nothing else."""

    destination = tmp_path / "report.json"

    result = runner.invoke(
        app, ["grade", str(CSV_FIXTURE), "--report", str(destination), "--compact"]
    )

    assert result.exit_code in (0, 1), result.stderr
    assert destination.read_text().startswith('{"_compact":')
    assert list(tmp_path.iterdir()) == [destination]


def test_full_and_compact_reports_coexist_and_read_alike(tmp_path):
    """Verify two runs leave both files, and inspect and compare read them alike."""

    full = tmp_path / "full.json"
    compact = tmp_path / "compact.json"

    # Hashing the source makes the two runs comparable.
    grade_args = ["grade", str(CSV_FIXTURE), "--hash-source", "--report"]
    runner.invoke(app, [*grade_args, str(full)])
    runner.invoke(app, [*grade_args, str(compact), "--compact"])

    assert TABLE_KEY not in json.loads(full.read_text())
    assert next(iter(json.loads(compact.read_text()))) == TABLE_KEY
    inspected = [runner.invoke(app, ["inspect", str(p)]) for p in (full, compact)]
    assert inspected[0].exit_code == inspected[1].exit_code == 0
    assert inspected[0].stdout == inspected[1].stdout
    compared = [
        runner.invoke(app, ["compare", str(full), str(p)]) for p in (full, compact)
    ]
    assert compared[0].exit_code == compared[1].exit_code == 0
    assert compared[0].stdout == compared[1].stdout
    assert json.loads(compared[1].stdout)["metric_changes"] == []


@pytest.mark.parametrize(
    ("flags", "reason"),
    [
        (["--report", "report.yaml"], "--report must end in .json"),
        ([], "--compact needs --report FILE.json, --json or --publish"),
    ],
    ids=["yaml", "alone"],
)
def test_compact_refuses_output_it_cannot_apply_to(monkeypatch, flags, reason):
    """Verify --compact without a JSON output exits 2 before grading."""

    def fail(*args, **kwargs):
        pytest.fail("grade ran")

    monkeypatch.setattr(api, "grade", fail)

    result = runner.invoke(app, ["grade", str(CSV_FIXTURE), "--compact", *flags])

    assert result.exit_code == 2
    assert reason in result.stderr


def test_json_compact_prints_the_compact_model():
    """Verify --json --compact prints one compact document that decodes to the model."""

    result = runner.invoke(app, ["grade", str(CSV_FIXTURE), "--json", "--compact"])

    assert result.exit_code in (0, 1), result.stderr
    assert result.stdout.startswith('{"_compact":')
    report = Report.model_validate(decode_keys(json.loads(result.stdout)))
    assert report.episodes


def test_report_yaml_writes_a_file_that_parses_back_into_the_model(tmp_path):
    """Verify --report x.yaml writes a file that parses back into the model."""

    destination = tmp_path / "report.yaml"

    result = runner.invoke(
        app, ["grade", str(CSV_FIXTURE), "--report", str(destination)]
    )

    assert result.exit_code in (0, 1)
    report = Report.model_validate(yaml.safe_load(destination.read_text()))
    assert report.episodes


def test_report_html_writes_a_rendered_page(tmp_path):
    """Verify --report x.html writes a page carrying the report's own path."""

    destination = tmp_path / "report.html"

    result = runner.invoke(
        app, ["grade", str(CSV_FIXTURE), "--report", str(destination)]
    )

    assert result.exit_code in (0, 1)
    html = destination.read_text()
    assert str(CSV_FIXTURE) in html


def test_html_and_json_reports_carry_the_same_scores(tmp_path):
    """Verify the HTML and JSON renders of one run agree, node for node.

    'HTML is a read-only view of the model and can never disagree with the
    score' is the acceptance criterion. `--json` and `--report` are
    independent flags, so one invocation produces both outputs from the
    same `Report` object — this walks both and checks every level rather
    than inspecting one file by eye.
    """

    html_path = tmp_path / "report.html"

    result = runner.invoke(
        app,
        ["grade", str(FIXTURES_DIR), "--json", "--report", str(html_path)],
    )

    assert result.exit_code in (0, 1)
    report = Report.model_validate_json(result.stdout)
    collector = ScoreAttributeCollector()
    collector.feed(html_path.read_text())

    expected = [("dataset", str(report.root), score_attr(report.score))]
    for family, _, score in family_scores(report.score.families):
        expected.append(("family", family, repr(score)))
    for episode in report.episodes:
        expected.append(("episode", episode.id, score_attr(episode.score)))
        for stream in episode.streams:
            expected.append(("stream", stream.taxonomy_type, score_attr(stream.score)))
            for graded in stream.channels:
                expected.append(
                    ("channel", graded.channel.name, score_attr(graded.score))
                )

    assert collector.rows == expected


@pytest.mark.parametrize(
    ("source", "bundle"),
    [(LEROBOT_FIXTURE, Path("vision-imitation-v1")), (FIXTURES_DIR, None)],
    ids=["lerobot", "corpus"],
)
def test_card_html_and_inspect_show_the_same_family_scores(tmp_path, source, bundle):
    """Verify the card, the HTML report and `inspect` show one run's families alike.

    The corpus has one episode scoring integrity below 70, so its tail is not
    trivially zero on every surface.
    """

    report = grade(source, bundle=bundle)
    json_path = tmp_path / "report.json"
    html_path = tmp_path / "report.html"
    write_report(report, json_path)
    write_report(report, html_path)

    inspected = runner.invoke(app, ["inspect", str(json_path)])

    assert inspected.exit_code == 0
    scores = family_scores(report.score.families)
    assert scores
    card = render_terminal(report, width=300).splitlines()
    html = html_path.read_text()
    collector = ScoreAttributeCollector()
    collector.feed(html)
    for family, label, score in scores:
        shown = format_family_score(score)
        assert any(line.split()[:2] == [label, shown] for line in card)
        assert ("family", family, repr(score)) in collector.rows
        assert f'<td>{label}</td><td class="mono">{shown}</td>' in html
        assert f"{label} {shown}" in inspected.stdout
        tail = report.score.family_tails[family]
        below, lowest = format_low_episodes(tail), format_lowest(tail)
        card_line = next(line for line in card if line.split()[:1] == [label])
        assert below in card_line and lowest in card_line
        assert (
            f'data-name="{family}" data-score="{score!r}" '
            f'data-below="{tail.n_below}" data-lowest="{tail.lowest!r}"'
        ) in html
        assert f"{below} below 70, lowest {lowest}" in inspected.stdout


def test_inspect_prints_the_card_flagged_rows_and_an_episode_worst(tmp_path):
    """Verify `inspect` lists the card's flagged metrics, and an episode's worst."""

    report = grade(LEROBOT_FIXTURE, bundle=Path("vision-imitation-v1"))
    json_path = tmp_path / "report.json"
    write_report(report, json_path)
    episode_id = report.episodes[0].id

    dataset = runner.invoke(app, ["inspect", str(json_path)])
    one = runner.invoke(app, ["inspect", str(json_path), "--episode", episode_id])

    assert dataset.exit_code == 0 and one.exit_code == 0
    flagged = [
        line for line in dataset.stdout.splitlines() if line.startswith("flagged ")
    ]
    assert flagged
    assert all(line.endswith("1 of 1 stream · 2 episodes") for line in flagged)
    card = _card_rows(render_terminal(report, width=300))
    labels = [line.removeprefix("flagged ").split(" 1 of")[0] for line in flagged]
    assert labels[: len(card)] == card
    episode_flagged = [
        line for line in one.stdout.splitlines() if line.startswith("flagged ")
    ]
    assert episode_flagged
    assert all("· worst " in line for line in episode_flagged)


def test_inspect_prints_dataset_warnings(tmp_path):
    """Verify `inspect` prints a dataset warning once in the dataset view,
    and not in one episode's view."""

    message = "5 of 5 episodes have a near-identical partner."
    report = grade(CSV_FIXTURE).model_copy(
        update={
            "dataset_warnings": [
                DatasetWarning(code="near_duplicates_saturated", message=message)
            ]
        }
    )
    json_path = tmp_path / "report.json"
    write_report(report, json_path)

    dataset = runner.invoke(app, ["inspect", str(json_path)])
    one = runner.invoke(
        app, ["inspect", str(json_path), "--episode", report.episodes[0].id]
    )

    assert dataset.exit_code == 0 and one.exit_code == 0
    assert dataset.stdout.splitlines().count(f"warning {message}") == 1
    assert message not in one.stdout


def _card_rows(text: str) -> list[str]:
    """The metric labels the card's Flagged channels section lists, in order."""

    lines = text.splitlines()
    start = lines.index("Flagged channels") + 1
    end = next(i for i in range(start, len(lines)) if not lines[i])
    rows = [line.strip() for line in lines[start:end]]
    return [row.split("  ")[0] for row in rows if not row.startswith("+")]


def test_report_with_an_unsupported_suffix_exits_nonzero_and_writes_nothing(
    tmp_path,
):
    """Verify a bad --report suffix fails before stdout carries anything.

    The reason belongs on stderr and stdout must stay empty — a partial
    card ahead of a write failure would be worse than no output at all.
    """

    destination = tmp_path / "report.txt"

    result = runner.invoke(
        app, ["grade", str(CSV_FIXTURE), "--report", str(destination)]
    )

    assert result.exit_code != 0
    assert result.stdout == ""
    assert "report.txt" in result.stderr
    assert not destination.exists()


def test_report_to_an_unwritable_path_exits_nonzero_with_the_os_error_on_stderr(
    tmp_path,
):
    """Verify a filesystem failure on --report fails as cleanly as a bad suffix.

    `write_report` ends in `Path.write_text`, so a missing parent directory
    raises `OSError` rather than `write_report`'s own `ValueError` — that
    has to fail the same way, not surface as an unhandled traceback.
    """

    destination = tmp_path / "does-not-exist" / "report.json"

    result = runner.invoke(
        app, ["grade", str(CSV_FIXTURE), "--report", str(destination)]
    )

    assert result.exit_code != 0
    assert result.stdout == ""
    assert result.stderr != ""


def test_a_source_loading_refuses_is_unresolved_rather_than_aborting_the_run(
    tmp_path,
):
    """Verify one pathological file does not stop the rest of a folder from grading.

    The adapter raises `AdapterRefusal` on a schema it resolved but still
    can't carry forward — see `_write_collision_csv`. The pipeline catches
    that per source, so a folder with one such file still grades everything
    else in it.
    """

    good = tmp_path / "arm_multi_device.csv"
    good.write_bytes(CSV_FIXTURE.read_bytes())
    _write_collision_csv(tmp_path / "collides.csv")

    result = runner.invoke(app, ["grade", str(tmp_path), "--json"])

    assert result.exit_code in (0, 1)
    report = Report.model_validate_json(result.stdout)
    analysed = [
        path.name for episode in report.episodes for path in episode.source_paths
    ]
    assert analysed == ["arm_multi_device.csv"]
    assert len(report.unresolved) == 1
    assert report.unresolved[0].path.name == "collides.csv"
    assert "time_s" in report.unresolved[0].reason


def test_a_source_that_fails_to_parse_is_unresolved_rather_than_aborting_the_run(
    tmp_path,
):
    """Verify a file polars itself refuses to read does not stop the run either.

    `CsvAdapter.parse` reads the file with polars before there is a schema
    to raise anything else against, so a malformed CSV — a ragged row
    count, here — surfaces as `polars.exceptions.ComputeError`, which
    `TabularAdapter.episodes` folds into `AdapterRefusal` the same way it
    does `_write_collision_csv`'s case. That must be caught, or the whole
    folder aborts on the one file polars itself cannot parse.
    """

    good = tmp_path / "arm_multi_device.csv"
    good.write_bytes(CSV_FIXTURE.read_bytes())
    (tmp_path / "ragged.csv").write_text("a,b,c\n1,2,3\n4,5,6,7,8\n9,10,11\n")

    result = runner.invoke(app, ["grade", str(tmp_path), "--json"])

    assert result.exit_code in (0, 1)
    report = Report.model_validate_json(result.stdout)
    analysed = [
        path.name for episode in report.episodes for path in episode.source_paths
    ]
    assert analysed == ["arm_multi_device.csv"]
    assert len(report.unresolved) == 1
    assert report.unresolved[0].path.name == "ragged.csv"


def test_kalanos_reports_dir_redirects_a_relative_report_path(monkeypatch, tmp_path):
    """Verify KALANOS_REPORTS_DIR resolves a relative --report against it."""

    monkeypatch.setenv("KALANOS_REPORTS_DIR", str(tmp_path))

    result = runner.invoke(app, ["grade", str(CSV_FIXTURE), "--report", "report.json"])

    assert result.exit_code in (0, 1)
    assert (tmp_path / "report.json").exists()


def test_a_second_subcommand_can_be_added_without_touching_grade():
    """Verify registering another command leaves `grade`'s own behaviour unchanged.

    Demonstrates the acceptance criterion directly: a trivial command is
    registered on `app` for the duration of this test alone, so nothing
    about the group's shape or `grade`'s wiring had to change to add it.
    """

    @app.command()
    def ping() -> None:
        """Answer, to prove a second command needs no changes to grade."""

        print("pong")

    try:
        ping_result = runner.invoke(app, ["ping"])
        grade_result = runner.invoke(app, ["grade", str(CSV_FIXTURE)])

        assert ping_result.exit_code in (0, 1)
        assert ping_result.stdout.strip() == "pong"
        assert grade_result.exit_code in (0, 1)
        assert "Assessment" in grade_result.stdout
    finally:
        app.registered_commands = [
            command
            for command in app.registered_commands
            if command.callback is not ping
        ]


def test_adapters_lists_the_built_in_csv_adapter():
    """Verify `kalanos adapters` names a built-in and where it came from."""

    result = runner.invoke(app, ["adapters"])

    assert result.exit_code == 0
    assert "csv" in result.stdout
    assert "kalanos" in result.stdout


def test_metrics_lists_a_built_in_metric():
    """Verify `kalanos metrics` names a registered metric."""

    result = runner.invoke(app, ["metrics"])

    assert result.exit_code == 0
    assert "drop_rate" in result.stdout


def test_reporters_lists_a_built_in_renderer():
    """Verify `kalanos reporters` names a registered renderer."""

    result = runner.invoke(app, ["reporters"])

    assert result.exit_code == 0
    assert "html" in result.stdout


def test_plugins_summarises_all_three_groups():
    """Verify `kalanos plugins` covers adapters, metrics and reporters at once."""

    result = runner.invoke(app, ["plugins"])

    assert result.exit_code == 0
    for group in ("adapters", "metrics", "reporters"):
        assert group in result.stdout


def test_metrics_family_filters_to_that_family_alone():
    """Verify --family keeps its own family's metrics and drops every other one."""

    timing = runner.invoke(app, ["metrics", "--family", "timing"])
    vision = runner.invoke(app, ["metrics", "--family", "vision"])

    assert timing.exit_code == 0
    assert "drop_rate" in timing.stdout
    assert vision.exit_code == 0
    assert "drop_rate" not in vision.stdout


def test_new_adapter_writes_a_package(tmp_path):
    """Verify `kalanos new adapter` writes a package rooted at the name it was given."""

    result = runner.invoke(app, ["new", "adapter", "myformat", "--into", str(tmp_path)])

    assert result.exit_code == 0
    assert (tmp_path / "kalanos-myformat" / "pyproject.toml").is_file()


def test_new_adapter_twice_exits_two_without_overwriting(tmp_path):
    """Verify a second run refuses rather than replacing what is already there."""

    runner.invoke(app, ["new", "adapter", "myformat", "--into", str(tmp_path)])
    written = tmp_path / "kalanos-myformat" / "src" / "kalanos_myformat" / "__init__.py"
    written.write_text("# mine\n")

    result = runner.invoke(app, ["new", "adapter", "myformat", "--into", str(tmp_path)])

    assert result.exit_code == 2
    assert written.read_text() == "# mine\n"


def test_grade_map_types_a_field_and_the_json_carries_the_override():
    result = runner.invoke(
        app,
        [
            "grade",
            str(FIXTURES_DIR / "lerobot_v3_tiny"),
            "--map",
            "observation.state=proprio.joint_position",
            "--json",
        ],
    )

    assert result.exit_code in (0, 1), result.output
    report = Report.model_validate_json(result.stdout)
    [override] = report.mapping_overrides
    assert override.feature == "observation.state"
    assert override.taxonomy_type == "proprio.joint_position"


@pytest.mark.parametrize("value", ["nonsense", "missing.field=proprio.joint_position"])
def test_grade_map_that_cannot_apply_exits_two(value):
    result = runner.invoke(
        app, ["grade", str(FIXTURES_DIR / "lerobot_v3_tiny"), "--map", value]
    )

    assert result.exit_code == 2
    assert result.stderr.startswith("kalanos: ")
    assert result.stdout == ""


@pytest.mark.parametrize(
    ("payload", "names"),
    [
        pytest.param(
            _half_weighted_metric_policy,
            ("integrity metrics", "flatline_pct"),
            id="metric",
        ),
        pytest.param(_half_weighted_family_policy, ("families", "extra"), id="family"),
    ],
)
def test_grade_with_a_half_weighted_policy_exits_two(
    payload, names, tmp_path, monkeypatch
):
    """Verify a policy weighting some metrics or families but not all exits 2."""

    policy = tmp_path / "policy.yaml"
    policy.write_text(yaml.safe_dump(payload()), encoding="utf-8")
    monkeypatch.setenv("KALANOS_POLICY_PATH", str(policy))

    result = runner.invoke(
        app, ["grade", str(FIXTURES_DIR / "lerobot_v3_tiny"), "--no-sidecar"]
    )

    assert result.exit_code == 2
    assert result.stdout == ""
    assert result.stderr.startswith("kalanos: ")
    assert result.stderr.count("\n") == 1
    assert "Traceback" not in result.stderr
    for name in names:
        assert name in result.stderr


def test_profiles_commands_validate_structure_and_resolve_policy(tmp_path):
    runner = CliRunner()
    assert "numeric-core-v1" in runner.invoke(app, ["profiles", "list"]).stdout
    shown = runner.invoke(app, ["profiles", "show", "vision-imitation-v1"])
    assert shown.exit_code == 0 and "video_quality" in shown.stdout
    assert runner.invoke(app, ["profiles", "show", "no-such-profile"]).exit_code == 2
    bundle = tmp_path / "profile.yaml"
    bundle.write_text("requirements:\n  id: numeric-core-v1\n")
    assert runner.invoke(app, ["profiles", "validate", str(bundle)]).exit_code == 0
    bundle.write_text("policy:\n  path: missing.yaml\n")
    assert runner.invoke(app, ["profiles", "validate", str(bundle)]).exit_code == 2


def test_new_cli_commands_are_registered_in_module_entrypoint():
    import os
    import subprocess
    import sys

    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    result = subprocess.run(
        [sys.executable, "-m", "kalanos.cli", "profiles", "list"],
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0 and "vision-imitation-v1" in result.stdout


@pytest.mark.parametrize("name", ["numeric-core-v1", "vision-imitation-v1"])
def test_grade_profile_accepts_a_built_in_profile_name(name):
    """A name that `profiles list` prints works as `--profile` without a file."""

    result = runner.invoke(
        app, ["grade", str(CSV_FIXTURE), "--json", "--profile", name]
    )

    assert "no bundle" not in result.stderr
    report = Report.model_validate_json(result.stdout)
    assert report.scope is not None
    assert report.scope.requirements_id == name


def test_grade_profile_names_the_built_in_profiles_when_nothing_matches():
    result = runner.invoke(app, ["grade", str(CSV_FIXTURE), "--profile", "no-such"])

    assert result.exit_code == 2
    assert "numeric-core-v1" in result.stderr


def test_a_malformed_selection_exits_2_before_grading(monkeypatch):
    """Verify `--episodes 5:1` is a usage error and nothing is graded."""

    graded = []
    monkeypatch.setattr(api, "_grade", lambda *args, **kwargs: graded.append(1))

    result = runner.invoke(app, ["grade", str(LEROBOT_FIXTURE), "--episodes", "5:1"])

    assert result.exit_code == 2
    assert "ends before it starts" in result.stderr
    assert not graded


def test_a_selection_cannot_be_published(monkeypatch):
    """Verify `--episodes` with `--publish` exits 2 before grading."""

    graded = []
    monkeypatch.setattr(api, "_grade", lambda *args, **kwargs: graded.append(1))

    result = runner.invoke(
        app, ["grade", str(LEROBOT_FIXTURE), "--episodes", "1", "--publish"]
    )

    assert result.exit_code == 2
    assert "--episodes can't be combined with --publish" in result.stderr
    assert not graded


def test_a_selection_on_a_format_without_episode_ids_exits_2():
    """Verify `--episodes` on a CSV exits 2 naming the adapter that can't select."""

    result = runner.invoke(app, ["grade", str(CSV_FIXTURE), "--episodes", "1"])

    assert result.exit_code == 2
    assert "the csv adapter can't select episodes" in result.stderr


def test_a_selection_of_an_empty_folder_has_nothing_to_grade(tmp_path):
    """Verify `--episodes` keeps the exit 2 for a path that holds no source."""

    result = runner.invoke(app, ["grade", str(tmp_path), "--episodes", "1"])

    assert result.exit_code == 2
    assert "nothing to grade" in result.stderr


def test_include_grades_a_folder(tmp_path):
    """Verify repeated `--include` flags grade a folder and exit 0."""

    root = _recordings(tmp_path)

    result = runner.invoke(
        app,
        ["grade", str(root), "--include", "run_a.csv", "--include", "x_a.csv"],
        color=False,
    )

    assert result.exit_code == 0, result.stderr
    assert "2 of 3 files" in result.stdout


def test_patterns_matching_no_file_exit_2(tmp_path):
    """Verify patterns that keep nothing exit 2 and say so."""

    root = _recordings(tmp_path)

    result = runner.invoke(app, ["grade", str(root), "--include", "*.mcap"])

    assert result.exit_code == 2
    assert "no file matches --include *.mcap" in result.stderr


def test_an_empty_pattern_exits_2_before_grading(monkeypatch, tmp_path):
    """Verify `--include ""` is a usage error and nothing is graded."""

    graded = []
    monkeypatch.setattr(api, "_grade", lambda *args, **kwargs: graded.append(1))

    result = runner.invoke(app, ["grade", str(tmp_path), "--include", ""])

    assert result.exit_code == 2
    assert "can't be empty" in result.stderr
    assert not graded


def test_patterns_cannot_be_published(monkeypatch, tmp_path):
    """Verify `--exclude` with `--publish` exits 2 before grading."""

    graded = []
    monkeypatch.setattr(api, "_grade", lambda *args, **kwargs: graded.append(1))

    result = runner.invoke(
        app, ["grade", str(tmp_path), "--exclude", "*.csv", "--publish"]
    )

    assert result.exit_code == 2
    assert "--include and --exclude can't be combined with --publish" in result.stderr
    assert not graded


def test_patterns_splitting_a_lerobot_folder_exit_2(tmp_path):
    """Verify leaving out part of a LeRobot folder exits 2, pointing to `--episodes`."""

    shutil.copytree(str(LEROBOT_FIXTURE), tmp_path / "ds")

    result = runner.invoke(
        app, ["grade", str(tmp_path), "--exclude", "ds/meta/episodes/**"]
    )

    assert result.exit_code == 2
    assert "--episodes" in result.stderr
