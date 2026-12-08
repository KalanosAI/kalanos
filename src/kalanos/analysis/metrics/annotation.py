"""The annotation family: whether an episode's labels are sound.

Its metrics:

- `task_instruction_missing` flags an episode recorded without the task instruction
  a language-conditioned policy learns to follow:
  such an episode teaches "act without being told what to do".
- `task_instruction_generic` flags an instruction too vague
  to tell a policy what to do, such as `Hold`.
- `episode_end_not_done` flags an episode whose last row is not marked done.

The default policy keeps all three report-only.
Whether a missing instruction matters depends on the model being trained:
it breaks a vision-language-action model and does not affect behaviour cloning.
The report lists the affected episodes in a dataset warning,
and the `language_conditioned` policy blocks them.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Internal
from kalanos.analysis.metrics.registry import metric
from kalanos.analysis.metrics.results import not_applicable
from kalanos.analysis.models.metrics import (
    EpisodeContext,
    Family,
    Level,
    MetricResult,
    MetricStatus,
)


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

# Instructions that name no task.
# An uncalibrated candidate list: no real dataset has been checked against it yet.
_PLACEHOLDER_INSTRUCTIONS: frozenset[str] = frozenset(
    {"do the task", "default task", "none", "null", "n/a", "todo"}
)

# Stripped from the end before matching, so `Hold.` reads as `hold`.
# Also an uncalibrated candidate.
_TRAILING_PUNCTUATION = ".!?,;:"


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _normalise_instruction(task: str) -> str:
    """Lowercase an instruction, collapse its whitespace and drop trailing punctuation.

    Parameters
    ----------
    task : str
        The instruction as the episode carries it.

    Returns
    -------
    str
        The normalised instruction.
    """

    return " ".join(task.lower().split()).rstrip(_TRAILING_PUNCTUATION + " ")


def _generic_rule(task: str) -> str | None:
    """Name the rule that makes a non-blank instruction generic, if any.

    The placeholder list is checked first,
    so `none` reads as a placeholder rather than as one word.
    An instruction of punctuation alone, such as `...`, counts as a placeholder.

    Parameters
    ----------
    task : str
        A non-blank instruction.

    Returns
    -------
    str or None
        `"placeholder"` or `"one_word"`, or `None` when the instruction is not generic.
    """

    normalised = _normalise_instruction(task)
    if not normalised or normalised in _PLACEHOLDER_INSTRUCTIONS:
        return "placeholder"
    if len(normalised.split()) == 1:
        return "one_word"
    return None


@metric(level=Level.EPISODE, family=Family.ANNOTATION, label="missing task instruction")
def task_instruction_missing(ctx: EpisodeContext) -> MetricResult:
    """Flag an episode that carries no task instruction.

    An instruction that is empty or only whitespace counts as missing.
    A placeholder such as `n/a` is present, and `task_instruction_generic` flags it.

    Parameters
    ----------
    ctx : EpisodeContext
        The episode to check; only its `tasks` are read.

    Returns
    -------
    MetricResult
        `not_applicable` when the dataset carries no instruction for any episode
        (`tasks` is `None`): a dataset never annotated with language is not
        missing anything. `report_only` otherwise: `1.0` when the episode has no
        non-blank instruction, `0.0` when it has at least one.
    """

    tasks = ctx.episode.tasks
    if tasks is None:
        return not_applicable(
            "the dataset carries no task instruction for any episode, "
            "so none is missing"
        )

    present = [task for task in tasks if task.strip()]
    return MetricResult(
        value=0.0 if present else 1.0,
        unit="flag",
        status=MetricStatus.REPORT_ONLY,
        evidence={"n_tasks": len(tasks), "n_blank": len(tasks) - len(present)},
    )


@metric(level=Level.EPISODE, family=Family.ANNOTATION, label="generic task instruction")
def task_instruction_generic(ctx: EpisodeContext) -> MetricResult:
    """Flag an episode whose task instruction is too vague to tell a policy what to do.

    Each non-blank instruction is normalised:
    lowercased, inner whitespace collapsed, trailing `.!?,;:` dropped.
    It is generic when it matches a placeholder
    (`do the task`, `default task`, `none`, `null`, `n/a`, `todo`)
    or is punctuation alone, or else when it is a single word.
    The episode is flagged when any of its non-blank instructions is generic.
    Both rules are uncalibrated candidates,
    and a one-word label can be specific (`stack`),
    so a flag marks an instruction to inspect, not a defect.
    A blank instruction is left to `task_instruction_missing`.

    Parameters
    ----------
    ctx : EpisodeContext
        The episode to check; only its `tasks` are read.

    Returns
    -------
    MetricResult
        `not_applicable` when the dataset carries no instruction for any episode
        (`tasks` is `None`), or when the episode carries no non-blank instruction.
        `report_only` otherwise:
        `1.0` when any non-blank instruction is generic, `0.0` when none is.
        `evidence["generic"]` lists each generic instruction as written,
        with the rule it matched.
    """

    tasks = ctx.episode.tasks
    if tasks is None:
        return not_applicable(
            "the dataset carries no task instruction for any episode, "
            "so none is generic"
        )

    present = [task for task in tasks if task.strip()]
    if not present:
        return not_applicable(
            "the episode carries no instruction; task_instruction_missing reports it"
        )

    generic = [
        {"instruction": task, "rule": rule}
        for task in present
        if (rule := _generic_rule(task)) is not None
    ]
    return MetricResult(
        value=1.0 if generic else 0.0,
        unit="flag",
        status=MetricStatus.REPORT_ONLY,
        evidence={"n_tasks": len(present), "generic": generic},
    )


@metric(
    level=Level.EPISODE,
    family=Family.ANNOTATION,
    label="episode whose last row is not marked done",
)
def episode_end_not_done(ctx: EpisodeContext) -> MetricResult:
    """Flag an episode whose last row has `next.done=false`.

    The metric only reports. A dataset step sends the episode to review once it has
    seen every episode, because one episode can't tell whether the dataset uses the
    flag: a dataset where no episode ends with `next.done=true` never set it.

    Parameters
    ----------
    ctx : EpisodeContext
        The episode to check; only its `done_flag_check` is read.

    Returns
    -------
    MetricResult
        `not_applicable` when the episode carries no Boolean `next.done` column,
        its data was not read, or its last row's flag is null.
        `report_only` otherwise: `1.0` when the last row has `next.done=false`,
        `0.0` when it has `next.done=true`.
    """

    check = ctx.episode.done_flag_check
    if check is None:
        return not_applicable(
            "the episode carries no Boolean next.done column, or its data was not read"
        )
    if check.last_done is None:
        return not_applicable("the last row's next.done is null")

    return MetricResult(
        value=0.0 if check.last_done else 1.0,
        unit="flag",
        status=MetricStatus.REPORT_ONLY,
        evidence={
            "field": check.field,
            "frame_index": check.last_frame,
            "path": str(check.source_path),
        },
    )
