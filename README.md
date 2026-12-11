# Kalanos

[![PyPI](https://img.shields.io/pypi/v/kalanos)](https://pypi.org/project/kalanos/) [![Python](https://img.shields.io/pypi/pyversions/kalanos)](https://pypi.org/project/kalanos/) [![CI](https://github.com/KalanosAI/kalanos/actions/workflows/ci.yaml/badge.svg)](https://github.com/KalanosAI/kalanos/actions/workflows/ci.yaml) [![License](https://img.shields.io/github/license/KalanosAI/kalanos)](https://github.com/KalanosAI/kalanos/blob/main/LICENSE)

**Check your robot recordings before training.** Kalanos runs locally and shows which episodes to replay and why.

## See one real finding

**Episode 13: 99.8% of left-wrist frames are frozen, repeating the previous frame while the arm moves, compared with 0% from the front camera.**

[![WetLab episode 13, frame 200: front, left-wrist, and right-wrist camera views. The audit flagged 99.8% of left-wrist frames as frozen, compared with 0% from the front camera.](https://raw.githubusercontent.com/KalanosAI/kalanos/main/docs/assets/wetlab-episode-13.jpg)](https://kalanos.ai/resources/episode-replay/wetlab-cap)

[Watch the replay](https://kalanos.ai/resources/episode-replay/wetlab-cap) · [Open the full audit](https://hub.kalanos.ai/d/%40kalanos/hf/wetlabrobodata/lerobot-data-cap)

<sub>Source: <a href="https://huggingface.co/datasets/WetLabRoboData/lerobot-data-cap">WetLabRoboData/lerobot-data-cap</a>, episode 13. The audit was incomplete. This finding tells you where to look; it does not establish a camera fault or verify training readiness.</sub>

## Check your own recordings

With Python 3.10+ in a virtual environment:

```bash
python -m pip install kalanos
kalanos grade ./my_recordings --report audit.html
```

Replace `./my_recordings` with a local dataset folder or recording file. Open `audit.html` in a browser. To use the results in code, set the output to `audit.json` instead.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KalanosAI/kalanos/blob/main/notebooks/kalanos_quickstart.ipynb)

## What the grader checks

- Scores LeRobot, HDF5, MCAP/ROS 2, CSV, and JSON datasets from 0–100 where the evidence supports a score. Decides every episode: pass, blocked, review, or unknown.
- Finds flatlined channels, dropped samples, clock jitter, and noisy commands. Each finding names the episode, stream, and channel behind it.
- Measures command tracking: `mean |action - state|` per action channel paired by name with its position state, in the channels' native units. Above the default 0.05 threshold, an uncalibrated candidate, the episode goes to [review](https://github.com/KalanosAI/kalanos/blob/main/docs/DIAGNOSTICS.md#paired-tracking-default).
- Writes an HTML report to inspect and JSON to automate. Gate CI with `--fail-on`.
- Runs on your machine. Nothing is uploaded unless you publish, and local audits need no account or API key.
- Publishing to [hub.kalanos.ai](https://hub.kalanos.ai) is opt-in. You get a public report and a badge for the dataset card.

Kalanos reads local LeRobot datasets, CSV, and JSON out of the box. For HDF5 or MCAP/ROS 2, install `"kalanos[hdf5,mcap]"` and see [adapters](https://github.com/KalanosAI/kalanos/blob/main/docs/ADAPTERS.md). For sampled camera checks, install `"kalanos[video]"` and choose a [vision profile](https://github.com/KalanosAI/kalanos/blob/main/docs/PROFILES.md).

| What you want to check | Where to start |
| --- | --- |
| Flatlined signals, missing samples, or timing issues | Run the local quickstart. Results depend on the recorded signals and timestamps. |
| Repeated or blurry camera footage | Install `kalanos[video]` and select a vision profile. The quickstart above does not reproduce the WetLab camera finding. |
| Cross-camera capture timing | Use a recording with real capture timestamps and the evidence required to compare clocks. Nominal FPS is not capture evidence. |

## Numeric example: compare two ALOHA episodes

In the [Colab quickstart](https://github.com/KalanosAI/kalanos/blob/main/notebooks/kalanos_quickstart.ipynb), Kalanos checks 50 simulated ALOHA cube-transfer demonstrations: **39 pass, 11 need review**. Start with **episode 2**: its left-waist command barely moves and has low signal-to-noise. Compare it with **episode 29**, which also moves little but passes. The chart shows where to look, not proof of a fault.

![Scatter plot of left-waist command movement versus signal-to-noise. Episodes to review are brown diamonds below the 15 dB line; passing episodes are green dots. Episode 2 has about −5 dB and needs review; episode 29 has about 19 dB and passes.](https://raw.githubusercontent.com/KalanosAI/kalanos/main/docs/assets/aloha-episode-review.png)

<sub>One dot per episode with a measured ratio: 47 of 50. This run checks numeric signals, not cameras. An episode decision reflects the checks that ran, not task success or training performance.</sub>

## Go further

[Website](https://kalanos.ai) · [Public reports](https://hub.kalanos.ai/?utm_source=github&utm_medium=referral&utm_campaign=grader_readme&utm_content=public_reports) · [How decisions work](https://github.com/KalanosAI/kalanos/blob/main/docs/DECISIONS.md) · [GitHub Action](https://github.com/marketplace/actions/kalanos-robotics-dataset-audit) · [Experiment tracking](https://github.com/KalanosAI/kalanos-tracking) · [More notebooks](https://github.com/KalanosAI/kalanos/blob/main/notebooks/README.md) · [Apache-2.0 license](https://github.com/KalanosAI/kalanos/blob/main/LICENSE)

[Report a bug](https://github.com/KalanosAI/kalanos/issues/new/choose) · Private feedback: [hello@kalanos.ai](mailto:hello@kalanos.ai)

## Use Kalanos in your editor

The Kalanos plugin adds the [dataset audit skill](https://github.com/KalanosAI/kalanos/blob/main/skills/audit-robot-dataset/SKILL.md) and a read-only MCP connection for published reports. It does not install the grader CLI.

- **Codex:** Add the GitHub catalog with `codex plugin marketplace add KalanosAI/kalanos`. In the Codex app's Plugins Directory, select **Kalanos AI** and install **kalanos**.
- **Claude Code:** Run `/plugin marketplace add KalanosAI/kalanos`, then `/plugin install kalanos@kalanos-ai`. Invoke it as `/kalanos:audit-robot-dataset`.
- **Cursor:** The portable plugin works in Cursor Desktop. Copy `plugin.json`, `mcp.json` and `skills/` into `~/.cursor/plugins/local/kalanos/` (copy, don't symlink) and reload the window; a Cursor Marketplace listing is not live yet. Or use the skill-only install below and add `https://mcp.kalanos.ai/mcp` as a Streamable HTTP server in Cursor’s MCP settings.
- **VS Code / Copilot:** Use the skill-only install and connect MCP separately.

### Install only the skill

From your project directory:

```bash
npx skills add KalanosAI/kalanos --skill audit-robot-dataset
```

Select your editor when prompted. Add `-a <agent>` to skip the prompt or `-g` to install for all projects. To refresh the skill, rerun the install command; the installed `metadata.version` shows which copy you have. Prefer a manual install? Copy the entire `skills/audit-robot-dataset/` folder into `.claude/skills/` for Claude Code, `.agents/skills/` for Codex or Cursor, or `.github/skills/` for VS Code with GitHub Copilot. Replace manual copies to update them.

For a fresh audit with either install, install the [Grader CLI](https://pypi.org/project/kalanos/0.11.0/) in your local Python environment (`python -m pip install "kalanos==0.11.0"`). To look up published reports from a skill-only install, add `https://mcp.kalanos.ai/mcp` as a Streamable HTTP server in your editor's MCP settings. No Kalanos account or API key is required for public reports.

- **Local audit:** “Which episodes in `./my_recordings` should I review before training?”
- **Published report:** “Is there a published audit for `lerobot/pusht`? Which checks did it cover?”

Related: [LeRobot episode selection](https://github.com/KalanosAI/kalanos-mcp) and [attaching an audit to a training run](https://github.com/KalanosAI/kalanos-tracking).
