# Kalanos

[![PyPI](https://img.shields.io/pypi/v/kalanos)](https://pypi.org/project/kalanos/) [![Python](https://img.shields.io/pypi/pyversions/kalanos)](https://pypi.org/project/kalanos/) [![CI](https://github.com/KalanosAI/kalanos/actions/workflows/ci.yaml/badge.svg)](https://github.com/KalanosAI/kalanos/actions/workflows/ci.yaml) [![License](https://img.shields.io/github/license/KalanosAI/kalanos)](https://github.com/KalanosAI/kalanos/blob/main/LICENSE)

[Website](https://kalanos.ai) · [Public Audits](https://hub.kalanos.ai/?utm_source=github&utm_medium=referral&utm_campaign=grader_readme&utm_content=public_reports) · [GitHub Action](https://github.com/marketplace/actions/kalanos-robotics-dataset-audit) · [Colab Quickstart](https://colab.research.google.com/github/KalanosAI/kalanos/blob/main/notebooks/kalanos_quickstart.ipynb) · [Discussions](https://github.com/KalanosAI/kalanos/discussions)

**Catch bad robot recordings before you burn GPU hours.** Kalanos is a local, open-source robotics data quality grader for **LeRobot, HDF5, MCAP/ROS 2, CSV, and JSON**. It flags flatlined joints, clock jitter, and noisy commands where the recording supports the checks. Add video checks to flag frozen camera frames. No account or API key is needed for local audits.

## See one real finding

**Episode 13: 99.8% of sampled left-wrist frames were near-static while the front view showed the moving arm (0% near-static).**

[![WetLab episode 13, frame 200: front, left-wrist, and right-wrist camera views. The audit flagged 99.8% of sampled left-wrist frames as near-static, compared with 0% from the front camera.](https://raw.githubusercontent.com/KalanosAI/kalanos/main/docs/assets/wetlab-episode-13.jpg)](https://kalanos.ai/resources/episode-replay/wetlab-cap)

[Watch the replay](https://kalanos.ai/resources/episode-replay/wetlab-cap) · [Open the full audit](https://hub.kalanos.ai/d/@kalanos/hf/wetlabrobodata/lerobot-data-cap)

<sub>Source: <a href="https://huggingface.co/datasets/WetLabRoboData/lerobot-data-cap">WetLabRoboData/lerobot-data-cap</a>, episode 13. Scope: frozen-frame check on this episode. Left-wrist footage is a replay cue; see the audit for coverage and limitations.</sub>

## Quickstart

### Validate a local LeRobot v3 dataset

In a Python 3.10+ virtual environment, point Kalanos at the dataset root (the directory containing `meta/info.json`).

```bash
python -m pip install "kalanos[video]"
kalanos grade ./my_lerobot_v3 --profile vision-imitation-v1 --tier full --report audit.html
# Open audit.html in your browser to review flagged episodes and check coverage.
```

The report shows episode-level Pass, Review, Blocked, and Unknown verdicts; the original recordings are unchanged. Use `--report audit.json` for automation. See the [LeRobot dataset validator guide](https://kalanos.ai/resources/lerobot-dataset-validator) or browse [precomputed public LeRobot dataset audits](https://hub.kalanos.ai).

### Try a public numeric example

No local dataset needed. In a Python 3.10+ virtual environment, run a numeric audit on the first 10 episodes of the public LeRobot PushT dataset:

```bash
python -m pip install "kalanos[hf]"
kalanos grade 'hf://datasets/lerobot/pusht@7628202a2180972f291ba1bc6723834921e72c19' --episodes 0:9 --profile numeric-core-v1 --report audit.html
```

![The generated audit.html for PushT, showing an expanded episode with its score, measurements, and reasons checks were unavailable](https://raw.githubusercontent.com/KalanosAI/kalanos/main/docs/assets/audit-html-preview.png)

Open `audit.html` in a browser to expand episodes and inspect findings and coverage. This example fetches public data and runs locally. It checks numeric signals, not camera frames. Use `--report audit.json` for scripts and CI.

### Check your own recordings

```bash
python -m pip install kalanos
kalanos grade ./my_recordings --report audit.html
```

Replace `./my_recordings` with your local dataset folder or recording file. For camera checks, use the LeRobot v3 quickstart above (also supported for v2). For MCAP image topics, install `"kalanos[mcap,video]"` and use the same `--profile` and `--tier`. The [WetLab walkthrough](https://github.com/KalanosAI/kalanos/blob/main/notebooks/kalanos_data_cap_frozen_wrist.ipynb) shows the pinned camera example.

**Prefer a notebook?** Run the numeric audit on 50 simulated ALOHA episodes in Colab.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KalanosAI/kalanos/blob/main/notebooks/kalanos_quickstart.ipynb)

## What the grader checks

- Scores LeRobot, HDF5, MCAP/ROS 2, CSV, and JSON datasets from 0–100 where the evidence supports a score. Decides every episode: pass, blocked, review, or unknown.
- Finds flatlined channels, dropped samples, clock jitter, and noisy commands. Each finding names the episode, stream, and channel behind it.
- Flags possible gaps between commanded and recorded joint positions when the signals can be matched. [How command tracking works](https://github.com/KalanosAI/kalanos/blob/main/docs/DIAGNOSTICS.md#paired-tracking-default).
- Writes an HTML report to inspect and JSON to automate. Gate CI with `--fail-on`.
- Runs on your machine. Nothing is uploaded unless you publish, and local audits need no account or API key.
- Publishing to [hub.kalanos.ai](https://hub.kalanos.ai) is opt-in. You get a public report and a badge for the dataset card.

[![WidowX baseline Kalanos dataset audit badge: 100/100, 100 of 100 episodes passed the numeric and video checks that ran](https://hub.kalanos.ai/badge/@kalanos/hf/ayushtara/widowx_pickcube_baseline.svg?style=seal&v=0MXF6YZ7L05F4F82A07704FE1B)](https://hub.kalanos.ai/d/@kalanos/hf/ayushtara/widowx_pickcube_baseline)

Kalanos reads local LeRobot v2/v3 datasets, CSV, and JSON out of the box. Install `"kalanos[hdf5]"` for HDF5 or `"kalanos[mcap]"` for MCAP files with ROS 2 (`ros2msg` schemas), protobuf or JSON messages, with their schemas embedded. Each MCAP file is one episode; split rosbag2 directories are not audited as one logical bag, and SQLite bags are not supported. Camera checks on MCAP image topics need both extras, `"kalanos[mcap,video]"`. See [adapters](https://github.com/KalanosAI/kalanos/blob/main/docs/ADAPTERS.md).

| What you want to check | Where to start |
| --- | --- |
| Flatlined signals, missing samples, or timing issues | Run the local quickstart. Results depend on the recorded signals and timestamps. |
| Per-camera video quality | With `kalanos[video]`, inspect supported video files, MCAP image topics and episode windows for near-static/frozen-frame candidates, blur, exposure, and frame-count/timebase discrepancies. Full tier attempts to decode every declared frame; missing or unreadable video cannot satisfy full coverage. Flags are replay cues, not camera-fault diagnoses. |
| Cross-camera or camera/action timing | Declared stream pairs can be compared on compatible timestamp axes, given the required clock evidence. Frame counts and playback timestamps alone do not establish physical capture synchronization; nominal FPS is not capture evidence. See [timing diagnostics](https://github.com/KalanosAI/kalanos/blob/main/docs/DIAGNOSTICS.md#timing-and-synchronization). |

## Numeric example: compare two ALOHA episodes

In the [Colab quickstart](https://github.com/KalanosAI/kalanos/blob/main/notebooks/kalanos_quickstart.ipynb), Kalanos 0.10.0 checks 50 simulated ALOHA cube-transfer demonstrations: **39 pass, 11 need review**. Start with **episode 2**: its left-waist command barely moves and has low signal-to-noise. Compare it with **episode 29**, which also moves little but passes. Use the chart to choose an episode to replay.

![Scatter plot of left-waist command movement versus signal-to-noise. Episodes to review are brown diamonds below the 15 dB line; passing episodes are green dots. Episode 2 has about −5 dB and needs review; episode 29 has about 19 dB and passes.](https://raw.githubusercontent.com/KalanosAI/kalanos/main/docs/assets/aloha-episode-review.png)

<sub>One dot per episode with a measured ratio: 47 of 50. Scope: numeric checks only.</sub>

## Go further

[Kalanos website](https://kalanos.ai) · [Public audit Hub](https://hub.kalanos.ai) · [How decisions work](https://github.com/KalanosAI/kalanos/blob/main/docs/DECISIONS.md) · [Experiment tracking](https://github.com/KalanosAI/kalanos-tracking) · [More notebooks](https://github.com/KalanosAI/kalanos/blob/main/notebooks/README.md)

[Report a bug](https://github.com/KalanosAI/kalanos/issues/new/choose) · Private feedback: [hello@kalanos.ai](mailto:hello@kalanos.ai)

## Use in CI & training pipelines

Add this step after checkout and after your recordings are available on the runner:

```yaml
- name: Audit robot recordings
  uses: KalanosAI/kalanos-action@v1
  with:
    path: ./my_lerobot_v3
    version: '0.11.1'
    extras: video
    profile: vision-imitation-v1
    tier: full
    fail-on: blocked,review,unknown
```

The [GitHub Action](https://github.com/KalanosAI/kalanos-action) writes a local JSON audit and can stop the job before training on the configured verdicts. This strict example gates on review and unknown as well as blocked; choose your team's policy explicitly. Pin the Action to a full commit SHA in production. Neither the gate nor its score proves policy success. For experiment tracking, [Kalanos Tracking](https://github.com/KalanosAI/kalanos-tracking) attaches an existing audit to a W&B, MLflow, Trackio, or TensorBoard run.

## Use Kalanos in your editor

The Kalanos plugin adds the [dataset audit skill](https://github.com/KalanosAI/kalanos/blob/main/skills/audit-robot-dataset/SKILL.md) and a read-only MCP connection for published reports. It does not install the grader CLI.

From your project directory:

```bash
npx skills add KalanosAI/kalanos --skill audit-robot-dataset
```

Select your editor when prompted. For a fresh local audit, [install the CLI](#check-your-own-recordings).

- **Local audit:** “Which episodes in `./my_recordings` should I review before training?”
- **Published report:** “Is there a published audit for `lerobot/pusht`? Which checks did it cover?”

<details>
<summary>Setup by editor</summary>

- **Codex:** Add the GitHub catalog with `codex plugin marketplace add KalanosAI/kalanos`. In the Codex app's Plugins Directory, select **Kalanos AI** and install **kalanos**.
- **Claude Code:** Run `/plugin marketplace add KalanosAI/kalanos`, then `/plugin install kalanos@kalanos-ai`. Invoke it as `/kalanos:audit-robot-dataset`.
- **Cursor:** The portable plugin works in Cursor Desktop. Copy `plugin.json`, `mcp.json` and `skills/` into `~/.cursor/plugins/local/kalanos/` (copy, don't symlink) and reload the window; a Cursor Marketplace listing is not live yet. Or use the skill-only install above and add `https://mcp.kalanos.ai/mcp` as a Streamable HTTP server in Cursor’s MCP settings.
- **VS Code / Copilot:** Use the skill-only install and connect MCP separately.

**Manual skill install:** Copy the entire `skills/audit-robot-dataset/` folder into `.claude/skills/` for Claude Code, `.agents/skills/` for Codex or Cursor, or `.github/skills/` for VS Code with GitHub Copilot. Replace manual copies to update them.

For public report lookup with a skill-only install, connect `https://mcp.kalanos.ai/mcp` as a Streamable HTTP server in your editor. No Kalanos account or API key is required.

</details>

Related: [LeRobot episode selection](https://github.com/KalanosAI/kalanos-mcp) and [attaching an audit to a training run](https://github.com/KalanosAI/kalanos-tracking).

Follow [Kalanos AI on LinkedIn](https://www.linkedin.com/company/kalanosai/) for robotics dataset audit findings and project updates.
