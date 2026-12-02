# /// script
# requires-python = ">=3.10"
# dependencies = ["kalanos[numeric,hf,video]==0.10.3"]
# ///
r"""Grade rollout_groot_so101_mdrift_crop_step5500_move_the_red_cube_from_t_sync_0903_1443_20260903_144403 and keep the parts of the report that its notebook charts.

Run on a local copy of the dataset at the notebook's pinned revision:

    hf download geonmin-kim/rollout_groot_so101_mdrift_crop_step5500_move_the_red_cube_from_t_sync_0903_1443_20260903_144403 --repo-type dataset \
        --revision 7f1256c85b7f038d30497d5aef4fed7f31a16ee9 \
        --local-dir rollout_groot_so101_mdrift_crop_step5500_move_the_red_cube_from_t_sync_0903_1443_20260903_144403
    uv run notebooks/reports/summarize_groot_rollout.py \
        rollout_groot_so101_mdrift_crop_step5500_move_the_red_cube_from_t_sync_0903_1443_20260903_144403 groot_rollout_findings.json

The grade uses the `vision-imitation-v1` profile at the full tier,
so every frame of every camera is read.
"""  # noqa: E501

import json
import logging
import sys
from pathlib import Path

import polars as pl

import kalanos


DATASET_ID = "geonmin-kim/rollout_groot_so101_mdrift_crop_step5500_move_the_red_cube_from_t_sync_0903_1443_20260903_144403"  # noqa: E501
REVISION = "7f1256c85b7f038d30497d5aef4fed7f31a16ee9"
PROFILE = "vision-imitation-v1"
TIER = "full"
# The per-camera measurements the notebook shows, besides the findings.
CAMERA_METRICS = (
    "corrupt_frame_pct",
    "frozen_frame_pct",
    "blank_frame_pct",
    "dark_frame_pct",
    "bright_frame_pct",
    "exposure_level",
    "exposure_shift_pct",
    "sharpness_score",
    "contrast_score",
    "still_scene_pct",
    "frame_count_vs_timebase",
    "max_gap_s",
)


def episode_rows(dataset: Path, info: dict) -> dict[int, dict]:
    """Read the dataset's own episode table.

    Parameters
    ----------
    dataset
        The local copy of the dataset.
    info
        Its `meta/info.json`.

    Returns
    -------
    dict
        Each episode's row, by episode index.
    """

    if info["codebase_version"].startswith("v3"):
        rows = pl.read_parquet(
            dataset / "meta" / "episodes" / "**" / "*.parquet"
        ).iter_rows(named=True)
    else:
        rows = (
            json.loads(line)
            for line in (dataset / "meta" / "episodes.jsonl").read_text().splitlines()
            if line
        )
    return {row["episode_index"]: row for row in rows}


def video_of(info: dict, row: dict, field: str) -> dict:
    """Locate one camera's video of one episode.

    Parameters
    ----------
    info
        The dataset's `meta/info.json`.
    row
        The episode's row in the episode table.
    field
        The camera's feature name.

    Returns
    -------
    dict
        The video file, relative to the dataset root,
        and where the episode starts and ends in it, in seconds.
        LeRobot v2 stores one file per episode,
        so the episode is the whole file and `to_s` is `None`.
    """

    index = row["episode_index"]
    if info["codebase_version"].startswith("v3"):
        key = f"videos/{field}"
        return {
            "video_file": info["video_path"].format(
                video_key=field,
                chunk_index=row[f"{key}/chunk_index"],
                file_index=row[f"{key}/file_index"],
            ),
            "from_s": row[f"{key}/from_timestamp"],
            "to_s": row[f"{key}/to_timestamp"],
        }
    return {
        "video_file": info["video_path"].format(
            episode_chunk=index // info["chunks_size"],
            video_key=field,
            episode_index=index,
        ),
        "from_s": 0.0,
        "to_s": None,
    }


def summarize(report: dict, dataset: Path) -> dict:
    """Keep the parts of a Kalanos report of this dataset that the notebook charts.

    Parameters
    ----------
    report
        The grade of the dataset, as JSON.
    dataset
        The local copy of the dataset that was graded.

    Returns
    -------
    dict
        Where the grade came from, the dataset's description, its decision counts,
        each camera's dataset-wide baseline, and one entry per episode.
    """

    info = json.loads((dataset / "meta" / "info.json").read_text())
    rows = episode_rows(dataset, info)
    cameras = sorted(
        k for k, v in info["features"].items() if v.get("dtype") == "video"
    )

    # Every finding on a camera, whatever its consequence,
    # plus every finding that sent an episode to review or blocked it.
    findings: dict[str, list] = {}
    for f in report["findings"]:
        if f["metric_id"].startswith("vision.") or f["consequence"] in (
            "review",
            "block",
        ):
            findings.setdefault(f["episode_id"], []).append(
                {
                    "metric": f["metric_id"],
                    "source": "/".join(
                        filter(None, [f.get("source_field"), f.get("channel")])
                    ),
                    "severity": f["severity"],
                    "consequence": f["consequence"],
                    "value": f.get("value"),
                    "evidence": f.get("evidence") or {},
                }
            )

    episodes = []
    for e in report["episodes"]:
        index = int(e["id"].rsplit("_", 1)[1])
        row = rows[index]
        streams = {s["source_field"]: s for s in e["streams"]}
        per_camera = {}
        for field in cameras:
            metrics = streams[field]["metrics"] if field in streams else {}
            values = {
                m: metrics[m].get("value") for m in CAMERA_METRICS if m in metrics
            }
            # `blur_vs_camera` compares this value across a camera's episodes,
            # so the notebook charts it.
            values["laplacian_var"] = (
                (metrics.get("sharpness_score") or {}).get("evidence") or {}
            ).get("laplacian_var")
            per_camera[field] = {
                "metrics": values,
                **video_of(info, row, field),
            }
        episodes.append(
            {
                "index": index,
                "decision": (e.get("eligibility") or {}).get("status", "unknown"),
                "score": round(e["score"]["score"], 1)
                if e["score"].get("score") is not None
                else None,
                "data_frames": row["length"],
                "findings": findings.get(e["id"], []),
                "cameras": per_camera,
            }
        )

    counts = report.get("eligibility_counts") or {}
    return {
        "source": {
            "dataset": DATASET_ID,
            "revision": REVISION,
            "kalanos": (report.get("producer") or {}).get("version"),
            "tier": (report.get("scope") or {}).get("tier"),
            "profile": (report.get("scope") or {}).get("requirements_id"),
        },
        "dataset": {
            "codebase_version": info["codebase_version"],
            "robot_type": info.get("robot_type"),
            "fps": info["fps"],
            "total_episodes": info["total_episodes"],
            "total_frames": info["total_frames"],
            "cameras": {c: info["features"][c].get("shape") for c in cameras},
            "tasks": sorted(
                {t for row in rows.values() for t in (row.get("tasks") or [])}
            ),
        },
        "counts": {
            k: counts.get(k) for k in ("pass_count", "review", "blocked", "unknown")
        },
        "camera_baselines": report.get("cameras") or [],
        "episodes": sorted(episodes, key=lambda e: e["index"]),
    }


if __name__ == "__main__":
    dataset, output = Path(sys.argv[1]), Path(sys.argv[2])
    # As the CLI's `--verbosity error`:
    # hides warnings about file formats this dataset doesn't use.
    logging.getLogger("kalanos").setLevel(logging.ERROR)
    report = kalanos.grade(dataset, bundle=PROFILE, tier=kalanos.ExecutionTier(TIER))
    summary = summarize(report.model_dump(mode="json"), dataset)
    output.write_text(json.dumps(summary, separators=(",", ":")) + "\n")
    print(f"Wrote {output}: {summary['counts']}")
