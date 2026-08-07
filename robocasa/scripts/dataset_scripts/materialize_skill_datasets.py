"""
Step 3 of the pick/place split: write the two skill datasets.

Reads the ranges chosen by select_split_points.py and emits, for every source dataset, a
<Task>_pick and a <Task>_place LeRobot dataset laid out exactly like the originals, so the
registry and every downstream loader address them unchanged.

Frames come from decoding the source mp4s rather than re-rendering the scene (which is what
convert_hdf5_lerobot.py does), so the pixels are the ones the demos actually shipped with.
No simulator is needed here.

Example:
    python -m robocasa.scripts.dataset_scripts.materialize_skill_datasets \\
        --split pretrain target --num_procs 8
"""

import argparse
import json
import multiprocessing as mp
import shutil
import time
import traceback
from pathlib import Path

import av
import numpy as np
import pandas as pd

import robocasa.utils.lerobot_utils as LU
import robocasa.utils.skill_utils as SU
from robocasa.scripts.dataset_scripts.convert_hdf5_lerobot import FPS, VIDEO_INFO, add_task_name
from robocasa.utils.dataset_registry_utils import get_ds_meta

CAMERAS = ["robot0_eye_in_hand", "robot0_agentview_left", "robot0_agentview_right"]

# Per-dataset PNG staging pool. Each job opens two datasets, so the live process count is
# 2 x IMAGE_WRITER_PROCESSES x --num_procs. Keep this small: the pools are the dominant
# memory consumer here, well ahead of the one episode of decoded frames each worker holds.
IMAGE_WRITER_PROCESSES = 2
IMAGE_WRITER_THREADS = 4


def build_features(img_shape):
    """Identical to convert_hdf5_lerobot.py's feature dict, so the datasets are inter-usable."""
    features = {
        f"observation.images.{cam}": {
            "dtype": "video",
            "shape": img_shape,
            "names": ["height", "width", "channel"],
            "video_info": VIDEO_INFO,
        }
        for cam in CAMERAS
    }
    features.update(
        {
            "annotation.human.task_description": {"dtype": "int64", "shape": (1,)},
            "annotation.human.task_name": {"dtype": "int64", "shape": (1,)},
            "observation.state": {"dtype": "float64", "shape": (16,)},
            "action": {"dtype": "float64", "shape": (12,)},
            "next.reward": {"dtype": "float32", "shape": (1,)},
            "next.done": {"dtype": "bool", "shape": (1,)},
        }
    )
    return features


def decode_video(path):
    """Whole mp4 -> (T, H, W, 3) uint8, decoded sequentially."""
    with av.open(str(path)) as container:
        return np.stack(
            [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
        )


def source_paths(src_dir, ep_idx):
    parquet = sorted(src_dir.glob(f"data/*/episode_{ep_idx:06d}.parquet"))
    assert len(parquet) == 1, f"episode {ep_idx}: {parquet}"
    videos = {}
    for cam in CAMERAS:
        hits = sorted(
            src_dir.glob(f"videos/*/observation.images.{cam}/episode_{ep_idx:06d}.mp4")
        )
        assert len(hits) == 1, f"episode {ep_idx} cam {cam}: {hits}"
        videos[cam] = hits[0]
    return parquet[0], videos


def skill_reward(sig_len, lo, hi, skill, t_moved, orig_reward):
    """
    next.reward for a segment.

    place keeps the original signal, which already tracks the task's own _check_success.
    pick has no such signal (the task only succeeds once the object is released), so we
    synthesise one from the skill's own criterion: the object is up.
    """
    if skill == "place":
        return orig_reward[lo : hi + 1].astype(np.float32)
    r = np.zeros(hi - lo + 1, dtype=np.float32)
    r[max(t_moved - lo, 0) :] = 1.0
    return r


def write_episode(dataset, ep, skill, frames, df, task_id, task_name_idx):
    """Append one segment of one episode to a skill dataset."""
    lo, hi = ep[skill]
    lang = ep[f"{skill}_task"]
    reward = skill_reward(
        len(df), lo, hi, skill, ep["t_moved"],
        np.asarray(df["next.reward"].tolist(), dtype=np.float32).reshape(-1),
    )
    for i, t in enumerate(range(lo, hi + 1)):
        frame = {f"observation.images.{cam}": frames[cam][t] for cam in CAMERAS}
        frame["observation.state"] = np.asarray(df["observation.state"].iloc[t])
        frame["action"] = np.asarray(df["action"].iloc[t])
        frame["annotation.human.task_description"] = np.array([task_id], dtype=np.int64)
        frame["annotation.human.task_name"] = np.array([task_name_idx], dtype=np.int64)
        frame["next.reward"] = np.array([reward[i]], dtype=np.float32)
        frame["next.done"] = np.array([t == hi], dtype=bool)
        dataset.add_frame(frame, task=lang)
    dataset.save_episode()


def process_dataset(src_dir, splits_path):
    """
    Write both skill datasets for one source dataset.

    Episodes are decoded one at a time and written to both datasets before being dropped:
    holding every episode's frames would cost ~50 MB each, i.e. tens of GB on the
    500-episode target datasets.
    """
    src_dir = Path(src_dir)
    splits = json.loads(Path(splits_path).read_text())
    episodes = splits["episodes"]
    ep_ids = sorted(episodes, key=int)
    if not ep_ids:
        return f"{splits['env_name']}: nothing to write"

    t0 = time.time()
    task_dir = src_dir.parent.parent  # .../atomic/<Task>
    date = src_dir.parent.name
    out_dirs = {
        skill: task_dir.parent / f"{task_dir.name}_{skill}" / date / "lerobot"
        for skill in SU.SKILLS
    }

    # Instruction ids in first-seen order, matching how lerobot assigns task indices as
    # episodes are added, so the parquet column agrees with meta/tasks.jsonl.
    task_to_id = {skill: {} for skill in SU.SKILLS}
    for ep_id in ep_ids:
        for skill in SU.SKILLS:
            lang = episodes[ep_id][f"{skill}_task"]
            task_to_id[skill].setdefault(lang, len(task_to_id[skill]))
    task_name_idx = {skill: len(task_to_id[skill]) for skill in SU.SKILLS}

    # peek at one frame to learn the image shape
    _, probe_videos = source_paths(src_dir, int(ep_ids[0]))
    with av.open(str(probe_videos[CAMERAS[0]])) as container:
        img_shape = next(container.decode(video=0)).to_ndarray(format="rgb24").shape

    datasets = {}
    try:
        for skill, out_dir in out_dirs.items():
            if out_dir.exists():
                shutil.rmtree(out_dir)
            datasets[skill] = LU.LerobotDatasetWrapper.create(
                repo_id=out_dir,
                robot_type="PandaOmron",
                fps=FPS,
                features=build_features(img_shape),
                image_writer_threads=IMAGE_WRITER_THREADS,
                image_writer_processes=IMAGE_WRITER_PROCESSES,
            )

        for out_idx, ep_id in enumerate(ep_ids):
            ep = episodes[ep_id]
            ep_idx = int(ep_id)
            parquet_path, videos = source_paths(src_dir, ep_idx)
            df = pd.read_parquet(parquet_path)
            states = LU.get_episode_states(src_dir, ep_idx)
            frames = {cam: decode_video(p) for cam, p in videos.items()}
            ep_meta_src = LU.get_episode_meta(src_dir, ep_idx)
            model_gz = src_dir / "extras" / f"episode_{ep_idx:06d}" / "model.xml.gz"

            for skill in SU.SKILLS:
                lang = ep[f"{skill}_task"]
                write_episode(
                    datasets[skill], ep, skill, frames, df,
                    task_to_id[skill][lang], task_name_idx[skill],
                )
                lo, hi = ep[skill]
                ep_meta = dict(ep_meta_src)
                ep_meta["lang"] = lang
                ep_meta["skill"] = {
                    "skill": skill,
                    "obj": ep["obj"],
                    "receptacle": ep["target"] if skill == "place" else None,
                    "src_task": splits["env_name"],
                    "src_episode": ep_idx,
                    "src_range": [lo, hi],
                    "t_grasp": ep["t_grasp"],
                    "t_moved": ep["t_moved"],
                    "t_success": ep["t_success"],
                }
                LU.save_extra_demo_info_raw(
                    out_dirs[skill], states[lo : hi + 1], ep_meta, model_gz, out_idx
                )
            del frames

        # env metadata deliberately still names the ORIGINAL task, so playback and the
        # chained evaluator rebuild the real scene.
        src_meta = json.loads((src_dir / "extras" / "dataset_meta.json").read_text())
        for skill, out_dir in out_dirs.items():
            meta = dict(src_meta)
            meta["total"] = int(datasets[skill].meta.total_frames)
            (out_dir / "extras" / "dataset_meta.json").write_text(json.dumps(meta, indent=4))
            add_task_name(out_dir, splits["env_name"], task_name_idx[skill])
            LU.add_groot_specific_metadata(out_dir.parent)
            shutil.rmtree(out_dir / "images", ignore_errors=True)
    finally:
        # Release the image-writer pools. A worker handles many datasets in sequence and
        # LeRobotDataset never shuts its pool down on its own, so without this every job
        # leaves its processes behind: observed 45 live writers on the slow target split and
        # 67 on the faster pretrain split, which exhausted RAM and all 7 GB of swap. In a
        # finally block because a failed job must not leak either.
        for ds in datasets.values():
            ds.stop_image_writer()

    return (
        f"{splits['env_name']}: {len(ep_ids)} episodes -> pick + place "
        f"in {time.time() - t0:.0f}s"
    )


def worker(job_queue, result_queue):
    while True:
        try:
            src_dir, splits_path = job_queue.get_nowait()
        except Exception:
            return
        try:
            result_queue.put(process_dataset(src_dir, splits_path))
        except Exception as exc:
            traceback.print_exc()
            result_queue.put(f"FAILED {src_dir}: {type(exc).__name__}: {exc}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", default=SU.PICK_PLACE_TASKS)
    p.add_argument("--split", nargs="+", default=["pretrain", "target"])
    p.add_argument("--num_procs", type=int, default=8)
    p.add_argument("--cache_dir", default=None)
    args = p.parse_args()

    jobs = []
    for split in args.split:
        for task in args.tasks:
            meta = get_ds_meta(task, split, "human")
            if meta is None:
                continue
            src = Path(meta["path"])
            cache = Path(args.cache_dir) if args.cache_dir else src.parent / "skill_cache"
            splits_path = cache / f"{task}_{split}_splits.json"
            if splits_path.exists():
                jobs.append((str(src), str(splits_path)))

    print(f"{len(jobs)} datasets to materialize with {args.num_procs} workers")

    ctx = mp.get_context("spawn")
    job_queue, result_queue = ctx.Queue(), ctx.Queue()
    for j in jobs:
        job_queue.put(j)
    procs = [
        ctx.Process(target=worker, args=(job_queue, result_queue))
        for _ in range(min(args.num_procs, len(jobs)))
    ]
    for pr in procs:
        pr.start()
    for _ in jobs:
        print(result_queue.get(), flush=True)
    for pr in procs:
        pr.join()


if __name__ == "__main__":
    main()
