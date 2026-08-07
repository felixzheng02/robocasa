"""
Step 1 of the pick/place split: replay every demo in the simulator and record the
per-frame signals that determine where the pick ends and the place begins.

This is the only expensive step (it rebuilds the MuJoCo scene once per episode, ~7 s), so
it is kept separate from the actual choice of split points. Re-tuning a threshold means
re-running select_split_points.py over the cache this writes, which takes seconds.

No rendering happens here, so no GL context is needed.

Example:
    python -m robocasa.scripts.dataset_scripts.extract_grasp_signals \\
        --split pretrain --num_procs 6
"""

import argparse
import json
import multiprocessing as mp
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import robosuite

import robocasa.utils.lerobot_utils as LU
import robocasa.utils.skill_utils as SU
from robocasa.scripts.dataset_scripts.playback_dataset import reset_to
from robocasa.utils.dataset_registry_utils import get_ds_meta

def make_env(dataset_dir):
    """Build the env this dataset was recorded in. No renderer, no camera obs."""
    env_meta = LU.get_env_metadata(dataset_dir)
    kwargs = dict(env_meta["env_kwargs"])
    kwargs["env_name"] = env_meta["env_name"]
    kwargs["has_renderer"] = False
    kwargs["has_offscreen_renderer"] = False
    kwargs["use_camera_obs"] = False
    return robosuite.make(**kwargs), env_meta["env_name"]


def episode_signals(env, dataset_dir, ep_idx):
    """Replay one episode densely and return its per-frame signals plus its slots."""
    states = LU.get_episode_states(dataset_dir, ep_idx)
    ep_meta = LU.get_episode_meta(dataset_dir, ep_idx)
    model_xml = LU.get_episode_model_xml(dataset_dir, ep_idx)

    parquet = sorted(dataset_dir.glob(f"data/*/episode_{ep_idx:06d}.parquet"))
    assert len(parquet) == 1, f"expected one parquet for episode {ep_idx}, got {parquet}"
    df = pd.read_parquet(parquet[0])
    assert len(df) == len(states), (
        f"episode {ep_idx}: {len(df)} parquet rows but {len(states)} sim states"
    )

    # the expensive part: reload the scene for this episode
    reset_to(env, {"model": model_xml, "ep_meta": json.dumps(ep_meta), "states": states[0]})

    T = len(states)
    out = {k: np.zeros(T, dtype=np.float32) for k in SU.SIGNAL_KEYS}
    for t in range(T):
        reset_to(env, {"states": states[t]})
        out["held"][t] = SU.is_holding_obj(env)
        # diagnostic only: any gripper geom touching the object, fingerpads or not
        out["held_loose"][t] = env.check_contact(env.robots[0].gripper["right"], env.objects["obj"])
        out["obj_z"][t] = SU.obj_pos(env)[2]
        out["gdist"][t] = SU.gripper_obj_dist(env)
        out["success"][t] = env._check_success()

    # sim-free cross-checks straight from the parquet.
    # next.reward is stored as a scalar per row; reshape keeps us safe either way.
    out["reward"] = np.asarray(df["next.reward"].tolist(), dtype=np.float32).reshape(-1)
    # action column is in parquet order, where index 11 is gripper_close
    out["grip_cmd"] = np.asarray([a[11] for a in df["action"]], dtype=np.float32)

    return out, SU.make_skill_slots(env.__class__.__name__, ep_meta)


def process_dataset(dataset_dir, out_path):
    """Replay a whole dataset and write one signals cache."""
    dataset_dir = Path(dataset_dir)
    env, env_name = make_env(dataset_dir)
    n_eps = len(LU.get_episodes(dataset_dir))

    per_signal = {k: [] for k in SU.SIGNAL_KEYS}
    ep_len, slots, failed = [], [], {}

    t0 = time.time()
    for ep_idx in range(n_eps):
        try:
            sig, sl = episode_signals(env, dataset_dir, ep_idx)
        except Exception as exc:
            failed[str(ep_idx)] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
            continue
        for k in SU.SIGNAL_KEYS:
            per_signal[k].append(sig[k])
        ep_len.append(len(sig["held"]))
        slots.append({"episode": ep_idx, **sl})

    env.close()

    arrays = {k: np.concatenate(per_signal[k]) for k in SU.SIGNAL_KEYS} if ep_len else {}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        ep_len=np.asarray(ep_len, dtype=np.int64),
        ep_index=np.asarray([s["episode"] for s in slots], dtype=np.int64),
        **arrays,
    )
    out_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "env_name": env_name,
                "dataset": str(dataset_dir),
                "n_episodes": n_eps,
                "slots": slots,
                "failed": failed,
                "seconds": round(time.time() - t0, 1),
            },
            indent=2,
        )
    )
    return f"{env_name}: {len(ep_len)}/{n_eps} episodes in {time.time() - t0:.0f}s"


def worker(job_queue, result_queue):
    while True:
        try:
            dataset_dir, out_path = job_queue.get_nowait()
        except Exception:
            return
        try:
            result_queue.put(process_dataset(dataset_dir, Path(out_path)))
        except Exception as exc:
            traceback.print_exc()
            result_queue.put(f"FAILED {dataset_dir}: {type(exc).__name__}: {exc}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", default=SU.PICK_PLACE_TASKS)
    p.add_argument("--split", nargs="+", default=["pretrain", "target"])
    p.add_argument("--num_procs", type=int, default=6)
    p.add_argument(
        "--cache_dir",
        default=None,
        help="where to write signal caches (default: <dataset>/../skill_cache)",
    )
    args = p.parse_args()

    jobs = []
    for split in args.split:
        for task in args.tasks:
            meta = get_ds_meta(task, split, "human")
            if meta is None:
                continue
            ds = Path(meta["path"])
            if not ds.exists():
                print(f"skip {task}/{split}: not downloaded")
                continue
            cache = Path(args.cache_dir) if args.cache_dir else ds.parent / "skill_cache"
            jobs.append((str(ds), str(cache / f"{task}_{split}_signals.npz")))

    print(f"{len(jobs)} datasets to process with {args.num_procs} workers")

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
