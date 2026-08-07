"""
Step 2 of the pick/place split: turn the signal caches from extract_grasp_signals.py into
concrete pick / place frame ranges.

Pure numpy, no simulator, so it runs in seconds and can be re-run freely while tuning the
thresholds in robocasa.utils.skill_utils.

Example:
    python -m robocasa.scripts.dataset_scripts.select_split_points --split pretrain target
"""

import argparse
import json
from pathlib import Path

import numpy as np

import robocasa.utils.skill_utils as SU
from robocasa.utils.dataset_registry_utils import get_ds_meta


def split_episode(sig, T):
    """
    Choose the pick / place ranges for one episode.

    Returns a dict of indices, or {"reject": reason}. Ranges are inclusive of both ends.
    """
    # next.reward as recorded at collection time, not env._check_success() re-evaluated on
    # replay. They agree on most tasks, but not all: PickPlaceCounterToBlender checks
    # obj_inside_of(..., th=0.01), and that tolerance does not survive state restoration —
    # 85 of its 106 demos have a recorded success that the replayed predicate misses.
    success = sig["reward"] > 0
    if not success.any():
        return {"reject": "never_succeeds"}
    t_success = int(np.argmax(success))

    # Two tiers of contact. Fingerpad contact is the precise signal, but handled objects
    # (ladles, measuring cups) are grasped by the handle and never register on both pads, so
    # fall back to any gripper contact when the strict tier yields nothing usable.
    def moved_after(t_grasp):
        """First frame within the window where the object's height has changed enough."""
        z0 = sig["obj_z"][t_grasp]
        window = sig["obj_z"][t_grasp : t_grasp + SU.MOVE_WINDOW]
        hits = np.flatnonzero(np.abs(window - z0) >= SU.MOVE_DZ)
        return t_grasp + int(hits[0]) if len(hits) else None

    t_grasp = t_moved = None
    n_runs = 0
    saw_grasp = False
    for key in ("held", "held_loose"):
        held = SU.close_gaps(sig[key] > 0, SU.GAP_CLOSE)
        runs = SU.true_runs(held, SU.MIN_GRASP_RUN)
        # The transport grasp is the last run that *starts* before success. A human who
        # re-grasps to nudge the object after placing it would otherwise hand us the
        # adjustment. Well defined because every PickPlace._check_success conjoins
        # gripper_obj_far, so no run can straddle t_success.
        candidates = [r for r in runs if r[0] < t_success]
        saw_grasp |= bool(candidates)
        # Require the object to actually move once grasped: this is what rejects closing on
        # a distractor, a grasp that never took, and (for the loose tier) a mere brush.
        # Unsigned, because half these tasks carry the object downwards.
        for run in reversed(candidates):
            hit = moved_after(int(run[0]))
            if hit is not None:
                t_grasp, t_moved, n_runs = int(run[0]), hit, len(runs)
                break
        if t_grasp is not None:
            break

    if t_grasp is None:
        return {"reject": "no_move" if saw_grasp else "no_grasp_before_success"}

    # Ending pick at t_moved rather than a fixed offset from t_grasp keeps the pick policy's
    # terminal states matched to the runtime handoff predicate even when the lift is slow.
    # Truncating place at t_success drops the idle tail every human demo has, which would
    # otherwise teach the place policy to stall.
    pick = (0, min(t_moved + SU.PICK_TAIL_PAD, T - 1))
    place = (t_grasp, min(t_success + SU.PLACE_TAIL_PAD, T - 1))

    for name, (a, b) in (("pick", pick), ("place", place)):
        if b - a + 1 < SU.MIN_SEG_LEN:
            return {"reject": f"{name}_too_short"}

    return {
        "t_grasp": t_grasp,
        "t_moved": t_moved,
        "t_success": t_success,
        "pick": [pick[0], pick[1]],
        "place": [place[0], place[1]],
        "n_grasp_runs": n_runs,
        "overlap": pick[1] - place[0] + 1,
    }


def process_cache(npz_path):
    """Apply split_episode to every episode in one signal cache."""
    npz_path = Path(npz_path)
    data = np.load(npz_path)
    meta = json.loads(npz_path.with_suffix(".json").read_text())
    slots_by_ep = {s["episode"]: s for s in meta["slots"]}

    ep_len = data["ep_len"]
    ep_index = data["ep_index"]
    starts = np.concatenate(([0], np.cumsum(ep_len)))

    episodes, rejected = {}, {}
    for i, ep in enumerate(ep_index):
        a, b = int(starts[i]), int(starts[i + 1])
        sig = {k: data[k][a:b] for k in SU.SIGNAL_KEYS if k in data}
        out = split_episode(sig, int(ep_len[i]))
        if "reject" in out:
            rejected[str(int(ep))] = out["reject"]
            continue
        slots = slots_by_ep[int(ep)]
        out["obj"] = slots["obj"]
        out["target"] = slots["target"]
        out["pick_task"] = SU.slots_to_task_string("pick", slots)
        out["place_task"] = SU.slots_to_task_string("place", slots)
        episodes[str(int(ep))] = out

    n_ok = len(episodes)
    summary = {
        "n_episodes": int(len(ep_index)),
        "n_ok": n_ok,
        "n_rejected": len(rejected),
        "reject_rate": round(len(rejected) / max(len(ep_index), 1), 4),
    }
    if n_ok:
        lens = np.array([[e["pick"][1] - e["pick"][0] + 1,
                          e["place"][1] - e["place"][0] + 1,
                          e["overlap"]] for e in episodes.values()], dtype=float)
        totals = np.array([int(ep_len[list(ep_index).index(int(k))]) for k in episodes])
        summary.update(
            mean_pick_frac=round(float((lens[:, 0] / totals).mean()), 3),
            mean_place_frac=round(float((lens[:, 1] / totals).mean()), 3),
            mean_overlap_frac=round(float((lens[:, 2] / totals).mean()), 3),
            mean_overlap_frames=round(float(lens[:, 2].mean()), 1),
            n_multi_grasp=int(sum(e["n_grasp_runs"] > 1 for e in episodes.values())),
        )
    return {
        "env_name": meta["env_name"],
        "dataset": meta["dataset"],
        "params": {
            k: getattr(SU, k)
            for k in ("MOVE_DZ", "MOVE_WINDOW", "MIN_GRASP_RUN", "GAP_CLOSE",
                      "PICK_TAIL_PAD", "PLACE_TAIL_PAD", "MIN_SEG_LEN")
        },
        "summary": summary,
        "episodes": episodes,
        "rejected": rejected,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", default=SU.PICK_PLACE_TASKS)
    p.add_argument("--split", nargs="+", default=["pretrain", "target"])
    p.add_argument("--cache_dir", default=None)
    args = p.parse_args()

    rows = []
    for split in args.split:
        for task in args.tasks:
            meta = get_ds_meta(task, split, "human")
            if meta is None:
                continue
            ds = Path(meta["path"])
            cache = Path(args.cache_dir) if args.cache_dir else ds.parent / "skill_cache"
            npz = cache / f"{task}_{split}_signals.npz"
            if not npz.exists():
                continue

            result = process_cache(npz)
            out = cache / f"{task}_{split}_splits.json"
            out.write_text(json.dumps(result, indent=2))
            rows.append((task, split, result["summary"]))

    print(f"{'task':32s} {'split':9s} {'ok':>5s} {'rej':>4s} {'rate':>6s} "
          f"{'pick':>6s} {'place':>6s} {'ovlp':>6s} {'multi':>6s}")
    for task, split, s in rows:
        print(f"{task:32s} {split:9s} {s['n_ok']:5d} {s['n_rejected']:4d} "
              f"{s['reject_rate']:6.1%} {s.get('mean_pick_frac', 0):6.2f} "
              f"{s.get('mean_place_frac', 0):6.2f} {s.get('mean_overlap_frac', 0):6.2f} "
              f"{s.get('n_multi_grasp', 0):6d}")

    tot_ok = sum(s["n_ok"] for _, _, s in rows)
    tot_rej = sum(s["n_rejected"] for _, _, s in rows)
    print(f"\ntotal: {tot_ok} usable episodes, {tot_rej} rejected "
          f"({tot_rej / max(tot_ok + tot_rej, 1):.1%})")

    reasons = {}
    for task, split, _ in rows:
        cache = Path(get_ds_meta(task, split, "human")["path"]).parent / "skill_cache"
        rej = json.loads((cache / f"{task}_{split}_splits.json").read_text())["rejected"]
        for reason in rej.values():
            reasons[reason] = reasons.get(reason, 0) + 1
    if reasons:
        print("reject reasons:", dict(sorted(reasons.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
