"""
Run a RoboCasa rollout that takes no actions, and ask a grasp detector what it sees each step.

The robot is commanded a zero action every step, so nothing is executed and nothing is
scored. The point is to watch the *detector*, not the policy: what does a 6-DoF grasp model
propose on a real kitchen scene, and does it propose the same thing twice?

That last question is the whole reason this script exists. With no actions the scene is
static, so the per-step clouds are near-identical and any variation in the output is the
detector's own nondeterminism rather than a change in the world. A stable detector traces
the same grasps every step; a jittery one does not. The overlay video and the
`top_translation_spread` field in the summary are both built to show that.

Requires two processes, because `robocasa` asserts numpy 2.2.5 while graspnet's pointnet2
kernels need torch 2.0.1 on numpy 1.x -- nothing can import both:

    # terminal 1, graspnet-baseline env
    python graspnet-baseline/grasp_server.py --checkpoint logs/log_rs/checkpoint.tar

    # terminal 2, robocasa env
    MUJOCO_GL=egl python robocasa/scripts/eval_grasp_rollout.py \
        --task PickPlaceCounterToCabinet --num_rollouts 1 --steps 60

Outputs land in `--output_dir`: one `.npz` of per-step grasps per rollout, an overlay `.mp4`
per rollout, and a `summary.json` across all of them.
"""

import argparse
import json
import os
import time

import numpy as np

import robosuite.utils.camera_utils as CU
from robocasa.utils import grasp_client as GC
from robocasa.utils import grasp_filters as GF
from robocasa.utils import grasp_perception as GP
from robocasa.utils.env_helpers import base_env, create_env

# graspnetAPI's own gripper model, so the overlay matches what the detector means by a grasp.
# `depth_base` is how far the fingers extend *behind* the grasp point, `tail_length` the stub
# drawn back along the approach axis to make the approach direction readable at a glance.
DEPTH_BASE, TAIL_LENGTH = 0.02, 0.04


def gripper_wireframe(t, R, width, depth):
    """
    Build the line segments that draw one grasp as a two-finger gripper.

    Inputs
    ------
    t : np.ndarray, `(3,)`
        Grasp translation in the camera frame, metres.
    R : np.ndarray, `(3, 3)`
        Grasp rotation; columns are `[approach, closing, ortho]`.
    width : float
        Jaw opening in metres.
    depth : float
        How far the fingers reach past the grasp point, metres.

    Outputs
    -------
    segments : np.ndarray, `(4, 2, 3)`
        Four segments -- left finger, right finger, the bar joining them, and the tail --
        each a pair of camera-frame endpoints in metres.

    Procedure
    ---------
    1. Lay the gripper out in its own frame, x along approach and y along closing.
    2. Rotate into the camera frame and translate to the grasp point.
    """
    half, back = width / 2.0, -DEPTH_BASE
    local = np.array([
        [[back, -half, 0], [depth, -half, 0]],                  # left finger
        [[back, +half, 0], [depth, +half, 0]],                  # right finger
        [[back, -half, 0], [back, +half, 0]],                   # bar joining the fingers
        [[back, 0, 0], [back - TAIL_LENGTH, 0, 0]],             # tail, shows approach dir
    ], dtype=np.float64)
    return local @ R.T + t


def draw_grasps(rgb, grasps, K, max_draw=20, colour=None, thickness=1):
    """
    Overlay projected grasp wireframes onto a camera image.

    Inputs
    ------
    rgb : np.ndarray, `(H, W, 3)`, uint8
        The camera image. Not modified in place.
    grasps : np.ndarray, `(M, 17)`
        Grasps from `grasp_client.detect`, already sorted by descending score.
    K : np.ndarray, `(3, 3)`
        Intrinsics of the camera that produced `rgb`.
    max_draw : int
        Draw at most this many of the top-scoring grasps. More than about 20 turns the
        frame into a solid mat of lines and stops being readable.
    colour : tuple of int or None
        Force one RGB colour for every grasp. None scores each one by confidence.
    thickness : int
        Line width. Raise it to make the selected grasp stand out from the candidates.

    Outputs
    -------
    frame : np.ndarray, `(H, W, 3)`, uint8
        A copy of `rgb` with the grasps drawn on it, warmer colours for higher scores.

    Procedure
    ---------
    1. Copy the image and take the top `max_draw` grasps.
    2. Draw them worst-first, so the best grasp ends up on top of the pile.
    3. Project each wireframe and skip any segment with an endpoint behind the camera.
    """
    import cv2

    frame = np.ascontiguousarray(rgb.copy())
    h, w = frame.shape[:2]

    for g in reversed(grasps[:max_draw]):
        t, R, width, score = GC.grasp_pose(g)
        segs = gripper_wireframe(t, R, width, float(g[3]))
        uv, valid = GP.project_points(segs.reshape(-1, 3), K)
        uv, valid = uv.reshape(4, 2, 2), valid.reshape(4, 2)

        s = float(np.clip(score, 0.0, 1.0))
        # red = confident, blue = not, unless the caller forces one colour
        line_colour = colour or (int(255 * s), 40, int(255 * (1 - s)))
        for (p0, p1), ok in zip(uv, valid):
            if not ok.all():
                continue
            if not (-w < p0[0] < 2 * w and -h < p0[1] < 2 * h):  # guard cv2 against wild ints
                continue
            cv2.line(frame, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), line_colour,
                     thickness, cv2.LINE_AA)
    return frame


def draw_mask_outline(rgb, mask, colour=(60, 255, 60)):
    """
    Outline the segmented object, so the video shows what the detector was actually given.

    Drawn as an outline rather than a tint because the grasp wireframes sit on top of it and
    a filled overlay would hide exactly the pixels worth looking at.

    Inputs
    ------
    rgb : np.ndarray, `(H, W, 3)`, uint8
        Camera image. Not modified in place.
    mask : np.ndarray, `(H, W)`, bool
        Object mask from `grasp_perception.object_mask`.
    colour : tuple of int
        RGB line colour.

    Outputs
    -------
    frame : np.ndarray, `(H, W, 3)`, uint8
        A copy with the mask boundary traced.

    Procedure
    ---------
    1. Return the image untouched if the mask is empty.
    2. Trace the mask's external contours and stroke them.
    """
    import cv2

    frame = np.ascontiguousarray(rgb.copy())
    if not mask.any():
        return frame
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(frame, contours, -1, colour, 1, cv2.LINE_AA)
    return frame


def object_category(be, obj_key):
    """
    Read the human-readable category of a task object, for labelling only.

    Inputs
    ------
    be : robosuite Kitchen env
        Already unwrapped.
    obj_key : str
        Key into `env.objects`, e.g. `"obj"`.

    Outputs
    -------
    category : str
        e.g. `"paprika"`. Falls back to `obj_key` if the episode meta is unavailable --
        `objects[key].name` is not it, that is literally the string `"obj"`.
    """
    try:
        for cfg in be.get_ep_meta().get("object_cfgs", []):
            if cfg.get("name") == obj_key:
                return str(cfg["info"]["cat"])
    except Exception:
        pass
    return obj_key


def annotate(frame, lines):
    """
    Stamp a few lines of status text onto a frame.

    Inputs
    ------
    frame : np.ndarray, `(H, W, 3)`, uint8
        Modified in place.
    lines : list of str
        Rendered top-left, one per row.

    Outputs
    -------
    frame : np.ndarray, `(H, W, 3)`, uint8
        The same array, for chaining.
    """
    import cv2

    for i, text in enumerate(lines):
        y = 18 + 16 * i
        cv2.putText(frame, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3,
                    cv2.LINE_AA)
        cv2.putText(frame, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return frame


def zero_action(env):
    """
    Build the do-nothing action for a RoboCasa gym env.

    The action space is a Dict, so a bare `np.zeros` of the wrong shape silently broadcasts
    or raises depending on the key. Deriving it from the space keeps this correct if the
    robot or controller changes.

    Inputs
    ------
    env : gymnasium.Env
        The env from `create_env`, whose `action_space` is a Dict of Boxes.

    Outputs
    -------
    action : dict of np.ndarray
        Zeros matching every sub-space. Zero is neutral for the delta OSC position and
        rotation terms and for base motion, and leaves the gripper open -- PandaOmron's
        converter only closes above 0.5.
    """
    return {k: np.zeros(space.shape, dtype=np.float32)
            for k, space in env.action_space.spaces.items()}


def eef_position(be):
    """
    Read the end-effector site position, used only to confirm the robot really is still.

    Inputs
    ------
    be : robosuite Kitchen env
        Already unwrapped.

    Outputs
    -------
    pos : np.ndarray, `(3,)`
        World-frame position of the grip site, or NaNs if this robot has no such site.
    """
    try:
        sid = be.sim.model.site_name2id("gripper0_right_grip_site")
        return np.array(be.sim.data.site_xpos[sid], dtype=np.float64)
    except Exception:
        return np.full(3, np.nan)


def run_rollout(args, task, rollout_idx, rng):
    """
    Run one no-action rollout, querying the detector at every step.

    Inputs
    ------
    args : argparse.Namespace
        Parsed command line.
    task : str
        RoboCasa task class name, without the `robocasa/` prefix.
    rollout_idx : int
        Index within this task; added to `--seed` so scenes are reproducible.
    rng : np.random.Generator
        Drives cloud subsampling, so the client half is reproducible too.

    Outputs
    -------
    record : dict
        Per-step diagnostics plus the arrays to be written to the `.npz`, and the frames
        for the overlay video.

    Procedure
    ---------
    1. Build the env at `seed + rollout_idx` and reset it exactly once.
    2. Each step: capture, unproject, subsample, ask the detector, record, draw a frame.
    3. Step the env with a zero action and track how far the end-effector drifted.
    """
    seed = args.seed + rollout_idx
    env = create_env(split=args.split, env_name=task, seed=seed)
    env.reset()                       # exactly one reset: __init__ already did the first
    be = base_env(env)

    body_ids = GP.object_body_ids(be, args.object)
    category = object_category(be, args.object)

    if args.camera == "auto":
        camera, cam_px = GP.best_camera(be, body_ids, width=args.width, height=args.height,
                                        erode=args.erode)
    else:
        camera, cam_px = args.camera, None

    K, E = GP.camera_matrices(be.sim, camera, args.width, args.height)
    start_eef = eef_position(be)

    ik = None
    if args.ik:
        ik = GF.DLSIKSolver(be, restarts=args.ik_restarts, pos_tol=args.ik_pos_tol,
                            max_iters=args.ik_iters, seed=seed)

    steps, frames, all_grasps, step_index, selected = [], [], [], [], []
    for step in range(args.steps):
        rgb, dm, seg = GP.capture(be, camera, args.width, args.height)
        mask = GP.object_mask(be, seg, body_ids, erode=args.erode)
        raw = GP.depth_to_cloud(dm, K, max_range=args.max_range, mask=mask,
                                depth_tol=args.depth_tol)

        # An invisible object is a real outcome, not an error: skip the round trip and
        # record it, so `steps_with_no_grasp` separates "occluded" from "detector declined".
        if len(raw) == 0:
            grasps, latency = np.zeros((0, 17), dtype=np.float32), 0.0
        else:
            cloud = GP.sample_points(raw, args.num_point, rng=rng)
            t0 = time.time()
            grasps = GC.detect(cloud, url=args.url, num_point=args.num_point,
                               collision_thresh=args.collision_thresh, top_k=args.top_k)
            latency = time.time() - t0

        # Everything the camera sees except the target object -- what the gripper must not
        # hit. Built from the same depth map, so it needs no extra render.
        scene_world = None
        if args.collision_filter:
            scene_cam = GP.depth_to_cloud(dm, K, max_range=args.max_range, mask=~mask)
            scene_world = GP.cam_to_world(scene_cam, E)

        n_raw = len(grasps)
        if ik is not None:
            ik.sync()                 # seed IK from this step's actual arm configuration
        t1 = time.time()
        grasps, rejects = GF.apply_filters(
            grasps, E, scene_world=scene_world, ik=ik, max_width=args.max_width,
            max_up=args.max_up, collision_pad=args.collision_pad,
            max_collision_points=args.max_collision_points)
        filter_s = time.time() - t1

        # One pose to execute: the highest-scoring survivor.
        top = GF.select_best(grasps)
        if top is not None:
            t_w, R_w = GF.to_world(top[13:16], top[4:13].reshape(3, 3), E)
            sel_pos, sel_mat = GF.eef_pose(t_w, R_w)
            selected.append(top)
        else:
            sel_pos = sel_mat = None
            selected.append(np.full(17, np.nan, dtype=np.float32))

        steps.append({
            "step": step,
            "mask_px": int(mask.sum()),
            "n_points": int(len(raw)),
            "n_grasps_raw": int(n_raw),
            "n_grasps": int(len(grasps)),
            "rejects": rejects,
            "filter_s": round(filter_s, 4),
            "scene_points": int(len(scene_world)) if scene_world is not None else 0,
            "top_score": float(top[0]) if top is not None else None,
            "top_translation": top[13:16].astype(float).tolist() if top is not None else None,
            "top_width": float(top[1]) if top is not None else None,
            # The selected pose in world coordinates: what an executor would be handed.
            "selected_eef_pos": sel_pos.tolist() if sel_pos is not None else None,
            "selected_eef_mat": sel_mat.flatten().tolist() if sel_mat is not None else None,
            "detect_latency_s": round(latency, 4),
            "eef_drift_m": float(np.linalg.norm(eef_position(be) - start_eef)),
        })
        all_grasps.append(grasps)
        step_index.append(np.full(len(grasps), step, dtype=np.int32))

        if args.video:
            frame = draw_mask_outline(rgb, mask)
            frame = draw_grasps(frame, grasps, K, max_draw=args.draw_k)
            if top is not None:      # the chosen pose, drawn last and heavier
                frame = draw_grasps(frame, top[None], K, max_draw=1,
                                    colour=(255, 230, 0), thickness=2)
            r = steps[-1]["rejects"]
            annotate(frame, [
                f"{task}  seed {seed}  step {step}",
                f"target '{category}'  mask {int(mask.sum())} px  cloud {len(raw)} pts",
                f"grasps {len(grasps)}/{n_raw} kept   top "
                + (f"{top[0]:.3f}" if top is not None else "--")
                + f"   detect {latency*1000:.0f} ms",
                f"rejected  width {r['width']}  below {r['approach']}  "
                f"collide {r['collision']}  reach {r['reach']}",
            ])
            frames.append(frame)

        env.step(zero_action(env))

    env.close()
    return {"task": task, "seed": seed, "camera": camera, "camera_px": cam_px,
            "category": category, "steps": steps, "frames": frames,
            "selected": np.array(selected, dtype=np.float32) if selected
            else np.zeros((0, 17), dtype=np.float32),
            "grasps": np.concatenate(all_grasps) if all_grasps else np.zeros((0, 17)),
            "step_index": np.concatenate(step_index) if step_index else np.zeros(0, np.int32),
            "K": K, "E": E}


def summarise(record):
    """
    Reduce one rollout to the numbers that answer "is the detector stable here?".

    Inputs
    ------
    record : dict
        The output of `run_rollout`.

    Outputs
    -------
    summary : dict
        Grasp-count and score statistics, the spread of the top grasp's position across
        steps, and the end-effector drift.

    Procedure
    ---------
    1. Aggregate per-step counts and scores.
    2. Measure how far the top grasp's translation wanders, which is the stability signal
       the static scene was set up to expose.
    """
    steps = record["steps"]
    counts = np.array([s["n_grasps"] for s in steps], dtype=float)
    mask_px = np.array([s["mask_px"] for s in steps], dtype=float)
    n_points = np.array([s["n_points"] for s in steps], dtype=float)
    scores = np.array([s["top_score"] for s in steps if s["top_score"] is not None])
    tops = np.array([s["top_translation"] for s in steps
                     if s["top_translation"] is not None], dtype=float)

    spread = float(np.linalg.norm(tops - tops.mean(axis=0), axis=1).mean()) if len(tops) else None
    return {
        "task": record["task"],
        "seed": record["seed"],
        "category": record["category"],
        "camera": record["camera"],
        "steps": len(steps),
        "mask_px_mean": float(mask_px.mean()) if len(mask_px) else 0.0,
        "n_points_mean": float(n_points.mean()) if len(n_points) else 0.0,
        "steps_object_invisible": int((n_points == 0).sum()),
        "steps_with_no_grasp": int((counts == 0).sum()),
        "n_grasps_raw_mean": float(np.mean([s["n_grasps_raw"] for s in steps]))
        if steps else 0.0,
        "rejected_total": {k: int(sum(s["rejects"][k] for s in steps))
                           for k in ("width", "approach", "collision", "reach")},
        "filter_s_median": float(np.median([s["filter_s"] for s in steps]))
        if steps else None,
        "n_grasps_mean": float(counts.mean()) if len(counts) else 0.0,
        "n_grasps_min_max": [int(counts.min()), int(counts.max())] if len(counts) else [0, 0],
        "top_score_mean": float(scores.mean()) if len(scores) else None,
        "top_score_std": float(scores.std()) if len(scores) else None,
        "top_translation_spread_m": spread,
        "eef_drift_m": steps[-1]["eef_drift_m"] if steps else None,
        "detect_latency_s_median": float(np.median([s["detect_latency_s"] for s in steps]))
        if steps else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--task", nargs="+", default=["PickPlaceCounterToCabinet"],
                    help="one or more RoboCasa task names, no robocasa/ prefix")
    ap.add_argument("--split", default="pretrain")
    ap.add_argument("--seed", type=int, default=100000)
    ap.add_argument("--num_rollouts", type=int, default=1)
    ap.add_argument("--steps", type=int, default=60, help="env steps per rollout")
    ap.add_argument("--camera", default="auto",
                    help="'auto' picks whichever agentview camera sees the most object "
                         "pixels; or name one explicitly")
    ap.add_argument("--object", default="obj", help="which env.objects key to segment")
    ap.add_argument("--erode", type=int, default=2,
                    help="mask erosion iterations; removes ray-smeared silhouette points")
    ap.add_argument("--depth_tol", type=float, default=0.10,
                    help="drop masked pixels this far from the median depth, metres")
    ap.add_argument("--width", type=int, default=GP.CAPTURE_W)
    ap.add_argument("--height", type=int, default=GP.CAPTURE_H)
    ap.add_argument("--max_range", type=float, default=2.5, help="depth clip, metres")
    ap.add_argument("--url", default=GC.DEFAULT_URL)
    ap.add_argument("--num_point", type=int, default=20000)
    ap.add_argument("--collision_thresh", type=float, default=0.01,
                    help="negative disables server-side collision filtering")
    ap.add_argument("--top_k", type=int, default=50)

    # Execution filters, applied cheapest-first: width -> approach -> collision -> reach.
    ap.add_argument("--max_width", type=float, default=GF.PANDA_MAX_WIDTH,
                    help="jaw limit in metres; <=0 disables the width filter")
    ap.add_argument("--max_up", type=float, default=0.0,
                    help="largest tolerated upward component of the approach axis; "
                         "0 rejects every grasp approached from below")
    ap.add_argument("--no_collision_filter", dest="collision_filter", action="store_false",
                    help="skip the gripper-vs-scene point cloud check")
    ap.add_argument("--collision_pad", type=float, default=0.005,
                    help="inflate the gripper boxes by this many metres per side")
    ap.add_argument("--max_collision_points", type=int, default=0,
                    help="intruding scene points tolerated before a grasp is rejected")
    ap.add_argument("--no_ik", dest="ik", action="store_false",
                    help="skip the reachability check")
    ap.add_argument("--ik_restarts", type=int, default=2,
                    help="random re-seeds after the first attempt; blunts local minima")
    ap.add_argument("--ik_iters", type=int, default=80)
    ap.add_argument("--ik_pos_tol", type=float, default=5e-3)
    ap.add_argument("--draw_k", type=int, default=20, help="grasps drawn per overlay frame")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--no_video", dest="video", action="store_false")
    ap.add_argument("--save_cloud", action="store_true",
                    help="also store the per-step clouds; large, off by default")
    ap.add_argument("--output_dir", default="grasp_rollout_out")
    args = ap.parse_args()

    if os.environ.get("MUJOCO_GL") != "egl":
        print("warning: MUJOCO_GL is not 'egl'; offscreen rendering will likely fail at "
              "scene creation", flush=True)

    health = GC.probe(args.url)
    print(f"-> detector {health['backend']} sha {health['sha']} epoch {health['epoch']} "
          f"on {health['device']}", flush=True)

    os.makedirs(args.output_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    summaries = []

    for task in args.task:
        for i in range(args.num_rollouts):
            t0 = time.time()
            record = run_rollout(args, task, i, rng)
            summary = summarise(record)
            summary["wall_s"] = round(time.time() - t0, 1)
            summaries.append(summary)

            stem = os.path.join(args.output_dir, f"{task}_seed{record['seed']}")
            np.savez_compressed(f"{stem}.npz", grasps=record["grasps"],
                                step_index=record["step_index"], selected=record["selected"],
                                K=record["K"], E=record["E"])
            if args.video and record["frames"]:
                import imageio.v2 as imageio
                imageio.mimsave(f"{stem}.mp4", record["frames"], fps=args.fps,
                                macro_block_size=1)

            print(f"[{task} seed {record['seed']}] target '{summary['category']}' via "
                  f"{summary['camera']}: mask {summary['mask_px_mean']:.0f} px -> "
                  f"{summary['n_points_mean']:.0f} pts, grasps/step "
                  f"{summary['n_grasps_mean']:.1f} of {summary['n_grasps_raw_mean']:.1f} "
                  f"(min/max {summary['n_grasps_min_max']}), "
                  f"rejected {summary['rejected_total']}, "
                  f"top score {summary['top_score_mean']}, "
                  f"spread {summary['top_translation_spread_m']}, "
                  f"eef drift {summary['eef_drift_m']:.4f} m, "
                  f"{summary['wall_s']}s", flush=True)

    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump({"args": vars(args), "detector": health, "rollouts": summaries}, f, indent=2)
    print(f"-> wrote {args.output_dir}/summary.json ({len(summaries)} rollouts)", flush=True)


if __name__ == "__main__":
    main()
