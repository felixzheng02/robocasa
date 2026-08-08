"""
Reject grasp proposals a real Panda could not, or should not, execute.

A detector scores grasps on local geometry alone. It does not know which arm will execute
them, where that arm's joints run out, or what else is in the room. These four filters add
that knowledge, cheapest first so the expensive ones see the fewest candidates:

    1. width      the jaw cannot open wider than the hardware allows
    2. approach   reject grasps approached from below
    3. collision  the gripper, placed at the pose, must not intersect the rest of the scene
    4. reach      an IK solution must exist with the base where it currently is

Applied in that order, not the order they are numbered above: width and approach are pure
arithmetic, collision is one vectorised box test, and IK is iterative. Reordering changes
only cost, never the set that survives.

Frames
------
Grasps arrive in the **camera** frame. Filters 2-4 are statements about the **world**, so
each grasp is lifted with the camera extrinsics before anything is tested.

The grasp-to-gripper mapping is a cyclic axis permutation, and it was measured in a live env
rather than assumed:

    graspnet:  approach = R[:,0]   closing = R[:,1]
    eef site:  approach = R[:,2]   closing = R[:,0]     (measured [0,0,1] and [1,0,0])

so `R_eef = R_grasp @ GRASP_TO_EEF`. Get this wrong and every pose is rotated 90 degrees
with no error raised anywhere. `gripper0_right_grip_site` also sits 3.6 mm from the fingerpad
midpoint, i.e. effectively *at* it, so the grasp point maps to the site with no tool offset.

Swapping the IK solver
----------------------
`DLSIKSolver` is deliberately behind a one-method interface: anything with
`.reachable(pos, mat) -> bool` works. To move to mink, implement that method over a
`mink.Configuration` plus a `FrameTask` and pass the instance in as `ik=`; nothing else in
this module or its callers changes. Note that mink is also a *local* differential method, so
it shares the false-unreachable failure mode that `restarts` exists to blunt.
"""

import numpy as np

# Columns permute: eef x <- grasp y, eef y <- grasp z, eef z <- grasp x. Determinant +1, so
# the result stays a right-handed rotation.
GRASP_TO_EEF = np.array([[0.0, 0.0, 1.0],
                         [1.0, 0.0, 0.0],
                         [0.0, 1.0, 0.0]])

# Panda's maximum jaw opening, metres.
PANDA_MAX_WIDTH = 0.08

# Gripper collision boxes in the eef site frame, read from MjModel: x is the closing axis,
# z the approach axis pointing towards the object. Finger extents come from the finger geom
# bounding boxes; the palm is the hand geom's box truncated to sit *behind* the finger bases,
# so the jaw gap itself is never treated as solid.
FINGER_HALF = np.array([0.0107, 0.0136, 0.0316])
FINGER_Z = -0.0208
PALM_HALF_XY = np.array([0.0316, 0.0487])
PALM_Z_MIN, PALM_Z_MAX = -0.1770, -0.0524


def to_world(t_cam, R_cam, E):
    """
    Lift a grasp pose from the camera frame into the world frame.

    Inputs
    ------
    t_cam : np.ndarray, `(3,)`
        Grasp translation in the camera frame, metres.
    R_cam : np.ndarray, `(3, 3)`
        Grasp rotation in the camera frame; columns `[approach, closing, ortho]`.
    E : np.ndarray, `(4, 4)`
        Camera-to-world transform from `grasp_perception.camera_matrices`.

    Outputs
    -------
    t_world : np.ndarray, `(3,)`
        Translation in world coordinates.
    R_world : np.ndarray, `(3, 3)`
        Rotation in world coordinates, same column meaning.
    """
    return E[:3, :3] @ t_cam + E[:3, 3], E[:3, :3] @ R_cam


def eef_pose(t_world, R_world):
    """
    Convert a world-frame grasp into the end-effector site pose that realises it.

    Inputs
    ------
    t_world : np.ndarray, `(3,)`
        Grasp translation in world coordinates.
    R_world : np.ndarray, `(3, 3)`
        Grasp rotation, columns `[approach, closing, ortho]`.

    Outputs
    -------
    pos : np.ndarray, `(3,)`
        Target position for `gripper0_right_grip_site`. Identical to `t_world`, since the
        site coincides with the fingerpad midpoint to 3.6 mm.
    mat : np.ndarray, `(3, 3)`
        Target orientation for the site, approach along its +z and closing along its +x.
    """
    return t_world, R_world @ GRASP_TO_EEF


def passes_width(width, max_width=PANDA_MAX_WIDTH):
    """
    Reject a grasp whose jaw opening exceeds the hardware limit.

    Inputs
    ------
    width : float
        Proposed opening in metres, column 1 of the grasp row.
    max_width : float
        Widest the gripper can open. Defaults to Panda's 0.08 m.

    Outputs
    -------
    ok : bool
        True if the gripper could open this far.

    Notes
    -----
    GraspNet's `width` is an inflated upper estimate, not a measurement -- `pred_decode`
    scales the regressed value by 1.2 and clamps it at `GRASP_MAX_WIDTH`. So this filter is
    conservative by construction: it rejects some grasps whose true required opening would
    have fitted.
    """
    return bool(width <= max_width)


def passes_approach(R_world, max_up=0.0):
    """
    Reject a grasp that would be approached from below.

    Inputs
    ------
    R_world : np.ndarray, `(3, 3)`
        Grasp rotation in world coordinates; column 0 is the approach axis, pointing from
        the gripper towards the object.
    max_up : float
        Largest tolerated upward component of the approach axis. 0.0 rejects anything with
        any upward travel; a small positive value permits slightly-rising approaches.

    Outputs
    -------
    ok : bool
        True if the gripper closes on the object moving downwards or horizontally.

    Procedure
    ---------
    1. Read the world-frame z component of the approach axis.
    2. Reject when it is positive, which means the gripper travels upward into the object
       and therefore started underneath it.
    """
    return bool(R_world[2, 0] <= max_up)


def gripper_boxes(width, pad=0.0):
    """
    Lay out the gripper's collision volume, in the eef site frame, at a given opening.

    Inputs
    ------
    width : float
        Jaw opening in metres. The finger inner faces are placed at +-width/2, so the
        volume reflects the pose the gripper would actually be in when it arrives.
    pad : float
        Inflate every box by this many metres per side. A little padding stands in for the
        point cloud's own sparsity -- a surface sampled every few millimetres can slip
        between two boxes that touch it in reality.

    Outputs
    -------
    boxes : list of (np.ndarray `(3,)`, np.ndarray `(3,)`)
        `(centre, half_extent)` pairs: left finger, right finger, palm.
    """
    half_open = width / 2.0
    fx = half_open + FINGER_HALF[0]
    finger_half = FINGER_HALF + pad
    palm_half = np.array([PALM_HALF_XY[0], PALM_HALF_XY[1],
                          (PALM_Z_MAX - PALM_Z_MIN) / 2.0]) + pad
    palm_centre = np.array([0.0, 0.0, (PALM_Z_MAX + PALM_Z_MIN) / 2.0])
    return [
        (np.array([-fx, 0.0, FINGER_Z]), finger_half),
        (np.array([+fx, 0.0, FINGER_Z]), finger_half),
        (palm_centre, palm_half),
    ]


def passes_collision(scene_world, pos, mat, width, pad=0.005, max_points=0):
    """
    Reject a grasp whose gripper would intersect the observed scene.

    Inputs
    ------
    scene_world : np.ndarray, `(N, 3)`
        World-frame points of everything *except* the target object. Empty is treated as
        collision-free.
    pos : np.ndarray, `(3,)`
        Eef site position for this grasp, from `eef_pose`.
    mat : np.ndarray, `(3, 3)`
        Eef site orientation for this grasp, from `eef_pose`.
    width : float
        Jaw opening the gripper will hold, metres.
    pad : float
        Box inflation in metres. Defaults to 5 mm.
    max_points : int
        Tolerate up to this many intruding points before declaring a collision. 0 means any
        single point rejects. Raise it if the depth map is noisy.

    Outputs
    -------
    ok : bool
        True if no more than `max_points` scene points fall inside the gripper volume.

    Procedure
    ---------
    1. Discard points far from the gripper with a cheap radius test.
    2. Rotate the survivors into the eef frame.
    3. Count points inside any of the three gripper boxes.

    Notes
    -----
    The robot's own arm is part of `scene_world` whenever the camera can see it, so a pose
    that buries the gripper in the robot's forearm is rejected too. That is usually what you
    want, but it means this filter is not purely about the environment.
    """
    if len(scene_world) == 0:
        return True

    boxes = gripper_boxes(width, pad=pad)
    reach = max(np.linalg.norm(c) + np.linalg.norm(h) for c, h in boxes)
    d = scene_world - pos
    near = scene_world[(d * d).sum(axis=1) < reach * reach]
    if len(near) == 0:
        return True

    local = (near - pos) @ mat          # world -> eef frame, mat's columns are eef axes
    hits = 0
    for centre, half in boxes:
        inside = (np.abs(local - centre) <= half).all(axis=1)
        hits += int(inside.sum())
        if hits > max_points:
            return False
    return hits <= max_points


class DLSIKSolver:
    """
    Damped least-squares inverse kinematics for a fixed-base arm, on a scratch MjData.

    Solves for the 6-DoF pose of one site using only the arm joints, iterating
    `dq = J^T (J J^T + lambda^2 I)^-1 e` with the joints clamped to their limits each step.
    The live simulation is never touched: all iteration happens in a private `MjData` seeded
    from the current state, so calling this mid-rollout cannot perturb the scene.

    Being a local method, it can report a reachable pose as unreachable by converging into a
    local minimum. `restarts` re-seeds from random configurations to blunt that; it does not
    eliminate it, and no differential IK solver (mink included) would.

    To replace with mink, provide any object exposing `reachable(pos, mat) -> bool`.
    """

    def __init__(self, env, site_name="gripper0_right_grip_site",
                 joint_names=tuple(f"robot0_joint{i}" for i in range(1, 8)),
                 pos_tol=5e-3, rot_tol=5e-2, max_iters=80, damping=0.08,
                 max_step=0.4, restarts=2, seed=0):
        """
        Inputs
        ------
        env : robosuite Kitchen env
            Already unwrapped. Supplies the compiled model and the current state.
        site_name : str
            Site whose pose is the IK target.
        joint_names : sequence of str
            The arm joints to solve over. The base is excluded, so "reachable" means
            "reachable without driving".
        pos_tol, rot_tol : float
            Convergence thresholds, metres and radians.
        max_iters : int
            Iterations per attempt.
        damping : float
            Levenberg damping. Larger is more stable near singularities and slower.
        max_step : float
            Per-iteration joint change cap, radians.
        restarts : int
            Extra attempts from random seeds after the first, which starts from the arm's
            current configuration.
        seed : int
            Seeds the restart sampling, so a run is reproducible.
        """
        import mujoco

        self._mj = mujoco
        self.model = env.sim.model._model
        self.live = env.sim.data._data
        self.data = mujoco.MjData(self.model)
        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, site_name)

        jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
                for n in joint_names]
        self.qadr = np.array([self.model.jnt_qposadr[j] for j in jids], dtype=int)
        self.dadr = np.array([self.model.jnt_dofadr[j] for j in jids], dtype=int)
        self.limits = np.array([self.model.jnt_range[j] for j in jids], dtype=float)

        self.pos_tol, self.rot_tol = pos_tol, rot_tol
        self.max_iters, self.damping = max_iters, damping
        self.max_step, self.restarts = max_step, restarts
        self.rng = np.random.default_rng(seed)

    def sync(self):
        """
        Copy the live simulation state into the scratch data.

        Call once per env step, before testing that step's grasps, so IK starts from the
        arm's actual configuration and the rest of the scene is current.
        """
        self.data.qpos[:] = self.live.qpos
        self.data.qvel[:] = 0.0
        self._mj.mj_forward(self.model, self.data)

    def _attempt(self, q0, target_pos, target_mat):
        """
        Run one damped least-squares descent from a given seed configuration.

        Inputs
        ------
        q0 : np.ndarray, `(7,)`
            Starting joint angles.
        target_pos : np.ndarray, `(3,)`
            Desired site position, world frame.
        target_mat : np.ndarray, `(3, 3)`
            Desired site orientation, world frame.

        Outputs
        -------
        ok : bool
            True if both tolerances were met.
        q : np.ndarray, `(7,)`
            The configuration reached, converged or not.
        """
        mj, m, d = self._mj, self.model, self.data
        q = np.clip(q0, self.limits[:, 0], self.limits[:, 1])

        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        q_tgt = np.zeros(4)
        q_cur = np.zeros(4)
        q_err = np.zeros(4)
        err_rot = np.zeros(3)
        mj.mju_mat2Quat(q_tgt, np.asarray(target_mat, dtype=float).flatten())

        for _ in range(self.max_iters):
            d.qpos[self.qadr] = q
            mj.mj_forward(m, d)

            err_pos = target_pos - d.site_xpos[self.site_id]
            mj.mju_mat2Quat(q_cur, d.site_xmat[self.site_id].copy())
            mj.mju_negQuat(q_cur, q_cur)
            mj.mju_mulQuat(q_err, q_tgt, q_cur)
            mj.mju_quat2Vel(err_rot, q_err, 1.0)

            if np.linalg.norm(err_pos) < self.pos_tol and np.linalg.norm(err_rot) < self.rot_tol:
                return True, q

            mj.mj_jacSite(m, d, jacp, jacr, self.site_id)
            J = np.vstack([jacp[:, self.dadr], jacr[:, self.dadr]])
            e = np.concatenate([err_pos, err_rot])
            JJt = J @ J.T + (self.damping ** 2) * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, e)
            q = np.clip(q + np.clip(dq, -self.max_step, self.max_step),
                        self.limits[:, 0], self.limits[:, 1])

        return False, q

    def reachable(self, pos, mat):
        """
        Decide whether the arm can place the site at this pose without moving the base.

        Inputs
        ------
        pos : np.ndarray, `(3,)`
            Target site position, world frame.
        mat : np.ndarray, `(3, 3)`
            Target site orientation, world frame.

        Outputs
        -------
        ok : bool
            True if any attempt converged inside both tolerances.

        Procedure
        ---------
        1. Try once from the arm's current configuration, which is the cheapest seed and the
           one most likely to succeed for nearby targets.
        2. Retry from random configurations inside the joint limits until `restarts` is spent.
        """
        seed_q = np.array(self.live.qpos[self.qadr], dtype=float)
        ok, _ = self._attempt(seed_q, pos, mat)
        if ok:
            return True
        for _ in range(self.restarts):
            q0 = self.rng.uniform(self.limits[:, 0], self.limits[:, 1])
            ok, _ = self._attempt(q0, pos, mat)
            if ok:
                return True
        return False


def select_best(grasps):
    """
    Choose the single grasp to execute, by detector score.

    Inputs
    ------
    grasps : np.ndarray, `(K, 17)`
        Surviving candidates, camera frame. Typically the output of `apply_filters`.

    Outputs
    -------
    best : np.ndarray, `(17,)` or None
        The highest-scoring row, or None if nothing survived filtering.

    Procedure
    ---------
    1. Return None when there are no candidates.
    2. Take the row with the largest value in column 0.

    Notes
    -----
    Uses an explicit argmax rather than taking row 0. The server does sort by descending
    score and `apply_filters` preserves that order, so the two agree today -- but this way
    the selection stays correct if either of those ever stops being true.

    The score is GraspNet's own confidence and is *not* calibrated: it ranks candidates
    within one frame and should not be compared across frames or read as a probability.
    """
    if len(grasps) == 0:
        return None
    return grasps[int(np.argmax(grasps[:, 0]))]


def apply_filters(grasps, E, scene_world=None, ik=None, max_width=PANDA_MAX_WIDTH,
                  max_up=0.0, collision_pad=0.005, max_collision_points=0):
    """
    Run every enabled filter over a step's grasps and report what survived and why.

    Inputs
    ------
    grasps : np.ndarray, `(M, 17)`
        Detector output, camera frame, sorted by descending score.
    E : np.ndarray, `(4, 4)`
        Camera-to-world transform.
    scene_world : np.ndarray, `(N, 3)` or None
        World-frame points of everything except the target object. None skips the collision
        filter entirely.
    ik : object or None
        Anything exposing `reachable(pos, mat) -> bool`. None skips the reachability filter.
    max_width : float
        Jaw limit in metres. Non-positive disables the width filter.
    max_up : float
        Largest tolerated upward component of the approach axis.
    collision_pad : float
        Gripper box inflation, metres.
    max_collision_points : int
        Intruding points tolerated before a grasp is called colliding.

    Outputs
    -------
    kept : np.ndarray, `(K, 17)`
        Survivors, in the input's score order.
    rejects : dict of str -> int
        How many grasps each filter removed, keyed `width`, `approach`, `collision`, `reach`.
        A grasp is counted against the first filter that rejected it, so the values sum to
        `M - K`.

    Procedure
    ---------
    1. Lift each grasp into the world frame and derive its eef pose.
    2. Test width, then approach, then collision, then reachability, stopping at the first
       failure so the expensive tests run on the fewest candidates.
    """
    rejects = {"width": 0, "approach": 0, "collision": 0, "reach": 0}
    if len(grasps) == 0:
        return grasps, rejects

    kept = []
    for g in grasps:
        width = float(g[1])
        if max_width > 0 and not passes_width(width, max_width):
            rejects["width"] += 1
            continue

        t_world, R_world = to_world(g[13:16], g[4:13].reshape(3, 3), E)
        if not passes_approach(R_world, max_up=max_up):
            rejects["approach"] += 1
            continue

        pos, mat = eef_pose(t_world, R_world)
        if scene_world is not None and not passes_collision(
                scene_world, pos, mat, width, pad=collision_pad,
                max_points=max_collision_points):
            rejects["collision"] += 1
            continue

        if ik is not None and not ik.reachable(pos, mat):
            rejects["reach"] += 1
            continue

        kept.append(g)

    kept = np.array(kept, dtype=np.float32) if kept else np.zeros((0, 17), dtype=np.float32)
    return kept, rejects
