"""
Panda kinematics and gripper geometry, read from the compiled MuJoCo model.

Facts about the *robot*, not about any grasping method: how wide the jaw opens, what volume
the hand occupies, and whether the arm can reach a pose. Any module that needs reachability
or a gripper-collision test wants these, so they live with the simulator rather than with
whichever project happened to need them first.

Every constant here was measured in a live env, not taken from a datasheet:
`finger_joint1` travels [0, 0.04] and `finger_joint2` [-0.04, 0], so the jaw opens 0.08 m.
"""

import numpy as np

# Panda's maximum jaw opening, metres: two fingers x 0.04 m of travel, measured from
# `jnt_range` on gripper0_right_finger_joint1/2.
PANDA_MAX_WIDTH = 0.08

# Gripper collision boxes in the eef site frame, read from MjModel: x is the closing axis,
# z the approach axis pointing towards the object. Finger extents come from the finger geom
# bounding boxes; the palm is the hand geom's box truncated to sit *behind* the finger bases,
# so the jaw gap itself is never treated as solid.
FINGER_HALF = np.array([0.0107, 0.0136, 0.0316])
FINGER_Z = -0.0208
PALM_HALF_XY = np.array([0.0316, 0.0487])
PALM_Z_MIN, PALM_Z_MAX = -0.1770, -0.0524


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

def gripper_clear(scene_world, pos, mat, width, pad=0.005, max_points=0):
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

    def solve(self, pos, mat, accept=None):
        """
        Solve for a joint configuration placing the site at a pose.

        Inputs
        ------
        pos : np.ndarray, `(3,)`
            Target site position, world frame.
        mat : np.ndarray, `(3, 3)`
            Target site orientation, world frame.
        accept : callable or None
            Extra condition a solution must satisfy, `accept(q) -> bool`. Solving alone only
            places the *site*; the rest of the arm can end up anywhere, including inside a
            counter. Pass a collision check here when the configuration itself has to be
            usable. `None` accepts the first converged solution.

        Outputs
        -------
        ok : bool
            True if an attempt converged inside both tolerances *and* satisfied `accept`.
        q : np.ndarray, `(7,)`
            The configuration reached. Meaningful only when `ok`; returned regardless so a
            caller can inspect a failure.

        Procedure
        ---------
        1. Try from the arm's current configuration, the cheapest seed and the one most
           likely to succeed for nearby targets.
        2. Retry from random configurations inside the joint limits until `restarts` is
           spent, returning the first solution that converges and is accepted.
        """
        seed_q = np.array(self.live.qpos[self.qadr], dtype=float)
        seeds = [seed_q] + [self.rng.uniform(self.limits[:, 0], self.limits[:, 1])
                            for _ in range(self.restarts)]
        q = seed_q
        for q0 in seeds:
            ok, q = self._attempt(q0, pos, mat)
            if ok and (accept is None or accept(q)):
                return True, q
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
        1. Defer to `solve` and discard the configuration it found.
        """
        return self.solve(pos, mat)[0]
