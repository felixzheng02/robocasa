"""
Drive the arm's end-effector to a pose with the stock OSC controller.

Facts about the *controller*, not about any task. The arm runs `OSC_POSE` with
`input_type: "delta"` and `goal_update_mode: "achieved"`, so each step the goal is rebuilt
from the arm's current pose plus the delta you send. Commanding `clip(error / output_max,
+-1)` is therefore a saturated unity-gain law: outside 5 cm it moves at full rate, inside
5 cm the delta *is* the error, so the goal becomes exactly the target and the OSC impedance
(kp=150) closes the rest. Nothing to tune, no integrator to wind up.

The one thing that silently ruins it: `input_ref_frame` is `"base"`, and the base frame is
**not** the world frame. Measured on PickPlaceCounterToCabinet, `origin_ori[:,0] == [0,1,0]`
-- a `+x` command moves the end-effector along world `+y`. World-frame error must be rotated
by `origin_ori.T` before being sent, and that rotation is load-bearing, not defensive.

The gripper is binary and asymmetric: the wrapper closes it only when `action.gripper_close`
is at least 0.5, so the conventional -1/+1 leaves it open forever.
"""

import numpy as np

OUTPUT_MAX_POS = 0.05
OUTPUT_MAX_ROT = 0.5

GRIP_OPEN, GRIP_CLOSE = 0.0, 1.0


def controller(env_unwrapped):
    """
    Reach the arm's OSC controller, which owns the base reference frame.

    Inputs
    ------
    env_unwrapped : robosuite Kitchen env
        Already unwrapped.

    Outputs
    -------
    osc : controller object
        Exposes `origin_pos` and `origin_ori`, the frame deltas are interpreted in.
    """
    return env_unwrapped.robots[0].composite_controller.part_controllers["right"]


def servo_action(env, target_pos, target_mat, cur_pos, cur_mat, origin_ori, grip):
    """
    Build one delta action that drives the end-effector towards a pose.

    Inputs
    ------
    env : gymnasium.Env
        Supplies `action_space`, so the returned dict matches whatever the robot expects.
    target_pos : np.ndarray, `(3,)`
        Desired site position, world frame.
    target_mat : np.ndarray, `(3, 3)`
        Desired site orientation, world frame.
    cur_pos : np.ndarray, `(3,)`
        Current site position, world frame.
    cur_mat : np.ndarray, `(3, 3)`
        Current site orientation, world frame.
    origin_ori : np.ndarray, `(3, 3)`
        Base frame orientation in world, read off the controller.
    grip : float
        `GRIP_OPEN` or `GRIP_CLOSE`.

    Outputs
    -------
    action : dict of np.ndarray
        Zeros everywhere except the arm terms and the gripper. Base and torso stay still.
    pos_err : float
        Remaining position error in metres, for convergence and jam checks.

    Procedure
    ---------
    1. Rotate the world-frame position error into the base frame and scale by `output_max`.
    2. Turn the orientation error into an axis-angle vector, rotate it into the base frame
       and scale the same way.
    3. Clip both to the action range and assemble the dict.
    """
    import robosuite.utils.transform_utils as T

    err_w = np.asarray(target_pos) - np.asarray(cur_pos)
    pos_cmd = np.clip((origin_ori.T @ err_w) / OUTPUT_MAX_POS, -1.0, 1.0)

    err_mat = np.asarray(target_mat) @ np.asarray(cur_mat).T
    axis_angle = T.quat2axisangle(T.mat2quat(err_mat))
    rot_cmd = np.clip((origin_ori.T @ axis_angle) / OUTPUT_MAX_ROT, -1.0, 1.0)

    action = {k: np.zeros(s.shape, dtype=np.float32)
              for k, s in env.action_space.spaces.items()}
    action["action.end_effector_position"][:] = pos_cmd
    action["action.end_effector_rotation"][:] = rot_cmd
    action["action.gripper_close"][:] = grip
    return action, float(np.linalg.norm(err_w))
