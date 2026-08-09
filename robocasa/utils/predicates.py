"""
Predicates over a RoboCasa env's physical state.

Facts the *simulator* can answer -- is the gripper holding the object, is it touching it,
where is it, how far is the hand from it. No task, no skill boundary, no experiment: any
module that scores a rollout needs these, so they live with the simulator.

The methodology built on top of them -- what counts as a completed pick, how a demo is split
into skills -- is an experiment choice and lives in
`diffusion_policy.skills.skill_utils`.
"""

import numpy as np

import robocasa.utils.object_utils as OU

def is_holding_obj(env, obj_name="obj"):
    """
    Strict grasp test: True when both fingerpads are in contact with the object.

    This is the preferred of the two contact tiers used throughout the split criterion.

    Inputs
    ------
    env : robosuite Kitchen env
        Already unwrapped (see `robocasa.utils.env_helpers.base_env`). Read at its current
        simulation step; nothing is stepped or mutated.
    obj_name : str
        Key into `env.objects`. Defaults to `"obj"`, the manipulation target in every
        PickPlace task.

    Outputs
    -------
    held : bool
        True if the named object exists and both fingerpads touch it. False if the object is
        absent from this scene, rather than raising.

    Procedure
    ---------
    1. Return False immediately if `obj_name` is not among the scene's objects.
    2. Ask the env whether the right gripper has a fingerpad grasp on that object's geoms.

    Notes
    -----
    Deliberately *not* `OU.check_obj_grasped`. That helper ANDs a plain gripper/object contact
    test with `both finger joints < 0.035`, and the fixed threshold does not survive RoboCasa's
    object range: measured over real demos, finger qpos during an unambiguous grasp runs 0.023
    (cereal) to 0.041 (juice, mayonnaise), so the threshold silently rejects every wide object.
    Fingerpad contact is size-independent, and already stricter than a whole-gripper contact
    test, which would also fire on a knuckle brushing the object.

    The signal is jittery frame to frame, so callers working over a whole trajectory should
    close short gaps afterwards -- see `close_gaps`.
    """
    if obj_name not in env.objects:
        return False
    return env._check_grasp(
        gripper=env.robots[0].gripper["right"], object_geoms=env.objects[obj_name]
    )


def touches_obj(env, obj_name="obj"):
    """
    Loose grasp test: True when any gripper geom touches the object.

    This is the fallback contact tier, used only when the strict fingerpad test never fires
    for an episode.

    Inputs
    ------
    env : robosuite Kitchen env
        Already unwrapped. Read at its current simulation step; nothing is stepped or mutated.
    obj_name : str
        Key into `env.objects`. Defaults to `"obj"`.

    Outputs
    -------
    touching : bool
        True if the named object exists and any part of the right gripper contacts it.
        False if the object is absent from this scene, rather than raising.

    Procedure
    ---------
    1. Return False immediately if `obj_name` is not among the scene's objects.
    2. Ask the env whether the right gripper contacts that object at all.

    Notes
    -----
    Needed because fingerpad contact is structurally unavailable for handled objects. A ladle
    or measuring cup is grasped by its handle, and in RoboCasa's demos that registers on one
    pad at most: all 12 rejected `PickPlaceCounterToDrawer` demos were ladles and measuring
    cups with zero strict-contact frames but 76-169 contiguous loose ones.

    On its own this would also fire on a knuckle brushing the object, so callers **must** pair
    it with the displacement test -- a brush does not move an object 2 cm.
    """
    if obj_name not in env.objects:
        return False
    return env.check_contact(env.robots[0].gripper["right"], env.objects[obj_name])


def obj_pos(env, obj_name="obj"):
    """
    Read an object's body position in world coordinates.

    Inputs
    ------
    env : robosuite Kitchen env
        Already unwrapped. Read at its current simulation step.
    obj_name : str
        Key into `env.obj_body_id`. Defaults to `"obj"`. Unlike the contact helpers this
        raises `KeyError` on an unknown name rather than returning a default.

    Outputs
    -------
    pos : np.ndarray, `(3,)`, float64
        World-frame `(x, y, z)` in metres. A fresh copy, safe to keep across sim steps --
        the underlying MuJoCo buffer is overwritten in place on every step.

    Procedure
    ---------
    1. Look up the MuJoCo body id for the named object.
    2. Index the simulation's body position buffer with it.
    3. Copy the row into a new array and return it.
    """
    return np.array(env.sim.data.body_xpos[env.obj_body_id[obj_name]])


def gripper_obj_dist(env, obj_name="obj"):
    """
    Straight-line distance from the right end effector to an object.

    Cached per frame as the `gdist` signal, where it serves as a soft cross-check on the
    contact tiers -- a "grasp" reported at 30 cm of separation is a bug, not a grasp.

    Inputs
    ------
    env : robosuite Kitchen env
        Already unwrapped. Read at its current simulation step.
    obj_name : str
        Key into `env.obj_body_id`. Defaults to `"obj"`.

    Outputs
    -------
    dist : float
        Euclidean distance in metres between the end effector site and the object's body
        origin. Always non-negative.

    Procedure
    ---------
    1. Read the world position of the right end effector site.
    2. Read the object's body position via `obj_pos`.
    3. Return the norm of the difference as a plain float.

    Notes
    -----
    Measured to the object's body *origin*, not its surface, so the value at contact is
    non-zero and varies with object size.
    """
    eef = env.sim.data.site_xpos[env.robots[0].eef_site_id["right"]]
    return float(np.linalg.norm(eef - obj_pos(env, obj_name)))
