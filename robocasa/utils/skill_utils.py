"""
Shared definitions for the pick / place skill split.

Both the offline splitter (extract_grasp_signals.py -> select_split_points.py) and the
online chained evaluator import from here, so the criterion that cuts the training data is
literally the same code as the criterion that hands off between policies at rollout time.
"""

import numpy as np

import robocasa.utils.object_utils as OU
from robocasa.scripts.dataset_scripts.playback_utils import _format_cat_as_lang

# ---------------------------------------------------------------------------
# thresholds (20 Hz data)
# ---------------------------------------------------------------------------

MOVE_DZ = 0.02  # metres the object's height must change to count as picked up
MOVE_WINDOW = 60  # frames after the grasp in which that must happen (3.0 s)
MIN_GRASP_RUN = 5  # ignore grasp blips shorter than this
GAP_CLOSE = 5  # bridge dropouts up to this many frames
PICK_TAIL_PAD = 10  # frames kept after t_moved in the pick segment
PLACE_TAIL_PAD = 15  # frames kept after t_success in the place segment
MIN_SEG_LEN = 32  # reject degenerate segments (horizon 10 + n_obs 2, with slack)

# per-frame signals cached by extract_grasp_signals.py and consumed by select_split_points.py
SIGNAL_KEYS = ["held", "held_loose", "obj_z", "gdist", "success", "reward", "grip_cmd"]


# ---------------------------------------------------------------------------
# grasp / move predicates
# ---------------------------------------------------------------------------


def is_holding_obj(env, obj_name="obj"):
    """
    True when the object is genuinely held: both fingerpads are in contact with it.

    Deliberately *not* OU.check_obj_grasped. That helper ANDs a plain gripper/object
    contact test with `both finger joints < 0.035`, and the fixed threshold does not
    survive RoboCasa's object range: measured over real demos, finger qpos during an
    unambiguous grasp runs 0.023 (cereal) to 0.041 (juice, mayonnaise), so the threshold
    silently rejects every wide object. Fingerpad contact is size-independent, and it is
    already stricter than a whole-gripper contact test, which would also fire on a knuckle
    brushing the object.

    Still jittery frame to frame, so callers working over a whole trajectory should close
    short gaps afterwards (see close_gaps).
    """
    if obj_name not in env.objects:
        return False
    return env._check_grasp(
        gripper=env.robots[0].gripper["right"], object_geoms=env.objects[obj_name]
    )


def touches_obj(env, obj_name="obj"):
    """
    Weaker fallback: any gripper geom in contact with the object.

    Needed because fingerpad contact is structurally unavailable for handled objects. A
    ladle or measuring cup is grasped by its handle, and in RoboCasa's demos that registers
    on one pad at most: all 12 rejected PickPlaceCounterToDrawer demos are ladles and
    measuring cups with zero strict-contact frames but 76-169 contiguous loose ones. On its
    own this would also fire on a knuckle brushing the object, so callers must pair it with
    the displacement test, which a brush does not pass.
    """
    if obj_name not in env.objects:
        return False
    return env.check_contact(env.robots[0].gripper["right"], env.objects[obj_name])


def obj_pos(env, obj_name="obj"):
    """World position of an object's body."""
    return np.array(env.sim.data.body_xpos[env.obj_body_id[obj_name]])


def gripper_obj_dist(env, obj_name="obj"):
    """Distance from the end effector site to the object."""
    eef = env.sim.data.site_xpos[env.robots[0].eef_site_id["right"]]
    return float(np.linalg.norm(eef - obj_pos(env, obj_name)))


class GraspMoveDetector:
    """
    Online form of the offline split criterion, for use during rollouts. Kept here so the
    chained evaluator's handoff fires on exactly the condition that ended the pick segments
    in training.

    Latches the object's height when it is first held, then fires once the object has been
    held continuously for MIN_GRASP_RUN steps and its height has changed by MOVE_DZ in
    either direction. A dropped grasp resets the run counter but keeps the latched height,
    so a regrasp does not move the reference.

    The displacement is deliberately unsigned. Half the PickPlace tasks carry the object
    *downwards* (cabinet -> counter drops it ~45 cm), and an upward-only test throws those
    demos away. A failed grasp or a grasp on a distractor still leaves the target object's
    height unchanged, so the test keeps its original purpose.
    """

    def __init__(self, obj_name="obj"):
        self.obj_name = obj_name
        self.z0 = None
        self.run = 0
        self.fired = False
        self.t = None
        self._step = 0
        self._ever_strict = False

    def update(self, env):
        # Same two tiers the splitter uses: prefer fingerpad contact, fall back to any
        # gripper contact for handled objects that can never satisfy it. The displacement
        # requirement below is what keeps the fallback honest.
        strict = is_holding_obj(env, self.obj_name)
        self._ever_strict |= strict
        held = strict or (not self._ever_strict and touches_obj(env, self.obj_name))
        z = obj_pos(env, self.obj_name)[2]

        if held:
            self.run += 1
            if self.z0 is None:
                self.z0 = z
        else:
            self.run = 0

        if not self.fired and self.run >= MIN_GRASP_RUN and self.z0 is not None:
            if abs(z - self.z0) >= MOVE_DZ:
                self.fired = True
                self.t = self._step

        self._step += 1
        return self.fired


# ---------------------------------------------------------------------------
# trajectory helpers (pure numpy, used by select_split_points.py)
# ---------------------------------------------------------------------------


def close_gaps(mask, max_gap=GAP_CLOSE):
    """Fill runs of False no longer than max_gap that sit between two True values."""
    mask = np.asarray(mask, dtype=bool).copy()
    (idx,) = np.where(mask)
    if len(idx) < 2:
        return mask
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            mask[a:b] = True
    return mask


def true_runs(mask, min_len=1):
    """Maximal runs of True as a list of (start, end_exclusive)."""
    mask = np.asarray(mask, dtype=bool)
    padded = np.concatenate(([False], mask, [False]))
    edges = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s >= min_len]


# ---------------------------------------------------------------------------
# slot extraction
# ---------------------------------------------------------------------------

# task -> the receptacle the object ends up in/on. A plain string is used verbatim as the
# noun phrase; "obj:<name>" means "use the category of the object cfg called <name>", which
# is how tasks whose receptacle is a movable object (a pan, a plate, a bowl) get filled in.
#
# Granularity matches what each task's _check_success actually tests, and the wording
# follows each task's own get_ep_meta in
# robocasa/environments/kitchen/atomic/kitchen_pick_place.py.
#
# There is no source slot: pick is pick(obj). The object is identified by category, and
# where it currently sits is visible in the images.
PICK_PLACE_TARGETS = {
    "PickPlaceCounterToCabinet": "cabinet",
    "PickPlaceCabinetToCounter": "counter",
    "PickPlaceCounterToSink": "sink",
    "PickPlaceSinkToCounter": "obj:container",
    "PickPlaceCounterToMicrowave": "microwave",
    "PickPlaceMicrowaveToCounter": "obj:container",
    "PickPlaceCounterToOven": "oven",
    "PickPlaceCounterToStove": "obj:container",
    "PickPlaceStoveToCounter": "obj:container",
    "PickPlaceToasterToCounter": "obj:plate",
    "PickPlaceCounterToToasterOven": "toaster oven",
    "PickPlaceToasterOvenToCounter": "obj:container",
    "PickPlaceCounterToStandMixer": "stand mixer bowl",
    "PickPlaceFridgeShelfToDrawer": "fridge drawer",
    "PickPlaceFridgeDrawerToShelf": "fridge shelf",
    "PickPlaceCounterToDrawer": "drawer",
    "PickPlaceDrawerToCounter": "counter",
    "PickPlaceCounterToBlender": "blender",
}

PICK_PLACE_TASKS = sorted(PICK_PLACE_TARGETS)


def _obj_cat_lang(ep_meta, cfg_name):
    """Formatted category of the object cfg named cfg_name, or None if it is absent."""
    for cfg in ep_meta.get("object_cfgs", []):
        if cfg.get("name") == cfg_name:
            return _format_cat_as_lang(cfg.get("info", {}).get("cat", ""))
    return None


def _resolve(spec, ep_meta):
    """Turn a table entry into a noun phrase."""
    if spec.startswith("obj:"):
        lang = _obj_cat_lang(ep_meta, spec[4:])
        if not lang:
            raise ValueError(f"episode has no object cfg named {spec[4:]!r}")
        return lang
    return spec


def make_skill_slots(env_name, ep_meta):
    """
    Structured conditioning slots for one episode.

    Returns {"obj": ..., "target": ...} as bare noun phrases. pick uses obj alone; place
    uses both.

    We never parse ep_meta["lang"]: five of the eighteen tasks store a place-only or
    non-parametric sentence, and PickPlaceToasterToCounter never names the object at all.
    Everything here comes from object_cfgs plus the table above.
    """
    if env_name not in PICK_PLACE_TARGETS:
        raise KeyError(f"{env_name} is not a PickPlace task")

    obj = _obj_cat_lang(ep_meta, "obj")
    if not obj:
        raise ValueError("episode has no object cfg named 'obj'")

    return {"obj": obj, "target": _resolve(PICK_PLACE_TARGETS[env_name], ep_meta)}


# ---------------------------------------------------------------------------
# the structured task string carried through the LeRobot datasets
# ---------------------------------------------------------------------------

SKILLS = ("pick", "place")


def slots_to_task_string(skill, slots):
    """
    Encode a skill's slots as the LeRobot per-episode `task` string.

        pick  | obj: beer
        place | obj: beer | recep: cabinet

    The dataset class splits this back apart and embeds each noun phrase separately, which
    is what makes obj and receptacle independently swappable at test time.
    """
    assert skill in SKILLS, skill
    if skill == "pick":
        return f"pick | obj: {slots['obj']}"
    return f"place | obj: {slots['obj']} | recep: {slots['target']}"


def parse_task_string(task):
    """
    Inverse of slots_to_task_string.

    Returns (skill, obj, recep), where recep is None for pick.
    """
    parts = [p.strip() for p in task.split("|")]
    skill = parts[0]
    if skill not in SKILLS:
        raise ValueError(f"unknown skill in task string: {task!r}")
    if not parts[1].startswith("obj:"):
        raise ValueError(f"malformed skill task string: {task!r}")
    obj = parts[1][len("obj:"):].strip()

    if skill == "pick":
        if len(parts) != 2:
            raise ValueError(f"pick task string must have exactly one slot: {task!r}")
        return skill, obj, None

    if len(parts) != 3 or not parts[2].startswith("recep:"):
        raise ValueError(f"malformed place task string: {task!r}")
    return skill, obj, parts[2][len("recep:"):].strip()
