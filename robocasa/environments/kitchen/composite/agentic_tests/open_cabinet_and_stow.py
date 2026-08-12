"""
Tasks written for this workspace's agentic pipeline, not part of upstream RoboCasa.

They live under `agentic_tests/` so that a `git pull` conflict here is unmistakable, and so
nobody mistakes one of these for a benchmark task the leaderboard numbers were measured on.
"""

from robocasa.environments.kitchen.kitchen import *


class OpenCabinetAndStow(Kitchen):
    """
    Open a closed cabinet, then stow an object from the counter inside it.

    Written to give the VLM planner a task that genuinely requires two skills. Every atomic
    `PickPlace*` task pre-opens its target fixture -- `PickPlaceCounterToCabinet` calls
    `self.cab.open_door(env=self)` in `_setup_scene` -- so "open the cabinet, then place into
    it" is a no-op followed by a pick-and-place in every task RoboCasa ships. This task is
    that one line inverted.

    It is `PickPlaceCounterToCabinet` with exactly two changes:

    1. `_setup_scene` closes the door instead of opening it.
    2. `cab_id` defaults to `CABINET_WITH_DOOR` rather than `CABINET`, which is the fixture
       type `OpenCabinet` itself selects from. It guarantees the cabinet actually has a door
       to open, and keeps the "Open the cabinet door." dispatch in distribution for a policy
       trained on that task.

    Everything else -- the counter reference, the robot base reference, and all three object
    configurations including both distractors -- is copied verbatim from
    `PickPlaceCounterToCabinet`, so the scene a policy sees is the one it was trained on.

    Success deliberately does NOT check the door. It is the unmodified
    `PickPlaceCounterToCabinet` predicate, so opening the cabinet is *required* to succeed
    but is not separately credited, and the number stays a plain task-success rate. If a
    rollout ever succeeds without the door opening, the door is not physically blocking and
    the task is broken -- worth checking rather than assuming.

    Args:
        cab_id (FixtureType): which cabinet to target. Must be a type that has a door.

        obj_groups (str): object groups to sample the stowed object from.

        exclude_obj_groups (str): object groups to exclude from that sampling.
    """

    def __init__(
        self,
        cab_id=FixtureType.CABINET_WITH_DOOR,
        obj_groups="all",
        exclude_obj_groups=None,
        *args,
        **kwargs,
    ):
        self.cab_id = cab_id
        self.obj_groups = obj_groups
        self.exclude_obj_groups = exclude_obj_groups
        super().__init__(*args, **kwargs)

    def _setup_kitchen_references(self):
        """
        Setup the kitchen references: the cabinet to stow the object in, and the counter it
        starts on.
        """
        super()._setup_kitchen_references()
        self.cab = self.register_fixture_ref("cab", dict(id=self.cab_id))
        self.counter = self.register_fixture_ref(
            "counter", dict(id=FixtureType.COUNTER, ref=self.cab)
        )
        self.init_robot_base_ref = self.cab

    def get_ep_meta(self):
        """
        Get the episode metadata, including the language description of the task.

        This string is the *only* source of the task text the VLM planner and monitor see:
        it travels `lang` -> `annotation.human.task_description` -> `env_server` -> both
        prompts. It does **not** reach the VLA, whose per-skill instructions come from
        `modules/vlm_planning/skills.py`, and it does not reach `_check_success`. So the
        wording is free to change -- deliberately so, since what the planner is asked to
        decompose is a knob of the experiment, not a fact about the scene. The flip side:
        nothing checks that the text and the success predicate still describe the same task.

        Two constraints on any rewording:

        1. It must name the sampled object. Otherwise the planner has nothing to bind its
           object argument to, and `verify_task_env.py` fails the seed on `lang_names_obj`.
           Hence the f-string -- without the prefix the placeholder ships literally.
        2. It must stay under 256 characters and inside
           `gym_wrapper.ALLOWED_LANGUAGE_CHARSET` (no `-`, `"`, `/`, `;`), which the
           observation space declares but nothing enforces.

        A sentence about opening the cabinet is optional here. `go_no_go_vla.py` drops one
        if present and uses the rest as its place-phase instruction.
        """
        ep_meta = super().get_ep_meta()
        obj_lang = self.get_obj_lang()
        ep_meta["lang"] = f"Place the {obj_lang} on the counter into cabinet."
        return ep_meta

    def _setup_scene(self):
        """
        Reset simulation internal configurations, then close the cabinet door.

        This is the whole point of the task. `PickPlaceCounterToCabinet` opens it here.
        """
        super()._setup_scene()
        self.cab.close_door(env=self)

    def _get_obj_cfgs(self):
        """
        Object configurations, copied from `PickPlaceCounterToCabinet`: the target object in
        the front area of the counter, one distractor elsewhere on the counter, and one
        distractor at the back of the cabinet.

        The in-cabinet distractor is placed geometrically and does not depend on the door
        being open, but it is the reason the closing door needs checking -- see the class
        docstring.
        """
        cfgs = []
        cfgs.append(
            dict(
                name="obj",
                obj_groups=self.obj_groups,
                exclude_obj_groups=self.exclude_obj_groups,
                graspable=True,
                placement=dict(
                    fixture=self.counter,
                    sample_region_kwargs=dict(
                        ref=self.cab,
                    ),
                    size=(0.60, 0.30),
                    pos=("ref", -1.0),
                    offset=(0.0, 0.10),
                ),
            )
        )

        # distractors
        cfgs.append(
            dict(
                name="distr_counter",
                obj_groups="all",
                placement=dict(
                    fixture=self.counter,
                    sample_region_kwargs=dict(
                        ref=self.cab,
                    ),
                    size=(1.0, 0.30),
                    pos=("ref", -1.0),
                    offset=(0.0, 0.30),
                ),
            )
        )
        cfgs.append(
            dict(
                name="distr_cab",
                obj_groups="all",
                placement=dict(
                    fixture=self.cab,
                    size=(1.0, 0.20),
                    pos=(None, 1.0),
                    offset=(0.0, 0.0),
                ),
            )
        )

        return cfgs

    def _check_success(self):
        """
        Check if the object ended up inside the cabinet with the gripper clear of it.

        Identical to `PickPlaceCounterToCabinet._check_success`, and identical on purpose:
        the door state is not part of it.

        Returns:
            bool: True if the task is successful, False otherwise
        """
        obj_inside_cab = OU.obj_inside_of(self, "obj", self.cab)
        gripper_obj_far = OU.gripper_obj_far(self)
        return obj_inside_cab and gripper_obj_far
