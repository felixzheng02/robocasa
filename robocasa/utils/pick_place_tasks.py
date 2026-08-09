"""
RoboCasa's own PickPlace task set, and the skill names its skill datasets are keyed by.

A description of what the simulator ships: which 18 `PickPlace*` tasks exist and, for each,
which fixture the object starts on and which it must end in. `skill_dataset_registry` names
every dataset `<task>_<skill>`, so the skill names are part of that registry's contract and
travel with the table.

This lives on the simulator side for a hard reason: `robocasa/utils/dataset_registry.py`
imports `skill_dataset_registry`, which needs these names. Were they to live in a module,
`import robocasa` would depend on that module and would fail outright in the plain
`robocasa` env, which has no policy code installed.

The *methodology* keyed off this table -- how a demo is split, how slots are resolved into
language -- is an experiment choice and lives in `diffusion_policy.skills.skill_utils`.
"""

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

SKILLS = ("pick", "place")
