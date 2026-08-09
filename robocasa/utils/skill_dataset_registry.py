"""
Registry entries for the pick / place skill datasets produced by
materialize_skill_datasets.py.

These are derived mechanically from the PickPlace entries in ATOMIC_TASK_DATASETS: a skill
dataset lives beside its parent, with the task folder renamed <Task>_pick / <Task>_place,
so the only thing that changes is one path segment.

dataset_registry.py folds these in *after* it has snapshotted TASK_SET_REGISTRY, which
keeps every pre-existing task set and dataset soup byte-identical.
"""

from collections import OrderedDict

from robocasa.utils.pick_place_tasks import PICK_PLACE_TASKS, SKILLS


def _skill_paths(entry, task, skill):
    """
    Point one task's registry paths at its skill dataset instead of its parent dataset.

    A skill dataset sits beside the dataset it was cut from, with only the task folder
    renamed, so deriving the path is a single path-segment rewrite rather than a new entry
    written by hand.

    Inputs
    ------
    entry : dict
        One `ATOMIC_TASK_DATASETS` entry. Read for its optional `"pretrain"` and `"target"`
        sub-dicts, each of which may carry a `"human_path"`.
    task : str
        The parent task name, e.g. `"PickPlaceCounterToCabinet"`.
    skill : str
        Either `"pick"` or `"place"`.

    Outputs
    -------
    paths : dict[str, dict]
        Keyed by split name, at most `{"pretrain": ..., "target": ...}`. Each value is
        `{"human_path": <rewritten path>}`. A split the parent does not define is left out
        entirely, so an empty dict means this task has no datasets at all.

    Procedure
    ---------
    1. For each of the two split names, read the parent's `human_path`, if it has one.
    2. Skip that split when the path is missing.
    3. Split the path on `/` and replace the second-to-last segment -- the task folder --
       with `<task>_<skill>`, turning `.../atomic/<Task>/<date>` into
       `.../atomic/<Task>_<skill>/<date>`.
    4. Rejoin and store it under the split name.
    5. Return the collected splits.
    """
    out = {}
    for split in ("pretrain", "target"):
        human_path = entry.get(split, {}).get("human_path")
        if human_path is None:
            continue
        # .../atomic/<Task>/<date>  ->  .../atomic/<Task>_<skill>/<date>
        parts = human_path.split("/")
        parts[-2] = f"{task}_{skill}"
        out[split] = dict(human_path="/".join(parts))
    return out


def build_skill_datasets(atomic_task_datasets):
    """
    Build the registry entries for every skill dataset, derived from their parent tasks.

    Nothing here is listed by hand: the entries are computed from the PickPlace tasks that
    already exist in the atomic registry, so a skill dataset cannot drift from the dataset it
    was cut out of.

    Inputs
    ------
    atomic_task_datasets : dict
        The `ATOMIC_TASK_DATASETS` registry: task name -> entry with a `"horizon"` and
        per-split path dicts.

    Outputs
    -------
    datasets : OrderedDict[str, dict]
        Keyed `"<Task>_pick"` / `"<Task>_place"`, in table order -- up to 36 entries for the
        18 PickPlace tasks. Each value has the parent's `"horizon"` plus whichever of
        `"pretrain"` / `"target"` that parent defined. Tasks absent from the input, or with
        no paths at all, are skipped rather than producing empty entries.

    Procedure
    ---------
    1. Walk the 18 PickPlace task names in sorted order.
    2. Skip any that the atomic registry does not define.
    3. For each of `"pick"` and `"place"`, rewrite the parent's paths for that skill.
    4. Skip the skill if that produced no splits.
    5. Store an entry inheriting the parent's `horizon` alongside the rewritten splits.
    6. Return the accumulated OrderedDict.

    Notes
    -----
    Inheriting `horizon` from the parent matters: it is the rollout budget the evaluators
    read, and it varies more than twofold across these tasks (450 to 1050 steps).
    """
    datasets = OrderedDict()
    for task in PICK_PLACE_TASKS:
        entry = atomic_task_datasets.get(task)
        if entry is None:
            continue
        for skill in SKILLS:
            splits = _skill_paths(entry, task, skill)
            if not splits:
                continue
            datasets[f"{task}_{skill}"] = dict(horizon=entry["horizon"], **splits)
    return datasets


def build_skill_task_sets(skill_datasets):
    """
    Group the skill datasets into the four named task sets used for training and evaluation.

    A task set is just a list of dataset names that training configs and dataset soups refer
    to by one label. Building them from what actually exists means there is no hard-coded
    list to fall out of date when a dataset is added or dropped.

    Inputs
    ------
    skill_datasets : dict[str, dict]
        As returned by `build_skill_datasets`: names like `"<Task>_pick"` mapped to entries
        whose keys record which splits that dataset has.

    Outputs
    -------
    task_sets : dict[str, list[str]]
        Exactly four keys -- `"pick_skill"`, `"place_skill"`, `"target_pick_skill"`,
        `"target_place_skill"` -- each a list of dataset names. The two pretrain sets hold
        18 entries each when every task materialised; the target sets hold 5 each. A set is
        an empty list, not a missing key, when nothing matches.

    Procedure
    ---------
    1. Define a helper that selects dataset names ending in a given skill and carrying a
       given split.
    2. Apply it for pick and place on the pretrain split.
    3. Apply it again for pick and place on the target split.
    4. Return the four lists under their task-set names.
    """

    def names(skill, split):
        """
        Select the dataset names matching one skill and one split.

        Inputs
        ------
        skill : str
            `"pick"` or `"place"`. Matched against the end of each dataset name.
        split : str
            `"pretrain"` or `"target"`. A dataset matches only if it defines this split.

        Outputs
        -------
        matches : list[str]
            Dataset names, in the order they appear in `skill_datasets`. Empty if none match.

        Procedure
        ---------
        1. Walk the enclosing `skill_datasets` mapping in order.
        2. Keep names ending in `_<skill>` whose entry also contains the split key.
        """
        return [
            k
            for k in skill_datasets
            if k.endswith(f"_{skill}") and split in skill_datasets[k]
        ]

    return dict(
        pick_skill=names("pick", "pretrain"),
        place_skill=names("place", "pretrain"),
        target_pick_skill=names("pick", "target"),
        target_place_skill=names("place", "target"),
    )
