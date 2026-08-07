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

from robocasa.utils.skill_utils import PICK_PLACE_TASKS, SKILLS


def _skill_paths(entry, task, skill):
    """Rewrite a task's human_path folders to point at its skill dataset."""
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
    """Return an OrderedDict of <Task>_pick / <Task>_place registry entries."""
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
    """Task-set lists naming the skill datasets that exist for each split."""

    def names(skill, split):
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
