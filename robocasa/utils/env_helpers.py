"""
Make a RoboCasa gym env, and dig back down to the robosuite env underneath it.

These two helpers live here rather than in a downstream project because neither has any
project content: `create_env` is a wrapper over robocasa's *own* gym registration
(robocasa/__init__.py -> wrappers/gym_wrapper.py:register), and `base_env` unwinds the
gym wrapper stack that same registration creates. The package that registers the envs is
the natural place to offer a helper for making and unwrapping one.

They were previously defined in the diffusion-policy repo, which meant every consumer --
including grasp evaluation, which never instantiates a policy -- had to import from it.
That was the last edge tying the grasp project to the diffusion policy, and importing
`create_env` from its old home dragged in wandb, torch, h5py, dill, CLIP and the whole
training stack for a seven-line `gym.make`.
"""

import gymnasium as gym

import robocasa  # noqa: F401  (import registers the robocasa/* gym env ids)


def create_env(split, env_name, seed=None):
    """
    A RoboCasa kitchen env as a gym env.

    `split` selects the object-instance and scene split ("pretrain" / "target" / "all" /
    None); `seed` seeds scene sampling, so the same seed reproduces the same layout and
    object set. Callers that need results comparable across runs should pass one.
    """
    return gym.make(f"robocasa/{env_name}", split=split, seed=seed)


def base_env(wrapper):
    """
    Dig out the underlying robosuite Kitchen env, which owns the predicates.

    Accepts anything with a `.env` chain -- a raw gym env or a further wrapper around one.

    Stops at the first object exposing `_check_success`. That is deliberate and not the
    bare robosuite env: gymnasium's `Wrapper.__getattr__` refuses to forward names starting
    with an underscore, so the gymnasium layers all peel away, while `RoboCasaGymEnv` has an
    unrestricted forwarder and therefore answers for `_check_success`, `sim`, `robots`,
    `objects`, `obj_body_id` and the rest. The returned object behaves as the Kitchen env
    for every attribute callers use.
    """
    env = wrapper.env if hasattr(wrapper, "env") else wrapper
    while not hasattr(env, "_check_success"):
        if hasattr(env, "env"):
            env = env.env
        elif hasattr(env, "unwrapped") and env.unwrapped is not env:
            env = env.unwrapped
        else:
            raise RuntimeError("could not find the robosuite env under the wrapper")
    return env
