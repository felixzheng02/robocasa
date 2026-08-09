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
    Make one RoboCasa kitchen task as a gym env.

    Inputs
    ------
    split : str or None
        Which object-instance and scene split to draw from: `"pretrain"`, `"target"`,
        `"all"`, or `None`. Pretrain and target use disjoint scenes and object instances, so
        this is what keeps a target score meaningful.
    env_name : str
        A task class name such as `"PickPlaceCounterToCabinet"`, without the `robocasa/`
        prefix -- this function adds it.
    seed : int or None
        Seeds scene sampling, so the same seed reproduces the same layout and object set.
        Pass one whenever results must be comparable across runs or checkpoints.
        `None` means a freshly sampled scene every call.

    Outputs
    -------
    env : gymnasium.Env
        The registered `robocasa/<env_name>` env, not yet reset. It is a wrapper stack, not
        the robosuite env -- use `base_env` to reach the predicates underneath.

    Procedure
    ---------
    1. Prefix the task name with `robocasa/` to form the registered gym id.
    2. Call `gym.make` with the split and seed passed straight through.

    Notes
    -----
    `MUJOCO_GL=egl` must be set in the environment for headless rendering. Without it this
    call still succeeds and the failure appears later, at scene creation.
    """
    return gym.make(f"robocasa/{env_name}", split=split, seed=seed)


def base_env(wrapper):
    """
    Dig down through a gym wrapper stack to the robosuite Kitchen env that owns the predicates.

    Success checks, contact queries and object poses all live on the robosuite env, not on the
    gym wrappers above it, so almost anything that inspects the simulation has to unwrap first.

    Inputs
    ------
    wrapper : object
        Anything with a `.env` or `.unwrapped` chain leading to a Kitchen env -- the env from
        `create_env`, a further wrapper around it, or the Kitchen env itself.

    Outputs
    -------
    env : robosuite Kitchen env (or a transparent forwarder to one)
        The first object in the chain exposing `_check_success`. Behaves as the Kitchen env
        for every attribute callers use: `_check_success`, `sim`, `robots`, `objects`,
        `obj_body_id` and the rest.

    Raises
    ------
    RuntimeError
        If the chain runs out before anything exposes `_check_success`.

    Procedure
    ---------
    1. Step one level in if the input has an `.env` attribute, otherwise start where we are.
    2. While the current object has no `_check_success`, descend one level:
       prefer `.env`, then fall back to `.unwrapped` when that actually moves.
    3. Raise `RuntimeError` if neither is available and we still have not found it.
    4. Return the first object that answers for `_check_success`.

    Notes
    -----
    Stopping at `_check_success` rather than at the bare robosuite env is deliberate.
    Gymnasium's `Wrapper.__getattr__` refuses to forward names starting with an underscore,
    so every gymnasium layer peels away, while `RoboCasaGymEnv` has an unrestricted forwarder
    and therefore answers for the underscore-prefixed predicates itself.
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
