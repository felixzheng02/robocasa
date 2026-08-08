"""
Turn a RoboCasa camera into a point cloud a 6-DoF grasp detector can consume.

Backend-agnostic on purpose. Nothing here imports torch, graspnet or any detector: this is
the *simulator* half of the grasp interface, so it stays importable from the plain `robocasa`
conda env and can be shared by any module that needs a cloud -- the grasp evaluator, the vlm
planner, or a future analytic detector.

Three conventions are decided here, once, because each of them silently produces a
plausible-looking wrong answer if you get it wrong:

1. **One flip, applied to every buffer together.** With `robosuite.macros.IMAGE_CONVENTION
   = "opengl"` the raw `sim.render` path returns bottom-row-first with no auto-flip, while
   `camera_utils.get_camera_segmentation` flips internally. Mix the two and the mask ends up
   mirrored against the depth map -- and because the intrinsics put the principal point at
   the exact image centre, the resulting cloud still looks like a plausible scene. So every
   buffer comes from `sim.render` and they are flipped as one.

2. **Depth is converted to metres before anything touches it.** `sim.render(depth=True)`
   returns the raw non-linear OpenGL depth buffer, not a distance.

3. **The cloud is in the camera frame, not the world frame.** Detectors are trained on
   camera-frame clouds. `camera_matrices` also returns the extrinsics so callers that need
   world coordinates (an executor, an on-object test) can convert explicitly rather than
   having the frame silently chosen for them.

Requires an offscreen renderer, so `MUJOCO_GL=egl` must be set before the env is built. It
fails at scene creation, not at import.
"""

import numpy as np
from scipy import ndimage

import robosuite.utils.camera_utils as CU

# 640 x 480 is the offscreen buffer's own size. Asking for more rebuilds the GL context.
CAPTURE_W, CAPTURE_H = 640, 480

# The three cameras worth trying. `robot0_eye_in_hand` is deliberately excluded: it moves
# with the wrist, so its extrinsics change every step and it sees almost nothing at rest.
SCENE_CAMERAS = ("robot0_agentview_center", "robot0_agentview_left", "robot0_agentview_right")


def capture(env, camera, width=CAPTURE_W, height=CAPTURE_H):
    """
    Render colour, metric depth and segmentation from one camera, in one orientation.

    Inputs
    ------
    env : robosuite Kitchen env
        Already unwrapped -- pass the result of `env_helpers.base_env`. Needs an offscreen
        renderer, so `MUJOCO_GL=egl` must be set.
    camera : str
        Camera name, e.g. `"robot0_agentview_left"`.
    width, height : int
        Render size in pixels. Defaults to 640 x 480.

    Outputs
    -------
    rgb : np.ndarray, `(height, width, 3)`, uint8
        Colour image, top row first.
    dm : np.ndarray, `(height, width)`, float
        Metric depth in metres.
    seg : np.ndarray, `(height, width, 2)`, int
        Segmentation; channel 1 holds geom ids.

    Procedure
    ---------
    1. Render colour and raw depth together from the requested camera.
    2. Render segmentation from the same camera.
    3. Flip all three vertically, as one, so they stay mutually consistent.
    4. Convert the raw depth buffer to metres.
    """
    sim = env.sim
    rgb, depth = sim.render(width=width, height=height, camera_name=camera, depth=True)
    seg = sim.render(width=width, height=height, camera_name=camera, segmentation=True)
    rgb, depth, seg = rgb[::-1], depth[::-1], seg[::-1]
    dm = CU.get_real_depth_map(sim, depth[..., None])[..., 0]
    return rgb, dm, seg


def object_body_ids(env, obj_key="obj"):
    """
    Resolve one RoboCasa object to every MuJoCo body it occupies.

    Inputs
    ------
    env : robosuite Kitchen env
        Already unwrapped.
    obj_key : str
        Key into `env.objects`, e.g. `"obj"` for the task's target.

    Outputs
    -------
    body_ids : set of int
        The object's root body and every descendant of it.

    Raises
    ------
    KeyError
        If `obj_key` is not among `env.objects`.

    Procedure
    ---------
    1. Look up the object's root body by name.
    2. Walk every body in the model, keeping those whose parent chain reaches that root.
    3. Union in any bodies the object names explicitly, in case the tree walk misses one.

    Notes
    -----
    Two traps live here, and both return a *partially correct* mask rather than an error.

    Resolving through `object.contact_geoms` finds only the bodies that carry **collision**
    geometry. RoboCasa assets are routinely multi-body -- a spice jar is `obj_main` plus
    `obj_..._Lid` plus `obj_..._Prop`, with `contact_geoms == ['obj_g4']` on the main body
    alone. Masking from that captured 1156 of the object's 1721 pixels: the jar without its
    cap. Measured on `PickPlaceCounterToCabinet`, seed 100000.

    Matching geom *names* against `sim.model.geom_names` is the other trap: collision geom
    names all resolve, but `sim.render(segmentation=True)` draws the **visual** geoms, so the
    lookup looks correct and masks nothing. Comparing at body level covers both geom sets.
    """
    obj = env.objects[obj_key]
    model = env.sim.model._model
    import mujoco

    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj.root_body)
    if root < 0:
        raise KeyError(f"root body {obj.root_body!r} of object {obj_key!r} not in the model")

    ids = {int(root)}
    for b in range(model.nbody):
        parent = b
        while parent != 0:
            if parent == root:
                ids.add(int(b))
                break
            parent = model.body_parentid[parent]

    for name in getattr(obj, "bodies", []) or []:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid >= 0:
            ids.add(int(bid))
    return ids


def object_mask(env, seg, body_ids, erode=2):
    """
    Turn a segmentation buffer into a clean boolean mask of one object.

    Inputs
    ------
    env : robosuite Kitchen env
        Already unwrapped; used to map geom ids to body ids.
    seg : np.ndarray, `(H, W, 2)`, int
        Segmentation from `capture`.
    body_ids : set of int
        From `object_body_ids`.
    erode : int
        Binary-erosion iterations. Defaults to 2.

    Outputs
    -------
    mask : np.ndarray, `(H, W)`, bool
        True on object pixels. All-False if the object is not visible from this camera.

    Procedure
    ---------
    1. Map every pixel's geom id to its body id and test membership.
    2. Erode the result, unless erosion would empty it.

    Notes
    -----
    Erosion is not cosmetic. Silhouette pixels sit where the depth buffer interpolates
    between object and background, so they unproject to points smeared down the viewing ray
    -- measured on this workspace, that turned a 0.14 m object extent into 0.63 m. Eroding
    an already-tiny mask to nothing is worse than keeping its edges, hence the guard.
    """
    mask = np.isin(env.sim.model.geom_bodyid[seg[..., 1]], list(body_ids))
    if erode > 0 and mask.any():
        eroded = ndimage.binary_erosion(mask, iterations=erode)
        if eroded.any():
            mask = eroded
    return mask


def best_camera(env, body_ids, cameras=SCENE_CAMERAS, width=CAPTURE_W, height=CAPTURE_H,
                erode=2):
    """
    Pick the camera that sees the most of the object.

    A fixed camera loses whole tasks: measured on this workspace, one scene showed 326 object
    pixels from `agentview_left` and exactly **0** from `agentview_right`. Choosing per scene
    costs one extra render per candidate and removes that failure mode.

    Inputs
    ------
    env : robosuite Kitchen env
        Already unwrapped.
    body_ids : set of int
        From `object_body_ids`.
    cameras : sequence of str
        Candidates to try. Defaults to the three fixed agentview cameras.
    width, height : int
        Render size in pixels.
    erode : int
        Erosion iterations, matching what `object_mask` will later apply.

    Outputs
    -------
    camera : str
        The winning camera name. The first candidate if the object is invisible everywhere.
    pixels : int
        How many object pixels it saw, 0 if none did.

    Procedure
    ---------
    1. Render segmentation from each candidate and count eroded object pixels.
    2. Return the camera with the highest count.
    """
    best, best_px = cameras[0], 0
    for cam in cameras:
        seg = env.sim.render(width=width, height=height, camera_name=cam,
                             segmentation=True)[::-1]
        px = int(object_mask(env, seg, body_ids, erode=erode).sum())
        if px > best_px:
            best, best_px = cam, px
    return best, best_px


def camera_matrices(sim, camera, width=CAPTURE_W, height=CAPTURE_H):
    """
    Read the intrinsics and extrinsics of one camera.

    Inputs
    ------
    sim : robosuite sim handle
    camera : str
        Camera name, matching the one the depth map came from.
    width, height : int
        Image size in pixels -- the intrinsic matrix depends on it.

    Outputs
    -------
    K : np.ndarray, `(3, 3)`
        Pinhole intrinsics. The principal point sits at the exact image centre.
    E : np.ndarray, `(4, 4)`
        Camera-to-world transform, robosuite's axis correction already applied.
    """
    K = CU.get_camera_intrinsic_matrix(sim, camera, height, width)
    E = CU.get_camera_extrinsic_matrix(sim, camera)
    return K, E


def depth_to_cloud(dm, K, max_range=2.5, min_range=0.05, mask=None, depth_tol=None):
    """
    Unproject a metric depth map into a camera-frame point cloud, optionally masked.

    With no mask this is the whole visible scene. With one it is a single object, which is
    what restricts a detector's proposals to the thing you actually want picked.

    Inputs
    ------
    dm : np.ndarray, `(H, W)`
        Metric depth in metres, from `capture`.
    K : np.ndarray, `(3, 3)`
        Intrinsics, from `camera_matrices`.
    max_range : float
        Drop points beyond this many metres. Defaults to 2.5, which keeps a kitchen's
        near walls and discards the skybox.
    min_range : float
        Drop points nearer than this. Defaults to 0.05, which removes the degenerate
        zero-depth pixels where nothing was rendered.
    mask : np.ndarray, `(H, W)`, bool, or None
        Restrict to these pixels, e.g. from `object_mask`. None keeps the whole frame.
    depth_tol : float or None
        Keep only pixels within this many metres of the *median* surviving depth. Intended
        for object masks, where a handful of edge pixels can still sit on the background
        behind the object and drag the cloud metres down the viewing ray. None disables it.

    Outputs
    -------
    pc_cam : np.ndarray, `(N, 3)`, float32
        Surviving points in the camera frame, metres. `(0, 3)` if every pixel is rejected,
        which is a normal outcome for a fully occluded object.

    Procedure
    ---------
    1. Build the pixel grid matching the depth map's shape.
    2. Keep pixels inside [min_range, max_range], intersected with `mask` if given.
    3. Reject pixels further than `depth_tol` from the median depth, if given.
    4. Unproject the survivors through the intrinsics into camera-frame 3-D.
    """
    h, w = dm.shape
    vs, us = np.mgrid[0:h, 0:w]
    keep = (dm > min_range) & (dm < max_range)
    if mask is not None:
        keep &= mask
    if not keep.any():
        return np.zeros((0, 3), dtype=np.float32)

    z, u, v = dm[keep], us[keep], vs[keep]
    if depth_tol is not None:
        near = np.abs(z - np.median(z)) < depth_tol
        if not near.any():
            return np.zeros((0, 3), dtype=np.float32)
        z, u, v = z[near], u[near], v[near]

    pc_cam = np.stack([(u - K[0, 2]) * z / K[0, 0],
                       (v - K[1, 2]) * z / K[1, 1], z], axis=1)
    return pc_cam.astype(np.float32)


def cam_to_world(pc_cam, E):
    """
    Move a camera-frame cloud into world coordinates.

    Inputs
    ------
    pc_cam : np.ndarray, `(N, 3)`
        Points in the camera frame, metres.
    E : np.ndarray, `(4, 4)`
        Camera-to-world transform from `camera_matrices`.

    Outputs
    -------
    pc_world : np.ndarray, `(N, 3)`, float32
        The same points in world coordinates.
    """
    if len(pc_cam) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    return ((E[:3, :3] @ pc_cam.T).T + E[:3, 3]).astype(np.float32)


def sample_points(pc, n, rng=None):
    """
    Resize a cloud to exactly `n` points, the way GraspNet's own dataloader does.

    Inputs
    ------
    pc : np.ndarray, `(N, 3)`
        The cloud to resize.
    n : int
        Target point count.
    rng : np.random.Generator or None
        Supply one to make the sampling reproducible across runs.

    Outputs
    -------
    sampled : np.ndarray, `(n, 3)`, float32
        Sampled without replacement when `N >= n`; otherwise every point is kept once and
        the remainder is drawn with replacement to pad up to `n`.

    Procedure
    ---------
    1. Return an all-zero cloud if the input is empty -- a detector handles that gracefully,
       whereas an empty tensor raises inside the backbone.
    2. Subsample without replacement if there are enough points.
    3. Otherwise keep every point and pad by sampling with replacement.
    """
    rng = rng or np.random.default_rng()
    if len(pc) == 0:
        return np.zeros((n, 3), dtype=np.float32)
    if len(pc) >= n:
        idx = rng.choice(len(pc), n, replace=False)
    else:
        idx = np.concatenate([np.arange(len(pc)),
                              rng.choice(len(pc), n - len(pc), replace=True)])
    return pc[idx].astype(np.float32)


def project_points(pts_cam, K):
    """
    Project camera-frame 3-D points back onto the image plane.

    The inverse of `depth_to_cloud`'s unprojection, and the basis of any 2-D grasp overlay.

    Inputs
    ------
    pts_cam : np.ndarray, `(N, 3)`
        Points in the camera frame, metres.
    K : np.ndarray, `(3, 3)`
        The same intrinsics used to build the cloud.

    Outputs
    -------
    uv : np.ndarray, `(N, 2)`, float
        Pixel coordinates, sub-pixel precision retained. Entries for points at or behind the
        image plane are meaningless and flagged by `valid`.
    valid : np.ndarray, `(N,)`, bool
        True where the point sits in front of the camera (`z > 0`).

    Procedure
    ---------
    1. Flag points with non-positive depth, which cannot project.
    2. Divide by depth (clamped away from zero) and apply the intrinsics.
    """
    z = pts_cam[:, 2]
    valid = z > 1e-6
    zc = np.where(valid, z, 1.0)
    u = pts_cam[:, 0] / zc * K[0, 0] + K[0, 2]
    v = pts_cam[:, 1] / zc * K[1, 1] + K[1, 2]
    return np.stack([u, v], axis=1), valid
