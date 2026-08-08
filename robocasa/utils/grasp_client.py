"""
HTTP client for a 6-DoF grasp detector served in another conda env.

The split is not a design flourish, it is forced: `robocasa` hard-asserts numpy 2.2.5 while
graspnet-baseline's pointnet2 kernels need torch 2.0.1, which is built against numpy 1.x.
Nothing can import both, so the two halves talk over a socket and neither can break the
other's environment. A detector crash cannot take a rollout with it.

Only `numpy` and `requests` are used here, both present in every env in the workspace, so
this module stays importable anywhere the simulator runs.

The wire format is deliberately boring: a request body is one `.npy` blob holding an
`(N, 3)` float32 camera-frame cloud, and a response body is one `.npy` blob holding an
`(M, 17)` float32 grasp array. No base64, no JSON number formatting, no precision question.

Grasp array columns, matching graspnetAPI's `GraspGroup`:

    0      score
    1      width, metres
    2      height, metres
    3      depth, metres
    4:13   rotation matrix, row-major (3, 3)
    13:16  translation, metres, camera frame
    16     object id, unused here

`R`'s columns are `[approach, closing, ortho]`. Any consumer that converts a grasp into an
end-effector pose depends on that, so `probe` asserts the server reports the same convention
rather than trusting it -- a backend that redefines `R` should fail loudly, not grasp at 90
degrees with no error.
"""

import io

import numpy as np
import requests

DEFAULT_URL = "http://127.0.0.1:8100"

# What this client is built to interpret. Checked against the server's own report in `probe`.
EXPECTED_CONVENTION = {"approach": "R[:,0]", "closing": "R[:,1]", "frame": "camera"}


def probe(url=DEFAULT_URL, timeout=10):
    """
    Check the server is up, loaded with real weights, and speaking the expected convention.

    Call this once before a sweep. An unreachable or randomly-initialised server should fail
    on the first second, not 200 rollouts in.

    Inputs
    ------
    url : str
        Server base URL. Defaults to `http://127.0.0.1:8100`.
    timeout : float
        Seconds to wait for the health response.

    Outputs
    -------
    health : dict
        The server's `/health` payload: backend name, checkpoint sha and epoch, device,
        `random_weights` flag and the frame convention.

    Raises
    ------
    RuntimeError
        If the server is unreachable, reports random weights, or reports a frame convention
        this client was not written against.

    Procedure
    ---------
    1. GET `/health`, turning any transport error into a RuntimeError naming the URL.
    2. Refuse a server running on randomly initialised weights.
    3. Refuse a server whose frame convention differs from `EXPECTED_CONVENTION`.
    """
    try:
        r = requests.get(f"{url}/health", timeout=timeout)
        r.raise_for_status()
        health = r.json()
    except Exception as e:
        raise RuntimeError(f"no grasp server at {url} ({type(e).__name__}: {e}) -- "
                           f"start it with grasp_server.py in the graspnet-baseline env") from e

    if health.get("random_weights"):
        raise RuntimeError(f"{url} is serving randomly initialised weights; results would be "
                           f"meaningless. Point it at a real checkpoint.")

    got = health.get("convention", {})
    mismatch = {k: (v, got.get(k)) for k, v in EXPECTED_CONVENTION.items() if got.get(k) != v}
    if mismatch:
        raise RuntimeError(f"{url} reports a different frame convention than this client "
                           f"expects (expected, got): {mismatch}")
    return health


def detect(cloud, url=DEFAULT_URL, num_point=20000, collision_thresh=0.01, top_k=50,
           timeout=60):
    """
    Ask the server for grasps on one camera-frame point cloud.

    Inputs
    ------
    cloud : np.ndarray, `(N, 3)`
        Camera-frame points in metres. Cast to float32 on the way out.
    url : str
        Server base URL.
    num_point : int
        How many points the server samples before the forward pass. GraspNet was trained at
        20000; changing it changes the detector's behaviour, not just its speed.
    collision_thresh : float
        Collision-detection threshold in metres, applied server-side against the cloud you
        sent. Pass a negative value to skip it, which is markedly faster.
    top_k : int
        Keep at most this many grasps after NMS and score sorting. 0 or less keeps all.
    timeout : float
        Seconds to wait for the response.

    Outputs
    -------
    grasps : np.ndarray, `(M, 17)`, float32
        Grasps sorted by descending score, in the column layout documented at module level.
        `(0, 17)` when the detector proposes nothing, which is a normal outcome on a sparse
        or fully occluded cloud -- not an error.

    Raises
    ------
    RuntimeError
        If the request fails or the server returns a non-array body.

    Procedure
    ---------
    1. Return an empty result immediately for an empty cloud, without a round trip.
    2. Serialise the cloud to a `.npy` blob in memory.
    3. POST it with the detector parameters as query arguments.
    4. Deserialise the response blob and sanity-check its shape.
    """
    cloud = np.asarray(cloud, dtype=np.float32)
    if len(cloud) == 0:
        return np.zeros((0, 17), dtype=np.float32)

    buf = io.BytesIO()
    np.save(buf, cloud, allow_pickle=False)
    params = {"num_point": num_point, "collision_thresh": collision_thresh, "top_k": top_k}

    try:
        r = requests.post(f"{url}/detect", params=params, data=buf.getvalue(),
                          headers={"Content-Type": "application/octet-stream"},
                          timeout=timeout)
        r.raise_for_status()
        grasps = np.load(io.BytesIO(r.content), allow_pickle=False)
    except Exception as e:
        raise RuntimeError(f"detect failed against {url}: {type(e).__name__}: {e}") from e

    if grasps.ndim != 2 or grasps.shape[1] != 17:
        raise RuntimeError(f"server returned shape {grasps.shape}, expected (M, 17)")
    return grasps.astype(np.float32)


def grasp_pose(grasp):
    """
    Split one grasp row into the pieces a caller actually uses.

    Inputs
    ------
    grasp : np.ndarray, `(17,)`
        One row of the array `detect` returns.

    Outputs
    -------
    t : np.ndarray, `(3,)`
        Translation in the camera frame, metres.
    R : np.ndarray, `(3, 3)`
        Rotation, columns `[approach, closing, ortho]`.
    width : float
        Jaw opening in metres. Note this is GraspNet's inflated upper estimate, not a
        measurement -- `pred_decode` scales it by 1.2 and clamps at 0.1 m.
    score : float
        Detector confidence. Not calibrated, only meaningful for ranking.
    """
    return (grasp[13:16].copy(), grasp[4:13].reshape(3, 3).copy(),
            float(grasp[1]), float(grasp[0]))
