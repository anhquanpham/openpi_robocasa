"""
Camera intrinsics / extrinsics for omniguide + RoboCasa.

Fovy defaults match `robocasa.utils.camera_utils.CAM_CONFIGS` (e.g. 60° for agentview
cameras). Intrinsics are built for the simulator render resolution, then scaled to match
`openpi_client.image_tools.resize_with_pad` output (policy / guidance image size).

Extrinsics are camera-to-world (4x4) from the live MuJoCo camera pose (`cam_xpos`, `cam_xmat`),
which is what VGGT / `collision/vggt_pcd.generate_pcd` expects before its in-place w2c fixup.
"""

from __future__ import annotations

import numpy as np

try:
    from robocasa.utils.camera_utils import CAM_CONFIGS
except Exception:  # pragma: no cover
    CAM_CONFIGS = None


def _fovy_deg_for_camera(cam_name: str) -> float:
    if CAM_CONFIGS is None:
        return 60.0
    cfg = CAM_CONFIGS.get("DEFAULT", {}).get(cam_name) or {}
    attribs = cfg.get("camera_attribs") or {}
    fovy = attribs.get("fovy", "60")
    return float(fovy)


def intrinsic_from_fovy_vertical(fovy_deg: float, height: int, width: int) -> np.ndarray:
    """Pinhole K from vertical FOV (MuJoCo-style), square pixels, principal point at center."""
    fovy_rad = np.deg2rad(float(fovy_deg))
    fy = (height / 2.0) / np.tan(fovy_rad / 2.0)
    fx = fy * (width / height)
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    return K


def scale_intrinsic_for_resize_with_pad(
    K: np.ndarray, in_h: int, in_w: int, out_h: int, out_w: int
) -> np.ndarray:
    """
    Match `openpi_client.image_tools.resize_with_pad`: uniform scale + center padding.
    For square in/out with same aspect, this is a single scale on fx, fy, cx, cy.
    """
    if (in_h, in_w) == (out_h, out_w):
        return K.astype(np.float32)
    ratio = max(in_w / out_w, in_h / out_h)
    resized_w = int(in_w / ratio)
    resized_h = int(in_h / ratio)
    pad_w = max(0, int((out_w - resized_w) / 2))
    pad_h = max(0, int((out_h - resized_h) / 2))
    s = 1.0 / ratio
    K2 = K.copy().astype(np.float64)
    K2[0, 0] *= s
    K2[1, 1] *= s
    K2[0, 2] = K2[0, 2] * s + pad_w
    K2[1, 2] = K2[1, 2] * s + pad_h
    return K2.astype(np.float32)


def extrinsic_c2w_from_mujoco(sim, camera_name: str) -> np.ndarray:
    """
    Build 4x4 camera-to-world from MuJoCo camera pose.

    `cam_xmat` columns are the camera coordinate axes expressed in the world frame;
    `cam_xpos` is the camera position in world coordinates. A world point p_w and camera
    point p_c satisfy p_w = R @ p_c + t with R = reshape(cam_xmat), t = cam_xpos.
    """
    cid = sim.model.camera_name2id(camera_name)
    R = sim.data.cam_xmat[cid].reshape(3, 3).copy()
    t = sim.data.cam_xpos[cid].copy()
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R.astype(np.float32)
    T[:3, 3] = t.astype(np.float32)
    return T


def camera_K_and_extrinsic_c2w(
    sim,
    camera_name: str,
    native_height: int,
    native_width: int,
    resize_height: int,
    resize_width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Intrinsics at resize output resolution + c2w extrinsic from sim."""
    cid = sim.model.camera_name2id(camera_name)
    try:
        fovy_deg = float(sim.model.cam_fovy[cid])
    except Exception:
        fovy_deg = _fovy_deg_for_camera(camera_name)
    K_native = intrinsic_from_fovy_vertical(fovy_deg, native_height, native_width)
    K = scale_intrinsic_for_resize_with_pad(
        K_native, native_height, native_width, resize_height, resize_width
    )
    ext = extrinsic_c2w_from_mujoco(sim, camera_name)
    return K, ext
