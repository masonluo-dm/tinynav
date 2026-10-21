"""Upright 3D boxes from an instance mask and a depth image registered to the same camera.

Frames: camera optical (x right, y down, z forward). "Level" is the camera frame pitched down by
`mount_pitch` about x, so its y is the assumed gravity direction (down): the camera is taken to be
mounted level apart from that fixed pitch, and no IMU or pose is read. Boxes therefore rotate only
about level y. A single view sees only the near faces, so a box is as deep as those faces reach.
"""
from typing import NamedTuple

import cv2
import numpy as np


class Box3D(NamedTuple):
    center: np.ndarray    # (3,) camera frame, m
    size: np.ndarray      # (3,) extent along the box's x, y (vertical) and z axes, m
    rotation: np.ndarray  # (3, 3) box axes as columns, in the camera frame
    yaw: float            # about level y, in [0, pi); box x is the longer horizontal side
    yaw_reliable: bool    # False when the footprint has no dominant direction; yaw is then 0 or pi/2
    n_points: int


def level_rotation(mount_pitch: float) -> np.ndarray:
    """R with p_level = R @ p_cam, for a camera pitched down by mount_pitch (rad)."""
    c, s = np.cos(mount_pitch), np.sin(mount_pitch)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])


def yaw_rotation(yaw: float) -> np.ndarray:
    """Rotation about level y; its columns are the box x, y, z axes in the level frame."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def instance_points(mask: np.ndarray, box, depth: np.ndarray, K: np.ndarray,
                    erode_px: int = 3, z_range=(0.3, 4.0), stride: int = 2) -> np.ndarray:
    """Camera-frame points (N, 3) under the eroded mask inside box (x1, y1, x2, y2 px).

    mask and depth (m, NaN/inf/0 allowed) must share the image size and the intrinsics K.
    """
    h, w = depth.shape
    x1, y1, x2, y2 = np.ceil(box).astype(int).clip(0, [w, h, w, h])  # the mask decode's rounding
    m = mask[y1:y2, x1:x2].astype(np.uint8)
    if erode_px > 0 and m.size:
        m = cv2.erode(m, np.ones((2 * erode_px + 1,) * 2, np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    m = m[::stride, ::stride].astype(bool)
    z = depth[y1:y2:stride, x1:x2:stride]
    with np.errstate(invalid="ignore"):
        m &= np.isfinite(z) & (z > z_range[0]) & (z < z_range[1])
    v, u = np.nonzero(m)
    z = z[v, u].astype(np.float64)
    u, v = x1 + u * stride, y1 + v * stride
    return np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=1)


def depth_inliers(z: np.ndarray, k: float = 3.0, floor: float = 0.1) -> np.ndarray:
    """Points within max(k * robust sigma, floor) m of the median depth: drops background seen past the mask edge."""
    med = np.median(z)
    dev = np.abs(z - med)
    return dev < max(k * 1.4826 * np.median(dev), floor)


def _quantiles(a: np.ndarray, q) -> list[np.ndarray]:
    """[np.quantile(a, qi, axis=-1) for qi in q], same linear interpolation, from a single np.partition.

    np.quantile's own per-call overhead is most of the fit's time on a Jetson CPU at these sizes.
    """
    n = a.shape[-1]
    pos = np.asarray(q, float) * (n - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    part = np.partition(a, np.unique(np.concatenate([lo, hi])), axis=-1)
    out = []
    for i, j, t in zip(lo, hi, pos - lo):
        x, d = part[..., i], part[..., j] - part[..., i]
        out.append(x + d * t if t < 0.5 else part[..., j] - d * (1 - t))  # np.quantile's lerp, for identical results
    return out


def _closeness(xz: np.ndarray, yaws: np.ndarray, q, d0: float) -> np.ndarray:
    """L-shape closeness score per yaw (rad) of footprint points xz (N, 2)."""
    c, s = np.cos(yaws)[:, None], np.sin(yaws)[:, None]
    dist = []
    for a in (c * xz[:, 0] - s * xz[:, 1], s * xz[:, 0] + c * xz[:, 1]):  # (yaws, points) on box x, z
        lo, hi = _quantiles(a, q)
        d_hi, d_lo = np.maximum(hi[:, None] - a, 0), np.maximum(a - lo[:, None], 0)
        # The visible side is the one the points as a whole lie nearer to.
        near_hi = np.einsum("ij,ij->i", d_hi, d_hi) < np.einsum("ij,ij->i", d_lo, d_lo)
        dist.append(np.where(near_hi[:, None], d_hi, d_lo))
    return (1.0 / np.maximum(np.minimum(*dist), d0)).sum(axis=1)


def fit_upright_obb(pts: np.ndarray, mount_pitch: float = 0.0, q=(0.01, 0.99), max_fit_points: int = 1000,
                    d0: float = 0.01, min_contrast: float = 1.5) -> Box3D:
    """Box about level y over camera-frame points (N, 3), extents taken between quantiles q.

    Yaw maximises the L-shape closeness criterion (Zhang et al. 2017) over [0, 90 deg), at 5 deg then
    1 deg around the best: in the footprint, each point's distance to the nearer of the rectangle's two
    visible sides, scored as sum(1 / max(d, d0)). Not minimum area: the hull of two visible faces is a
    right triangle, whose min-area rectangle is equally well aligned with the hypotenuse. A footprint
    scoring alike at every yaw (a round object, best/worst < min_contrast) has no direction:
    yaw_reliable is False and the box is aligned with the camera's heading instead.
    """
    R_level = level_rotation(mount_pitch)
    p = pts @ R_level.T
    xz = p[:: max(1, len(p) // max_fit_points)][:, [0, 2]]
    coarse = np.deg2rad(np.arange(0.0, 90.0, 5.0))
    coarse_score = _closeness(xz, coarse, q, d0)
    fine = (coarse[np.argmax(coarse_score)] + np.deg2rad(np.arange(-4.0, 5.0))) % (np.pi / 2)
    fine_score = _closeness(xz, fine, q, d0)
    i = int(np.argmax(fine_score))
    yaw_reliable = bool(fine_score[i] >= min_contrast * coarse_score.min())
    yaw = float(fine[i]) if yaw_reliable else 0.0

    lo, hi = _quantiles((p @ yaw_rotation(yaw)).T, q)  # p @ R = coordinates on the box axes
    if hi[2] - lo[2] > hi[0] - lo[0]:  # make box x the longer side
        yaw += np.pi / 2
        lo, hi = _quantiles((p @ yaw_rotation(yaw)).T, q)
    R_box = yaw_rotation(yaw)
    return Box3D(center=R_level.T @ R_box @ ((lo + hi) / 2), size=hi - lo, rotation=R_level.T @ R_box,
                 yaw=yaw, yaw_reliable=yaw_reliable, n_points=len(pts))


def estimate_box(mask: np.ndarray, box, depth: np.ndarray, K: np.ndarray, mount_pitch: float = 0.0,
                 z_range=(0.3, 4.0), min_points: int = 50, camera_height: float | None = None,
                 erode_px: int = 3, stride: int = 2) -> Box3D | None:
    """One instance's box, or None when fewer than min_points survive the filters.

    camera_height (m above the floor, along level y) drops points within 3 cm of the floor.
    """
    pts = instance_points(mask, box, depth, K, erode_px, z_range, stride)
    if len(pts) < min_points:
        return None
    pts = pts[depth_inliers(pts[:, 2])]
    if camera_height is not None:
        pts = pts[pts @ level_rotation(mount_pitch)[1] < camera_height - 0.03]
    if len(pts) < min_points:
        return None
    return fit_upright_obb(pts, mount_pitch)
