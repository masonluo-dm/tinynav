"""object_box3d against a ray-cast box: a loose mask over a box in front of a wall, seen by the
Looper's 544x640 left camera. Two adjacent faces are visible, so the full footprint is recoverable.

Pure numpy + cv2, no ROS.
"""
import unittest

import cv2
import numpy as np

from tinynav.core.object_box3d import (_quantiles, estimate_box, fit_upright_obb, level_rotation, yaw_rotation)

W, H = 544, 640
K = np.array([[312.27, 0.0, 270.9], [0.0, 312.27, 314.9], [0.0, 0.0, 1.0]])


def render(center_level, size, yaw, mount_pitch=0.0, wall_z=3.5, noise=0.005, seed=0):
    """Depth (m) of a box in front of a camera-facing wall, and the box's mask dilated by 4 px."""
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)  # z = 1
    R_cam_box = level_rotation(mount_pitch).T @ yaw_rotation(yaw)
    c_cam = level_rotation(mount_pitch).T @ np.asarray(center_level)
    o, d = -c_cam @ R_cam_box, rays @ R_cam_box  # camera origin and rays in the box frame
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (-np.asarray(size) / 2 - o) / d, (np.asarray(size) / 2 - o) / d
    t_near = np.nanmax(np.minimum(t1, t2), -1)
    t_far = np.nanmin(np.maximum(t1, t2), -1)
    hit = (t_near < t_far) & (t_near > 0)
    depth = np.where(hit, t_near, wall_z)  # rays have z = 1, so t is depth
    depth += np.random.default_rng(seed).normal(0, noise, depth.shape) * depth
    mask = cv2.dilate(hit.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    ys, xs = np.nonzero(mask)
    return depth.astype(np.float32), mask, np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)


def yaw_err(a, b):
    """Difference mod pi, in degrees."""
    return np.degrees(abs((a - b + np.pi / 2) % np.pi - np.pi / 2))


class TestEstimateBox(unittest.TestCase):
    CENTER, SIZE, YAW = np.array([0.2, 0.1, 2.0]), np.array([0.8, 0.5, 0.4]), np.radians(30)

    def check(self, box, mount_pitch=0.0):
        self.assertIsNotNone(box)
        self.assertTrue(box.yaw_reliable)
        self.assertLess(yaw_err(box.yaw, self.YAW), 5.0)
        np.testing.assert_allclose(box.size, self.SIZE, atol=0.05)
        np.testing.assert_allclose(level_rotation(mount_pitch) @ box.center, self.CENTER, atol=0.05)

    def test_box_in_front_of_wall(self):
        depth, mask, bbox = render(self.CENTER, self.SIZE, self.YAW)
        self.check(estimate_box(mask, bbox, depth, K))

    def test_mount_pitch_is_undone(self):
        pitch = np.radians(15)
        depth, mask, bbox = render(self.CENTER, self.SIZE, self.YAW, mount_pitch=pitch)
        self.check(estimate_box(mask, bbox, depth, K, mount_pitch=pitch), mount_pitch=pitch)

    def test_yaw_across_headings(self):
        # Size is not checked: at 0 and 10 deg only the long face is visible, so depth is ~0.
        for deg, dz in [(0, 0), (10, 0), (30, 0), (60, 0), (45, 1.5)]:
            with self.subTest(yaw=deg, extra_depth=dz):
                depth, mask, bbox = render(self.CENTER + [0, 0, dz], self.SIZE, np.radians(deg))
                box = estimate_box(mask, bbox, depth, K)
                self.assertTrue(box.yaw_reliable)
                self.assertLess(yaw_err(box.yaw, np.radians(deg)), 3.0)

    def test_rotation_matches_yaw(self):
        depth, mask, bbox = render(self.CENTER, self.SIZE, self.YAW)
        box = estimate_box(mask, bbox, depth, K)
        np.testing.assert_allclose(box.rotation, yaw_rotation(box.yaw), atol=1e-9)

    def test_floor_points_dropped(self):
        # The box stands on a floor 0.35 m below the camera; a floor strip inside the mask runs toward
        # the camera and, kept, stretches the box's depth to ~0.67 m.
        depth, mask, bbox = render(self.CENTER, self.SIZE, self.YAW)
        floor_v = int(K[1, 2] + K[1, 1] * 0.35 / 2.3)
        depth[floor_v:] = np.minimum(depth[floor_v:], 0.35 * K[1, 1] / (np.arange(floor_v, H) - K[1, 2])[:, None])
        mask[floor_v:floor_v + 30, int(bbox[0]):int(bbox[2])] = True
        bbox[3] = max(bbox[3], floor_v + 30)
        box = estimate_box(mask, bbox, depth, K, camera_height=0.35)
        np.testing.assert_allclose(box.size, self.SIZE, atol=0.05)

    def test_too_few_points(self):
        depth, mask, bbox = render(self.CENTER, self.SIZE, self.YAW)
        x1, y1 = int(bbox[0]) + 20, int(bbox[1]) + 20
        tiny = np.zeros_like(mask)
        tiny[y1:y1 + 10, x1:x1 + 10] = True
        self.assertIsNone(estimate_box(tiny, (x1, y1, x1 + 10, y1 + 10), depth, K))

    def test_out_of_range(self):
        depth, mask, bbox = render(self.CENTER + [0, 0, 3.0], self.SIZE, self.YAW, wall_z=8.0)
        self.assertIsNone(estimate_box(mask, bbox, depth, K))


class TestQuantiles(unittest.TestCase):
    def test_matches_np_quantile_exactly(self):
        rng = np.random.default_rng(0)
        for shape in [(7,), (18, 999), (3, 2), (5, 1)]:
            a = rng.normal(size=shape)
            for q in [(0.01, 0.99), (0.0, 1.0), (0.05, 0.5, 0.95)]:
                got = _quantiles(a, q)
                for qi, g in zip(q, got):
                    np.testing.assert_array_equal(g, np.quantile(a, qi, axis=-1))


class TestFitUprightObb(unittest.TestCase):
    def test_round_footprint_has_no_yaw(self):
        # The near half of a vertical cylinder, r = 0.3 m, 2 m ahead.
        rng = np.random.default_rng(0)
        a, y = rng.uniform(np.pi, 2 * np.pi, 3000), rng.uniform(-0.3, 0.3, 3000)
        pts = np.stack([0.3 * np.cos(a), y, 2.0 + 0.3 * np.sin(a)], 1)
        box = fit_upright_obb(pts)
        self.assertFalse(box.yaw_reliable)
        self.assertIn(round(np.degrees(box.yaw)), (0, 90))

    def test_single_face_gives_its_direction(self):
        rng = np.random.default_rng(0)
        s, y = rng.uniform(-0.5, 0.5, 3000), rng.uniform(-0.3, 0.3, 3000)
        yaw = np.radians(120)
        R = yaw_rotation(yaw)
        pts = (R @ np.stack([s, y, rng.normal(0, 0.005, 3000)])).T + [0, 0, 2.0]
        box = fit_upright_obb(pts)
        self.assertTrue(box.yaw_reliable)
        self.assertLess(yaw_err(box.yaw, yaw), 3.0)
        self.assertLess(box.size[2], 0.03)


if __name__ == "__main__":
    unittest.main()
