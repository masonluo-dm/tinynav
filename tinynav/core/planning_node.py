import os
import json
from collections import deque
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo, PointField
from nav_msgs.msg import Path, Odometry, OccupancyGrid
from cv_bridge import CvBridge
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_dilation
from scipy.spatial.transform import Rotation as R
from numba import njit
import message_filters
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointCloud
from geometry_msgs.msg import PoseStamped, Point32
import sensor_msgs_py.point_cloud2 as pc2
from std_msgs.msg import Header
from codetiming import Timer
import cv2
from tinynav.core.math_utils import rotvec_to_matrix, quat_to_matrix, matrix_to_quat, msg2np
from tinynav.core.robot_specs import ROBOT_CONFIG, ObstacleConfig

# Dimensionless soft costs; collision filtering is independent of weights.
def _env_override(name, default):
    return float(os.environ.get(f"TINYNAV_{name}", default))


_HEADING_FADE_DIST = 2.0
W_OBS = _env_override("W_OBS", 8.0)
W_DIST = _env_override("W_DIST", 2.0)
W_HEADING = _env_override("W_HEADING", 0.4)
W_VEL_SMOOTH = _env_override("W_VEL_SMOOTH", 0.08)
W_OMEGA_SMOOTH = _env_override("W_OMEGA_SMOOTH", 0.08)
W_PROGRESS = _env_override("W_PROGRESS", 1.0)
W_LOOKAHEAD = _env_override("W_LOOKAHEAD", 2.0)
W_GOAL_OMEGA = _env_override("W_GOAL_OMEGA", 0.15)
GOAL_RADIUS = _env_override("GOAL_RADIUS", 0.3)
GOAL_EXIT_RADIUS = _env_override("GOAL_EXIT_RADIUS", 0.35)
STUCK_SMOOTHNESS_RELIEF = _env_override("STUCK_SMOOTHNESS_RELIEF", 0.2)

# === Helper functions ===
@njit(cache=True)
def run_raycasting_loopy(depth_image, T_cam_to_world, grid_shape, fx, fy, cx, cy, origin, step, resolution, filter_ground = False):
    """
    A "C-style" version of run_raycasting that uses explicit loops instead of
    NumPy vector operations, designed for optimal Numba performance.
    Reference: https://numba.readthedocs.io/en/stable/user/performance-tips.html#loops
    """
    occupancy_grid = np.zeros(grid_shape)
    depth_height, depth_width = depth_image.shape

    grid_shape_x, grid_shape_y, grid_shape_z = grid_shape
    origin_x, origin_y, origin_z = origin

    cam_orig_x = T_cam_to_world[0, 3]
    cam_orig_y = T_cam_to_world[1, 3]
    cam_orig_z = T_cam_to_world[2, 3]

    start_voxel_x = int(np.floor((cam_orig_x - origin_x) / resolution))
    start_voxel_y = int(np.floor((cam_orig_y - origin_y) / resolution))
    start_voxel_z = int(np.floor((cam_orig_z - origin_z) / resolution))

    for v in range(0, depth_height, step):
        for u in range(0, depth_width, step):
            d = depth_image[v, u]
            if (not np.isfinite(d)) or d <= 0:
                continue

            # Project to camera coordinates
            px = (u - cx) * d / fx
            py = (v - cy) * d / fy
            pz = d
            is_ground = py > 0

            # Transform to world coordinates (manual matrix multiplication)
            pw_x = T_cam_to_world[0, 0] * px + T_cam_to_world[0, 1] * py + T_cam_to_world[0, 2] * pz + T_cam_to_world[0, 3]
            pw_y = T_cam_to_world[1, 0] * px + T_cam_to_world[1, 1] * py + T_cam_to_world[1, 2] * pz + T_cam_to_world[1, 3]
            pw_z = T_cam_to_world[2, 0] * px + T_cam_to_world[2, 1] * py + T_cam_to_world[2, 2] * pz + T_cam_to_world[2, 3]

            # Calculate end voxel
            end_voxel_x = int(np.floor((pw_x - origin_x) / resolution))
            end_voxel_y = int(np.floor((pw_y - origin_y) / resolution))
            end_voxel_z = int(np.floor((pw_z - origin_z) / resolution))

            # Bresenham's line algorithm (simplified)
            diff_x = end_voxel_x - start_voxel_x
            diff_y = end_voxel_y - start_voxel_y
            diff_z = end_voxel_z - start_voxel_z

            steps = max(abs(diff_x), abs(diff_y), abs(diff_z))
            if steps == 0:
                continue

            for i in range(steps + 1):
                t = i / steps
                interp_x = int(round(start_voxel_x + t * diff_x))
                interp_y = int(round(start_voxel_y + t * diff_y))
                interp_z = int(round(start_voxel_z + t * diff_z))

                if (0 <= interp_x < grid_shape_x and
                    0 <= interp_y < grid_shape_y and
                    0 <= interp_z < grid_shape_z):
                    occupancy_grid[interp_x, interp_y, interp_z] -= 0.05

            if (0 <= end_voxel_x < grid_shape_x and
                0 <= end_voxel_y < grid_shape_y and
                0 <= end_voxel_z < grid_shape_z):
                if filter_ground and is_ground:
                    pass
                else:
                    occupancy_grid[end_voxel_x, end_voxel_y, end_voxel_z] += 0.2

    # Explicit clipping loop
    for i in range(grid_shape_x):
        for j in range(grid_shape_y):
            for k in range(grid_shape_z):
                if occupancy_grid[i, j, k] < -0.1:
                    occupancy_grid[i, j, k] = -0.1
                elif occupancy_grid[i, j, k] > 0.1:
                    occupancy_grid[i, j, k] = 0.1

    return occupancy_grid


def build_obstacle_map(occupancy_grid, origin, resolution, robot_z, config=None):
    """Obstacle = cells where occupied voxels span >= min_wall_span_m in z.
    Walls have large z-span; stair risers / ground bumps have small span."""
    config = config or ObstacleConfig()
    h, w, z_dim = occupancy_grid.shape
    z_world = origin[2] + (np.arange(z_dim) + 0.5) * resolution
    z_rel = z_world - robot_z
    z_mask = (z_rel >= config.robot_z_bottom) & (z_rel <= config.robot_z_top)

    obstacle = np.zeros((h, w), dtype=bool)
    if np.any(z_mask):
        band_occ = occupancy_grid[:, :, z_mask] > config.occ_threshold
        has_occ = np.any(band_occ, axis=2)
        n_z = band_occ.shape[2]
        z_idx = np.arange(n_z, dtype=np.float32)
        occ_high = np.where(band_occ, z_idx[np.newaxis, np.newaxis, :], -1).max(axis=2)
        occ_low = np.where(band_occ, z_idx[np.newaxis, np.newaxis, :], n_z).min(axis=2)
        z_span = (occ_high - occ_low) * resolution
        obstacle = has_occ & (z_span >= config.min_wall_span_m)

    if config.dilation_cells > 0 and np.any(obstacle):
        obstacle = binary_dilation(obstacle, iterations=config.dilation_cells)
    return obstacle

@njit(cache=True)
def generate_trajectory_library_3d(
    num_samples=15, duration=3.0, dt=0.1,
    init_p=np.zeros(3), init_q=np.array([0, 0, 0, 1]),
    max_linear_vel=0.5, max_angular_vel=np.pi / 3,
):
    """Regular sampled lattice (forward-only)."""
    num_steps = int(duration / dt) + 1

    vx_max = max_linear_vel
    n_vx = max(3, int(num_samples / 2))
    vx_samples = np.linspace(0.0, vx_max, n_vx)
    omega_y_samples = np.linspace(-max_angular_vel, max_angular_vel, num_samples)

    num_samples = len(vx_samples) * len(omega_y_samples)

    trajectories = np.empty((num_samples, num_steps, 7))
    params = np.empty((num_samples, 2))

    k = -1
    for i_vx in range(len(vx_samples)):
        for i_omega in range(len(omega_y_samples)):
            k += 1
            vx = vx_samples[i_vx]
            omega_y = omega_y_samples[i_omega]
            p = init_p.copy()
            q = quat_to_matrix(init_q)
            traj = np.empty((num_steps, 7))
            for i in range(num_steps):
                dq = rotvec_to_matrix(np.array([0.0, omega_y * dt, 0.0]))
                q = q @ dq
                v_world = q @ np.array([0.0, 0.0, vx])
                p += v_world * dt
                traj[i, :3] = p
                traj[i, 3:] = matrix_to_quat(q)
            #hack
            for i in range(num_steps):
                traj[i, 2] = traj[0, 2]
            trajectories[k] = traj
            params[k, 0] = vx
            params[k, 1] = omega_y
    return trajectories, params


def generate_predefined_trajectory_vocabularies(
    duration=3.0, dt=0.1,
    init_p=np.zeros(3), init_q=np.array([0, 0, 0, 1])
):
    """
    Predefined trajectory vocabularies.
    """
    num_steps = int(duration / dt) + 1
    trajectories = []
    params = []

    # constant reverse trajectory
    # vx = -0.3 m/s, omega = 0
    reverse_speed = 0.3
    p = init_p.copy()
    q = quat_to_matrix(init_q)
    traj = np.empty((num_steps, 7), dtype=np.float64)
    for i in range(num_steps):
        v_world = q @ np.array([0.0, 0.0, -reverse_speed])
        p += v_world * dt
        traj[i, :3] = p
        traj[i, 3:] = matrix_to_quat(q)
    for i in range(num_steps):
        traj[i, 2] = traj[0, 2]
    trajectories.append(traj)
    params.append(np.array([-reverse_speed, 0.0], dtype=np.float64))

    return np.asarray(trajectories), np.asarray(params)

@njit(cache=True)
def score_trajectories_by_ESDF(trajectories, ESDF_map, origin, resolution, safety_radius=0.1,
                                front_len=0.35, rear_len=0.35, half_w=0.15):
    """Per-trajectory minimum ESDF clearance across the robot footprint (center + 4 corners),
    split into a hard collision flag and a smooth [0,1] soft clearance cost. Collision is a hard
    constraint -- callers must discard a colliding trajectory outright, not just down-weight it --
    kept as its own return value so it can never be blended into the soft cost by accident."""
    is_collision = []
    clearance_cost = []
    occ_points = []
    ESDF_rows, ESDF_cols = ESDF_map.shape

    for t in range(len(trajectories)):
        traj = trajectories[t]
        min_dist_for_traj = float('inf')
        closest_step_for_traj = -1

        for i in range(len(traj)):
            x_world, y_world = traj[i, 0], traj[i, 1]
            qx, qy, qz, qw = traj[i, 3], traj[i, 4], traj[i, 5], traj[i, 6]

            # world XY forward from quaternion (body +Z forward)
            fwd_x = 2.0 * (qx * qz + qw * qy)
            fwd_y = 2.0 * (qy * qz - qw * qx)
            n = (fwd_x * fwd_x + fwd_y * fwd_y) ** 0.5
            if n > 1e-6:
                fwd_x /= n
                fwd_y /= n
            else:
                fwd_x, fwd_y = 1.0, 0.0
            left_x = -fwd_y
            left_y = fwd_x

            # center + 4 corners, unrolled for numba
            check_xs = (
                x_world,
                x_world + fwd_x * front_len + left_x * half_w,
                x_world + fwd_x * front_len - left_x * half_w,
                x_world - fwd_x * rear_len  + left_x * half_w,
                x_world - fwd_x * rear_len  - left_x * half_w,
            )
            check_ys = (
                y_world,
                y_world + fwd_y * front_len + left_y * half_w,
                y_world + fwd_y * front_len - left_y * half_w,
                y_world - fwd_y * rear_len  + left_y * half_w,
                y_world - fwd_y * rear_len  - left_y * half_w,
            )

            for k in range(5):
                x_img = int((check_xs[k] - origin[0]) / resolution)
                y_img = int((check_ys[k] - origin[1]) / resolution)
                if 0 <= x_img < ESDF_rows and 0 <= y_img < ESDF_cols:
                    dist = ESDF_map[x_img, y_img]
                    if dist < min_dist_for_traj:
                        min_dist_for_traj = dist
                        closest_step_for_traj = i

        is_collision.append(min_dist_for_traj < 1e-3)

        # never-measured (trajectory never entered the ESDF grid) is treated as fully clear
        clearance = safety_radius if min_dist_for_traj == float('inf') else min_dist_for_traj
        clip_ratio = clearance / safety_radius
        if clip_ratio > 1.0:
            clip_ratio = 1.0
        elif clip_ratio < 0.0:
            clip_ratio = 0.0
        # smooth quadratic ramp: 0 (and flat) at the safety boundary, rising to 1 at the obstacle --
        # no discontinuous jump/derivative at safety_radius the way a hard threshold would have
        soft_cost = (1.0 - clip_ratio) ** 2

        max_steps = len(traj)
        if closest_step_for_traj >= 0:
            # a close call that happens sooner (large closest_step-to-go) is weighted more than one
            # only reached near the end of the 3s horizon, when the trajectory will already have
            # been replanned
            decay_factor = (max_steps - closest_step_for_traj) / max_steps
        else:
            decay_factor = 1.0
        clearance_cost.append(decay_factor * soft_cost)
        occ_points.append(closest_step_for_traj)
    return is_collision, clearance_cost, occ_points

@njit(cache=True)
def terminal_progress(trajectories, params, target, esdf, origin, resolution,
                      front_len, rear_len, half_w):
    """Safe straight continuation potential, not an executable extra path.

    A turn toward a wall must not look better than alignment with a corridor.
    Stop the probe at obstacles or the map boundary; never use scene geometry.
    """
    result = np.zeros(len(trajectories))
    for i in range(len(trajectories)):
        end = trajectories[i, -1]
        qx, qy, qz, qw = end[3:7]
        fx = 2 * (qx*qz + qw*qy)
        fy = 2 * (qy*qz - qw*qx)
        norm = max(np.hypot(fx, fy), 1e-9)
        fx, fy = fx/norm, fy/norm
        direction = -1.0 if params[i, 0] < 0 else 1.0
        initial_dist = np.hypot(end[0]-target[0], end[1]-target[1])
        best_dist = initial_dist
        for step in range(1, 21):
            x = end[0] + direction * fx * step * 0.075
            y = end[1] + direction * fy * step * 0.075
            safe = True
            for forward, left in ((0.0, 0.0), (front_len, half_w), (front_len, -half_w),
                                  (-rear_len, half_w), (-rear_len, -half_w)):
                ix = int(np.floor((x + fx*forward - fy*left - origin[0]) / resolution))
                iy = int(np.floor((y + fy*forward + fx*left - origin[1]) / resolution))
                if ix < 0 or iy < 0 or ix >= esdf.shape[0] or iy >= esdf.shape[1]:
                    safe = False
                    break
                if esdf[ix, iy] < 0.05:
                    safe = False
                    break
            if not safe:
                break
            best_dist = min(best_dist, np.hypot(x-target[0], y-target[1]))
        result[i] = (initial_dist - best_dist) / 1.5
    return result


def goal_heading_error(traj_end, target):
    """Absolute yaw error between a trajectory's end heading and the bearing to the target."""
    dx = target[0] - traj_end[0]
    dy = target[1] - traj_end[1]
    if np.hypot(dx, dy) < 1e-9:
        return 0.0
    forward = R.from_quat(traj_end[3:7]).as_matrix()[:2, 2]
    yaw1 = np.arctan2(forward[1], forward[0])
    yaw2 = np.arctan2(dy, dx)
    return abs(np.arctan2(np.sin(yaw2 - yaw1), np.cos(yaw2 - yaw1)))


def roll_occupancy_grid(occupancy_grid, old_origin, new_origin, resolution):
    shift_m = new_origin - old_origin
    shift_voxels = np.round(shift_m / resolution).astype(int)
    if np.all(shift_voxels == 0):
        return occupancy_grid, old_origin
    rolled = np.roll(occupancy_grid, shift=tuple(-shift_voxels), axis=(0, 1, 2))
    x, y, z = occupancy_grid.shape
    if shift_voxels[0] > 0:
        rolled[-shift_voxels[0]:, :, :] = 0
    elif shift_voxels[0] < 0:
        rolled[:-shift_voxels[0], :, :] = 0
    if shift_voxels[1] > 0:
        rolled[:, -shift_voxels[1]:, :] = 0
    elif shift_voxels[1] < 0:
        rolled[:, :-shift_voxels[1], :] = 0
    if shift_voxels[2] > 0:
        rolled[:, :, -shift_voxels[2]:] = 0
    elif shift_voxels[2] < 0:
        rolled[:, :, :-shift_voxels[2]] = 0
    updated_origin = old_origin + shift_voxels * resolution
    return rolled, updated_origin


def generate_trajectories(init_p, init_q, max_linear_vel=None):
    trajectories, params = generate_trajectory_library_3d(
        init_p=init_p, init_q=init_q,
        max_linear_vel=ROBOT_CONFIG.max_linear_vel if max_linear_vel is None else max_linear_vel,
        max_angular_vel=ROBOT_CONFIG.max_angular_vel,
    )
    vocab_trajs, vocab_params = generate_predefined_trajectory_vocabularies(init_p=init_p, init_q=init_q)
    trajectories = np.concatenate([trajectories, vocab_trajs], axis=0)
    params = np.concatenate([params, vocab_params], axis=0)
    return trajectories, params


# === PlanningNode class ===
class PlanningNode(Node):
    def __init__(self):
        super().__init__('planning_node')
        self.get_logger().info(
            f"Robot: {ROBOT_CONFIG.name} ({ROBOT_CONFIG.shape} {ROBOT_CONFIG.length}x{ROBOT_CONFIG.width}m, "
            f"cam=({ROBOT_CONFIG.camera_x},{ROBOT_CONFIG.camera_y}), "
            f"ctrl=({ROBOT_CONFIG.control_x},{ROBOT_CONFIG.control_y}), "
            f"safety_r={ROBOT_CONFIG.safety_radius}m, " 
            f"z_band=[{ROBOT_CONFIG.obstacle.robot_z_bottom}, {ROBOT_CONFIG.obstacle.robot_z_top}]m)"
        )
        self.bridge = CvBridge()
        self.path_pub = self.create_publisher(Path, '/planning/trajectory_path', 10)
        self.height_map_pub = self.create_publisher(Image, "/planning/height_map", 10)
        self.obstacle_mask_pub = self.create_publisher(OccupancyGrid, '/planning/obstacle_mask', 10)
        self.footprint_pub = self.create_publisher(PointCloud, '/planning/footprint', 10)
        self.occupancy_cloud_pub = self.create_publisher(PointCloud2, '/planning/occupied_voxels', 10)
        self.occupancy_cloud_esdf_pub = self.create_publisher(PointCloud2, '/planning/occupied_voxels_with_esdf', 10)
        self.occupancy_grid_pub = self.create_publisher(OccupancyGrid, '/planning/occupancy_grid', 10)
        self.depth_sub = message_filters.Subscriber(self, Image, '/slam/depth')
        self.pose_sub = message_filters.Subscriber(self, Odometry, '/slam/odometry_visual')

        self.ts = message_filters.TimeSynchronizer([self.depth_sub, self.pose_sub], queue_size=10)
        self.ts.registerCallback(self.sync_callback)
        self.camerainfo_sub = self.create_subscription(CameraInfo, '/camera/camera/infra2/camera_info', self.info_callback, 10)

        self.grid_shape = (100, 100, 10)
        self.resolution = 0.05
        self.origin = np.array(self.grid_shape) * self.resolution / -2.
        self.step = 10
        self.occupancy_grid = np.zeros(self.grid_shape)
        self.map_frames = 0
        self.K = None
        self.baseline = None
        self.last_T = None
        self.last_param = (0.0, 0.0)  # linear and angular velocity
        self.obstacle_config = ROBOT_CONFIG.obstacle
        self.stamp = None
        self.current_pose = None  # Store the latest pose from odometry

        self.smoothed_velocity = 0.0

        # Reverse gate hysteresis: engage reverse at reverse_enter_threshold, stay
        # engaged until front_clearance climbs past the higher reverse_exit_threshold.
        # A single threshold flip-flopped forward/backward every cycle when
        # front_clearance jittered near the boundary.
        self.reverse_enter_threshold = 0.30
        self.reverse_exit_threshold = 0.45
        self.reverse_engaged = False

        # Measure control-center displacement over a bounded recovery window.
        self.motion_history = deque()
        self.recovery_until = 0.0
        self.recovery_turn = 0.0
        self.arrived = False
        self.debug_level = int(os.environ.get("TINYNAV_PLANNING_DEBUG", "0"))
        self.last_debug_stamp = -float("inf")
        self.last_debug_state = None

        self.create_subscription(Odometry, '/control/target_pose', self.target_pose_callback, 10)
        self.target_pose = None

        self.poi_change_sub = self.create_subscription(Odometry, "/mapping/poi_change", self.poi_change_callback, 10)

    def poi_change_callback(self, msg):
        self.target_pose = None

    def target_pose_callback(self, msg):
        target = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z])
        if self.target_pose is None or not np.allclose(target[:2], self.target_pose[:2], atol=1e-4, rtol=0):
            self.arrived = False
            self.motion_history.clear()
            self.recovery_until = 0.0
            self.recovery_turn = 0.0
            self.reverse_engaged = False
            self.last_param = (0.0, 0.0)
        self.target_pose = target

    def info_callback(self, msg):
        if self.K is None:
            self.K = np.array(msg.k).reshape(3, 3)
            # P[0,3] = -fx * baseline
            fx = self.K[0, 0]
            Tx = msg.p[3] # From the right camera's projection matrix
            self.baseline = -Tx / fx
            self.get_logger().info(f"Camera intrinsics and baseline received. Baseline: {self.baseline:.4f}m")
            self.destroy_subscription(self.camerainfo_sub)

    def camera_to_robot_center(self, T):
        """World control-center position derived from camera pose T_cam->world."""
        return T[:3, 3] - T[:3, :3] @ ROBOT_CONFIG.cam_offset_3d

    def publish_footprint(self, T, stamp):
        """Publish robot footprint rectangle as a PointCloud for RViz."""
        forward = T[:3, :3] @ np.array([0.0, 0.0, 1.0])
        left    = T[:3, :3] @ np.array([1.0, 0.0, 0.0])
        center  = self.camera_to_robot_center(T)
        fl, rl, hw = ROBOT_CONFIG.footprint_from_control()
        corners = [
            center + forward * fl + left * hw,
            center + forward * fl - left * hw,
            center - forward * rl - left * hw,
            center - forward * rl + left * hw,
        ]
        points = []
        for i in range(4):
            a, b = corners[i], corners[(i + 1) % 4]
            for k in range(21):
                t = k / 20
                p = (1.0 - t) * a + t * b
                points.append(Point32(x=float(p[0]), y=float(p[1]), z=float(p[2])))
        msg = PointCloud()
        msg.header = Header()
        msg.header.stamp = stamp
        msg.header.frame_id = "world"
        msg.points = points
        self.footprint_pub.publish(msg)

    def _front_obstacle_dist(self, T, obstacle_mask, max_dist=0.5):
        """Distance from the robot's front face to the nearest obstacle in the forward corridor.
        Scans start at the front face so the returned value matches physical clearance."""
        center = self.camera_to_robot_center(T)
        fwd = T[:3, :3] @ np.array([0.0, 0.0, 1.0])
        n = (fwd[0] ** 2 + fwd[1] ** 2) ** 0.5
        fx, fy = (fwd[0] / n, fwd[1] / n) if n > 1e-6 else (1.0, 0.0)
        lx, ly = -fy, fx
        fl, _, hw = ROBOT_CONFIG.footprint_from_control()
        rows, cols = obstacle_mask.shape
        steps = int(max_dist / self.resolution) + 1
        for step in range(steps):
            d_from_face = step * self.resolution
            d_from_center = fl + d_from_face
            for w in (-hw, 0.0, hw):
                xi = int((center[0] + fx * d_from_center + lx * w - self.origin[0]) / self.resolution)
                yi = int((center[1] + fy * d_from_center + ly * w - self.origin[1]) / self.resolution)
                if 0 <= xi < rows and 0 <= yi < cols and obstacle_mask[xi, yi]:
                    return d_from_face
        return max_dist + 1.0

    def publish_obstacle_mask(self, mask, stamp):
        msg = OccupancyGrid()
        msg.header = Header()
        msg.header.stamp = stamp
        msg.header.frame_id = "world"
        msg.info.resolution = self.resolution
        msg.info.width = mask.shape[1]
        msg.info.height = mask.shape[0]
        msg.info.origin.position.x = self.origin[0]
        msg.info.origin.position.y = self.origin[1]
        msg.info.origin.position.z = self.origin[2] + self.grid_shape[2] * self.resolution / 2
        msg.info.origin.orientation.w = 1.0
        msg.data = np.where(mask, 100, 0).astype(np.int8).ravel(order="F").tolist()
        self.obstacle_mask_pub.publish(msg)

    def publish_height_map(self, origin, esdf_map, header):
        height_normalized = np.clip(esdf_map / 2.0 * 255, 0, 255).astype(np.uint8)
        color_image = cv2.applyColorMap(height_normalized, cv2.COLORMAP_JET)
        img_msg = self.bridge.cv2_to_imgmsg(color_image, encoding="bgr8")
        img_msg.header = header
        self.height_map_pub.publish(img_msg)

    def publish_2d_occupancy_grid(self, ESDF_map, origin, resolution, stamp, z_offset=0.0):
        occupancy_grid_msg = OccupancyGrid()
        occupancy_grid_msg.header = Header()
        occupancy_grid_msg.header.stamp = stamp
        occupancy_grid_msg.header.frame_id = "world"
        occupancy_grid_msg.info.resolution = resolution
        occupancy_grid_msg.info.width = ESDF_map.shape[1]
        occupancy_grid_msg.info.height = ESDF_map.shape[0]
        occupancy_grid_msg.info.origin.position.x = origin[0]
        occupancy_grid_msg.info.origin.position.y = origin[1]
        occupancy_grid_msg.info.origin.position.z = origin[2] + z_offset
        occupancy_grid_msg.info.origin.orientation.w = 1.0
        flat_data = np.where(ESDF_map <= 0.00, 100, np.clip(((1-ESDF_map/0.5) * 120).astype(int), 0, 120)).ravel(order="F").tolist()
        occupancy_grid_msg.data = flat_data
        self.occupancy_grid_pub.publish(occupancy_grid_msg)

    def publish_3d_occupancy_cloud(self, grid3d, resolution=0.1, origin=(0, 0, 0)):
        occupied = np.argwhere(grid3d > 0.1)
        # vectorized operation to avoid for loop
        if len(occupied) == 0:
            points = []
        else:
            origin_np = np.array(origin)
            world_coords = origin_np + occupied * resolution
            points = world_coords.tolist()

        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = "world"
        pc2_msg = pc2.create_cloud_xyz32(header, points)
        self.occupancy_cloud_pub.publish(pc2_msg)

    def publish_3d_occupancy_cloud_with_esdf(self, grid3d, ESDF_map, resolution=0.1, origin=(0, 0, 0), max_dist=1.0):
        X, Y, Z = grid3d.shape
        # ground
        gx, gy = np.meshgrid(np.arange(X), np.arange(Y), indexing='ij')
        ground = np.stack([gx.ravel(), gy.ravel(), np.zeros_like(gx).ravel()+2], axis=-1)
        coords = ground * resolution + np.asarray(origin)
        # query ESDF
        ix, iy = ground[:, 0].astype(int), ground[:, 1].astype(int)
        valid = (0 <= ix) & (ix < ESDF_map.shape[0]) & (0 <= iy) & (iy < ESDF_map.shape[1])
        dist = np.full(len(ground), max_dist, dtype=np.float32)
        dist[valid] = np.clip(ESDF_map[ix[valid], iy[valid]], 0, max_dist)
        # map color
        v = np.uint8((1 - dist / max_dist) * 255)
        colors = cv2.applyColorMap(v.reshape(-1, 1), cv2.COLORMAP_JET).reshape(-1, 3)
        rgb = (colors[:, 2].astype(np.uint32) << 16) | (colors[:, 1].astype(np.uint32) << 8) | colors[:, 0].astype(np.uint32)
        # build point cloud
        dtype = np.dtype([('x', np.float32), ('y', np.float32), ('z', np.float32), ('rgb', np.uint32)])
        points = np.zeros(coords.shape[0], dtype=dtype)
        points['x'], points['y'], points['z'] = coords[:, 0], coords[:, 1], coords[:, 2]
        points['rgb'] = rgb
        header = Header(stamp=self.get_clock().now().to_msg(), frame_id="world")
        fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name="rgb", offset=12, datatype=PointField.UINT32, count=1),
        ]
        self.occupancy_cloud_esdf_pub.publish(pc2.create_cloud(header, fields, points))

    def update_velocity_estimate(self, T, stamp):
        if self.last_T is None or stamp <= self.last_stamp:
            self.smoothed_velocity = 0.0
            return
        displacement = self.camera_to_robot_center(T)[:2] - self.camera_to_robot_center(self.last_T)[:2]
        velocity = np.linalg.norm(displacement) / (stamp - self.last_stamp)
        self.smoothed_velocity = 0.9 * self.smoothed_velocity + 0.1 * velocity

    def update_occupancy_grid(self, depth, T, fx, fy, cx, cy):
        center = self.origin + np.array(self.grid_shape) * self.resolution / 2
        robot_pos = T[:3, 3]
        delta = robot_pos - center
        if np.linalg.norm(delta) > .1:
            new_center = robot_pos
            new_origin = new_center - np.array(self.grid_shape) * self.resolution / 2
            self.occupancy_grid, self.origin = roll_occupancy_grid(self.occupancy_grid, self.origin, new_origin, self.resolution)
        new_occ = run_raycasting_loopy(depth, T, self.grid_shape, fx, fy, cx, cy, self.origin, self.step, self.resolution)
        self.occupancy_grid *= 0.99
        self.occupancy_grid += new_occ
        self.occupancy_grid = np.clip(self.occupancy_grid, -0.2, 0.2)

    def trajectory_terms(self, traj, param, clearance_cost, target_pose, d0_bar,
                         obs_gain=1.0, smoothness_relief=1.0):
        target = traj[-1, :3] if target_pose is None else target_pose
        dist = np.linalg.norm(traj[-1, :2] - target[:2])
        d0 = d0_bar
        horizon_distance = ROBOT_CONFIG.max_linear_vel * len(traj) * 0.1
        scale = max(horizon_distance, 0.1)
        gate = np.clip((dist - GOAL_RADIUS) / (_HEADING_FADE_DIST - GOAL_RADIUS), 0.0, 1.0)
        heading = goal_heading_error(traj[-1], target)
        if param[0] < 0:
            heading = np.pi - heading
        active = float(d0 > GOAL_RADIUS)
        return {
            "obstacle": W_OBS * clearance_cost,
            "distance": W_DIST * max(0.0, dist - GOAL_RADIUS) / scale,
            "heading": W_HEADING * heading / np.pi * gate,
            "progress": -W_PROGRESS * (d0 - dist) / scale * active,
            "velocity_smooth": smoothness_relief * W_VEL_SMOOTH * abs(self.last_param[0] - param[0]) / ROBOT_CONFIG.max_linear_vel,
            "omega_smooth": smoothness_relief * W_OMEGA_SMOOTH * abs(self.last_param[1] - param[1]) / (2.0 * ROBOT_CONFIG.max_angular_vel),
            "goal_omega": W_GOAL_OMEGA * (1.0 - gate) * abs(param[1]) / ROBOT_CONFIG.max_angular_vel,
        }

    def trajectory_cost(self, traj, param, is_collision, clearance_cost, target_pose, should_reverse, d0_bar,
                         obs_gain=1.0, smoothness_relief=1.0):
        if is_collision or (param[0] < 0 and not should_reverse):
            return float("inf")
        return sum(self.trajectory_terms(traj, param, clearance_cost, target_pose,
                                        d0_bar, obs_gain, smoothness_relief).values())

    def update_arrival(self, distance):
        self.arrived = distance <= (GOAL_EXIT_RADIUS if self.arrived else GOAL_RADIUS)
        return self.arrived

    def update_recovery(self, position, stamp):
        if self.motion_history and stamp <= self.motion_history[-1][0]:
            self.motion_history.clear()
            self.recovery_until = 0.0
        if self.recovery_until and stamp >= self.recovery_until:
            self.recovery_until = 0.0
            self.recovery_turn = 0.0
            self.motion_history.clear()
        self.motion_history.append((stamp, position[:2].copy()))
        while len(self.motion_history) > 1 and self.motion_history[1][0] <= stamp - 2.0:
            self.motion_history.popleft()
        displacement = float(np.linalg.norm(position[:2] - self.motion_history[0][1]))
        if not self.recovery_until and stamp - self.motion_history[0][0] >= 2.0 and displacement < 0.1:
            self.recovery_until = stamp + 2.0
        return stamp < self.recovery_until, displacement

    def publish_stop(self, position, quaternion, header):
        trajectory = np.tile(np.r_[position, quaternion], (31, 1))
        self.last_param = (0.0, 0.0)
        self.publish_selected_path(trajectory[None, :, :], [0], header)

    def publish_selected_path(self, trajectories, top_indices, header):
        path = Path()
        path.header = header
        path.header.frame_id = "world"

        for i in top_indices:
            for j in range(0, len(trajectories[i]), 10):
                x,y,z,qx,qy,qz,qw = trajectories[i][j]
                pose = PoseStamped()
                pose.header = header
                pose.pose.position.x = x
                pose.pose.position.y = y
                pose.pose.position.z = z
                pose.pose.orientation.x = qx
                pose.pose.orientation.y = qy
                pose.pose.orientation.z = qz
                pose.pose.orientation.w = qw
                path.poses.append(pose)
        self.path_pub.publish(path)

    @Timer(name="Planning Loop", text="\n\n[{name}] Elapsed time: {milliseconds:.0f} ms")
    def sync_callback(self, depth_msg, odom_msg):
        if self.K is None:
            return
        with Timer(name='preprocess', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='32FC1')
            stamp = Time.from_msg(odom_msg.header.stamp).nanoseconds / 1e9
            T,_ = msg2np(odom_msg)
            self.update_velocity_estimate(T, stamp)
            fx, fy = self.K[0, 0], self.K[1, 1]
            cx, cy = self.K[0, 2], self.K[1, 2]

        with Timer(name='raycasting', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            self.update_occupancy_grid(depth, T, fx, fy, cx, cy)
            self.map_frames += 1

            self.publish_3d_occupancy_cloud(self.occupancy_grid, self.resolution, self.origin)

        with Timer(name='obstacle map', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            obstacle_mask = build_obstacle_map(
                self.occupancy_grid, self.origin, self.resolution,
                robot_z=T[2, 3], config=self.obstacle_config,
            )
            ESDF_map = distance_transform_edt(~obstacle_mask).astype(np.float32) * self.resolution

        with Timer(name='vis', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            self.publish_3d_occupancy_cloud_with_esdf(self.occupancy_grid, ESDF_map, self.resolution, self.origin)
            self.publish_height_map(T[:3,3], ESDF_map, depth_msg.header)
            self.publish_2d_occupancy_grid(ESDF_map, self.origin, self.resolution, depth_msg.header.stamp, z_offset=self.grid_shape[2]*self.resolution/2)
            self.publish_obstacle_mask(obstacle_mask, depth_msg.header.stamp)
            self.publish_footprint(T, depth_msg.header.stamp)

        with Timer(name='traj gen', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            init_p = self.camera_to_robot_center(T)
            init_q = np.array([odom_msg.pose.pose.orientation.x, odom_msg.pose.pose.orientation.y, odom_msg.pose.pose.orientation.z, odom_msg.pose.pose.orientation.w])
            goal_distance = np.linalg.norm(init_p[:2] - self.target_pose[:2]) if self.target_pose is not None else float("inf")
            speed_limit = min(ROBOT_CONFIG.max_linear_vel, max(0.1, goal_distance / 3.1))
            trajectories, params = generate_trajectories(init_p, init_q, speed_limit)
            self.last_T = T
            self.last_stamp = stamp

        with Timer(name='traj score', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            front_len, rear_len, half_w = ROBOT_CONFIG.footprint_from_control()
            is_collision, clearance_cost, occ_points = score_trajectories_by_ESDF(trajectories, ESDF_map, self.origin, self.resolution, ROBOT_CONFIG.safety_radius, front_len, rear_len, half_w)

        with Timer(name='pub', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            front_clearance = self._front_obstacle_dist(T, obstacle_mask)
            threshold = self.reverse_exit_threshold if self.reverse_engaged else self.reverse_enter_threshold
            should_reverse = front_clearance <= threshold
            self.reverse_engaged = should_reverse

            if self.target_pose is None or self.map_frames < 3:
                self.publish_stop(init_p, init_q, depth_msg.header)
                return
            d0 = float(np.linalg.norm(init_p[:2] - self.target_pose[:2]))
            arrived = self.update_arrival(d0)
            recovery, displacement = self.update_recovery(init_p, stamp) if not arrived else (False, 0.0)
            if arrived:
                self.motion_history.clear()
                self.recovery_until = 0.0
                self.recovery_turn = 0.0
            # Reverse remains a recovery maneuver; rotation is always eligible when safe.
            allow_reverse = should_reverse or recovery
            valid = np.flatnonzero(~np.asarray(is_collision, dtype=bool))
            valid = valid[(params[valid, 0] >= 0) | allow_reverse]
            if recovery and self.recovery_turn:
                valid = valid[(params[valid, 1] * self.recovery_turn >= 0)]
            if recovery:
                moving = valid[np.abs(params[valid, 0]) > 1e-6]
                if len(moving):
                    valid = moving
                else:
                    turning = valid[np.abs(params[valid, 1]) > 1e-6]
                    if len(turning):
                        valid = turning
            relief = STUCK_SMOOTHNESS_RELIEF if recovery else 1.0
            terms = [self.trajectory_terms(trajectories[i], params[i], clearance_cost[i],
                                          self.target_pose, d0, smoothness_relief=relief) for i in valid]
            lookahead = terminal_progress(trajectories, params, self.target_pose, ESDF_map,
                                          self.origin, self.resolution, front_len, rear_len, half_w)
            horizon_distance = max(ROBOT_CONFIG.max_linear_vel * trajectories.shape[1] * 0.1, 0.1)
            for j, i in enumerate(valid):
                future_progress = d0 - np.linalg.norm(trajectories[i, -1, :2] - self.target_pose[:2]) + 1.5 * lookahead[i]
                terms[j]["lookahead"] = -W_LOOKAHEAD * future_progress / horizon_distance * min(1.0, max(0.0, d0 - GOAL_RADIUS))
            costs = np.array([sum(t.values()) for t in terms])
            order = np.argsort(costs, kind="stable")
            state = "arrived" if arrived else ("blocked" if not len(valid) else ("recovery" if recovery else "tracking"))
            if arrived or not len(valid):
                self.publish_stop(init_p, init_q, depth_msg.header)
            else:
                selected = valid[order[0]]
                self.last_param = params[selected]
                if recovery and self.recovery_turn == 0:
                    self.recovery_turn = float(np.sign(self.last_param[1]))
                self.publish_selected_path(trajectories, [selected], depth_msg.header)
            if self.debug_level and (state != self.last_debug_state or stamp - self.last_debug_stamp >= 1.0):
                count = 5 if self.debug_level > 1 else 1
                candidates = [{"param": params[valid[j]].tolist(), "cost": float(costs[j]), "terms": terms[j]} for j in order[:count]]
                self.get_logger().info("planning_debug " + json.dumps({"stamp": stamp, "state": state,
                    "distance": d0, "displacement_2s": displacement, "velocity": self.smoothed_velocity,
                    "valid": len(valid), "front_clearance": float(front_clearance), "reverse": bool(should_reverse),
                    "selected": list(map(float, self.last_param)), "candidates": candidates}))
                self.last_debug_stamp, self.last_debug_state = stamp, state


def main(args=None):
    rclpy.init(args=args)
    node = PlanningNode()

    try:
        rclpy.spin(node)
        node.destroy_node()
        rclpy.shutdown()
    except KeyboardInterrupt:
        pass

if __name__ == '__main__':
    main()
