
import numpy as np
import time
import sys
import os
from numba import njit
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tinynav', 'core'))
from planning_node import (
    run_raycasting_loopy,
    generate_trajectory_library_3d,
    goal_heading_error,
    score_trajectories_by_ESDF,
    PlanningNode,
)
from tinynav.core.math_utils import matrix_to_quat
from tinynav.core.robot_specs import ROBOT_CONFIG
from tinynav.tinynav_cpp_bind import run_raycasting_cpp

@njit
def run_raycasting(depth_image, T_cam_to_world, grid_shape, fx, fy, cx, cy, origin, step, resolution):
    occupancy_grid = np.zeros(grid_shape)
    depth_height, depth_width = depth_image.shape
    for v in range(0, depth_height, step):
        for u in range(0, depth_width, step):
            d = depth_image[v, u]
            if d <= 0:
                continue
            x = (u - cx) * d / fx
            y = (v - cy) * d / fy
            z = d
            point_cam = np.array([x, y, z, 1.0])
            point_world = T_cam_to_world @ point_cam
            camera_origin = T_cam_to_world[:3, 3]
            start_voxel = np.floor((camera_origin - origin) / resolution).astype(np.int32)
            end_voxel = np.floor((point_world[:3] - origin) / resolution).astype(np.int32)
            diff = end_voxel - start_voxel
            steps = np.max(np.abs(diff))
            if steps == 0:
                continue
            for i in range(steps + 1):
                t = i / steps
                interp = np.round(start_voxel + t * diff).astype(np.int32)
                if np.any(interp < 0) or np.any(interp >= np.array(grid_shape)):
                    continue
                x, y, z = interp[0], interp[1], interp[2]
                occupancy_grid[x, y, z] -= 0.05
            if np.all(end_voxel >= 0) and np.all(end_voxel < np.array(grid_shape)):
                x, y, z = end_voxel[0], end_voxel[1], end_voxel[2]
                occupancy_grid[x, y, z] += 0.2
    #clip the occupancy grid to [-5, 10]
    occupancy_grid = np.clip(occupancy_grid, -0.1, 0.1)
    return occupancy_grid

def print_diffs(arr1, arr2, name1, name2):
    """Helper function to print differences between two arrays."""
    print(f"\nERROR: Outputs of {name1} and {name2} implementations do not match.")
    diff = np.abs(arr1 - arr2)
    
    num_diffs_to_show = 5
    num_diffs = np.count_nonzero(diff > 1e-6) # Count non-trivial differences
    if num_diffs < num_diffs_to_show:
        num_diffs_to_show = num_diffs

    if num_diffs_to_show == 0:
        print("No significant non-zero differences found, but np.allclose failed. This might be a tolerance issue or very small floating point discrepancies.")
        return

    flat_diff_indices = np.argsort(diff.flatten())[-num_diffs_to_show:][::-1]
    
    print(f"\n--- Top {num_diffs_to_show} Largest Differences ---")
    for flat_idx in flat_diff_indices:
        idx = np.unravel_index(flat_idx, diff.shape)
        print(f"Index: {idx}")
        print(f"  {name1} value: {arr1[idx]:.8f}")
        print(f"  {name2} value:    {arr2[idx]:.8f}")
        print(f"  Difference:   {diff[idx]:.8f}")
        print("-" * 20)

def test_run_raycasting_comparison():
    # Test parameters
    grid_shape = (100, 20, 100)
    resolution = 0.1
    origin = np.array(grid_shape) * resolution / -2.
    step = 10
    fx, fy, cx, cy = 500.0, 500.0, 320.0, 240.0
    T_cam_to_world = np.eye(4)
    
    # Create a sample depth image
    depth_height, depth_width = 480, 640
    depth_image = 4.0 * np.ones((depth_height, depth_width), dtype=np.float32)

    # --- Python (Numba, Vectorized) version ---
    print("--- Benchmarking Python (Numba, Vectorized) ---")
    print("Warming up Numba JIT...")
    run_raycasting(depth_image, T_cam_to_world, grid_shape, fx, fy, cx, cy, origin, step, resolution)
    print("Warmup complete.")

    num_runs = 10
    py_timings = []
    for _ in range(num_runs):
        start_time = time.perf_counter()
        py_occupancy_grid = run_raycasting(depth_image, T_cam_to_world, grid_shape, fx, fy, cx, cy, origin, step, resolution)
        end_time = time.perf_counter()
        py_timings.append(end_time - start_time)

    avg_py_time_ms = (sum(py_timings) / num_runs) * 1000
    print(f"Avg execution time: {avg_py_time_ms:.2f} ms")
    print(f"Result sum: {np.sum(py_occupancy_grid)}")

    # --- Python (Numba, Loopy) version ---
    print("\n--- Benchmarking Python (Numba, Loopy) ---")
    print("Warming up Numba JIT...")
    run_raycasting_loopy(depth_image, T_cam_to_world, grid_shape, fx, fy, cx, cy, origin, step, resolution)
    print("Warmup complete.")

    loopy_timings = []
    for _ in range(num_runs):
        start_time = time.perf_counter()
        loopy_occupancy_grid = run_raycasting_loopy(depth_image, T_cam_to_world, grid_shape, fx, fy, cx, cy, origin, step, resolution)
        end_time = time.perf_counter()
        loopy_timings.append(end_time - start_time)
    avg_loopy_time_ms = (sum(loopy_timings) / num_runs) * 1000
    print(f"Avg execution time: {avg_loopy_time_ms:.2f} ms")
    print(f"Result sum: {np.sum(loopy_occupancy_grid)}")

    # --- C++ (pybind11) version ---
    print("\n--- Benchmarking C++ (pybind11) ---")
    cpp_timings = []
    for _ in range(num_runs):
        start_time = time.perf_counter()
        cpp_occupancy_grid_flat = run_raycasting_cpp(depth_image, T_cam_to_world, list(grid_shape), fx, fy, cx, cy, origin, step, resolution)
        end_time = time.perf_counter()
        cpp_timings.append(end_time - start_time)
    cpp_occupancy_grid = cpp_occupancy_grid_flat.reshape(grid_shape)
    avg_cpp_time_ms = (sum(cpp_timings) / num_runs) * 1000
    print(f"Avg execution time: {avg_cpp_time_ms:.2f} ms")
    print(f"Result sum: {np.sum(cpp_occupancy_grid)}")

    # --- Verification ---
    print("\n--- Verifying Results ---")
    vectorized_vs_loopy = np.allclose(py_occupancy_grid, loopy_occupancy_grid, atol=1e-5)
    vectorized_vs_cpp = np.allclose(py_occupancy_grid, cpp_occupancy_grid, atol=1e-5)

    if vectorized_vs_loopy and vectorized_vs_cpp:
        print("Success! All implementations produce consistent results.")
    else:
        if not vectorized_vs_loopy:
            print_diffs(py_occupancy_grid, loopy_occupancy_grid, "Vectorized", "Loopy")
        if not vectorized_vs_cpp:
            print_diffs(py_occupancy_grid, cpp_occupancy_grid, "Vectorized", "C++")
        assert False, "Implementations do not match."

# body +Z (forward) along world +X, body +Y (down) along world -Z: the camera convention
_FACING_X = np.array([[0.0, 0.0, 1.0],
                      [-1.0, 0.0, 0.0],
                      [0.0, -1.0, 0.0]])


class _CostStub:
    """Minimal stand-in for PlanningNode carrying only what trajectory_cost reads off self,
    so tests can call the real cost formula without constructing a full rclpy Node."""
    trajectory_terms = PlanningNode.trajectory_terms

    def __init__(self, last_param=(0.0, 0.0)):
        self.last_param = last_param


def _default_d0_bar(target, start=np.zeros(3)):
    """Current control-center distance in the planning plane."""
    return np.linalg.norm(np.asarray(start)[:2] - np.asarray(target)[:2])


def _cost(traj, param, clearance_cost, target_end, is_collision=False, should_reverse=False,
          last_param=(0.0, 0.0), d0_bar=None, obs_gain=1.0, smoothness_relief=1.0):
    """Call the real PlanningNode.trajectory_cost (the single source of truth for the cost
    formula) via a lightweight stub, instead of keeping a hand-duplicated mirror in sync."""
    if d0_bar is None:
        d0_bar = _default_d0_bar(target_end)
    return PlanningNode.trajectory_cost(
        _CostStub(last_param=last_param), traj, param, is_collision, clearance_cost, target_end,
        should_reverse, d0_bar, obs_gain, smoothness_relief
    )


def _pick(target, last_param=(0.0, 0.0)):
    """Lowest-cost (vx, omega) from the planner's own cost terms, with a clear ESDF
    (clearance_cost=0, no collision), no reverse gating and a standing start."""
    trajectories, params = generate_trajectory_library_3d(init_p=np.zeros(3), init_q=matrix_to_quat(_FACING_X))
    costs = [
        _cost(trajectories[i], params[i], 0.0, target, last_param=last_param)
        for i in range(len(trajectories))
    ]
    return params[np.argsort(costs, kind='stable')[0]]


def test_goal_heading_error():
    end = np.zeros(7)
    end[3:] = matrix_to_quat(_FACING_X)
    for target, expected in (
        ([5.0, 0.0, 0.0], 0.0),
        ([-5.0, 0.0, 0.0], np.pi),
        ([0.0, 5.0, 0.0], np.pi / 2),
        ([0.0, -5.0, 0.0], np.pi / 2),  # unsigned, so both sides score the same
        ([0.0, 0.0, 5.0], 0.0),         # no XY bearing
    ):
        got = goal_heading_error(end, np.array(target))
        assert abs(got - expected) < 1e-6, f"target {target}: {got} != {expected}"


def test_collision_is_a_hard_constraint():
    """A colliding trajectory's cost must dominate every other trajectory's cost regardless of
    how good its other terms are, and regardless of how good the colliding trajectory's own
    clearance_cost/dist/heading happen to be -- collision is a hard reject, not just a heavily
    weighted soft term."""
    trajectories, params = generate_trajectory_library_3d(init_p=np.zeros(3), init_q=matrix_to_quat(_FACING_X))
    target = np.array([5.0, 0.0, 0.0])
    traj, param = trajectories[0], params[0]

    # worst-case non-colliding cost (max clearance_cost, max dist/heading/smoothness terms) vs.
    # best-case colliding cost (zero clearance_cost, perfect goal alignment, zero smoothness)
    worst_clear = _cost(traj, param, 1.0, target, is_collision=False, last_param=(-1.0, -1.0))
    best_collision = _cost(traj, param, 0.0, target, is_collision=True, last_param=tuple(param))
    assert np.isinf(best_collision) and np.isfinite(worst_clear)
    clear_turn = _cost(traj, (0.0, 0.5), 1.0, target, should_reverse=True)
    unsafe_reverse = _cost(traj, (-0.3, 0.0), 0.0, target, is_collision=True, should_reverse=True)
    assert np.isfinite(clear_turn) and np.isinf(unsafe_reverse)


def test_clearance_cost_is_bounded_and_smooth():
    """score_trajectories_by_ESDF's soft clearance_cost must stay within [0, 1], hit exactly 0 at
    or beyond safety_radius (no discontinuous jump), and increase smoothly as clearance shrinks,
    while is_collision only trips at the 1e-3 hard floor -- independent of clearance_cost."""
    resolution = 1.0
    safety_radius = 0.2
    origin = np.array([0.0, 0.0])
    # cell i holds a known ESDF value distances[i]; querying the center of cell i maps back to
    # exactly that cell (no floating-point/quantization ambiguity to worry about)
    distances = [0.002, 0.05, 0.1, safety_radius / 2, safety_radius, safety_radius * 2]
    grid = np.array(distances, dtype=np.float32).reshape(-1, 1)

    init_q = matrix_to_quat(_FACING_X)
    trajectories = []
    for i in range(len(distances)):
        traj = np.zeros((1, 7))
        traj[0, 0] = (i + 0.5) * resolution  # cell-center x -> maps back to cell i exactly
        traj[0, 3:] = init_q
        trajectories.append(traj)
    trajectories = np.asarray(trajectories)

    is_collision, clearance_cost, _ = score_trajectories_by_ESDF(
        trajectories, grid, origin, resolution, safety_radius, front_len=0.0, rear_len=0.0, half_w=0.0
    )

    clearance_cost = np.asarray(clearance_cost)
    assert np.all(clearance_cost >= 0.0) and np.all(clearance_cost <= 1.0), clearance_cost
    assert clearance_cost[-1] == 0.0 and clearance_cost[-2] == 0.0, "must be exactly 0 at/beyond safety_radius"
    assert np.all(np.diff(clearance_cost) <= 0.0), f"clearance_cost must shrink as distance grows: {clearance_cost}"
    assert not any(is_collision), "none of these distances are within the 1e-3 hard collision floor"


def test_progress_rewards_displacement_not_speed_label():
    node = _CostStub()
    target = np.array([4.0, 0.0, 0.0])
    traj = np.tile(np.r_[np.zeros(3), matrix_to_quat(_FACING_X)], (31, 1))
    stationary = node.trajectory_terms(traj, (0.0, 0.0), 0.0, target, 4.0)
    mislabeled = node.trajectory_terms(traj, (1.0, 0.0), 0.0, target, 4.0)
    assert stationary["progress"] == mislabeled["progress"] == 0.0
    traj[-1, 0] = 1.0
    assert node.trajectory_terms(traj, (0.3, 0.0), 0.0, target, 4.0)["progress"] < 0
    traj[-1, 0] = -1.0
    assert node.trajectory_terms(traj, (0.3, 0.0), 0.0, target, 4.0)["progress"] > 0


def test_goal_omega_penalizes_persistent_rotation():
    node = _CostStub(last_param=(0.0, 0.5))
    traj = np.tile(np.r_[np.zeros(3), matrix_to_quat(_FACING_X)], (31, 1))
    target = np.array([0.6, 0.0, 0.0])
    turn = node.trajectory_terms(traj, (0.0, 0.5), 0.0, target, 0.6)
    stop = node.trajectory_terms(traj, (0.0, 0.0), 0.0, target, 0.6)
    assert turn["goal_omega"] > stop["goal_omega"]
    assert sum(stop.values()) < sum(turn.values())


def test_arrival_hysteresis_and_target_reset():
    from collections import deque
    from nav_msgs.msg import Odometry
    node = _CostStub()
    node.arrived = False
    node.target_pose = np.array([1.0, 0.0, 0.0])
    node.motion_history = deque()
    assert not PlanningNode.update_arrival(node, 0.6)
    assert PlanningNode.update_arrival(node, 0.29)
    assert PlanningNode.update_arrival(node, 0.35)
    msg = Odometry()
    msg.pose.pose.position.x = 1.0
    PlanningNode.target_pose_callback(node, msg)
    assert node.arrived
    assert not PlanningNode.update_arrival(node, 0.66)
    node.arrived = True
    msg.pose.pose.position.x = 2.0
    PlanningNode.target_pose_callback(node, msg)
    assert not node.arrived and node.last_param == (0.0, 0.0)


def test_recovery_uses_displacement_and_expires():
    from collections import deque
    node = _CostStub()
    node.motion_history = deque()
    node.recovery_until = 0.0
    node.recovery_turn = 0.0
    p = np.zeros(3)
    assert not PlanningNode.update_recovery(node, p, 0.0)[0]
    assert not PlanningNode.update_recovery(node, p, 1.0)[0]
    assert PlanningNode.update_recovery(node, p, 2.0)[0]
    assert PlanningNode.update_recovery(node, p, 3.9)[0]
    assert not PlanningNode.update_recovery(node, p, 4.0)[0]
    assert not PlanningNode.update_recovery(node, np.array([0.2, 0, 0]), 6.0)[0]


def test_stop_path_produces_zero_command():
    from types import SimpleNamespace
    from std_msgs.msg import Header
    from tinynav.platforms.simulator_control import SimulatorControlNode
    published = []
    node = _CostStub()
    node.path_pub = SimpleNamespace(publish=published.append)
    node.publish_selected_path = lambda *args: PlanningNode.publish_selected_path(node, *args)
    PlanningNode.publish_stop(node, np.array([1.0, 2.0, 0.0]), matrix_to_quat(_FACING_X), Header())
    assert len(published[0].poses) >= 2
    commands = []
    controller = SimpleNamespace(last_path=None, cmd_pub=SimpleNamespace(publish=commands.append),
        T_robot_to_camera=np.array([[0,-1,0,0],[0,0,-1,0],[1,0,0,0],[0,0,0,1]]),
        planner_dt=0.1, path_pose_stride=10, lookahead_steps=1,
        max_forward_speed=1.0, max_angular_speed=0.75)
    SimulatorControlNode.path_callback(controller, published[0])
    assert abs(commands[0].linear.x) < 1e-9 and abs(commands[0].angular.z) < 1e-9


def test_goal_ahead_still_drives_straight():
    vx, omega = _pick(np.array([5.0, 0.0, 0.0]))
    assert vx > 0 and abs(omega) < 1e-6


def test_terminal_progress_prefers_corridor_over_wall():
    from planning_node import terminal_progress
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial.transform import Rotation
    origin = np.array([-2.0, -2.0, 0.0])
    occupied = np.zeros((80, 80), dtype=bool)
    occupied[:, 50] = True  # wall at y=0.5
    esdf = distance_transform_edt(~occupied).astype(np.float32) * 0.05
    qx = matrix_to_quat(_FACING_X)
    qy = (Rotation.from_euler("z", np.pi/2) * Rotation.from_quat(qx)).as_quat()
    trajectories = np.array([np.tile(np.r_[np.zeros(3), q], (31, 1)) for q in (qx, qy)])
    params = np.zeros((2, 2))
    potential = terminal_progress(trajectories, params, np.array([4., 4., 0.]), esdf, origin, 0.05, 0.2, 0.2, 0.15)
    assert potential[0] > potential[1] + 0.2
    trajectories[:, :, 0] = 20.0
    assert np.all(terminal_progress(trajectories, params, np.array([24., 4., 0.]), esdf, origin, 0.05, 0.2, 0.2, 0.15) == 0)


def test_callback_stops_on_collision_and_moves_during_recovery():
    from collections import deque
    from functools import partial
    from types import SimpleNamespace
    from unittest.mock import patch
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Image
    from tinynav.core.robot_specs import ObstacleConfig
    import planning_node as module

    published = []
    node = SimpleNamespace(K=np.eye(3), last_T=None, smoothed_velocity=0.0,
        origin=np.array([-2.5, -2.5, -0.25]), resolution=0.05, grid_shape=(100, 100, 10),
        occupancy_grid=np.zeros((100, 100, 10)), obstacle_config=ObstacleConfig(),
        bridge=SimpleNamespace(imgmsg_to_cv2=lambda *args, **kwargs: np.ones((10, 10))),
        map_frames=3, target_pose=np.array([3.0, 0.0, 0.0]), reverse_engaged=False,
        reverse_enter_threshold=0.3, reverse_exit_threshold=0.45, arrived=False,
        motion_history=deque(), recovery_until=0.0, recovery_turn=0.0, debug_level=0,
        last_param=(0.5, 0.2), path_pub=SimpleNamespace(publish=published.append))
    for name in ("update_velocity_estimate", "camera_to_robot_center", "update_arrival",
                 "update_recovery", "publish_stop", "publish_selected_path", "trajectory_terms"):
        setattr(node, name, partial(getattr(PlanningNode, name), node))
    for name in ("update_occupancy_grid", "publish_3d_occupancy_cloud", "publish_3d_occupancy_cloud_with_esdf",
                 "publish_height_map", "publish_2d_occupancy_grid", "publish_obstacle_mask", "publish_footprint"):
        setattr(node, name, lambda *args, **kwargs: None)
    node._front_obstacle_dist = lambda *args: 0.1
    odom = Odometry()
    q = matrix_to_quat(_FACING_X)
    odom.pose.pose.orientation.x, odom.pose.pose.orientation.y, odom.pose.pose.orientation.z, odom.pose.pose.orientation.w = q
    odom.header.stamp.sec = 10
    depth = Image()
    depth.header = odom.header
    def collision_scores(trajectories, *args):
        return [True] * len(trajectories), [0.0] * len(trajectories), [-1] * len(trajectories)
    with patch.object(module, "score_trajectories_by_ESDF", collision_scores):
        PlanningNode.sync_callback(node, depth, odom)
    assert node.last_param == (0.0, 0.0)
    assert len(published) == 1 and len(published[0].poses) >= 2
    assert all(pose.pose == published[0].poses[0].pose for pose in published[0].poses)
    T, _ = module.msg2np(odom)
    node.motion_history = deque([(8.0, node.camera_to_robot_center(T)[:2])])
    def two_safe_options(trajectories, *args):
        collision = [True] * len(trajectories)
        collision[7] = collision[22] = False  # stationary and slow straight motion
        return collision, [0.0] * len(trajectories), [-1] * len(trajectories)
    with patch.object(module, "score_trajectories_by_ESDF", two_safe_options):
        PlanningNode.sync_callback(node, depth, odom)
    assert node.last_param[0] > 0.0
    assert len(published) == 2


def test_near_goal_library_includes_small_forward_steps():
    from planning_node import generate_trajectories
    trajectories, params = generate_trajectories(np.zeros(3), matrix_to_quat(_FACING_X), 0.55 / 3.1)
    slow = np.flatnonzero((params[:, 0] > 0) & (np.abs(params[:, 1]) < 1e-9))
    assert np.min(trajectories[slow, -1, 0]) < 0.1


def test_velocity_estimate_ignores_camera_motion_during_rotation():
    from types import SimpleNamespace
    from functools import partial
    from scipy.spatial.transform import Rotation
    previous = np.eye(4)
    previous[:3, :3] = _FACING_X
    previous[:3, 3] = previous[:3, :3] @ ROBOT_CONFIG.cam_offset_3d
    current = np.eye(4)
    current[:3, :3] = Rotation.from_euler("z", 0.5).as_matrix() @ _FACING_X
    current[:3, 3] = current[:3, :3] @ ROBOT_CONFIG.cam_offset_3d
    node = SimpleNamespace(last_T=previous, last_stamp=1.0, smoothed_velocity=0.0)
    node.camera_to_robot_center = partial(PlanningNode.camera_to_robot_center, node)
    PlanningNode.update_velocity_estimate(node, current, 2.0)
    assert node.smoothed_velocity < 1e-9


if __name__ == "__main__":
    for name, function in list(globals().items()):
        if name.startswith("test_"):
            function()
    print("planning tests passed")
