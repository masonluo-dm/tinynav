import os

# Must precede the numpy import (cv2 pulls it in): OpenBLAS threads gain nothing at these sizes and spin
# on a CPU shared with nav.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import logging
import signal
import sys
import time
import zlib

import message_filters
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
from vision_msgs.msg import Detection2DArray, Detection3D, Detection3DArray
from visualization_msgs.msg import Marker, MarkerArray

from tinynav.core.object_box3d import Box3D, estimate_box

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Box corner k has sign bits (x, y, z) = (k & 1, k & 2, k & 4); edges join corners one bit apart.
_SIGNS = np.array([[(k >> i & 1) - 0.5 for i in range(3)] for k in range(8)])
_EDGES = [(a, a | b) for b in (1, 2, 4) for a in range(8) if not a & b]


def class_color(name: str) -> tuple[float, float, float]:
    """A fixed colour per class name, the same in every process."""
    r, g, b = np.random.default_rng(zlib.crc32(name.encode())).integers(64, 256, 3) / 255.0
    return float(r), float(g), float(b)


def box_markers(header, boxes: list[tuple[int, str, Box3D]]) -> MarkerArray:
    """Wireframe and label per (instance id, class name, box); clears the previous frame's markers first."""
    out = MarkerArray(markers=[Marker(header=header, action=Marker.DELETEALL)])
    for inst, name, box in boxes:
        corners = box.center + (_SIGNS * box.size) @ box.rotation.T
        r, g, b = class_color(name)
        lines = Marker(header=header, ns="box", id=inst, type=Marker.LINE_LIST, action=Marker.ADD)
        lines.pose.orientation.w = 1.0
        lines.scale.x = 0.01
        lines.color.r, lines.color.g, lines.color.b, lines.color.a = r, g, b, 1.0
        lines.points = [Point(x=float(x), y=float(y), z=float(z)) for e in _EDGES for x, y, z in corners[list(e)]]
        label = Marker(header=header, ns="label", id=inst, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
        top = box.center - box.rotation[:, 1] * (box.size[1] / 2 + 0.05)  # box y points down
        label.pose.position = Point(x=float(top[0]), y=float(top[1]), z=float(top[2]))
        label.pose.orientation.w = 1.0
        label.scale.z = 0.08
        label.color.r, label.color.g, label.color.b, label.color.a = r, g, b, 1.0
        label.text = name if box.yaw_reliable else f"{name} (yaw?)"
        out.markers += [lines, label]
    return out


class ObjectBox3DNode(Node):
    """An upright 3D box per object_detection_node instance, from a depth image registered to its camera.

    Subscribes, exactly synchronised on one stamp:
      /object_detection/detections, /object_detection/instance_mask  from object_detection_node
      depth_topic        depth registered to that image (same size and intrinsics): 32FC1 m or 16UC1 mm,
                         e.g. looper_bridge_node's /slam/depth
      camera_info_topic  the intrinsics of both
    Publishes, stamped with the depth header:
      /object_detection/detections_3d  vision_msgs/Detection3DArray in the depth frame; ids as in 2D
      /object_detection/markers        box wireframes, drawn only while someone subscribes

    A pixel two instances claim belongs to the higher-scoring one (the instance mask's rule), so an occluded
    object gets none of its occluder's depth. Boxes assume the camera is level apart from mount_pitch
    (object_box3d).
    """

    def __init__(self, depth_topic: str = "/slam/depth", camera_info_topic: str = "/slam/camera_info",
                 mount_pitch_deg: float = 0.0, max_range: float = 4.0, min_points: int = 50,
                 camera_height: float | None = None):
        super().__init__("object_box3d_node")
        self.bridge = CvBridge()
        self.box_args = dict(mount_pitch=np.radians(mount_pitch_deg), z_range=(0.3, max_range),
                             min_points=min_points, camera_height=camera_height)
        self.det3d_pub = self.create_publisher(Detection3DArray, "/object_detection/detections_3d", 10)
        self.marker_pub = self.create_publisher(MarkerArray, "/object_detection/markers", 1)
        self.sync = message_filters.TimeSynchronizer(
            [message_filters.Subscriber(self, Detection2DArray, "/object_detection/detections"),
             message_filters.Subscriber(self, Image, "/object_detection/instance_mask"),
             message_filters.Subscriber(self, Image, depth_topic),
             message_filters.Subscriber(self, CameraInfo, camera_info_topic)], 10)
        self.sync.registerCallback(self.callback)
        self.stats = {}  # exponential moving averages, ms
        self.last_t = None
        self.create_timer(2.0, self.log_stats)
        logger.info(f"3D boxes from {depth_topic} and /object_detection/{{detections,instance_mask}}")

    def _update(self, key: str, value: float, alpha: float = 0.1):
        self.stats[key] = value if key not in self.stats else (1 - alpha) * self.stats[key] + alpha * value

    def callback(self, dets: Detection2DArray, mask_msg: Image, depth_msg: Image, info_msg: CameraInfo):
        t0 = time.perf_counter()
        label = self.bridge.imgmsg_to_cv2(mask_msg, "mono8")
        depth = self.bridge.imgmsg_to_cv2(depth_msg, "passthrough")
        if depth_msg.encoding in ("mono16", "16UC1"):  # the Looper's raw depth, mm; /slam/depth is already m
            depth = depth.astype(np.float32) / 1000.0
        if depth.shape != label.shape:
            logger.error(f"depth {depth.shape} is not registered to the {label.shape} image; no 3D boxes")
            return
        K = np.array(info_msg.k).reshape(3, 3)
        h, w = label.shape

        out, drawn = Detection3DArray(header=depth_msg.header), []
        for d in dets.detections:
            inst, c, sx, sy = int(d.id), d.bbox.center.position, d.bbox.size_x, d.bbox.size_y
            box = (c.x - sx / 2, c.y - sy / 2, c.x + sx / 2, c.y + sy / 2)
            x1, y1, x2, y2 = np.ceil(box).astype(int).clip(0, [w, h, w, h])
            mask = np.zeros(label.shape, bool)
            mask[y1:y2, x1:x2] = label[y1:y2, x1:x2] == inst
            b = estimate_box(mask, box, depth, K, **self.box_args)
            if b is None:
                continue
            d3 = Detection3D(header=depth_msg.header, id=d.id, results=d.results)
            d3.bbox.center.position = Point(x=float(b.center[0]), y=float(b.center[1]), z=float(b.center[2]))
            qx, qy, qz, qw = Rotation.from_matrix(b.rotation).as_quat()
            d3.bbox.center.orientation.x, d3.bbox.center.orientation.y = float(qx), float(qy)
            d3.bbox.center.orientation.z, d3.bbox.center.orientation.w = float(qz), float(qw)
            d3.bbox.size.x, d3.bbox.size.y, d3.bbox.size.z = (float(v) for v in b.size)
            out.detections.append(d3)
            drawn.append((inst, d.results[0].hypothesis.class_id, b))
        self.det3d_pub.publish(out)
        if self.marker_pub.get_subscription_count() > 0:
            self.marker_pub.publish(box_markers(depth_msg.header, drawn))

        self._update("box3d", (time.perf_counter() - t0) * 1e3)
        if self.last_t is not None:
            self._update("interval", (t0 - self.last_t) * 1e3)
        self.last_t = t0

    def log_stats(self):
        if "interval" in self.stats:
            s = self.stats
            logger.info(f"rate {1e3 / s['interval']:.1f} Hz | box3d {s['box3d']:.2f} ms")


def main(args=None):
    # As object_detection_node: KeyboardInterrupt on SIGINT, not rclpy's handler.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    parser = argparse.ArgumentParser(description='Upright 3D boxes for object_detection_node instances.')
    parser.add_argument('--depth_topic', default='/slam/depth', help='Depth registered to the image: 32FC1 m, or 16UC1 mm.')
    parser.add_argument('--camera_info_topic', default='/slam/camera_info', help='Intrinsics of the image and depth.')
    parser.add_argument('--mount_pitch', type=float, default=0.0, help='Camera pitch below level, deg.')
    parser.add_argument('--max_range', type=float, default=4.0, help='Ignore depth beyond this, m.')
    parser.add_argument('--min_points', type=int, default=50, help='No 3D box for an instance with fewer depth points.')
    parser.add_argument('--camera_height', type=float, default=None, help='Camera height above the floor, m; drops floor points.')
    a = parser.parse_args(args=sys.argv[1:] if args is None else args)

    node = ObjectBox3DNode(a.depth_topic, a.camera_info_topic, a.mount_pitch, a.max_range, a.min_points, a.camera_height)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
