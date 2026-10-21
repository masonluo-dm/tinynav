import os

# Must precede the numpy import (cv2 pulls it in). The mask decode's small matmul gains nothing from
# OpenBLAS threads, and on a CPU shared with nav they spin: 3.5 ms -> 0.7 ms per frame on Orin Nano.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import asyncio
import logging
import platform
import signal
import sys
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from tinynav.core.models_trt import YoloSegTRT

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

_COLORS = np.random.default_rng(0).integers(64, 256, (80, 3)).astype(np.uint8)


def put_label(img: np.ndarray, text: str, org: tuple[int, int], color, scale: float = 0.5) -> None:
    """Draw text on a filled background whose top-left corner is at org."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x, y), (x + tw + 4, y + th + base + 4), color, -1)
    cv2.putText(img, text, (x + 2, y + th + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)


def draw_instances(gray: np.ndarray, det: np.ndarray, masks: np.ndarray, names: list[str]) -> np.ndarray:
    """BGR copy of gray with half-transparent masks, boxes and class/score labels."""
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for (x1, y1, x2, y2), cls, mask in zip(np.ceil(det[:, :4]).astype(int).clip(0), det[:, 5], masks):
        # Masks are empty outside their boxes, so blend only the box region.
        roi, m = vis[y1:y2, x1:x2], mask[y1:y2, x1:x2]
        roi[m] = roi[m] // 2 + _COLORS[int(cls) % len(_COLORS)] // 2
    for x1, y1, x2, y2, score, cls in det:
        color = tuple(int(c) for c in _COLORS[int(cls) % len(_COLORS)])
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        put_label(vis, f"{names[int(cls)]} {score:.2f}", (int(x1), max(int(y1) - 20, 0)), color)
    return vis


class ObjectDetectionNode(Node):
    """YOLO instance segmentation on the left camera image.

    Publishes, all stamped with the input image header:
      /object_detection/detections     vision_msgs/Detection2DArray; Detection2D.id is the instance id
      /object_detection/instance_mask  mono8, 0 = background, k = instance id k (higher score wins overlaps)
      /object_detection/visualization  bgr8 debug overlay, drawn only while someone subscribes

    3D boxes are object_box3d_node's, a separate process: run in this one, their numpy work holds the GIL
    and slows the 2D rate.
    """

    def __init__(self, engine_path: str | None = None, conf: float = 0.25,
                 image_topic: str = "/camera/camera/infra1/image_rect_raw"):
        super().__init__("object_detection_node")
        self.model = YoloSegTRT(conf=conf) if engine_path is None else YoloSegTRT(engine_path, conf=conf)
        self.bridge = CvBridge()
        self._async_loop = asyncio.new_event_loop()
        self.det_pub = self.create_publisher(Detection2DArray, "/object_detection/detections", 10)
        self.mask_pub = self.create_publisher(Image, "/object_detection/instance_mask", 10)
        self.vis_pub = self.create_publisher(Image, "/object_detection/visualization", 1)
        # Best-effort depth 1: always process the newest frame, drop stale ones when inference falls behind.
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, image_topic, self.image_callback, qos)
        self.stats = {}  # exponential moving averages, ms
        self.last_t = None
        self.create_timer(2.0, self.log_stats)
        logger.info(f"YOLO seg on {platform.machine()}, waiting for {image_topic}")

    def _update(self, key: str, value: float, alpha: float = 0.1):
        self.stats[key] = value if key not in self.stats else (1 - alpha) * self.stats[key] + alpha * value

    def image_callback(self, msg: Image):
        t0 = time.perf_counter()
        gray = self.bridge.imgmsg_to_cv2(msg, "mono8")
        det, masks = self._async_loop.run_until_complete(self.model.infer(gray))
        t1 = time.perf_counter()

        det_msg = Detection2DArray(header=msg.header)
        label = np.zeros(gray.shape, dtype=np.uint8)
        for i in reversed(range(min(len(det), 255))):  # low score first, so higher scores overwrite
            x1, y1, x2, y2, score, cls = det[i]
            label[masks[i]] = i + 1
            d = Detection2D(header=msg.header, id=str(i + 1))
            d.bbox.center.position.x = float(x1 + x2) / 2
            d.bbox.center.position.y = float(y1 + y2) / 2
            d.bbox.size_x = float(x2 - x1)
            d.bbox.size_y = float(y2 - y1)
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = self.model.names[int(cls)]
            hyp.hypothesis.score = float(score)
            d.results.append(hyp)
            det_msg.detections.append(d)
        det_msg.detections.reverse()
        self.det_pub.publish(det_msg)
        mask_msg = self.bridge.cv2_to_imgmsg(label, "mono8")
        mask_msg.header = msg.header
        self.mask_pub.publish(mask_msg)
        t2 = time.perf_counter()

        self._update("infer", (t1 - t0) * 1e3)
        self._update("publish", (t2 - t1) * 1e3)
        if self.last_t is not None:
            self._update("interval", (t0 - self.last_t) * 1e3)
        self.last_t = t0

        if self.vis_pub.get_subscription_count() > 0:
            vis = draw_instances(gray, det, masks, self.model.names)
            s = self.stats
            put_label(vis, f"infer {s['infer']:.1f} ms | {len(det)} objs | {gray.shape[0]}x{gray.shape[1]}", (0, 0), (0, 255, 255))
            vis_msg = self.bridge.cv2_to_imgmsg(vis, "bgr8")
            vis_msg.header = msg.header
            self.vis_pub.publish(vis_msg)

    def log_stats(self):
        if "interval" in self.stats:
            s = self.stats
            logger.info(f"fps {1e3 / s['interval']:.1f} | infer {s['infer']:.2f} ms | publish {s['publish']:.2f} ms")

    def destroy_node(self):
        self._async_loop.close()
        super().destroy_node()


def main(args=None):
    # rclpy's own SIGINT handler invalidates the context under an in-flight callback's publish();
    # raise KeyboardInterrupt instead (also when SIGINT was inherited as ignored, e.g. `cmd &`).
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    parser = argparse.ArgumentParser(description='Run TinyNav YOLO instance segmentation node.')
    parser.add_argument('--engine', default=None, help='TensorRT plan (default: tinynav/models/yolo26s_seg_dynamic_<arch>.plan)')
    parser.add_argument('--conf', type=float, default=0.25, help='Score threshold.')
    parser.add_argument('--image_topic', default='/camera/camera/infra1/image_rect_raw', help='Left camera mono8 image.')
    parsed_args = parser.parse_args(args=sys.argv[1:] if args is None else args)

    node = ObjectDetectionNode(parsed_args.engine, parsed_args.conf, parsed_args.image_topic)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
