"""RT-DETR person detector as a ROS 2 node: camera image and point cloud in, vision_msgs/Detection3DArray out."""

from __future__ import annotations

import message_filters
import numpy as np
import rclpy
import torch
from arena_rclpy_mixins.params import Param, ParamGroup
from arena_rclpy_mixins.spin import spin_node
from box_point import box_to_point
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, PointCloud2
from sensor_msgs_py import point_cloud2
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

MODEL = "PekingU/rtdetr_r18vd"  # RT-DETR-R18 trained on COCO, Apache-2.0
MODEL_REVISION = "ac77a11ff0170a41b771c03264987f8ce2b0d753"
OUTPUT_TOPIC = "people_detections"  # every Arena detector publishes here, so the perception node reads any of them


class DetectorParams(ParamGroup):
    INPUT_TOPIC = Param[str]("input_topic", "camera/image", "Camera image (rgb8 or bgr8) to detect people in.")
    POINTS_TOPIC = Param[str]("points_topic", "camera/points", "Organized point cloud of the same camera.")
    CONF_THRESHOLD = Param[float]("conf_threshold", 0.5, "Detections below this confidence are dropped.")
    RATE = Param[float]("rate", 10.0, "Frames per second to detect in; the perception node's tracker expects 10.")


def image_to_array(msg: Image) -> np.ndarray:
    """(H, W, 3) RGB array of an rgb8 or bgr8 image."""
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    image = rows[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
    if msg.encoding == "bgr8":
        return image[:, :, ::-1]
    if msg.encoding != "rgb8":
        raise ValueError(f"RT-DETR node reads rgb8 or bgr8 images, got {msg.encoding}")
    return image


class RtDetrNode(Node):
    def __init__(self) -> None:
        super().__init__("rtdetr")
        params = DetectorParams(self)
        self.conf_threshold = params.CONF_THRESHOLD.value
        self.period = 1.0 / params.RATE.value
        self.next_stamp = 0.0
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = RTDetrImageProcessor.from_pretrained(MODEL, revision=MODEL_REVISION)
        self.model = RTDetrForObjectDetection.from_pretrained(MODEL, revision=MODEL_REVISION)
        self.model.to(self.device)  # pyright: ignore[reportArgumentType]  transformers types Module.to as unbound
        self.model.eval()
        labels = self.model.config.label2id
        if labels is None:
            raise ValueError(f"{MODEL} has no class names")
        self.person_label = labels["person"]
        self.publisher = self.create_publisher(Detection3DArray, OUTPUT_TOPIC, 10)
        image_sub = message_filters.Subscriber(self, Image, params.INPUT_TOPIC.value, qos_profile=qos_profile_sensor_data)
        points_sub = message_filters.Subscriber(self, PointCloud2, params.POINTS_TOPIC.value, qos_profile=qos_profile_sensor_data)
        self.sync = message_filters.ApproximateTimeSynchronizer([image_sub, points_sub], queue_size=5, slop=0.01)
        self.sync.registerCallback(self.on_frame)
        self.get_logger().info(f"RT-DETR ready on {self.device.upper()}")

    def on_frame(self, image_msg: Image, cloud_msg: PointCloud2) -> None:
        stamp = image_msg.header.stamp.sec + image_msg.header.stamp.nanosec * 1e-9
        # Detect on a fixed time grid (next_stamp, next_stamp + period, ...), so a dropped camera frame
        # does not lower the average rate.
        if abs(stamp - self.next_stamp) > 2 * self.period:  # first frame, or the simulation time jumped
            self.next_stamp = stamp
        if stamp < self.next_stamp - 0.1 * self.period:  # too early; 0.1 because frames are not exactly evenly spaced
            return
        self.next_stamp += self.period

        image = image_to_array(image_msg)
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        result = self.processor.post_process_object_detection(outputs, threshold=self.conf_threshold, target_sizes=[image.shape[:2]])[0]
        cloud = point_cloud2.read_points_numpy(cloud_msg, field_names=["x", "y", "z"]).reshape(cloud_msg.height, cloud_msg.width, 3)

        out = Detection3DArray()
        out.header.stamp = image_msg.header.stamp
        out.header.frame_id = cloud_msg.header.frame_id  # the points' frame, which the positions are in
        detections: list[Detection3D] = []
        for box, label, score in zip(result["boxes"].cpu().numpy(), result["labels"].tolist(), result["scores"].tolist(), strict=True):
            if label != self.person_label:
                continue
            point = box_to_point(cloud, box, image.shape[:2])
            if point is None:
                continue
            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = "person"
            hypothesis.hypothesis.score = float(score)
            hypothesis.pose.pose.position.x = float(point[0])
            hypothesis.pose.pose.position.y = float(point[1])
            hypothesis.pose.pose.position.z = float(point[2])
            detection = Detection3D()
            detection.header = out.header
            detection.results = [hypothesis]
            detection.bbox.center.position = hypothesis.pose.pose.position
            detections.append(detection)
        out.detections = detections
        self.publisher.publish(out)


def main() -> None:
    rclpy.init()
    node = RtDetrNode()
    try:
        spin_node(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
