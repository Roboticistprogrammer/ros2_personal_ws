"""ROS 2 YOLOv11 pallet detector and monocular 6-DoF pose estimation node."""

from collections import deque
import json
from pathlib import Path
import time
from typing import Dict, List, Optional

from ament_index_python.packages import get_package_share_directory
from ament_index_python.packages import PackageNotFoundError
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseArray
import message_filters
import numpy as np
from rcl_interfaces.msg import SetParametersResult
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo
from sensor_msgs.msg import Image
from std_msgs.msg import String
from ultralytics import YOLO
from vision_msgs.msg import Detection2D
from vision_msgs.msg import Detection2DArray
from vision_msgs.msg import ObjectHypothesisWithPose
from visualization_msgs.msg import MarkerArray

from yolov11_warehouse_pallet_detector.pose_estimator import CameraIntrinsics
from yolov11_warehouse_pallet_detector.pose_estimator import PalletDimensions
from yolov11_warehouse_pallet_detector.pose_estimator import PalletPoseEstimator
from yolov11_warehouse_pallet_detector.pose_estimator import PalletTFBroadcaster
from yolov11_warehouse_pallet_detector.pose_estimator import pose_estimates_to_marker_array
from yolov11_warehouse_pallet_detector.pose_estimator import pose_estimates_to_pose_array
from yolov11_warehouse_pallet_detector.pose_estimator import PoseEstimate


PACKAGE_NAME = 'yolov11_warehouse_pallet_detector'
DEFAULT_MODEL_NAME = 'whole_pallet_n_640.pt'


def get_default_model_path() -> str:
    """Return the installed model path, falling back to the source tree."""
    try:
        package_share = Path(get_package_share_directory(PACKAGE_NAME))
        installed_model = package_share / 'models' / DEFAULT_MODEL_NAME
        if installed_model.exists():
            return str(installed_model)
    except PackageNotFoundError:
        pass

    package_dir = Path(__file__).resolve().parent
    source_model = package_dir.parent / 'models' / DEFAULT_MODEL_NAME
    return str(source_model)


def infer_backend_name(model_path: str) -> str:
    """Identify inference runtime backend from model file extension."""
    suffix = Path(model_path).suffix.lower()
    if suffix == '.pt':
        return 'pytorch'
    if suffix == '.onnx':
        return 'onnx'
    if suffix in ('.engine', '.trt'):
        return 'tensorrt'
    return suffix.lstrip('.') or 'unknown'


class Yolov11Detector(Node):
    """Subscribe to camera streams and publish 2D detections and 6-DoF poses."""

    def __init__(self, node_name: str = 'yolov11_detector', **kwargs):
        """Initialize parameters, model backend, pose estimator, and ROS I/O."""
        super().__init__(node_name, **kwargs)

        # Model & inference parameters
        self.declare_parameter('model_path', get_default_model_path())
        self.declare_parameter('imgsz', 640)
        self.declare_parameter('device', '')
        self.declare_parameter('conf_threshold', 0.25)
        self.declare_parameter('confidence_threshold', -1.0)
        self.declare_parameter('iou_threshold', 0.45)
        self.declare_parameter('half', False)

        # Topic parameters
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/camera_info')
        self.declare_parameter('depth_topic', '~/depth/image_raw')
        self.declare_parameter('annotated_image_topic', '/camera/detections/image')
        self.declare_parameter('detections_topic', '/camera/detections')
        self.declare_parameter('poses_topic', '~/pallet_poses')
        self.declare_parameter('markers_topic', '~/pallet_markers')
        self.declare_parameter('timing_topic', '~/timing_metrics')

        # 6-DoF monocular solvePnP parameters
        self.declare_parameter('enable_pnp', True)
        self.declare_parameter('pallet_type', 'eur')
        self.declare_parameter('pallet_width_m', 1.20)
        self.declare_parameter('pallet_height_m', 0.144)
        self.declare_parameter('pallet_depth_m', 0.80)
        self.declare_parameter('pnp_method', 'ippe')
        self.declare_parameter('corner_estimation_mode', 'contour')
        self.declare_parameter('min_contour_area_ratio', 0.25)

        # Visualization & TF2 parameters
        self.declare_parameter('publish_tf', True)
        self.declare_parameter('publish_markers', True)
        self.declare_parameter('publish_annotated_image', True)
        self.declare_parameter('tf_prefix', 'pallet')
        self.declare_parameter('camera_optical_frame', '')
        self.declare_parameter('marker_lifetime_sec', 0.5)

        # Optional RGB-D ablation parameters
        self.declare_parameter('use_depth', False)
        self.declare_parameter('depth_scale', 0.001)
        self.declare_parameter('depth_sync_slop_sec', 0.05)
        self.declare_parameter('depth_sync_queue_size', 10)
        self.declare_parameter('depth_inner_roi_ratio', 0.5)
        self.declare_parameter('depth_min_m', 0.2)
        self.declare_parameter('depth_max_m', 25.0)

        # Timing diagnostics
        self.declare_parameter('log_timing_interval', 50)

        self.model_path = str(self.get_parameter('model_path').value)
        self.backend = infer_backend_name(self.model_path)
        self.imgsz = int(self.get_parameter('imgsz').value)
        self.device = str(self.get_parameter('device').value)
        self.conf_threshold = float(self.get_parameter('conf_threshold').value)
        legacy_conf = float(self.get_parameter('confidence_threshold').value)
        if 0.0 <= legacy_conf <= 1.0:
            self.conf_threshold = legacy_conf
        self.iou_threshold = float(self.get_parameter('iou_threshold').value)
        self.half = bool(self.get_parameter('half').value)

        image_topic = str(self.get_parameter('image_topic').value)
        camera_info_topic = str(self.get_parameter('camera_info_topic').value)
        depth_topic = str(self.get_parameter('depth_topic').value)
        annotated_topic = str(self.get_parameter('annotated_image_topic').value)
        detections_topic = str(self.get_parameter('detections_topic').value)
        poses_topic = str(self.get_parameter('poses_topic').value)
        markers_topic = str(self.get_parameter('markers_topic').value)
        timing_topic = str(self.get_parameter('timing_topic').value)

        self.enable_pnp = bool(self.get_parameter('enable_pnp').value)
        self.publish_tf = bool(self.get_parameter('publish_tf').value)
        self.publish_markers = bool(self.get_parameter('publish_markers').value)
        self.publish_annotated_image = bool(
            self.get_parameter('publish_annotated_image').value
        )
        self.tf_prefix = str(self.get_parameter('tf_prefix').value)
        self.camera_optical_frame = str(
            self.get_parameter('camera_optical_frame').value
        )
        self.marker_lifetime_sec = float(
            self.get_parameter('marker_lifetime_sec').value
        )

        self.use_depth = bool(self.get_parameter('use_depth').value)
        self.depth_scale = float(self.get_parameter('depth_scale').value)
        self.depth_inner_roi_ratio = float(
            self.get_parameter('depth_inner_roi_ratio').value
        )
        self.depth_min_m = float(self.get_parameter('depth_min_m').value)
        self.depth_max_m = float(self.get_parameter('depth_max_m').value)
        self.log_timing_interval = int(
            self.get_parameter('log_timing_interval').value
        )

        if not Path(self.model_path).is_file():
            raise FileNotFoundError(f'YOLOv11 model not found: {self.model_path}')

        self.pallet_dimensions = PalletDimensions.from_preset(
            pallet_type=str(self.get_parameter('pallet_type').value),
            width_m=float(self.get_parameter('pallet_width_m').value),
            height_m=float(self.get_parameter('pallet_height_m').value),
            depth_m=float(self.get_parameter('pallet_depth_m').value),
        )
        self.pose_estimator = PalletPoseEstimator(
            dimensions=self.pallet_dimensions,
            pnp_method=str(self.get_parameter('pnp_method').value),
            corner_estimation_mode=str(
                self.get_parameter('corner_estimation_mode').value
            ),
            min_contour_area_ratio=float(
                self.get_parameter('min_contour_area_ratio').value
            ),
        )

        self.bridge = CvBridge()
        self.model = YOLO(self.model_path, task='detect')
        self.intrinsics: Optional[CameraIntrinsics] = None
        self._warned_no_camera_info = False

        # Rolling timing window for periodic diagnostics
        self._frame_count = 0
        self._timing_window: deque = deque(maxlen=200)

        # Publishers
        self.annotated_image_publisher = self.create_publisher(
            Image,
            annotated_topic,
            10,
        )
        self.detections_publisher = self.create_publisher(
            Detection2DArray,
            detections_topic,
            10,
        )
        self.poses_publisher = self.create_publisher(
            PoseArray,
            poses_topic,
            10,
        )
        self.markers_publisher = self.create_publisher(
            MarkerArray,
            markers_topic,
            10,
        )
        self.timing_publisher = self.create_publisher(
            String,
            timing_topic,
            10,
        )
        self.tf_broadcaster = PalletTFBroadcaster(self, tf_prefix=self.tf_prefix)

        # CameraInfo subscription (used for solvePnP and RGB-D back-projection)
        self.camera_info_subscription = self.create_subscription(
            CameraInfo,
            camera_info_topic,
            self.camera_info_callback,
            10,
        )

        # RGB-only (passive monocular) vs. synchronized RGB-D ablation mode
        self.image_subscription = None
        self._rgb_filter_sub = None
        self._depth_filter_sub = None
        self._rgbd_sync = None
        if self.use_depth:
            queue_size = int(self.get_parameter('depth_sync_queue_size').value)
            slop = float(self.get_parameter('depth_sync_slop_sec').value)
            self._rgb_filter_sub = message_filters.Subscriber(
                self, Image, image_topic
            )
            self._depth_filter_sub = message_filters.Subscriber(
                self, Image, depth_topic
            )
            self._rgbd_sync = message_filters.ApproximateTimeSynchronizer(
                [self._rgb_filter_sub, self._depth_filter_sub],
                queue_size=queue_size,
                slop=slop,
            )
            self._rgbd_sync.registerCallback(self.rgbd_callback)
        else:
            self.image_subscription = self.create_subscription(
                Image,
                image_topic,
                self.image_callback,
                10,
            )

        # Dynamic parameter callback for live tuning
        self.add_on_set_parameters_callback(self._on_set_parameters)

        mode_str = 'rgbd_ablation' if self.use_depth else 'passive_monocular'
        self.get_logger().info(
            f'YOLOv11 detector ready: model={self.model_path} '
            f'(backend={self.backend}, imgsz={self.imgsz}), mode={mode_str}, '
            f'image_topic={image_topic}, camera_info_topic={camera_info_topic}, '
            f'enable_pnp={self.enable_pnp}'
        )

    def _on_set_parameters(self, params) -> SetParametersResult:
        """Validate and apply live dynamic parameter updates."""
        for param in params:
            name = param.name
            val = param.value
            if name in ('conf_threshold', 'confidence_threshold'):
                fval = float(val)
                if not 0.0 <= fval <= 1.0:
                    return SetParametersResult(
                        successful=False,
                        reason=f'{name} must be within [0.0, 1.0], got {fval}',
                    )
                self.conf_threshold = fval
            elif name == 'iou_threshold':
                fval = float(val)
                if not 0.0 <= fval <= 1.0:
                    return SetParametersResult(
                        successful=False,
                        reason=f'iou_threshold must be within [0.0, 1.0], got {fval}',
                    )
                self.iou_threshold = fval
            elif name == 'enable_pnp':
                self.enable_pnp = bool(val)
            elif name == 'publish_tf':
                self.publish_tf = bool(val)
            elif name == 'publish_markers':
                self.publish_markers = bool(val)
            elif name == 'publish_annotated_image':
                self.publish_annotated_image = bool(val)
            elif name == 'pnp_method':
                try:
                    self.pose_estimator.set_pnp_method(str(val))
                except ValueError as exc:
                    return SetParametersResult(successful=False, reason=str(exc))
            elif name == 'corner_estimation_mode':
                try:
                    self.pose_estimator.set_corner_estimation_mode(str(val))
                except ValueError as exc:
                    return SetParametersResult(successful=False, reason=str(exc))
        return SetParametersResult(successful=True)

    def camera_info_callback(self, msg: CameraInfo) -> None:
        """Cache camera intrinsics K and distortion D from CameraInfo."""
        intrinsics = CameraIntrinsics.from_camera_info(msg)
        if intrinsics.is_valid:
            self.intrinsics = intrinsics
            self._warned_no_camera_info = False

    def image_callback(self, msg: Image) -> None:
        """Handle passive monocular RGB frames."""
        self._process_frame(msg, depth_msg=None)

    def rgbd_callback(self, rgb_msg: Image, depth_msg: Image) -> None:
        """Handle synchronized RGB + aligned depth frames for ablation."""
        self._process_frame(rgb_msg, depth_msg=depth_msg)

    def _process_frame(
        self,
        rgb_msg: Image,
        depth_msg: Optional[Image] = None,
    ) -> None:
        """Run detection, optional 6-DoF PnP / RGB-D comparison, and publish."""
        t_callback_start = time.perf_counter()

        # 1. Preprocessing: ROS Image -> OpenCV numpy array
        t_pre_start = time.perf_counter()
        cv_image = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
        depth_image: Optional[np.ndarray] = None
        if depth_msg is not None:
            depth_image = self.bridge.imgmsg_to_cv2(
                depth_msg, desired_encoding='passthrough'
            )
        t_pre_ms = (time.perf_counter() - t_pre_start) * 1000.0

        # 2. Pure model forward pass
        predict_kwargs = {
            'conf': self.conf_threshold,
            'iou': self.iou_threshold,
            'imgsz': self.imgsz,
            'verbose': False,
        }
        if self.device:
            predict_kwargs['device'] = self.device
        if self.half and self.backend == 'pytorch':
            predict_kwargs['half'] = True

        t_inf_start = time.perf_counter()
        results = self.model.predict(cv_image, **predict_kwargs)
        t_inf_ms = (time.perf_counter() - t_inf_start) * 1000.0
        result = results[0]

        detection_array = self._to_detection_array(result, rgb_msg.header)
        self.detections_publisher.publish(detection_array)

        # 3. Monocular 6-DoF solvePnP + optional RGB-D back-projection
        t_pnp_start = time.perf_counter()
        pose_estimates: List[PoseEstimate] = []
        depth_comparisons: List[Dict[str, float]] = []

        if self.enable_pnp or depth_image is not None:
            if self.intrinsics is None or not self.intrinsics.is_valid:
                if not self._warned_no_camera_info:
                    self.get_logger().warning(
                        'Waiting for valid sensor_msgs/CameraInfo before '
                        'computing 6-DoF pallet poses.'
                    )
                    self._warned_no_camera_info = True
            else:
                pose_estimates, depth_comparisons = self._estimate_poses(
                    cv_image,
                    result,
                    depth_image=depth_image,
                )

                pose_array = pose_estimates_to_pose_array(
                    pose_estimates,
                    rgb_msg.header,
                    frame_id_override=self.camera_optical_frame,
                )
                self.poses_publisher.publish(pose_array)

                if self.publish_tf and pose_estimates:
                    self.tf_broadcaster.broadcast(
                        pose_estimates,
                        rgb_msg.header,
                        frame_id_override=self.camera_optical_frame,
                    )

                if self.publish_markers:
                    marker_array = pose_estimates_to_marker_array(
                        pose_estimates,
                        rgb_msg.header,
                        dimensions=self.pallet_dimensions,
                        lifetime_sec=self.marker_lifetime_sec,
                        frame_id_override=self.camera_optical_frame,
                    )
                    self.markers_publisher.publish(marker_array)

        t_pnp_ms = (time.perf_counter() - t_pnp_start) * 1000.0

        # Optional annotated image publication
        if self.publish_annotated_image:
            annotated_frame = result.plot()
            if self.intrinsics is not None and self.intrinsics.is_valid:
                for est in pose_estimates:
                    self.pose_estimator.draw_pose_overlay(
                        annotated_frame, est, self.intrinsics
                    )
            annotated_msg = self.bridge.cv2_to_imgmsg(
                annotated_frame, encoding='bgr8'
            )
            annotated_msg.header = rgb_msg.header
            self.annotated_image_publisher.publish(annotated_msg)

        t_e2e_ms = (time.perf_counter() - t_callback_start) * 1000.0

        # Optional header-stamp end-to-end latency (when ROS clock is synchronized)
        stamp_e2e_ms = None
        if rgb_msg.header.stamp.sec > 0 or rgb_msg.header.stamp.nanosec > 0:
            now_ns = self.get_clock().now().nanoseconds
            stamp_ns = (
                int(rgb_msg.header.stamp.sec) * 1_000_000_000
                + int(rgb_msg.header.stamp.nanosec)
            )
            delta_ms = (now_ns - stamp_ns) / 1e6
            if 0.0 <= delta_ms <= 60_000.0:
                stamp_e2e_ms = round(delta_ms, 3)

        # Publish timing & depth ablation diagnostics
        metrics_payload = {
            'frame': self._frame_count,
            'model': Path(self.model_path).name,
            'backend': self.backend,
            'imgsz': self.imgsz,
            'pre_ms': round(t_pre_ms, 4),
            'inf_ms': round(t_inf_ms, 4),
            'pnp_ms': round(t_pnp_ms, 4),
            'e2e_ms': round(t_e2e_ms, 4),
            'stamp_e2e_ms': stamp_e2e_ms,
            'num_detections': len(detection_array.detections),
            'num_poses': len(pose_estimates),
            'depth_comparisons': depth_comparisons,
        }
        timing_msg = String()
        timing_msg.data = json.dumps(metrics_payload)
        self.timing_publisher.publish(timing_msg)

        self._frame_count += 1
        self._timing_window.append((t_pre_ms, t_inf_ms, t_pnp_ms, t_e2e_ms))

        if depth_comparisons:
            for cmp_item in depth_comparisons:
                self.get_logger().info(
                    f"[Depth Ablation] pallet_{int(cmp_item['pallet_id'])}: "
                    f"Z_pnp={cmp_item['z_pnp_m']:.3f}m, "
                    f"Z_depth={cmp_item['z_depth_m']:.3f}m, "
                    f"err={cmp_item['z_error_m']:+.3f}m "
                    f"(|err|={cmp_item['z_abs_error_m']:.3f}m)"
                )

        if (
            self.log_timing_interval > 0
            and self._frame_count % self.log_timing_interval == 0
        ):
            arr = np.array(self._timing_window, dtype=np.float64)
            means = arr.mean(axis=0)
            fps = 1000.0 / means[3] if means[3] > 0.0 else 0.0
            self.get_logger().info(
                f'Timing (last {len(arr)} frames): '
                f'pre={means[0]:.2f}ms, inf={means[1]:.2f}ms, '
                f'pnp={means[2]:.2f}ms, e2e={means[3]:.2f}ms ({fps:.1f} FPS)'
            )

    def _estimate_poses(
        self,
        cv_image: np.ndarray,
        result,
        depth_image: Optional[np.ndarray] = None,
    ):
        """Estimate 6-DoF poses for all detected pallets and compare with depth."""
        estimates: List[PoseEstimate] = []
        depth_comparisons: List[Dict[str, float]] = []

        boxes = result.boxes
        if boxes is None or self.intrinsics is None:
            return estimates, depth_comparisons

        names = result.names or {}
        for idx, box in enumerate(boxes):
            xyxy = box.xyxy[0].tolist()
            class_index = int(box.cls[0].item())
            score = float(box.conf[0].item())
            class_id = str(names.get(class_index, class_index))

            est = None
            if self.enable_pnp:
                est = self.pose_estimator.estimate_pose(
                    image=cv_image,
                    bbox_xyxy=xyxy,
                    intrinsics=self.intrinsics,
                    pallet_id=idx,
                    confidence=score,
                    class_id=class_id,
                )

            depth_pos = None
            if depth_image is not None:
                depth_pos = PalletPoseEstimator.backproject_depth(
                    depth_image=depth_image,
                    bbox_xyxy=xyxy,
                    intrinsics=self.intrinsics,
                    inner_roi_ratio=self.depth_inner_roi_ratio,
                    depth_scale=self.depth_scale,
                    min_depth_m=self.depth_min_m,
                    max_depth_m=self.depth_max_m,
                )

            if est is not None:
                if depth_pos is not None:
                    est.depth_position = depth_pos
                    est.depth_z_m = float(depth_pos[2])
                    z_pnp = float(est.position[2])
                    z_depth = float(depth_pos[2])
                    z_err = z_pnp - z_depth
                    depth_comparisons.append({
                        'pallet_id': float(idx),
                        'z_pnp_m': round(z_pnp, 4),
                        'z_depth_m': round(z_depth, 4),
                        'z_error_m': round(z_err, 4),
                        'z_abs_error_m': round(abs(z_err), 4),
                        'xyz_l2_error_m': round(
                            float(np.linalg.norm(est.position - depth_pos)), 4
                        ),
                    })
                estimates.append(est)
            elif depth_pos is not None:
                # Depth-only fallback when PnP is disabled dynamically
                corners = self.pose_estimator.extract_corners(cv_image, xyxy)
                estimates.append(
                    PoseEstimate(
                        pallet_id=idx,
                        position=depth_pos,
                        quaternion=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
                        rvec=np.zeros((3, 1), dtype=np.float64),
                        tvec=depth_pos.reshape((3, 1)),
                        corners_2d=corners,
                        bbox_xyxy=(
                            float(xyxy[0]),
                            float(xyxy[1]),
                            float(xyxy[2]),
                            float(xyxy[3]),
                        ),
                        reprojection_error_px=0.0,
                        confidence=score,
                        class_id=class_id,
                        depth_z_m=float(depth_pos[2]),
                        depth_position=depth_pos,
                    )
                )

        return estimates, depth_comparisons

    def _to_detection_array(self, result, header) -> Detection2DArray:
        """Convert one Ultralytics result into a Detection2DArray message."""
        detection_array = Detection2DArray()
        detection_array.header = header

        names = result.names or {}
        boxes = result.boxes
        if boxes is None:
            return detection_array

        for box in boxes:
            xywh = box.xywh[0].tolist()
            class_index = int(box.cls[0].item())
            score = float(box.conf[0].item())

            detection = Detection2D()
            detection.header = header
            detection.bbox.center.position.x = float(xywh[0])
            detection.bbox.center.position.y = float(xywh[1])
            detection.bbox.center.theta = 0.0
            detection.bbox.size_x = float(xywh[2])
            detection.bbox.size_y = float(xywh[3])

            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = str(names.get(class_index, class_index))
            hypothesis.hypothesis.score = score
            detection.results.append(hypothesis)

            detection_array.detections.append(detection)

        return detection_array


def main(args=None):
    """Start the YOLOv11 detector node."""
    rclpy.init(args=args)
    node = Yolov11Detector()

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
