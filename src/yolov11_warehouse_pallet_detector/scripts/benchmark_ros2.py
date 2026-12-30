#!/usr/bin/env python3
"""Reproducible ROS 2 latency and localisation benchmarking suite."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Allow running directly from the repository without colcon install.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from yolov11_warehouse_pallet_detector.pose_estimator import CameraIntrinsics  # noqa: E402
from yolov11_warehouse_pallet_detector.pose_estimator import PalletDimensions  # noqa: E402
from yolov11_warehouse_pallet_detector.pose_estimator import PalletPoseEstimator  # noqa: E402


MODEL_NAME_RE = re.compile(
    r'^(?:whole_pallet|yolov11)_?([nsmlx])_?(\d+)\.(pt|onnx|engine|trt)$',
    re.IGNORECASE,
)

CSV_COLUMNS = [
    'Model',
    'Resolution',
    'Backend',
    'Avg Dets',
    'Pre (ms)',
    'Inf (ms)',
    'PnP (ms)',
    'E2E (ms)',
    'FPS',
    'p50 (ms)',
    'p95 (ms)',
    'p99 (ms)',
]


@dataclass
class ModelCandidate:
    """One model + resolution + backend entry to benchmark."""

    path: Path
    model_label: str
    resolution: int
    backend_label: str
    suffix: str


@dataclass
class BenchmarkRow:
    """Aggregated latency metrics for a single benchmark configuration."""

    model: str
    resolution: int
    backend: str
    avg_dets: float
    pre_ms: float
    inf_ms: float
    pnp_ms: float
    e2e_ms: float
    fps: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mode: str
    frames: int

    def to_csv_dict(self) -> Dict[str, object]:
        """Return dict keyed by exact CSV_COLUMNS names."""
        return {
            'Model': self.model,
            'Resolution': self.resolution,
            'Backend': self.backend,
            'Avg Dets': f'{self.avg_dets:.2f}',
            'Pre (ms)': f'{self.pre_ms:.3f}',
            'Inf (ms)': f'{self.inf_ms:.3f}',
            'PnP (ms)': f'{self.pnp_ms:.3f}',
            'E2E (ms)': f'{self.e2e_ms:.3f}',
            'FPS': f'{self.fps:.2f}',
            'p50 (ms)': f'{self.p50_ms:.3f}',
            'p95 (ms)': f'{self.p95_ms:.3f}',
            'p99 (ms)': f'{self.p99_ms:.3f}',
        }


def backend_display_name(suffix: str) -> str:
    """Map model file suffix to a paper-ready backend name."""
    low = suffix.lower()
    if low == '.pt':
        return 'PyTorch'
    if low == '.onnx':
        return 'ONNX'
    if low in ('.engine', '.trt'):
        try:
            import tensorrt as trt
            if not hasattr(trt.BuilderFlag, 'FP16'):
                return 'TensorRT (TF32)'
        except Exception:
            pass
        return 'TensorRT FP16'
    return low.lstrip('.').upper()


def parse_model_file(path: Path) -> ModelCandidate:
    """Infer model scale, resolution, and backend from a weight filename."""
    match = MODEL_NAME_RE.match(path.name)
    if match:
        scale = match.group(1).lower()
        res = int(match.group(2))
        ext = '.' + match.group(3).lower()
        return ModelCandidate(
            path=path,
            model_label=f'YOLOv11{scale}',
            resolution=res,
            backend_label=backend_display_name(ext),
            suffix=ext,
        )

    return ModelCandidate(
        path=path,
        model_label=path.stem,
        resolution=640,
        backend_label=backend_display_name(path.suffix),
        suffix=path.suffix.lower(),
    )


def discover_models(
    models_dir: Path,
    pt_resolutions: Optional[Sequence[int]] = None,
) -> List[ModelCandidate]:
    """Discover all .pt, .onnx, and .engine models in models_dir."""
    candidates: List[ModelCandidate] = []
    exts = ('.pt', '.onnx', '.engine', '.trt')
    files = sorted(
        p for p in models_dir.iterdir()
        if p.is_file() and p.suffix.lower() in exts
    )

    seen_keys = set()
    for path in files:
        base = parse_model_file(path)
        if base.suffix == '.pt' and pt_resolutions:
            for res in pt_resolutions:
                key = (base.model_label, int(res), base.backend_label, str(path))
                if key not in seen_keys:
                    seen_keys.add(key)
                    candidates.append(
                        ModelCandidate(
                            path=base.path,
                            model_label=base.model_label,
                            resolution=int(res),
                            backend_label=base.backend_label,
                            suffix=base.suffix,
                        )
                    )
        else:
            key = (base.model_label, base.resolution, base.backend_label, str(path))
            if key not in seen_keys:
                seen_keys.add(key)
                candidates.append(base)

    candidates.sort(key=lambda c: (c.model_label, c.resolution, c.backend_label))
    return candidates


def can_load_backend(suffix: str) -> Tuple[bool, str]:
    """Check runtime availability before attempting to load a model backend."""
    if suffix == '.pt':
        return True, ''
    if suffix == '.onnx':
        try:
            import onnxruntime  # noqa: F401
            return True, ''
        except ImportError:
            return False, 'onnxruntime not installed in active environment'
    if suffix in ('.engine', '.trt'):
        try:
            import tensorrt  # noqa: F401
            return True, ''
        except ImportError:
            return False, 'tensorrt not installed in active environment'
    return False, f'unsupported suffix {suffix}'


def default_camera_intrinsics(width: int = 1280, height: int = 720) -> CameraIntrinsics:
    """Return representative pinhole camera intrinsics for 1280x720 RGB-D camera."""
    fx = 910.0 * (width / 1280.0)
    fy = 910.0 * (height / 720.0)
    cx = width * 0.5
    cy = height * 0.5
    k_mat = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return CameraIntrinsics(
        camera_matrix=k_mat,
        dist_coeffs=np.zeros((5, 1), dtype=np.float64),
        width=width,
        height=height,
        frame_id='camera_optical_frame',
    )


def generate_synthetic_frames(
    count: int = 16,
    width: int = 1280,
    height: int = 720,
) -> Tuple[List[np.ndarray], List[Tuple[float, float, float, float]]]:
    """Create deterministic synthetic warehouse frames with projected EUR pallets."""
    intrinsics = default_camera_intrinsics(width, height)
    dims = PalletDimensions.from_preset('eur')
    obj_pts = dims.front_face_object_points()

    frames: List[np.ndarray] = []
    gt_boxes: List[Tuple[float, float, float, float]] = []

    rng = np.random.default_rng(42)
    for idx in range(count):
        # Concrete warehouse floor & aisle background
        img = np.full((height, width, 3), 135, dtype=np.uint8)
        noise = rng.integers(-12, 13, size=(height, width, 3), dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        cv2.line(img, (0, height // 2), (width, height // 2), (95, 95, 95), 2)

        # Vary pallet distance and yaw across frames
        z_m = 2.0 + 3.0 * (idx / max(1, count - 1))
        x_m = -0.6 + 1.2 * ((idx % 5) / 4.0)
        y_m = 0.25
        yaw_rad = np.deg2rad(-15.0 + 30.0 * ((idx % 7) / 6.0))
        rvec = np.array([[0.0], [yaw_rad], [0.0]], dtype=np.float64)
        tvec = np.array([[x_m], [y_m], [z_m]], dtype=np.float64)

        proj, _ = cv2.projectPoints(
            obj_pts, rvec, tvec, intrinsics.camera_matrix, intrinsics.dist_coeffs
        )
        poly = proj.reshape((4, 2)).astype(np.int32)
        cv2.fillConvexPoly(img, poly, (65, 115, 165))
        cv2.polylines(img, [poly], True, (30, 55, 85), 3)

        # Draw two dark fork-entry pockets inside the front face
        for pocket_x in (-0.30, 0.30):
            pocket_pts = np.array(
                [
                    [pocket_x - 0.12, -0.045, 0.0],
                    [pocket_x + 0.12, -0.045, 0.0],
                    [pocket_x + 0.12, 0.055, 0.0],
                    [pocket_x - 0.12, 0.055, 0.0],
                ],
                dtype=np.float64,
            )
            p_proj, _ = cv2.projectPoints(
                pocket_pts, rvec, tvec, intrinsics.camera_matrix, intrinsics.dist_coeffs
            )
            cv2.fillConvexPoly(img, p_proj.reshape((4, 2)).astype(np.int32), (25, 25, 30))

        x1 = float(np.min(proj[:, 0, 0]))
        y1 = float(np.min(proj[:, 0, 1]))
        x2 = float(np.max(proj[:, 0, 0]))
        y2 = float(np.max(proj[:, 0, 1]))
        frames.append(img)
        gt_boxes.append((x1, y1, x2, y2))

    return frames, gt_boxes


def load_image_dir(image_dir: Path) -> List[np.ndarray]:
    """Load BGR images from a directory."""
    exts = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}
    paths = sorted(
        p for p in image_dir.rglob('*')
        if p.is_file() and p.suffix.lower() in exts
    )
    images = []
    for path in paths:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is not None:
            images.append(img)
    if not images:
        raise FileNotFoundError(f'No readable images found in {image_dir}')
    return images


def aggregate_samples(
    candidate: ModelCandidate,
    samples: Sequence[Tuple[float, float, float, float, float]],
    mode: str,
) -> BenchmarkRow:
    """Compute mean, FPS, detection count, and p50/p95/p99 E2E percentiles."""
    arr = np.asarray(samples, dtype=np.float64)
    pre_mean = float(np.mean(arr[:, 0]))
    inf_mean = float(np.mean(arr[:, 1]))
    pnp_mean = float(np.mean(arr[:, 2]))
    e2e = arr[:, 3]
    e2e_mean = float(np.mean(e2e))
    avg_dets = float(np.mean(arr[:, 4]))
    fps = 1000.0 / e2e_mean if e2e_mean > 0.0 else 0.0
    p50, p95, p99 = [float(v) for v in np.percentile(e2e, [50, 95, 99])]

    return BenchmarkRow(
        model=candidate.model_label,
        resolution=candidate.resolution,
        backend=candidate.backend_label,
        avg_dets=avg_dets,
        pre_ms=pre_mean,
        inf_ms=inf_mean,
        pnp_ms=pnp_mean,
        e2e_ms=e2e_mean,
        fps=fps,
        p50_ms=p50,
        p95_ms=p95,
        p99_ms=p99,
        mode=mode,
        frames=len(samples),
    )


def benchmark_standalone(
    candidate: ModelCandidate,
    frames: Sequence[np.ndarray],
    fallback_boxes: Optional[Sequence[Tuple[float, float, float, float]]],
    warmup: int,
    timed_frames: int,
    device: str,
    conf: float,
    iou: float,
    pallet_type: str,
) -> BenchmarkRow:
    """Run direct Python Pre + YOLO Inference + solvePnP benchmark."""
    import torch
    from ultralytics import YOLO

    model = YOLO(str(candidate.path), task='detect')
    height, width = frames[0].shape[:2]
    intrinsics = default_camera_intrinsics(width, height)
    estimator = PalletPoseEstimator(
        dimensions=PalletDimensions.from_preset(pallet_type),
        pnp_method='ippe',
        corner_estimation_mode='contour',
    )

    predict_kwargs: Dict[str, object] = {
        'conf': conf,
        'iou': iou,
        'imgsz': candidate.resolution,
        'verbose': False,
    }
    if device:
        predict_kwargs['device'] = device

    use_cuda_sync = torch.cuda.is_available() and device != 'cpu' and candidate.suffix != '.onnx'
    total_iters = warmup + timed_frames
    samples: List[Tuple[float, float, float, float, float]] = []

    for idx in range(total_iters):
        src_img = frames[idx % len(frames)]
        t_e2e_start = time.perf_counter()

        # Preprocessing equivalent to CvBridge BGR8 conversion/copy
        t_pre_start = time.perf_counter()
        cv_img = np.ascontiguousarray(src_img.copy())
        t_pre_ms = (time.perf_counter() - t_pre_start) * 1000.0

        # Pure model forward pass
        if use_cuda_sync:
            torch.cuda.synchronize()
        t_inf_start = time.perf_counter()
        results = model.predict(cv_img, **predict_kwargs)
        if use_cuda_sync:
            torch.cuda.synchronize()
        t_inf_ms = (time.perf_counter() - t_inf_start) * 1000.0

        # 6-DoF solvePnP stage (falls back to synthetic ROI if synthetic image has 0 dets)
        t_pnp_start = time.perf_counter()
        boxes = results[0].boxes
        n_dets = 0
        if boxes is not None and len(boxes) > 0:
            n_dets = len(boxes)
            for pallet_id, box in enumerate(boxes):
                xyxy = box.xyxy[0].tolist()
                score = float(box.conf[0].item())
                estimator.estimate_pose(
                    cv_img, xyxy, intrinsics, pallet_id=pallet_id, confidence=score
                )
        elif fallback_boxes is not None:
            n_dets = 1
            estimator.estimate_pose(
                cv_img,
                fallback_boxes[idx % len(fallback_boxes)],
                intrinsics,
                pallet_id=0,
                confidence=1.0,
            )
        t_pnp_ms = (time.perf_counter() - t_pnp_start) * 1000.0
        t_e2e_ms = (time.perf_counter() - t_e2e_start) * 1000.0

        if idx >= warmup:
            samples.append((t_pre_ms, t_inf_ms, t_pnp_ms, t_e2e_ms, float(n_dets)))

    return aggregate_samples(candidate, samples, mode='standalone')


def benchmark_ros2_inprocess(
    candidate: ModelCandidate,
    frames: Sequence[np.ndarray],
    warmup: int,
    timed_frames: int,
    device: str,
    conf: float,
    iou: float,
    pallet_type: str,
    rosbag_path: Optional[Path] = None,
    live_topics: Optional[Tuple[str, str]] = None,
) -> BenchmarkRow:
    """Benchmark an actual in-process ROS 2 Yolov11Detector node via rclpy."""
    from cv_bridge import CvBridge
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from sensor_msgs.msg import CameraInfo
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    from yolov11_warehouse_pallet_detector.yolov11_node import Yolov11Detector

    if not rclpy.ok():
        rclpy.init()

    use_external_stream = rosbag_path is not None or live_topics is not None
    if live_topics is not None:
        image_topic, info_topic = live_topics
    else:
        image_topic = '/camera/image_raw' if rosbag_path else '/bench/camera/image_raw'
        info_topic = '/camera/camera_info' if rosbag_path else '/bench/camera/camera_info'

    param_overrides = [
        Parameter('model_path', value=str(candidate.path)),
        Parameter('imgsz', value=int(candidate.resolution)),
        Parameter('device', value=str(device)),
        Parameter('conf_threshold', value=float(conf)),
        Parameter('iou_threshold', value=float(iou)),
        Parameter('pallet_type', value=str(pallet_type)),
        Parameter('enable_pnp', value=True),
        Parameter('publish_annotated_image', value=False),
        Parameter('log_timing_interval', value=0),
        Parameter('image_topic', value=image_topic),
        Parameter('camera_info_topic', value=info_topic),
        Parameter('detections_topic', value='/bench/camera/detections'),
        Parameter('timing_topic', value='/bench/timing_metrics'),
    ]

    detector_node = Yolov11Detector(
        node_name='yolov11_detector_bench',
        parameter_overrides=param_overrides,
    )
    driver = Node('yolov11_benchmark_driver')

    received: List[Dict[str, float]] = []

    def _timing_cb(msg: String):
        received.append(json.loads(msg.data))

    driver.create_subscription(String, '/bench/timing_metrics', _timing_cb, 10)

    executor = SingleThreadedExecutor()
    executor.add_node(detector_node)
    executor.add_node(driver)

    bag_proc = None
    total_iters = warmup + timed_frames

    try:
        if use_external_stream:
            if rosbag_path is not None:
                bag_proc = subprocess.Popen(
                    ['ros2', 'bag', 'play', '--loop', str(rosbag_path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            deadline = time.perf_counter() + max(60.0, total_iters * 1.0)
            while len(received) < total_iters and time.perf_counter() < deadline:
                executor.spin_once(timeout_sec=0.01)
            if len(received) < total_iters:
                raise RuntimeError(
                    f'Timed out waiting for {total_iters} frames '
                    f'(received {len(received)}).'
                )
        else:
            height, width = frames[0].shape[:2]
            intrinsics = default_camera_intrinsics(width, height)
            bridge = CvBridge()
            img_pub = driver.create_publisher(Image, image_topic, 10)
            info_pub = driver.create_publisher(CameraInfo, info_topic, 10)

            cam_info = CameraInfo()
            cam_info.header.frame_id = 'camera_optical_frame'
            cam_info.width = width
            cam_info.height = height
            cam_info.k = intrinsics.camera_matrix.reshape(-1).tolist()
            cam_info.d = intrinsics.dist_coeffs.reshape(-1).tolist()

            for _ in range(5):
                cam_info.header.stamp = driver.get_clock().now().to_msg()
                info_pub.publish(cam_info)
                executor.spin_once(timeout_sec=0.02)

            for idx in range(total_iters):
                target_count = len(received) + 1
                msg = bridge.cv2_to_imgmsg(frames[idx % len(frames)], encoding='bgr8')
                msg.header.frame_id = 'camera_optical_frame'
                msg.header.stamp = driver.get_clock().now().to_msg()
                img_pub.publish(msg)

                deadline = time.perf_counter() + 10.0
                while len(received) < target_count and time.perf_counter() < deadline:
                    executor.spin_once(timeout_sec=0.005)
    finally:
        if bag_proc is not None:
            bag_proc.terminate()
            bag_proc.wait(timeout=5)
        executor.remove_node(detector_node)
        executor.remove_node(driver)
        detector_node.destroy_node()
        driver.destroy_node()

    timed = received[warmup:warmup + timed_frames]
    samples = [
        (
            float(item['pre_ms']),
            float(item['inf_ms']),
            float(item['pnp_ms']),
            float(item['e2e_ms']),
            float(item.get('num_detections', 0)),
        )
        for item in timed
    ]
    return aggregate_samples(candidate, samples, mode='ros2')


def run_synthetic_depth_ablation(
    pallet_type: str = 'eur',
    pixel_noise_std: float = 1.0,
    depth_noise_std_m: float = 0.015,
) -> List[Dict[str, object]]:
    """Evaluate Monocular solvePnP vs. RGB-D back-projection on synthetic pallets."""
    width, height = 1280, 720
    intrinsics = default_camera_intrinsics(width, height)
    dims = PalletDimensions.from_preset(pallet_type)
    obj_pts = dims.front_face_object_points()
    estimator = PalletPoseEstimator(
        dimensions=dims, pnp_method='ippe', corner_estimation_mode='bbox'
    )

    rng = np.random.default_rng(123)
    rows: List[Dict[str, object]] = []
    for dist_m in (1.5, 2.5, 3.5, 5.0, 6.5):
        pnp_errs: List[float] = []
        rgbd_errs: List[float] = []
        diff_errs: List[float] = []

        for yaw_deg in (-20.0, -10.0, 0.0, 10.0, 20.0):
            for _ in range(10):
                rvec = np.array([[0.0], [np.deg2rad(yaw_deg)], [0.0]], dtype=np.float64)
                tvec = np.array([[0.1], [0.15], [dist_m]], dtype=np.float64)
                proj, _ = cv2.projectPoints(
                    obj_pts, rvec, tvec, intrinsics.camera_matrix, intrinsics.dist_coeffs
                )
                noisy_corners = proj.reshape((4, 2)) + rng.normal(
                    0.0, pixel_noise_std, size=(4, 2)
                )
                x1, y1 = np.min(noisy_corners, axis=0)
                x2, y2 = np.max(noisy_corners, axis=0)
                bbox = (float(x1), float(y1), float(x2), float(y2))

                est = estimator.estimate_pose(
                    image=np.zeros((height, width, 3), dtype=np.uint8),
                    bbox_xyxy=bbox,
                    intrinsics=intrinsics,
                    corners_2d=noisy_corners,
                )
                if est is None:
                    continue

                # Construct synthetic aligned depth patch with realistic sensor noise
                depth_img = np.full((height, width), dist_m, dtype=np.float32)
                depth_img += rng.normal(
                    0.0, depth_noise_std_m, size=(height, width)
                ).astype(np.float32)
                depth_pos = PalletPoseEstimator.backproject_depth(
                    depth_img, bbox, intrinsics, inner_roi_ratio=0.5
                )
                if depth_pos is None:
                    continue

                z_pnp = float(est.position[2])
                z_rgbd = float(depth_pos[2])
                pnp_errs.append(abs(z_pnp - dist_m))
                rgbd_errs.append(abs(z_rgbd - dist_m))
                diff_errs.append(abs(z_pnp - z_rgbd))

        rows.append({
            'Distance (m)': f'{dist_m:.1f}',
            'PnP MAE (m)': f'{float(np.mean(pnp_errs)):.4f}',
            'PnP RMSE (m)': f'{float(np.sqrt(np.mean(np.square(pnp_errs)))):.4f}',
            'RGB-D MAE (m)': f'{float(np.mean(rgbd_errs)):.4f}',
            '|Z_pnp - Z_depth| (m)': f'{float(np.mean(diff_errs)):.4f}',
        })
    return rows


def collect_hardware_info() -> Dict[str, str]:
    """Collect GPU, CPU, and library version metadata for reproducibility."""
    info = {
        'timestamp_utc': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC'),
        'platform': platform.platform(),
        'cpu': platform.processor() or platform.machine(),
        'python': platform.python_version(),
        'opencv': cv2.__version__,
        'gpu': 'CPU-only',
        'torch': 'n/a',
        'ultralytics': 'n/a',
    }
    try:
        import torch
        info['torch'] = torch.__version__
        if torch.cuda.is_available():
            info['gpu'] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        import ultralytics
        info['ultralytics'] = ultralytics.__version__
    except Exception:
        pass
    return info


def write_results(
    out_dir: Path,
    rows: Sequence[BenchmarkRow],
    skipped: Sequence[Tuple[ModelCandidate, str]],
    warmup: int,
    timed_frames: int,
    source_desc: str,
    depth_ablation: Optional[Sequence[Dict[str, object]]] = None,
) -> Tuple[Path, Path]:
    """Write benchmarks/results.csv and benchmarks/SUMMARY.md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / 'results.csv'
    md_path = out_dir / 'SUMMARY.md'

    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_csv_dict())

    hw = collect_hardware_info()
    modes = sorted({r.mode for r in rows}) if rows else ['none']

    lines = [
        '# YOLOv11 Warehouse Pallet Detector — Benchmark Summary',
        '',
        '## Environment & Protocol',
        f'- **Generated:** {hw["timestamp_utc"]}',
        f'- **Execution Mode:** `{", ".join(modes)}`',
        f'- **Input Source:** {source_desc}',
        f'- **Frames:** {warmup} warmup + {timed_frames} timed per configuration',
        f'- **GPU:** {hw["gpu"]}',
        f'- **Platform / CPU:** {hw["platform"]} (`{hw["cpu"]}`)',
        (
            f'- **Software:** Python `{hw["python"]}`, PyTorch `{hw["torch"]}`, '
            f'Ultralytics `{hw["ultralytics"]}`, OpenCV `{hw["opencv"]}`'
        ),
        '',
        '## Pipeline Latency Breakdown',
        '',
        '| ' + ' | '.join(CSV_COLUMNS) + ' |',
        '| ' + ' | '.join([':---', ':---:', ':---:'] + ['---:'] * 9) + ' |',
    ]

    for row in rows:
        d = row.to_csv_dict()
        lines.append('| ' + ' | '.join(str(d[col]) for col in CSV_COLUMNS) + ' |')

    if skipped:
        lines.extend([
            '',
            '## Skipped Configurations',
            '',
            '| File | Model | Resolution | Backend | Reason |',
            '| :--- | :--- | :---: | :---: | :--- |',
        ])
        for cand, reason in skipped:
            lines.append(
                f'| `{cand.path.name}` | {cand.model_label} | {cand.resolution} | '
                f'{cand.backend_label} | {reason} |'
            )

    if depth_ablation:
        ab_cols = list(depth_ablation[0].keys())
        lines.extend([
            '',
            '## Synthetic Monocular `solvePnP` vs. RGB-D Localisation Ablation',
            '',
            'Evaluated on projected EUR pallets (`1.20 m x 0.144 m` front face) '
            'with 1.0 px corner jitter and 1.5 cm RGB-D depth noise across '
            'yaw in `[-20 deg, +20 deg]`.',
            '',
            '| ' + ' | '.join(ab_cols) + ' |',
            '| ' + ' | '.join(['---:'] * len(ab_cols)) + ' |',
        ])
        for item in depth_ablation:
            lines.append('| ' + ' | '.join(str(item[c]) for c in ab_cols) + ' |')

        ab_csv = out_dir / 'depth_ablation.csv'
        with ab_csv.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=ab_cols)
            writer.writeheader()
            for item in depth_ablation:
                writer.writerow(item)

    lines.append('')
    md_path.write_text('\n'.join(lines), encoding='utf-8')
    return csv_path, md_path


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for benchmark_ros2.py."""
    parser = argparse.ArgumentParser(
        description='Automated ROS 2 & standalone latency benchmark for YOLOv11 pallet models.'
    )
    parser.add_argument(
        '--models-dir',
        type=Path,
        default=REPO_ROOT / 'models',
        help='Directory containing .pt / .onnx / .engine weights.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=REPO_ROOT / 'benchmarks',
        help='Directory where results.csv and SUMMARY.md are written.',
    )
    parser.add_argument(
        '--image-dir',
        type=Path,
        default=None,
        help='Optional directory of real/sim test images (otherwise synthetic frames).',
    )
    parser.add_argument(
        '--rosbag',
        type=Path,
        default=None,
        help='Optional rosbag2 directory to replay during ROS 2 benchmarking.',
    )
    parser.add_argument(
        '--live',
        action='store_true',
        help='Benchmark against live ROS 2 topics (e.g., Isaac Sim open_warehouse_stage.py).',
    )
    parser.add_argument(
        '--image-topic',
        type=str,
        default='/camera/image_raw',
        help='Live RGB image topic used with --live.',
    )
    parser.add_argument(
        '--camera-info-topic',
        type=str,
        default='/camera/camera_info',
        help='Live CameraInfo topic used with --live.',
    )
    parser.add_argument(
        '--mode',
        choices=['auto', 'ros2', 'standalone'],
        default='auto',
        help='Run via in-process ROS 2 node or standalone Python pipeline.',
    )
    parser.add_argument(
        '--warmup',
        type=int,
        default=20,
        help='Number of warmup frames per configuration (default: 20).',
    )
    parser.add_argument(
        '--frames',
        type=int,
        default=200,
        help='Number of timed frames per configuration (default: 200).',
    )
    parser.add_argument(
        '--pt-resolutions',
        type=int,
        nargs='+',
        default=None,
        help='Optional list of resolutions to sweep for .pt checkpoints (e.g. 320 640 960 1280).',
    )
    parser.add_argument(
        '--device',
        type=str,
        default='',
        help='Ultralytics device override (e.g. 0, cuda:0, cpu).',
    )
    parser.add_argument(
        '--conf',
        type=float,
        default=0.25,
        help='Detection confidence threshold.',
    )
    parser.add_argument(
        '--iou',
        type=float,
        default=0.45,
        help='NMS IoU threshold.',
    )
    parser.add_argument(
        '--pallet-type',
        type=str,
        default='eur',
        choices=['eur', 'gma'],
        help='Pallet dimension preset for solvePnP benchmarking.',
    )
    parser.add_argument(
        '--depth-ablation',
        action='store_true',
        help='Also run synthetic Monocular solvePnP vs. RGB-D ablation sweep.',
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Execute the benchmark sweep and generate CSV + Markdown summaries."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    mode = args.mode
    if mode == 'auto':
        try:
            import rclpy  # noqa: F401
            mode = 'ros2'
        except ImportError:
            mode = 'standalone'

    live_topics = (args.image_topic, args.camera_info_topic) if args.live else None
    if args.rosbag is not None or args.live:
        if mode != 'ros2':
            print(
                'ERROR: --rosbag and --live require ROS 2 mode (source ROS 2 first).',
                file=sys.stderr,
            )
            return 1
        frames = []
        fallback_boxes = None
        source_desc = (
            f'rosbag2 (`{args.rosbag}`)'
            if args.rosbag is not None
            else f'live ROS 2 topic (`{args.image_topic}`)'
        )
    elif args.image_dir is not None:
        frames = load_image_dir(args.image_dir)
        fallback_boxes = None
        source_desc = f'image directory (`{args.image_dir}`, {len(frames)} images)'
    else:
        frames, fallback_boxes = generate_synthetic_frames(count=16)
        source_desc = 'synthetic warehouse pallet frames (1280x720, 16 variants)'

    candidates = discover_models(
        args.models_dir.resolve(),
        pt_resolutions=args.pt_resolutions,
    )
    if not candidates:
        print(f'ERROR: No model weights found in {args.models_dir}', file=sys.stderr)
        return 1

    rows: List[BenchmarkRow] = []
    skipped: List[Tuple[ModelCandidate, str]] = []

    for cand in candidates:
        ok, reason = can_load_backend(cand.suffix)
        if not ok:
            print(f'[SKIP] {cand.path.name} ({cand.backend_label}): {reason}')
            skipped.append((cand, reason))
            continue

        print(
            f'[RUN] {cand.model_label} @ {cand.resolution} '
            f'({cand.backend_label}, mode={mode}, '
            f'warmup={args.warmup}, frames={args.frames})...'
        )
        try:
            if mode == 'ros2':
                row = benchmark_ros2_inprocess(
                    candidate=cand,
                    frames=frames,
                    warmup=args.warmup,
                    timed_frames=args.frames,
                    device=args.device,
                    conf=args.conf,
                    iou=args.iou,
                    pallet_type=args.pallet_type,
                    rosbag_path=args.rosbag,
                    live_topics=live_topics,
                )
            else:
                row = benchmark_standalone(
                    candidate=cand,
                    frames=frames,
                    fallback_boxes=fallback_boxes,
                    warmup=args.warmup,
                    timed_frames=args.frames,
                    device=args.device,
                    conf=args.conf,
                    iou=args.iou,
                    pallet_type=args.pallet_type,
                )
            rows.append(row)
            print(
                f'  -> Dets={row.avg_dets:.2f} Pre={row.pre_ms:.2f}ms Inf={row.inf_ms:.2f}ms '
                f'PnP={row.pnp_ms:.2f}ms E2E={row.e2e_ms:.2f}ms '
                f'({row.fps:.1f} FPS, p95={row.p95_ms:.2f}ms)'
            )
        except Exception as exc:
            print(f'[FAIL] {cand.path.name}: {exc}', file=sys.stderr)
            skipped.append((cand, str(exc)))

    depth_ablation = None
    if args.depth_ablation:
        depth_ablation = run_synthetic_depth_ablation(pallet_type=args.pallet_type)

    csv_path, md_path = write_results(
        out_dir=args.output_dir.resolve(),
        rows=rows,
        skipped=skipped,
        warmup=args.warmup,
        timed_frames=args.frames,
        source_desc=source_desc,
        depth_ablation=depth_ablation,
    )
    print(f'\nWrote CSV:      {csv_path}')
    print(f'Wrote Markdown: {md_path}')
    return 0 if rows else 1


if __name__ == '__main__':
    sys.exit(main())
