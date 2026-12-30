#!/usr/bin/env python3
"""
Run the live ROS 2 Yolov11Detector node on recorded Isaac Sim RGB+Depth frames.

Produces an annotated MP4 video (2D detections, 6-DoF solvePnP 3D wireframes,
fork-entry axes, RGB-D ablation comparison, and latency HUD) plus a 2x3 visual
keyframe contact sheet.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def draw_hud(
    frame: np.ndarray,
    frame_idx: int,
    total_frames: int,
    metrics: Dict[str, object],
    model_name: str,
) -> np.ndarray:
    """Draw a clean semi-transparent ROS 2 telemetry HUD at top-left."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (12, 12), (565, 118), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0.0, frame)

    e2e = float(metrics.get('e2e_ms', 0.0))
    inf = float(metrics.get('inf_ms', 0.0))
    pnp = float(metrics.get('pnp_ms', 0.0))
    fps = 1000.0 / e2e if e2e > 0.0 else 0.0
    n_det = int(metrics.get('num_detections', 0))
    n_pose = int(metrics.get('num_poses', 0))

    lines = [
        f'ROS 2 Jazzy | {model_name} | Frame {frame_idx + 1}/{total_frames}',
        f'Inf: {inf:.2f} ms | PnP: {pnp:.2f} ms | E2E: {e2e:.2f} ms ({fps:.1f} FPS)',
        f'Detections: {n_det} | 6-DoF Poses: {n_pose} | Mode: Passive PnP + RGB-D Ablation',
    ]
    depth_cmps = metrics.get('depth_comparisons') or []
    if depth_cmps:
        c0 = depth_cmps[0]
        lines.append(
            f"P0 Depth: Z_pnp={c0['z_pnp_m']:.2f}m vs Z_rgbd={c0['z_depth_m']:.2f}m "
            f"(err={c0['z_error_m']:+.2f}m)"
        )
    else:
        lines.append('P0 Depth: waiting for pallet detection...')

    for i, text in enumerate(lines):
        color = (110, 255, 140) if i == 0 else (240, 244, 248)
        cv2.putText(
            frame,
            text,
            (22, 34 + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            1,
            cv2.LINE_AA,
        )
    return frame


def make_contact_sheet(frames: List[np.ndarray], out_path: Path) -> None:
    """Save a 2x3 contact sheet from 6 evenly spaced annotated frames."""
    if not frames:
        return
    indices = np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype=int)
    tiles = []
    tile_w, tile_h = 640, 360
    for idx in indices:
        tile = cv2.resize(frames[int(idx)], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        tiles.append(tile)
    while len(tiles) < 6:
        tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))

    row1 = np.hstack(tiles[:3])
    row2 = np.hstack(tiles[3:6])
    sheet = np.vstack([row1, row2])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)


def main() -> int:
    """Run live ROS 2 Yolov11Detector over recorded Isaac Sim RGB+Depth frames."""
    parser = argparse.ArgumentParser(
        description='Record annotated ROS 2 6-DoF demo MP4 from Isaac Sim RGB+Depth output.'
    )
    parser.add_argument('--sim-dir', type=Path, required=True)
    parser.add_argument(
        '--model',
        type=Path,
        default=REPO_ROOT / 'models' / 'whole_pallet_s_640.engine',
    )
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--pallet-type', type=str, default='custom')
    parser.add_argument('--pallet-width-m', type=float, default=1.20)
    parser.add_argument('--pallet-height-m', type=float, default=0.85)
    parser.add_argument('--pallet-depth-m', type=float, default=0.80)
    parser.add_argument('--corner-mode', type=str, default='bbox')
    parser.add_argument(
        '--out-mp4',
        type=Path,
        default=REPO_ROOT / 'demos' / 'isaac_sim_warehouse_6dof_demo.mp4',
    )
    parser.add_argument(
        '--out-grid',
        type=Path,
        default=REPO_ROOT / 'demos' / 'isaac_sim_keyframes_grid.png',
    )
    parser.add_argument(
        '--out-summary',
        type=Path,
        default=REPO_ROOT / 'demos' / 'isaac_sim_demo_metrics.json',
    )
    args = parser.parse_args()

    meta_path = args.sim_dir / 'metadata.json'
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    cam_meta = meta['camera_intrinsics']
    fps = int(meta.get('fps', 15))

    rgb_paths = sorted(glob.glob(str(args.sim_dir / 'rgb_*.png')))
    depth_paths = sorted(glob.glob(str(args.sim_dir / 'distance_to_image_plane_*.npy')))
    if not rgb_paths:
        raise FileNotFoundError(f'No rgb_*.png frames found in {args.sim_dir}')

    use_depth = len(depth_paths) == len(rgb_paths) and len(depth_paths) > 0

    from cv_bridge import CvBridge
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from sensor_msgs.msg import CameraInfo
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    from yolov11_warehouse_pallet_detector.yolov11_node import Yolov11Detector

    rclpy.init()
    overrides = [
        Parameter('model_path', value=str(args.model)),
        Parameter('imgsz', value=int(args.imgsz)),
        Parameter('conf_threshold', value=float(args.conf)),
        Parameter('enable_pnp', value=True),
        Parameter('use_depth', value=use_depth),
        Parameter('publish_annotated_image', value=True),
        Parameter('publish_markers', value=True),
        Parameter('publish_tf', value=True),
        Parameter('pallet_type', value=str(args.pallet_type)),
        Parameter('pallet_width_m', value=float(args.pallet_width_m)),
        Parameter('pallet_height_m', value=float(args.pallet_height_m)),
        Parameter('pallet_depth_m', value=float(args.pallet_depth_m)),
        Parameter('corner_estimation_mode', value=str(args.corner_mode)),
        Parameter('log_timing_interval', value=0),
        Parameter('image_topic', value='/demo/camera/image_raw'),
        Parameter('camera_info_topic', value='/demo/camera/camera_info'),
        Parameter('depth_topic', value='/demo/camera/depth/image_raw'),
        Parameter('annotated_image_topic', value='/demo/detections/image'),
        Parameter('detections_topic', value='/demo/detections'),
        Parameter('timing_topic', value='/demo/timing_metrics'),
    ]

    detector = Yolov11Detector(node_name='yolov11_demo_node', parameter_overrides=overrides)
    driver = Node('yolov11_demo_driver')
    bridge = CvBridge()

    rgb_pub = driver.create_publisher(Image, '/demo/camera/image_raw', 10)
    depth_pub = driver.create_publisher(Image, '/demo/camera/depth/image_raw', 10)
    info_pub = driver.create_publisher(CameraInfo, '/demo/camera/camera_info', 10)

    latest_img: List[Optional[np.ndarray]] = [None]
    latest_metrics: List[Optional[Dict[str, object]]] = [None]

    def _on_annot(msg: Image):
        latest_img[0] = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

    def _on_metrics(msg: String):
        latest_metrics[0] = json.loads(msg.data)

    driver.create_subscription(Image, '/demo/detections/image', _on_annot, 10)
    driver.create_subscription(String, '/demo/timing_metrics', _on_metrics, 10)

    executor = SingleThreadedExecutor()
    executor.add_node(detector)
    executor.add_node(driver)

    cam_info = CameraInfo()
    cam_info.header.frame_id = 'camera_optical_frame'
    cam_info.width = int(cam_meta['width'])
    cam_info.height = int(cam_meta['height'])
    cam_info.k = [float(v) for v in cam_meta['k']]
    cam_info.d = [float(v) for v in cam_meta['d']]
    for _ in range(5):
        cam_info.header.stamp = driver.get_clock().now().to_msg()
        info_pub.publish(cam_info)
        executor.spin_once(timeout_sec=0.02)

    annotated_frames: List[np.ndarray] = []
    all_metrics: List[Dict[str, object]] = []

    try:
        for idx, rgb_file in enumerate(rgb_paths):
            bgr = cv2.imread(rgb_file, cv2.IMREAD_COLOR)
            if bgr is None:
                continue

            latest_img[0] = None
            latest_metrics[0] = None
            stamp = driver.get_clock().now().to_msg()

            rgb_msg = bridge.cv2_to_imgmsg(bgr, encoding='bgr8')
            rgb_msg.header.frame_id = 'camera_optical_frame'
            rgb_msg.header.stamp = stamp
            rgb_pub.publish(rgb_msg)

            if use_depth:
                depth_arr = np.load(depth_paths[idx]).astype(np.float32)
                depth_msg = bridge.cv2_to_imgmsg(depth_arr, encoding='32FC1')
                depth_msg.header.frame_id = 'camera_optical_frame'
                depth_msg.header.stamp = stamp
                depth_pub.publish(depth_msg)

            deadline = time.perf_counter() + 10.0
            while (
                (latest_img[0] is None or latest_metrics[0] is None)
                and time.perf_counter() < deadline
            ):
                executor.spin_once(timeout_sec=0.005)

            if latest_img[0] is not None and latest_metrics[0] is not None:
                hud_frame = draw_hud(
                    latest_img[0],
                    idx,
                    len(rgb_paths),
                    latest_metrics[0],
                    args.model.name,
                )
                annotated_frames.append(hud_frame)
                all_metrics.append(latest_metrics[0])
    finally:
        executor.remove_node(detector)
        executor.remove_node(driver)
        detector.destroy_node()
        driver.destroy_node()
        rclpy.shutdown()

    if not annotated_frames:
        raise RuntimeError('No annotated frames produced by Yolov11Detector.')

    args.out_mp4.parent.mkdir(parents=True, exist_ok=True)
    h, w = annotated_frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(args.out_mp4), fourcc, float(fps), (w, h))
    for frame in annotated_frames:
        writer.write(frame)
    writer.release()

    make_contact_sheet(annotated_frames, args.out_grid)

    det_counts = [int(m['num_detections']) for m in all_metrics]
    e2e_list = [float(m['e2e_ms']) for m in all_metrics]
    depth_errs = [
        float(c['z_abs_error_m'])
        for m in all_metrics
        for c in (m.get('depth_comparisons') or [])
    ]
    summary = {
        'model': args.model.name,
        'frames_processed': len(annotated_frames),
        'frames_with_detections': sum(1 for c in det_counts if c > 0),
        'max_detections_per_frame': max(det_counts),
        'mean_detections_per_frame': round(float(np.mean(det_counts)), 2),
        'mean_e2e_ms': round(float(np.mean(e2e_list)), 3),
        'mean_fps': round(1000.0 / float(np.mean(e2e_list)), 2),
        'depth_comparison_samples': len(depth_errs),
        'mean_abs_z_diff_m': round(float(np.mean(depth_errs)), 4) if depth_errs else None,
        'out_mp4': str(args.out_mp4),
        'out_grid': str(args.out_grid),
    }
    args.out_summary.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
