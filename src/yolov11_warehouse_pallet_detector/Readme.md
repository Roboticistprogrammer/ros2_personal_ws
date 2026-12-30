# YOLOv11 Warehouse Pallet Detector & Passive Monocular 6-DoF Localisation

ROS 2 Jazzy package for end-to-end **passive monocular warehouse pallet
detection and 6-DoF pose estimation** (`solvePnP`) with YOLOv11, an optional
**RGB-D back-projection ablation baseline**, and a reproducible **multi-backend
(`PyTorch` / `ONNX` / `TensorRT FP16`) latency benchmarking suite**.

## Features

- **Passive Monocular 6-DoF Localisation (`pose_estimator.py`)**:
  - Subscribes to `sensor_msgs/msg/CameraInfo` (`K`, `D`) alongside RGB frames.
  - Refines the 4 front-face corners inside each detected pallet ROI via
    contour/geometric refinement (with a pluggable corner-extractor interface
    and bounding-box fallback).
  - Solves 6-DoF pose using `cv2.solvePnPGeneric` (`SOLVEPNP_IPPE`,
    `SOLVEPNP_ITERATIVE`, or `SOLVEPNP_EPNP`) with configurable physical pallet
    dimensions (`EUR` `1.20 m × 0.144 m × 0.80 m` or `GMA` `48 × 40 in`).
  - Publishes `PoseArray`, TF2 frames (`pallet_<id>`), and RViz2 3D wireframe
    + forward fork-entry arrow `MarkerArray`.
- **Optional RGB-D Back-Projection Ablation (`use_depth:=true`)**:
  - Disabled by default (`use_depth:=false`) to preserve interference-free
    passive monocular operation.
  - Synchronizes RGB + aligned depth via `ApproximateTimeSynchronizer`,
    computes median depth inside the inner 50% ROI, back-projects `(X, Y, Z)`
    using $K^{-1}$, and logs $Z_{\text{pnp}}$ vs. $Z_{\text{depth}}$ error.
- **Multi-Backend & Live Dynamic Parameter Support**:
  - Supports `.pt` (PyTorch), `.onnx` (ONNX Runtime), and `.engine`
    (TensorRT FP16) weights via Ultralytics.
  - Live runtime tuning via `ros2 param set` for `conf_threshold`,
    `iou_threshold`, `enable_pnp`, `pnp_method`, `corner_estimation_mode`,
    `publish_tf`, `publish_markers`, and `publish_annotated_image`.
- **Instrumented ROS 2 Latency Diagnostics & Benchmarking**:
  - Publishes per-frame millisecond timings (`pre_ms`, `inf_ms`, `pnp_ms`,
    `e2e_ms`) on `~/timing_metrics`.
  - Automated multi-model sweep via `scripts/benchmark_ros2.py` outputting
    `benchmarks/results.csv` and `benchmarks/SUMMARY.md`.

## Interfaces

### Subscribed Topics

| Topic | Type | Description |
| :--- | :--- | :--- |
| `/camera/image_raw` | `sensor_msgs/msg/Image` | Input RGB image stream (`image_topic`). |
| `/camera/camera_info` | `sensor_msgs/msg/CameraInfo` | Camera intrinsics $K$ and distortion $D$ (`camera_info_topic`). |
| `~/depth/image_raw` | `sensor_msgs/msg/Image` | Aligned depth stream, subscribed only when `use_depth:=true` (`depth_topic`). |

### Published Topics & TF2

| Topic / TF | Type | Description |
| :--- | :--- | :--- |
| `/camera/detections` | `vision_msgs/msg/Detection2DArray` | Structured 2D pallet bounding boxes and confidences. |
| `/camera/detections/image` | `sensor_msgs/msg/Image` | Annotated RGB frame with 2D boxes and projected 3D wireframes/axes. |
| `~/pallet_poses` | `geometry_msgs/msg/PoseArray` | 6-DoF front-face poses in `camera_optical_frame`. |
| `~/pallet_markers` | `visualization_msgs/msg/MarkerArray` | RViz2 3D pallet wireframes, fork-entry direction arrows, and distance labels. |
| `~/timing_metrics` | `std_msgs/msg/String` | Per-frame JSON latency breakdown and optional RGB-D comparison metrics. |
| `TF2: pallet_<id>` | `geometry_msgs/msg/TransformStamped` | Pallet transforms relative to `camera_optical_frame` (or image `header.frame_id`). |

### Key Launch & Node Parameters (`config/pallet_params.yaml`)

- `params_file`: YAML config file (default `config/pallet_params.yaml`)
- `model_path`: Path to `.pt`, `.onnx`, or `.engine` weight file
- `imgsz`: Inference resolution (`320`, `640`, `960`, `1280`)
- `device`: Ultralytics device (`''`, `cpu`, `0`, `cuda:0`)
- `conf_threshold` / `iou_threshold`: Detection thresholds (dynamically tunable)
- `enable_pnp`: Enable monocular 6-DoF `solvePnP` (default `true`, dynamically tunable)
- `pallet_type`: Physical pallet preset (`eur`, `gma`, or `custom`)
- `use_depth`: Enable synchronized RGB-D back-projection ablation (default `false`)
- `use_sim_time`: Use Isaac Sim simulation clock (default `true`)

## Setup

Install ROS 2 Jazzy dependencies:

```bash
sudo apt update
sudo apt install \
  ros-jazzy-cv-bridge \
  ros-jazzy-geometry-msgs \
  ros-jazzy-launch \
  ros-jazzy-launch-ros \
  ros-jazzy-message-filters \
  ros-jazzy-rcl-interfaces \
  ros-jazzy-rclpy \
  ros-jazzy-sensor-msgs \
  ros-jazzy-std-msgs \
  ros-jazzy-tf2-ros \
  ros-jazzy-vision-msgs \
  ros-jazzy-visualization-msgs \
  python3-colcon-common-extensions
```

Create the isolated `uv` environment from this package directory:

```bash
source /opt/ros/jazzy/setup.bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt
# Optional for ONNX / TensorRT / Hugging Face export workflows:
# uv pip install onnx onnxslim onnxruntime-gpu tensorrt huggingface-hub
export PYTHONPATH="$(pwd)/.venv/lib/python3.12/site-packages:${PYTHONPATH}"
```

The `.venv` directory is local development state and should not be committed.

## Build

From the ROS workspace root (`/home/amir/workspaces/ros2_ws`):

```bash
source /opt/ros/jazzy/setup.bash
source src/yolov11_warehouse_pallet_detector/.venv/bin/activate
export PYTHONPATH="$(pwd)/src/yolov11_warehouse_pallet_detector/.venv/lib/python3.12/site-packages:${PYTHONPATH}"
colcon build --packages-select yolov11_warehouse_pallet_detector
source install/setup.bash
```

## Run

Source the all-in-one helper in each terminal (configures ROS 2 Jazzy, workspace overlay, `.venv` `PYTHONPATH`, and Isaac Sim 6.0.0 paths):

```bash
source /home/amir/workspaces/ros2_ws/src/yolov11_warehouse_pallet_detector/scripts/launch.bash
```

### Passive Monocular 6-DoF Mode (Default)

```bash
ros2 launch yolov11_warehouse_pallet_detector yolov11_core.launch.py
```

### With Isaac Sim Nova Carter Warehouse (`carter_warehouse_navigation.usd`)

```bash
ros2 launch yolov11_warehouse_pallet_detector yolov11_core.launch.py \
  model_path:=/home/amir/workspaces/ros2_ws/src/yolov11_warehouse_pallet_detector/models/whole_pallet_n_640.engine \
  image_topic:=/front_stereo_camera/left/image_raw \
  camera_info_topic:=/front_stereo_camera/left/camera_info \
  imgsz:=640 \
  use_sim_time:=true
```

### RGB-D Back-Projection Ablation Mode

```bash
ros2 launch yolov11_warehouse_pallet_detector yolov11_core.launch.py \
  use_depth:=true \
  depth_topic:=/camera/aligned_depth_to_color/image_raw
```

### Live Inspection, TF2, RViz2 & Dynamic Parameter Tuning

```bash
ros2 topic hz /yolov11_detector/pallet_poses
ros2 topic echo /yolov11_detector/pallet_poses
ros2 topic echo /yolov11_detector/timing_metrics
ros2 run tf2_ros tf2_echo camera_optical_frame pallet_0

# Tune live without restarting:
ros2 param set /yolov11_detector conf_threshold 0.35
ros2 param set /yolov11_detector iou_threshold 0.50
ros2 param set /yolov11_detector enable_pnp false
ros2 param set /yolov11_detector enable_pnp true

# Visualize (set Fixed Frame = camera_optical_frame or left camera optical frame):
rviz2
```

## Multi-Backend Model Export

Download and/or export `yolov11n` (`320, 640, 960, 1280`) and `yolov11s`
(`640, 1280`) across `.pt`, `.onnx`, and TensorRT (`.engine`):

```bash
# Preview planned exports
python3 scripts/export_models.py --dry-run

# Export all configured resolutions and backends (downloads from EFFGRP on HF)
python3 scripts/export_models.py --download --formats pt onnx engine --device 0
```

## Reproducible Benchmarking

Sweep all available weights in `models/` with 20 warmup frames and 200 timed
frames, generating `benchmarks/results.csv` and `benchmarks/SUMMARY.md`:

```bash
# Sweep available models (auto-uses ROS 2 when sourced, standalone otherwise)
python3 scripts/benchmark_ros2.py \
  --mode ros2 \
  --warmup 20 \
  --frames 200 \
  --depth-ablation

# Benchmark against a directory of warehouse frames
python3 scripts/benchmark_ros2.py --image-dir /path/to/warehouse_frames

# Benchmark against a recorded rosbag2 or live Isaac Sim stream
python3 scripts/benchmark_ros2.py --mode ros2 --rosbag /path/to/warehouse_bag
python3 scripts/benchmark_ros2.py --mode ros2 --live --image-topic /front_stereo_camera/left/image_raw --camera-info-topic /front_stereo_camera/left/camera_info
```

## Isaac Sim 6.0.0

Default Isaac Sim install path in `scripts/launch.bash` is
`/mnt/d/isaacsim/isaac-sim-6.0.0` (Windows: `D:\isaacsim\isaac-sim-6.0.0`).

### Recommended Built-In Warehouse Stages

1. `/Isaac/Samples/ROS2/Scenario/carter_warehouse_navigation.usd` *(default — full warehouse with pallets, racks, and Nova Carter ROS 2 camera rig)*
2. `/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd` *(warehouse with forklifts & pallets)*
3. `/Isaac/Environments/Simple_Warehouse/warehouse.usd` *(simple warehouse environment)*

### Launch From WSL2

```bash
# Option A: Start Carter Warehouse ROS 2 stereo demo (auto-enables camera publishers + /clock)
scripts/launch.bash carter

# Option B: Open the default or a custom warehouse USD stage in Isaac Sim GUI
scripts/launch.bash start
WAREHOUSE_USD=/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd scripts/launch.bash start
```

### Launch From Windows PowerShell / CMD (with ROS 2 Jazzy Bridge)

```bat
cd /d D:\isaacsim\isaac-sim-6.0.0
call setup_ros_env.bat
set ROS_DOMAIN_ID=0
python.bat standalone_examples\api\isaacsim.ros2.bridge\carter_stereo.py
```

## Checks & Tests

```bash
python3 -m py_compile \
  yolov11_warehouse_pallet_detector/pose_estimator.py \
  yolov11_warehouse_pallet_detector/yolov11_node.py \
  scripts/export_models.py \
  scripts/benchmark_ros2.py
pytest test/test_pose_estimator.py
colcon test --packages-select yolov11_warehouse_pallet_detector
colcon test-result --verbose
```

## Future Work

The following extensions are intentionally deferred to future iterations and
documented as part of the system roadmap:

1. **Multi-Object Tracking (`ByteTrack` / `BoT-SORT`)**: Persistent track IDs
   and temporal pose smoothing across warehouse aisles and occlusions.
2. **Dataset Expansion for Empty & Racked Pallets**: Broadening training data
   beyond floor-level whole pallets to multi-tier racking, damaged pallets, and
   partially occluded fork pockets.
3. **Physical AMR / Forklift Trials**: Closed-loop validation on physical
   warehouse mobile manipulators under real lighting and floor reflections.

## License

This package is licensed under the **GNU Affero General Public License v3.0
(`AGPL-3.0-only`)** — see [LICENSE](LICENSE) — consistent with Ultralytics
YOLO11 and the packaged `EFFGRP` warehouse pallet weights.
