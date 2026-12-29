# Implementation & Paper Benchmark Plan: `yolov11_warehouse_pallet_detector`

## 1. Project Context & Objective
* **Repository:** `yolov11_warehouse_pallet_detector` (ROS 2 Python package)
* **Base Models:** `amir-salar/yolov11n-warehouse-pallets-640` (and multi-resolution/size variants: `yolov11n` @ 320/640/960/1280, `yolov11s` @ 640/1280)
* **Inspiration / Reference:** `arXiv:2503.22965` (*Pallet Detection And Localisation From Synthetic Data* — passive monocular pallet detection + 6-DoF pose estimation for warehouses without active sensor interference).
* **Goal:** Upgrade the current 2D ROS 2 detector into an end-to-end **Passive Monocular 6-DoF Localisation + Multi-Backend Edge Benchmarking** package, and generate reproducible metrics (`CSV`/`Markdown` tables) for an arXiv (`cs.RO`) and ResearchGate systems paper.

---

## 2. Current Repository Structure
```text
yolov11_warehouse_pallet_detector/
├── launch/
│   └── yolov11_core.launch.py
├── models/
│   ├── whole_pallet_n_640.onnx
│   └── whole_pallet_n_640.pt
├── resource/
├── scripts/
│   ├── launch.bash
│   └── open_warehouse_stage.py
├── test/
├── yolov11_warehouse_pallet_detector/
│   ├── __init__.py
│   └── yolov11_node.py
├── Readme.md
├── package.xml
├── requirements.txt
├── setup.cfg
└── setup.py
```

---

## 3. Scope of Upgrades (Active Implementation)

> **Note:** Multi-object tracking (`ByteTrack`/`BoT-SORT`) and dataset expansion for empty/racked pallets are explicitly deferred to **Future Work** and should only be documented in `Readme.md` / paper roadmap, not implemented right now.

### Upgrade A: Passive Monocular 6-DoF Pose Estimation (`solvePnP`)
* **Target Files:**
  * `yolov11_warehouse_pallet_detector/pose_estimator.py` *(new module)*
  * `yolov11_warehouse_pallet_detector/yolov11_node.py` *(integrate pose estimation)*
  * `config/pallet_params.yaml` *(new config for standard pallet dimensions & camera topics)*
* **Requirements:**
  1. Subscribe to `sensor_msgs/CameraInfo` (alongside the existing RGB `sensor_msgs/Image` topic) to extract camera intrinsics matrix $K$ and distortion coefficients $D$.
  2. Estimate the 4 front-face corners of each detected pallet ROI (either via geometric front-face keypoint heuristic/contour refinement inside the 2D bounding box or a pluggable corner keypoint regressor interface).
  3. Solve 6-DoF pose via `cv2.solvePnP` (e.g., `SOLVEPNP_IPPE` or `SOLVEPNP_ITERATIVE`) using configurable physical pallet front-face dimensions (default EUR pallet: $1.20\text{ m} \times 0.144\text{ m}$ front face, or GMA $48\times40\text{ in}$).
  4. Publish:
     * `geometry_msgs/PoseArray` on `~/pallet_poses`
     * TF2 transforms (`pallet_<id>`) relative to `camera_optical_frame`
     * `visualization_msgs/MarkerArray` on `~/pallet_markers` (3D wireframe bounding boxes + forward fork-entry arrows for RViz2).

### Upgrade B: Optional RGB-D Back-Projection Mode (Ablation Baseline)
* **Target Files:** `yolov11_warehouse_pallet_detector/yolov11_node.py`, `launch/yolov11_core.launch.py`
* **Requirements:**
  1. Add launch/node parameter `use_depth:=false` (default `false` to preserve passive monocular operation).
  2. When `use_depth:=true`, synchronize RGB and aligned depth (`sensor_msgs/Image` on `~/depth/image_raw`) using `message_filters.ApproximateTimeSynchronizer`.
  3. Compute median depth inside the inner 50% of the 2D pallet bounding box to reject background clutter and back-project the 3D centroid $(X, Y, Z)$ using $K^{-1}$.
  4. Log both Monocular PnP depth $Z_{\text{pnp}}$ and RGB-D depth $Z_{\text{depth}}$ when available so we can report **Monocular vs. RGB-D localisation error** in the paper.

### Upgrade C: Multi-Backend Runtime & Precision Support (`PT` / `ONNX` / `TensorRT`)
* **Target Files:** `scripts/export_models.py` *(new)*, `yolov11_warehouse_pallet_detector/yolov11_node.py`, `launch/yolov11_core.launch.py`
* **Requirements:**
  1. Create `scripts/export_models.py` to download/export `yolov11n` (`320, 640, 960, 1280`) and `yolov11s` (`640, 1280`) weights into `models/` across `.pt`, `.onnx`, and `.engine` (TensorRT `FP16`).
  2. Update `yolov11_node.py` to accept `model_path`, `imgsz`, `device`, `conf_threshold`, and `iou_threshold` as ROS 2 parameters.
  3. Add dynamic parameter callback (`add_on_set_parameters_callback`) so `conf_threshold`, `iou_threshold`, and `enable_pnp` can be tuned live without restarting the node.

### Upgrade D: Reproducible ROS 2 Latency & Accuracy Benchmarking Suite
* **Target Files:**
  * `scripts/benchmark_ros2.py` *(new)*
  * `yolov11_warehouse_pallet_detector/yolov11_node.py` *(add timing diagnostics)*
* **Requirements:**
  1. Instrument `yolov11_node.py` to measure and publish/log per-frame timings in milliseconds:
     * $t_{\text{pre}}$: ROS `Image` to tensor/array conversion
     * $t_{\text{inf}}$: Pure model forward pass
     * $t_{\text{pnp}}$: 6-DoF `solvePnP` calculation
     * $t_{\text{e2e}}$: Total end-to-end ROS 2 callback latency (header stamp / receipt to publication)
  2. Build `scripts/benchmark_ros2.py` to run automated sweeps across available weights in `models/` (using `scripts/open_warehouse_stage.py` or a test image directory / `rosbag2`), performing 20 warmup frames and 200 timed frames per configuration.
  3. Output results directly to `benchmarks/results.csv` and `benchmarks/SUMMARY.md` with columns:
     `Model | Resolution | Backend | Pre (ms) | Inf (ms) | PnP (ms) | E2E (ms) | FPS | p50 (ms) | p95 (ms) | p99 (ms)`

---

## 4. Paper Outline & Data Mapping (`cs.RO` / ResearchGate)

* **Working Title:** *Passive Monocular Pallet Detection and 6-DoF Localisation in ROS 2: Multi-Resolution Edge Benchmarking with YOLOv11*
* **Sections & Artifacts Generated by This Plan:**
  1. **Introduction & Related Work:** Connects `arXiv:2503.22965` (passive warehouse pallet localisation) with open-source ROS 2 deployment.
  2. **System Architecture:** Generated from `yolov11_core.launch.py` and `yolov11_node.py` topic/TF graph (`rqt_graph` diagram + RViz2 3D marker screenshot).
  3. **Methodology:** Documents the 2D detection $\rightarrow$ front-face corner extraction $\rightarrow$ `solvePnP` pipeline and optional RGB-D ablation.
  4. **Experimental Results (Populated by `benchmarks/SUMMARY.md`):**
     * **Table 1:** Accuracy vs. Resolution (`YOLOv11n` 320–1280 & `YOLOv11s` 640–1280).
     * **Table 2:** ROS 2 Pipeline Latency Breakdown (`PyTorch` vs. `ONNX` vs. `TensorRT FP16`).
     * **Table 3:** Monocular `solvePnP` vs. RGB-D Depth Localisation Comparison in simulation (`open_warehouse_stage.py`).
  5. **Conclusion & Future Work:** Explicitly notes multi-object tracking (`ByteTrack`), empty/racked pallet dataset expansion, and physical AMR forklift trials as next steps.

---

## 5. Execution Checklist for Coding Agent
1. Inspect existing `yolov11_node.py`, `yolov11_core.launch.py`, `open_warehouse_stage.py`, and `package.xml` to align topic names, dependencies, and conventions.
2. Implement `pose_estimator.py` (`solvePnP` + RViz2 `MarkerArray` + TF2 broadcaster) and `config/pallet_params.yaml`.
3. Update `yolov11_node.py` with `CameraInfo` subscription, monocular PnP, optional depth back-projection (`use_depth`), dynamic parameters, and millisecond latency instrumentation.
4. Create `scripts/export_models.py` and `scripts/benchmark_ros2.py` to generate `benchmarks/SUMMARY.md`.
5. Update `package.xml`, `setup.py`, and `Readme.md` with build/launch/benchmark instructions, and verify with `colcon build --packages-select yolov11_warehouse_pallet_detector`.