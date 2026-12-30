# YOLOv11 Warehouse Pallet Detector — Benchmark Summary

## Environment & Protocol
- **Generated:** 2026-12-30 10:04:27 UTC
- **Execution Mode:** `ros2`
- **Input Source:** image directory (`/tmp/real_warehouse_clean`, 10 images)
- **Frames:** 20 warmup + 200 timed per configuration
- **GPU:** NVIDIA GeForce RTX 3070
- **Platform / CPU:** Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.39 (`x86_64`)
- **Software:** Python `3.12.3`, PyTorch `2.12.0+cu130`, Ultralytics `8.4.62`, OpenCV `4.11.0`

## Pipeline Latency Breakdown

| Model | Resolution | Backend | Avg Dets | Pre (ms) | Inf (ms) | PnP (ms) | E2E (ms) | FPS | p50 (ms) | p95 (ms) | p99 (ms) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv11n | 320 | ONNX | 1.00 | 0.804 | 19.606 | 10.575 | 32.228 | 31.03 | 29.751 | 56.253 | 67.423 |
| YOLOv11n | 320 | PyTorch | 0.90 | 0.820 | 23.436 | 9.461 | 34.871 | 28.68 | 30.962 | 62.907 | 72.712 |
| YOLOv11n | 640 | ONNX | 1.00 | 0.528 | 17.902 | 9.124 | 28.685 | 34.86 | 25.190 | 51.289 | 67.301 |
| YOLOv11n | 640 | PyTorch | 1.00 | 0.726 | 23.594 | 9.699 | 35.269 | 28.35 | 31.012 | 61.424 | 76.478 |
| YOLOv11n | 640 | TensorRT (TF32) | 1.00 | 0.661 | 13.257 | 9.699 | 24.826 | 40.28 | 23.594 | 39.197 | 49.514 |
| YOLOv11n | 960 | ONNX | 0.70 | 0.630 | 20.813 | 5.988 | 28.317 | 35.32 | 26.066 | 50.305 | 59.502 |
| YOLOv11n | 960 | PyTorch | 0.70 | 0.778 | 24.303 | 5.751 | 31.691 | 31.55 | 28.518 | 64.629 | 72.317 |
| YOLOv11n | 1280 | ONNX | 1.10 | 0.718 | 27.906 | 10.888 | 40.909 | 24.44 | 39.573 | 66.210 | 77.865 |
| YOLOv11n | 1280 | PyTorch | 1.20 | 0.618 | 24.153 | 9.941 | 36.076 | 27.72 | 32.347 | 62.279 | 75.319 |
| YOLOv11s | 640 | ONNX | 1.00 | 0.858 | 21.867 | 10.511 | 34.504 | 28.98 | 31.824 | 63.098 | 73.081 |
| YOLOv11s | 640 | PyTorch | 1.00 | 0.750 | 24.162 | 10.476 | 36.568 | 27.35 | 31.986 | 69.744 | 80.552 |
| YOLOv11s | 640 | TensorRT (TF32) | 1.00 | 0.527 | 11.148 | 9.001 | 21.701 | 46.08 | 20.566 | 31.152 | 46.521 |
| YOLOv11s | 1280 | ONNX | 0.20 | 0.562 | 32.305 | 2.066 | 35.298 | 28.33 | 29.223 | 60.762 | 72.565 |
| YOLOv11s | 1280 | PyTorch | 0.10 | 0.528 | 22.846 | 1.182 | 24.811 | 40.30 | 22.828 | 43.744 | 49.880 |

## Synthetic Monocular `solvePnP` vs. RGB-D Localisation Ablation

Evaluated on projected EUR pallets (`1.20 m x 0.144 m` front face) with 1.0 px corner jitter and 1.5 cm RGB-D depth noise across yaw in `[-20 deg, +20 deg]`.

| Distance (m) | PnP MAE (m) | PnP RMSE (m) | RGB-D MAE (m) | |Z_pnp - Z_depth| (m) |
| ---: | ---: | ---: | ---: | ---: |
| 1.5 | 0.0102 | 0.0128 | 0.0001 | 0.0102 |
| 2.5 | 0.0325 | 0.0419 | 0.0002 | 0.0324 |
| 3.5 | 0.0506 | 0.0705 | 0.0002 | 0.0506 |
| 5.0 | 0.1324 | 0.1690 | 0.0004 | 0.1323 |
| 6.5 | 0.1841 | 0.2327 | 0.0005 | 0.1842 |
