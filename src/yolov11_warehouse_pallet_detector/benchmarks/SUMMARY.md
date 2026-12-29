# YOLOv11 Warehouse Pallet Detector — Benchmark Summary

## Environment & Protocol
- **Generated:** 2026-12-29 10:20:23 UTC
- **Execution Mode:** `ros2`
- **Input Source:** synthetic warehouse pallet frames (1280x720, 16 variants)
- **Frames:** 20 warmup + 200 timed per configuration
- **GPU:** NVIDIA GeForce RTX 3070
- **Platform / CPU:** Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.39 (`x86_64`)
- **Software:** Python `3.12.3`, PyTorch `2.12.0+cu130`, Ultralytics `8.4.62`, OpenCV `4.11.0`

## Pipeline Latency Breakdown

| Model | Resolution | Backend | Pre (ms) | Inf (ms) | PnP (ms) | E2E (ms) | FPS | p50 (ms) | p95 (ms) | p99 (ms) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv11n | 320 | ONNX | 0.407 | 12.944 | 0.231 | 13.729 | 72.84 | 12.657 | 20.677 | 27.597 |
| YOLOv11n | 320 | PyTorch | 0.538 | 17.053 | 0.292 | 18.065 | 55.36 | 16.310 | 28.566 | 42.065 |
| YOLOv11n | 640 | ONNX | 0.521 | 13.263 | 0.482 | 14.562 | 68.67 | 13.979 | 20.004 | 27.511 |
| YOLOv11n | 640 | PyTorch | 0.442 | 17.989 | 0.688 | 19.564 | 51.11 | 17.510 | 34.708 | 40.024 |
| YOLOv11n | 640 | TensorRT (TF32) | 0.456 | 8.356 | 0.433 | 9.518 | 105.07 | 8.481 | 14.109 | 19.062 |
| YOLOv11n | 960 | ONNX | 0.400 | 15.401 | 0.321 | 16.318 | 61.28 | 14.887 | 24.109 | 30.078 |
| YOLOv11n | 960 | PyTorch | 0.503 | 18.613 | 0.235 | 19.496 | 51.29 | 18.129 | 28.986 | 33.095 |
| YOLOv11n | 1280 | ONNX | 0.457 | 17.060 | 0.249 | 17.914 | 55.82 | 16.565 | 25.063 | 30.825 |
| YOLOv11n | 1280 | PyTorch | 0.583 | 19.495 | 0.348 | 20.629 | 48.48 | 18.890 | 29.981 | 35.650 |
| YOLOv11s | 640 | ONNX | 0.478 | 13.953 | 0.269 | 14.859 | 67.30 | 13.252 | 26.203 | 30.717 |
| YOLOv11s | 640 | PyTorch | 0.469 | 18.071 | 0.238 | 18.924 | 52.84 | 17.730 | 29.476 | 32.229 |
| YOLOv11s | 640 | TensorRT (TF32) | 0.390 | 8.931 | 0.237 | 9.702 | 103.07 | 8.905 | 14.179 | 16.786 |
| YOLOv11s | 1280 | ONNX | 0.414 | 23.997 | 0.238 | 24.795 | 40.33 | 24.357 | 27.815 | 30.312 |
| YOLOv11s | 1280 | PyTorch | 0.365 | 19.902 | 0.226 | 20.631 | 48.47 | 19.078 | 30.984 | 35.601 |

## Synthetic Monocular `solvePnP` vs. RGB-D Localisation Ablation

Evaluated on projected EUR pallets (`1.20 m x 0.144 m` front face) with 1.0 px corner jitter and 1.5 cm RGB-D depth noise across yaw in `[-20 deg, +20 deg]`.

| Distance (m) | PnP MAE (m) | PnP RMSE (m) | RGB-D MAE (m) | |Z_pnp - Z_depth| (m) |
| ---: | ---: | ---: | ---: | ---: |
| 1.5 | 0.0102 | 0.0128 | 0.0001 | 0.0102 |
| 2.5 | 0.0325 | 0.0419 | 0.0002 | 0.0324 |
| 3.5 | 0.0506 | 0.0705 | 0.0002 | 0.0506 |
| 5.0 | 0.1324 | 0.1690 | 0.0004 | 0.1323 |
| 6.5 | 0.1841 | 0.2327 | 0.0005 | 0.1842 |
