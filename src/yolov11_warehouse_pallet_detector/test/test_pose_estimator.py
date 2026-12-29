"""Unit tests for 6-DoF pallet pose estimation and benchmark utilities."""

from pathlib import Path
import sys

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from yolov11_warehouse_pallet_detector.pose_estimator import (  # noqa: E402
    CameraIntrinsics,
    order_quad_corners,
    PalletDimensions,
    PalletPoseEstimator,
    rotation_matrix_to_quaternion,
)


def _make_intrinsics(width: int = 1280, height: int = 720) -> CameraIntrinsics:
    k_mat = np.array(
        [
            [910.0, 0.0, width * 0.5],
            [0.0, 910.0, height * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return CameraIntrinsics(
        camera_matrix=k_mat,
        dist_coeffs=np.zeros((5, 1), dtype=np.float64),
        width=width,
        height=height,
    )


def test_pallet_presets_and_coplanar_front_face():
    """Verify EUR/GMA presets produce coplanar Z=0 front-face corners."""
    eur = PalletDimensions.from_preset('eur')
    assert np.isclose(eur.width_m, 1.20)
    assert np.isclose(eur.height_m, 0.144)
    assert np.isclose(eur.depth_m, 0.80)

    gma = PalletDimensions.from_preset('gma')
    assert np.isclose(gma.width_m, 1.2192)
    assert np.isclose(gma.depth_m, 1.016)

    pts = eur.front_face_object_points()
    assert pts.shape == (4, 3)
    assert np.allclose(pts[:, 2], 0.0)


def test_order_quad_corners_and_quaternion():
    """Verify corner ordering and rotation-to-quaternion normalization."""
    shuffled = np.array([[200, 150], [100, 100], [100, 150], [200, 100]], dtype=np.float64)
    ordered = order_quad_corners(shuffled)
    expected = np.array([[100, 100], [200, 100], [200, 150], [100, 150]], dtype=np.float64)
    assert np.allclose(ordered, expected)

    quat = rotation_matrix_to_quaternion(np.eye(3))
    assert np.allclose(quat, np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-6)


def test_solve_pnp_recovers_ground_truth_pose():
    """Verify IPPE and ITERATIVE solvePnP recover synthetic ground-truth pose."""
    intrinsics = _make_intrinsics()
    dims = PalletDimensions.from_preset('eur')
    obj_pts = dims.front_face_object_points()

    gt_rvec = np.array([[0.05], [0.22], [-0.03]], dtype=np.float64)
    gt_tvec = np.array([[0.35], [0.18], [3.20]], dtype=np.float64)
    proj, _ = cv2.projectPoints(
        obj_pts, gt_rvec, gt_tvec, intrinsics.camera_matrix, intrinsics.dist_coeffs
    )
    corners_2d = proj.reshape((4, 2))
    bbox = (
        float(corners_2d[:, 0].min()),
        float(corners_2d[:, 1].min()),
        float(corners_2d[:, 0].max()),
        float(corners_2d[:, 1].max()),
    )
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)

    for method in ('ippe', 'iterative'):
        estimator = PalletPoseEstimator(
            dimensions=dims,
            pnp_method=method,
            corner_estimation_mode='bbox',
        )
        est = estimator.estimate_pose(
            image=blank,
            bbox_xyxy=bbox,
            intrinsics=intrinsics,
            pallet_id=2,
            confidence=0.92,
            corners_2d=corners_2d,
        )
        assert est is not None
        assert est.pallet_id == 2
        assert est.reprojection_error_px < 0.25
        assert np.allclose(est.position, gt_tvec.reshape(3), atol=0.02)
        assert np.isclose(np.linalg.norm(est.quaternion), 1.0, atol=1e-6)


def test_contour_corner_refinement_on_drawn_pallet():
    """Verify contour extractor refines front face corners inside a padded ROI."""
    intrinsics = _make_intrinsics()
    dims = PalletDimensions.from_preset('eur')
    obj_pts = dims.front_face_object_points()
    gt_rvec = np.array([[0.0], [0.15], [0.0]], dtype=np.float64)
    gt_tvec = np.array([[0.0], [0.1], [2.5]], dtype=np.float64)
    proj, _ = cv2.projectPoints(
        obj_pts, gt_rvec, gt_tvec, intrinsics.camera_matrix, intrinsics.dist_coeffs
    )
    poly = proj.reshape((4, 2)).astype(np.int32)

    img = np.full((720, 1280, 3), 20, dtype=np.uint8)
    cv2.fillConvexPoly(img, poly, (220, 220, 220))
    padded_bbox = (
        float(poly[:, 0].min() - 10),
        float(poly[:, 1].min() - 10),
        float(poly[:, 0].max() + 10),
        float(poly[:, 1].max() + 10),
    )

    estimator = PalletPoseEstimator(
        dimensions=dims,
        pnp_method='ippe',
        corner_estimation_mode='contour',
    )
    est = estimator.estimate_pose(img, padded_bbox, intrinsics)
    assert est is not None
    assert abs(est.position[2] - 2.5) < 0.15


def test_depth_backprojection_rejects_background_clutter():
    """Verify inner-50% median depth rejects outer background clutter and NaNs."""
    intrinsics = _make_intrinsics()
    depth_mm = np.full((720, 1280), 9000, dtype=np.uint16)  # 9.0 m background
    # Pallet box centered at image center (640, 360), size 200x100
    bbox = (540.0, 310.0, 740.0, 410.0)
    # Place true pallet at 3.25 m (3250 mm) in the inner 60%
    depth_mm[330:390, 580:700] = 3250
    # Add invalid zero pixels
    depth_mm[350:355, 635:645] = 0

    pos = PalletPoseEstimator.backproject_depth(
        depth_mm,
        bbox,
        intrinsics,
        inner_roi_ratio=0.5,
        depth_scale=0.001,
    )
    assert pos is not None
    assert np.isclose(pos[2], 3.25, atol=1e-3)
    assert abs(pos[0]) < 1e-3
    assert abs(pos[1]) < 1e-3


def test_pluggable_corner_extractor():
    """Verify custom corner extractor callback is invoked by PalletPoseEstimator."""
    intrinsics = _make_intrinsics()
    called = {'count': 0}

    def custom_extractor(_img, bbox):
        called['count'] += 1
        x1, y1, x2, y2 = bbox
        return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)

    estimator = PalletPoseEstimator(corner_extractor=custom_extractor)
    est = estimator.estimate_pose(
        np.zeros((720, 1280, 3), dtype=np.uint8),
        (440.0, 330.0, 840.0, 380.0),
        intrinsics,
    )
    assert called['count'] == 1
    assert est is not None
    assert est.position[2] > 0.0
