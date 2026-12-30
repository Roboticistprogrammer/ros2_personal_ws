"""Passive monocular 6-DoF pallet pose estimation and RViz2/TF2 utilities."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class PalletDimensions:
    """Physical dimensions of a pallet in meters."""

    width_m: float = 1.20
    height_m: float = 0.144
    depth_m: float = 0.80

    @classmethod
    def from_preset(
        cls,
        pallet_type: str,
        width_m: float = 1.20,
        height_m: float = 0.144,
        depth_m: float = 0.80,
    ) -> 'PalletDimensions':
        """Return standard pallet dimensions or custom overrides."""
        key = pallet_type.strip().lower()
        if key == 'eur':
            return cls(width_m=1.20, height_m=0.144, depth_m=0.80)
        if key == 'gma':
            # Standard North American GMA pallet: 48 x 40 in, ~144 mm height.
            return cls(width_m=1.2192, height_m=0.144, depth_m=1.016)
        return cls(
            width_m=float(width_m),
            height_m=float(height_m),
            depth_m=float(depth_m),
        )

    def front_face_object_points(self) -> np.ndarray:
        """
        Return 4 coplanar front-face corners [TL, TR, BR, BL] in pallet frame.

        Pallet local frame (matches camera optical frame when facing camera):
        +X right along pallet width, +Y down along front-face height,
        +Z forward into the pallet (fork-entry direction).
        """
        half_w = self.width_m * 0.5
        half_h = self.height_m * 0.5
        return np.array(
            [
                [-half_w, -half_h, 0.0],
                [half_w, -half_h, 0.0],
                [half_w, half_h, 0.0],
                [-half_w, half_h, 0.0],
            ],
            dtype=np.float64,
        )

    def wireframe_vertices(self) -> np.ndarray:
        """Return the 8 vertices of the 3D pallet bounding box in pallet frame."""
        half_w = self.width_m * 0.5
        half_h = self.height_m * 0.5
        depth = self.depth_m
        return np.array(
            [
                [-half_w, -half_h, 0.0],
                [half_w, -half_h, 0.0],
                [half_w, half_h, 0.0],
                [-half_w, half_h, 0.0],
                [-half_w, -half_h, depth],
                [half_w, -half_h, depth],
                [half_w, half_h, depth],
                [-half_w, half_h, depth],
            ],
            dtype=np.float64,
        )


BOX_EDGE_INDICES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 0),  # Front face
    (4, 5), (5, 6), (6, 7), (7, 4),  # Back face
    (0, 4), (1, 5), (2, 6), (3, 7),  # Depth edges
)


@dataclass
class CameraIntrinsics:
    """Pinhole camera intrinsics matrix K and distortion vector D."""

    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    width: int = 0
    height: int = 0
    frame_id: str = 'camera_optical_frame'

    @classmethod
    def from_camera_info(cls, msg) -> 'CameraIntrinsics':
        """Construct intrinsics from a ROS 2 sensor_msgs/CameraInfo message."""
        camera_matrix = np.array(msg.k, dtype=np.float64).reshape((3, 3))
        if len(msg.d) > 0:
            dist_coeffs = np.array(msg.d, dtype=np.float64).reshape((-1, 1))
        else:
            dist_coeffs = np.zeros((5, 1), dtype=np.float64)
        frame_id = msg.header.frame_id or 'camera_optical_frame'
        return cls(
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs,
            width=int(msg.width),
            height=int(msg.height),
            frame_id=frame_id,
        )

    @property
    def is_valid(self) -> bool:
        """Return True when focal lengths are strictly positive."""
        return (
            self.camera_matrix.shape == (3, 3)
            and float(self.camera_matrix[0, 0]) > 0.0
            and float(self.camera_matrix[1, 1]) > 0.0
        )


@dataclass
class PoseEstimate:
    """Estimated 6-DoF pallet pose and optional RGB-D ablation measurement."""

    pallet_id: int
    position: np.ndarray  # [x, y, z] in camera optical frame (meters)
    quaternion: np.ndarray  # [qx, qy, qz, qw]
    rvec: np.ndarray
    tvec: np.ndarray
    corners_2d: np.ndarray  # (4, 2) ordered [TL, TR, BR, BL]
    bbox_xyxy: Tuple[float, float, float, float]
    reprojection_error_px: float
    confidence: float
    class_id: str = 'pallet'
    depth_z_m: Optional[float] = None
    depth_position: Optional[np.ndarray] = None


def order_quad_corners(points: np.ndarray) -> np.ndarray:
    """Order 4 2D image points consistently as [TL, TR, BR, BL]."""
    pts = np.asarray(points, dtype=np.float64).reshape((4, 2))
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)

    ordered = np.zeros((4, 2), dtype=np.float64)
    ordered[0] = pts[np.argmin(sums)]   # Top-left: smallest x + y
    ordered[2] = pts[np.argmax(sums)]   # Bottom-right: largest x + y
    ordered[1] = pts[np.argmin(diffs)]  # Top-right: smallest y - x
    ordered[3] = pts[np.argmax(diffs)]  # Bottom-left: largest y - x
    return ordered


def rotation_matrix_to_quaternion(rotation_matrix: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a normalized quaternion [qx, qy, qz, qw]."""
    rot = np.asarray(rotation_matrix, dtype=np.float64).reshape((3, 3))
    trace = float(rot[0, 0] + rot[1, 1] + rot[2, 2])

    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        qw = 0.25 * s
        qx = (rot[2, 1] - rot[1, 2]) / s
        qy = (rot[0, 2] - rot[2, 0]) / s
        qz = (rot[1, 0] - rot[0, 1]) / s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = 2.0 * math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2])
        qw = (rot[2, 1] - rot[1, 2]) / s
        qx = 0.25 * s
        qy = (rot[0, 1] + rot[1, 0]) / s
        qz = (rot[0, 2] + rot[2, 0]) / s
    elif rot[1, 1] > rot[2, 2]:
        s = 2.0 * math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2])
        qw = (rot[0, 2] - rot[2, 0]) / s
        qx = (rot[0, 1] + rot[1, 0]) / s
        qy = 0.25 * s
        qz = (rot[1, 2] + rot[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1])
        qw = (rot[1, 0] - rot[0, 1]) / s
        qx = (rot[0, 2] + rot[2, 0]) / s
        qy = (rot[1, 2] + rot[2, 1]) / s
        qz = 0.25 * s

    quat = np.array([qx, qy, qz, qw], dtype=np.float64)
    norm = float(np.linalg.norm(quat))
    if norm > 0.0:
        quat /= norm
    return quat


def bbox_to_corners(bbox_xyxy: Sequence[float]) -> np.ndarray:
    """Convert an axis-aligned [x1, y1, x2, y2] box to [TL, TR, BR, BL] corners."""
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    return np.array(
        [
            [x1, y1],
            [x2, y1],
            [x2, y2],
            [x1, y2],
        ],
        dtype=np.float64,
    )


def estimate_front_face_corners_contour(
    image: np.ndarray,
    bbox_xyxy: Sequence[float],
    min_area_ratio: float = 0.25,
) -> np.ndarray:
    """
    Refine the 4 front-face corners inside a pallet ROI via contour geometry.

    Falls back to the 2D bounding-box corners if no clean quadrilateral or
    oriented bounding rectangle dominates the ROI.
    """
    fallback = bbox_to_corners(bbox_xyxy)
    if image is None or image.size == 0:
        return fallback

    img_h, img_w = image.shape[:2]
    x1 = max(0, min(img_w - 1, int(math.floor(bbox_xyxy[0]))))
    y1 = max(0, min(img_h - 1, int(math.floor(bbox_xyxy[1]))))
    x2 = max(0, min(img_w, int(math.ceil(bbox_xyxy[2]))))
    y2 = max(0, min(img_h, int(math.ceil(bbox_xyxy[3]))))

    roi_w = x2 - x1
    roi_h = y2 - y1
    if roi_w < 12 or roi_h < 8:
        return fallback

    roi = image[y1:y2, x1:x2]
    if roi.ndim == 3:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    else:
        gray = roi

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    median_val = float(np.median(blurred))
    low_thresh = int(max(10, 0.66 * median_val))
    high_thresh = int(min(255, max(low_thresh + 20, 1.33 * median_val)))
    edges = cv2.Canny(blurred, low_thresh, high_thresh)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return fallback

    largest = max(contours, key=cv2.contourArea)
    roi_area = float(roi_w * roi_h)
    hull = cv2.convexHull(largest)
    hull_area = float(cv2.contourArea(hull))
    if hull_area < min_area_ratio * roi_area:
        return fallback

    peri = cv2.arcLength(hull, True)
    approx = cv2.approxPolyDP(hull, 0.04 * peri, True)
    if len(approx) == 4 and cv2.isContourConvex(approx):
        quad_local = approx.reshape((4, 2)).astype(np.float64)
    else:
        rect = cv2.minAreaRect(hull)
        quad_local = cv2.boxPoints(rect).astype(np.float64)

    quad_global = quad_local + np.array([float(x1), float(y1)], dtype=np.float64)
    quad_global[:, 0] = np.clip(quad_global[:, 0], float(x1), float(x2))
    quad_global[:, 1] = np.clip(quad_global[:, 1], float(y1), float(y2))

    ordered = order_quad_corners(quad_global)
    # Reject degenerate quads where two corners collapse together.
    edge_lengths = [
        float(np.linalg.norm(ordered[(i + 1) % 4] - ordered[i]))
        for i in range(4)
    ]
    if min(edge_lengths) < 4.0:
        return fallback

    return ordered


CornerExtractorFn = Callable[[np.ndarray, Sequence[float]], np.ndarray]


class PalletPoseEstimator:
    """Monocular 6-DoF pallet pose estimator using OpenCV solvePnP."""

    PNP_FLAGS = {
        'ippe': cv2.SOLVEPNP_IPPE,
        'iterative': cv2.SOLVEPNP_ITERATIVE,
        'epnp': cv2.SOLVEPNP_EPNP,
    }

    def __init__(
        self,
        dimensions: Optional[PalletDimensions] = None,
        pnp_method: str = 'ippe',
        corner_estimation_mode: str = 'contour',
        min_contour_area_ratio: float = 0.25,
        corner_extractor: Optional[CornerExtractorFn] = None,
    ):
        """Initialize the pose estimator with pallet geometry and solver config."""
        self.dimensions = dimensions or PalletDimensions()
        self.pnp_method = self._normalize_pnp_method(pnp_method)
        self.corner_estimation_mode = corner_estimation_mode.strip().lower()
        self.min_contour_area_ratio = float(min_contour_area_ratio)
        self.custom_corner_extractor = corner_extractor

    @classmethod
    def _normalize_pnp_method(cls, method: str) -> str:
        key = method.strip().lower()
        if key not in cls.PNP_FLAGS:
            raise ValueError(
                f"Unsupported pnp_method '{method}'. "
                f'Expected one of {sorted(cls.PNP_FLAGS.keys())}.'
            )
        return key

    def set_pnp_method(self, method: str) -> None:
        """Update the solvePnP solver method at runtime."""
        self.pnp_method = self._normalize_pnp_method(method)

    def set_corner_estimation_mode(self, mode: str) -> None:
        """Update corner extraction mode ('contour' or 'bbox') at runtime."""
        key = mode.strip().lower()
        if key not in ('contour', 'bbox'):
            raise ValueError(
                f"Unsupported corner_estimation_mode '{mode}'. "
                "Expected 'contour' or 'bbox'."
            )
        self.corner_estimation_mode = key

    def extract_corners(
        self,
        image: np.ndarray,
        bbox_xyxy: Sequence[float],
    ) -> np.ndarray:
        """Extract 4 ordered [TL, TR, BR, BL] front-face corners from a 2D ROI."""
        if self.custom_corner_extractor is not None:
            return order_quad_corners(self.custom_corner_extractor(image, bbox_xyxy))
        if self.corner_estimation_mode == 'contour':
            return estimate_front_face_corners_contour(
                image,
                bbox_xyxy,
                min_area_ratio=self.min_contour_area_ratio,
            )
        return bbox_to_corners(bbox_xyxy)

    def estimate_pose(
        self,
        image: np.ndarray,
        bbox_xyxy: Sequence[float],
        intrinsics: CameraIntrinsics,
        pallet_id: int = 0,
        confidence: float = 1.0,
        class_id: str = 'pallet',
        corners_2d: Optional[np.ndarray] = None,
    ) -> Optional[PoseEstimate]:
        """Solve 6-DoF pallet pose from a single RGB image and 2D detection box."""
        if intrinsics is None or not intrinsics.is_valid:
            return None

        object_pts = self.dimensions.front_face_object_points()
        if corners_2d is None:
            image_pts = self.extract_corners(image, bbox_xyxy)
        else:
            image_pts = order_quad_corners(corners_2d)

        flag = self.PNP_FLAGS[self.pnp_method]
        rvec, tvec, reproj_err = self._solve_pnp(
            object_pts,
            image_pts,
            intrinsics.camera_matrix,
            intrinsics.dist_coeffs,
            flag,
        )
        if rvec is None or tvec is None:
            return None

        rot_mat, _ = cv2.Rodrigues(rvec)
        quat = rotation_matrix_to_quaternion(rot_mat)
        pos = tvec.reshape(3).astype(np.float64)

        return PoseEstimate(
            pallet_id=int(pallet_id),
            position=pos,
            quaternion=quat,
            rvec=rvec.reshape(3, 1).astype(np.float64),
            tvec=tvec.reshape(3, 1).astype(np.float64),
            corners_2d=image_pts.astype(np.float64),
            bbox_xyxy=(
                float(bbox_xyxy[0]),
                float(bbox_xyxy[1]),
                float(bbox_xyxy[2]),
                float(bbox_xyxy[3]),
            ),
            reprojection_error_px=float(reproj_err),
            confidence=float(confidence),
            class_id=str(class_id),
        )

    def _solve_pnp(
        self,
        object_pts: np.ndarray,
        image_pts: np.ndarray,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
        flag: int,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
        """Run solvePnPGeneric with positive-depth filtering and iterative fallback."""
        candidates: List[Tuple[np.ndarray, np.ndarray, float]] = []
        try:
            retval, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                object_pts,
                image_pts,
                camera_matrix,
                dist_coeffs,
                flags=flag,
            )
            if retval > 0:
                for rv, tv in zip(rvecs, tvecs):
                    if float(tv.reshape(3)[2]) > 0.0:
                        err = self._reprojection_error(
                            object_pts, image_pts, rv, tv, camera_matrix, dist_coeffs
                        )
                        candidates.append((rv, tv, err))
        except cv2.error:
            pass

        if not candidates and flag != cv2.SOLVEPNP_ITERATIVE:
            try:
                ok, rv, tv = cv2.solvePnP(
                    object_pts,
                    image_pts,
                    camera_matrix,
                    dist_coeffs,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )
                if ok and float(tv.reshape(3)[2]) > 0.0:
                    err = self._reprojection_error(
                        object_pts, image_pts, rv, tv, camera_matrix, dist_coeffs
                    )
                    candidates.append((rv, tv, err))
            except cv2.error:
                pass

        if not candidates:
            return None, None, float('inf')

        candidates.sort(key=lambda item: item[2])
        return candidates[0]

    @staticmethod
    def _reprojection_error(
        object_pts: np.ndarray,
        image_pts: np.ndarray,
        rvec: np.ndarray,
        tvec: np.ndarray,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
    ) -> float:
        """Compute mean L2 pixel reprojection error across all 4 corners."""
        projected, _ = cv2.projectPoints(
            object_pts, rvec, tvec, camera_matrix, dist_coeffs
        )
        projected = projected.reshape((-1, 2))
        diffs = projected - image_pts.reshape((-1, 2))
        return float(np.mean(np.linalg.norm(diffs, axis=1)))

    @staticmethod
    def backproject_depth(
        depth_image: np.ndarray,
        bbox_xyxy: Sequence[float],
        intrinsics: CameraIntrinsics,
        inner_roi_ratio: float = 0.5,
        depth_scale: float = 0.001,
        min_depth_m: float = 0.2,
        max_depth_m: float = 25.0,
    ) -> Optional[np.ndarray]:
        """Compute median depth inside the inner ROI and back-project 3D centroid."""
        if depth_image is None or depth_image.size == 0 or not intrinsics.is_valid:
            return None

        img_h, img_w = depth_image.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        ratio = max(0.05, min(1.0, float(inner_roi_ratio)))
        half_w = 0.5 * (x2 - x1) * ratio
        half_h = 0.5 * (y2 - y1) * ratio

        ix1 = max(0, min(img_w - 1, int(math.floor(cx - half_w))))
        iy1 = max(0, min(img_h - 1, int(math.floor(cy - half_h))))
        ix2 = max(ix1 + 1, min(img_w, int(math.ceil(cx + half_w))))
        iy2 = max(iy1 + 1, min(img_h, int(math.ceil(cy + half_h))))

        patch = depth_image[iy1:iy2, ix1:ix2]
        if patch.size == 0:
            return None

        if np.issubdtype(patch.dtype, np.integer):
            depth_m = patch.astype(np.float64) * float(depth_scale)
        else:
            depth_m = patch.astype(np.float64)

        valid = depth_m[
            np.isfinite(depth_m)
            & (depth_m >= float(min_depth_m))
            & (depth_m <= float(max_depth_m))
        ]
        if valid.size == 0:
            return None

        z_m = float(np.median(valid))
        fx = float(intrinsics.camera_matrix[0, 0])
        fy = float(intrinsics.camera_matrix[1, 1])
        px = float(intrinsics.camera_matrix[0, 2])
        py = float(intrinsics.camera_matrix[1, 2])

        x_m = (cx - px) * z_m / fx
        y_m = (cy - py) * z_m / fy
        return np.array([x_m, y_m, z_m], dtype=np.float64)

    def draw_pose_overlay(
        self,
        image: np.ndarray,
        estimate: PoseEstimate,
        intrinsics: CameraIntrinsics,
    ) -> np.ndarray:
        """Draw projected 3D wireframe box, front-face corners, and depth text."""
        if not intrinsics.is_valid:
            return image

        vertices = self.dimensions.wireframe_vertices()
        projected, _ = cv2.projectPoints(
            vertices,
            estimate.rvec,
            estimate.tvec,
            intrinsics.camera_matrix,
            intrinsics.dist_coeffs,
        )
        pts = projected.reshape((-1, 2)).astype(np.int32)

        for idx_a, idx_b in BOX_EDGE_INDICES:
            color = (0, 255, 0) if idx_a < 4 and idx_b < 4 else (255, 180, 0)
            cv2.line(image, tuple(pts[idx_a]), tuple(pts[idx_b]), color, 2)

        for corner in estimate.corners_2d:
            cv2.circle(
                image,
                (int(round(corner[0])), int(round(corner[1]))),
                4,
                (0, 0, 255),
                -1,
            )

        # Draw local XYZ axes at front-face center.
        axis_len = min(0.35, self.dimensions.width_m * 0.3)
        axis_pts = np.array(
            [
                [0.0, 0.0, 0.0],
                [axis_len, 0.0, 0.0],
                [0.0, axis_len, 0.0],
                [0.0, 0.0, axis_len],
            ],
            dtype=np.float64,
        )
        axis_proj, _ = cv2.projectPoints(
            axis_pts,
            estimate.rvec,
            estimate.tvec,
            intrinsics.camera_matrix,
            intrinsics.dist_coeffs,
        )
        a_pts = axis_proj.reshape((-1, 2)).astype(np.int32)
        origin = tuple(a_pts[0])
        cv2.line(image, origin, tuple(a_pts[1]), (0, 0, 255), 2)
        cv2.line(image, origin, tuple(a_pts[2]), (0, 255, 0), 2)
        cv2.line(image, origin, tuple(a_pts[3]), (255, 0, 0), 2)

        label = f'P{estimate.pallet_id} Z:{estimate.position[2]:.2f}m'
        if estimate.depth_z_m is not None:
            label += f' (D:{estimate.depth_z_m:.2f}m)'
        img_h = image.shape[0]
        text_y = int(estimate.bbox_xyxy[3]) + 20
        if text_y > img_h - 8:
            text_y = max(22, int(estimate.bbox_xyxy[1]) - 26)
        text_org = (max(4, int(estimate.bbox_xyxy[0])), text_y)
        cv2.putText(
            image,
            label,
            text_org,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            label,
            text_org,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return image


def pose_estimates_to_pose_array(
    estimates: Sequence[PoseEstimate],
    header,
    frame_id_override: str = '',
):
    """Convert PoseEstimate items into a geometry_msgs/PoseArray."""
    from geometry_msgs.msg import Pose
    from geometry_msgs.msg import PoseArray

    pose_array = PoseArray()
    pose_array.header = header
    if frame_id_override:
        pose_array.header.frame_id = frame_id_override
    elif not pose_array.header.frame_id:
        pose_array.header.frame_id = 'camera_optical_frame'

    for est in estimates:
        pose = Pose()
        pose.position.x = float(est.position[0])
        pose.position.y = float(est.position[1])
        pose.position.z = float(est.position[2])
        pose.orientation.x = float(est.quaternion[0])
        pose.orientation.y = float(est.quaternion[1])
        pose.orientation.z = float(est.quaternion[2])
        pose.orientation.w = float(est.quaternion[3])
        pose_array.poses.append(pose)

    return pose_array


def pose_estimates_to_transforms(
    estimates: Sequence[PoseEstimate],
    header,
    tf_prefix: str = 'pallet',
    frame_id_override: str = '',
):
    """Convert PoseEstimate items into TF2 TransformStamped messages."""
    from geometry_msgs.msg import TransformStamped

    parent_frame = frame_id_override or header.frame_id or 'camera_optical_frame'
    transforms = []
    for est in estimates:
        tf_msg = TransformStamped()
        tf_msg.header.stamp = header.stamp
        tf_msg.header.frame_id = parent_frame
        tf_msg.child_frame_id = f'{tf_prefix}_{est.pallet_id}'
        tf_msg.transform.translation.x = float(est.position[0])
        tf_msg.transform.translation.y = float(est.position[1])
        tf_msg.transform.translation.z = float(est.position[2])
        tf_msg.transform.rotation.x = float(est.quaternion[0])
        tf_msg.transform.rotation.y = float(est.quaternion[1])
        tf_msg.transform.rotation.z = float(est.quaternion[2])
        tf_msg.transform.rotation.w = float(est.quaternion[3])
        transforms.append(tf_msg)
    return transforms


def pose_estimates_to_marker_array(
    estimates: Sequence[PoseEstimate],
    header,
    dimensions: PalletDimensions,
    lifetime_sec: float = 0.5,
    frame_id_override: str = '',
):
    """Build RViz2 3D wireframe bounding boxes and fork-entry arrows."""
    from builtin_interfaces.msg import Duration
    from geometry_msgs.msg import Point
    from visualization_msgs.msg import Marker
    from visualization_msgs.msg import MarkerArray

    frame_id = frame_id_override or header.frame_id or 'camera_optical_frame'
    sec = int(max(0.0, lifetime_sec))
    nanosec = int(round((max(0.0, lifetime_sec) - sec) * 1e9))
    lifetime = Duration(sec=sec, nanosec=nanosec)

    marker_array = MarkerArray()

    # Clear stale markers from previous frames in RViz2.
    clear_marker = Marker()
    clear_marker.header.stamp = header.stamp
    clear_marker.header.frame_id = frame_id
    clear_marker.action = Marker.DELETEALL
    marker_array.markers.append(clear_marker)

    vertices = dimensions.wireframe_vertices()

    for est in estimates:
        # 1. 3D Wireframe Bounding Box (LINE_LIST in pallet pose frame).
        box_marker = Marker()
        box_marker.header.stamp = header.stamp
        box_marker.header.frame_id = frame_id
        box_marker.ns = 'pallet_wireframe'
        box_marker.id = int(est.pallet_id)
        box_marker.type = Marker.LINE_LIST
        box_marker.action = Marker.ADD
        box_marker.lifetime = lifetime
        box_marker.pose.position.x = float(est.position[0])
        box_marker.pose.position.y = float(est.position[1])
        box_marker.pose.position.z = float(est.position[2])
        box_marker.pose.orientation.x = float(est.quaternion[0])
        box_marker.pose.orientation.y = float(est.quaternion[1])
        box_marker.pose.orientation.z = float(est.quaternion[2])
        box_marker.pose.orientation.w = float(est.quaternion[3])
        box_marker.scale.x = 0.015
        box_marker.color.r = 0.1
        box_marker.color.g = 0.9
        box_marker.color.b = 0.2
        box_marker.color.a = 0.95

        for idx_a, idx_b in BOX_EDGE_INDICES:
            va = vertices[idx_a]
            vb = vertices[idx_b]
            box_marker.points.append(Point(x=float(va[0]), y=float(va[1]), z=float(va[2])))
            box_marker.points.append(Point(x=float(vb[0]), y=float(vb[1]), z=float(vb[2])))
        marker_array.markers.append(box_marker)

        # 2. Forward fork-entry direction arrow (+Z into pallet front face).
        arrow_marker = Marker()
        arrow_marker.header.stamp = header.stamp
        arrow_marker.header.frame_id = frame_id
        arrow_marker.ns = 'pallet_fork_entry'
        arrow_marker.id = int(est.pallet_id)
        arrow_marker.type = Marker.ARROW
        arrow_marker.action = Marker.ADD
        arrow_marker.lifetime = lifetime
        arrow_marker.pose = box_marker.pose
        arrow_marker.points = [
            Point(x=0.0, y=0.0, z=-0.35),
            Point(x=0.0, y=0.0, z=0.25),
        ]
        arrow_marker.scale.x = 0.035  # Shaft diameter
        arrow_marker.scale.y = 0.07   # Head diameter
        arrow_marker.scale.z = 0.10   # Head length
        arrow_marker.color.r = 0.1
        arrow_marker.color.g = 0.55
        arrow_marker.color.b = 1.0
        arrow_marker.color.a = 0.95
        marker_array.markers.append(arrow_marker)

        # 3. Distance label above the pallet front face.
        text_marker = Marker()
        text_marker.header.stamp = header.stamp
        text_marker.header.frame_id = frame_id
        text_marker.ns = 'pallet_label'
        text_marker.id = int(est.pallet_id)
        text_marker.type = Marker.TEXT_VIEW_FACING
        text_marker.action = Marker.ADD
        text_marker.lifetime = lifetime
        text_marker.pose.position.x = float(est.position[0])
        text_marker.pose.position.y = float(est.position[1]) - (dimensions.height_m + 0.12)
        text_marker.pose.position.z = float(est.position[2])
        text_marker.pose.orientation.w = 1.0
        text_marker.scale.z = 0.12
        text_marker.color.r = 1.0
        text_marker.color.g = 1.0
        text_marker.color.b = 0.2
        text_marker.color.a = 1.0
        if est.depth_z_m is not None:
            err = est.position[2] - est.depth_z_m
            text_marker.text = (
                f'pallet_{est.pallet_id} '
                f'PnP:{est.position[2]:.2f}m RGBD:{est.depth_z_m:.2f}m '
                f'(err:{err:+.2f}m)'
            )
        else:
            text_marker.text = f'pallet_{est.pallet_id} Z:{est.position[2]:.2f}m'
        marker_array.markers.append(text_marker)

    return marker_array


class PalletTFBroadcaster:
    """Thin wrapper around tf2_ros.TransformBroadcaster for pallet poses."""

    def __init__(self, node, tf_prefix: str = 'pallet'):
        """Initialize the TF2 broadcaster bound to a ROS 2 node."""
        from tf2_ros import TransformBroadcaster

        self.tf_prefix = tf_prefix
        self._broadcaster = TransformBroadcaster(node)

    def broadcast(
        self,
        estimates: Sequence[PoseEstimate],
        header,
        frame_id_override: str = '',
    ) -> int:
        """Broadcast TF2 transforms for all estimated pallets."""
        transforms = pose_estimates_to_transforms(
            estimates,
            header,
            tf_prefix=self.tf_prefix,
            frame_id_override=frame_id_override,
        )
        if transforms:
            self._broadcaster.sendTransform(transforms)
        return len(transforms)
