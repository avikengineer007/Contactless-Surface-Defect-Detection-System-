"""Phase 3: Camera-projector calibration, reprojection error report, and drift check."""

from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np


@dataclass
class ReprojectionReport:
    """Reprojection error statistics in pixels."""
    rmse_px: float
    mean_px: float
    max_px: float
    num_points: int


@dataclass
class DriftCheckResult:
    """Pre-session calibration drift check against a reference plane."""
    passed: bool
    mean_error_mm: float
    rmse_mm: float
    max_drift_mm: float


def compute_reprojection_error(
    points_3d: np.ndarray,
    points_2d: np.ndarray,
    K: np.ndarray,
    R: Optional[np.ndarray] = None,
    t: Optional[np.ndarray] = None,
    dist: Optional[np.ndarray] = None,
) -> ReprojectionReport:
    """Compute reprojection error (RMSE, mean, max in pixels) for 3D->2D projection."""
    pts3 = np.asarray(points_3d, dtype=np.float64).reshape(-1, 3)
    pts2 = np.asarray(points_2d, dtype=np.float64).reshape(-1, 2)

    rvec = np.zeros(3, dtype=np.float64) if R is None else cv2.Rodrigues(R)[0].ravel()
    tvec = np.zeros(3, dtype=np.float64) if t is None else np.asarray(t, dtype=np.float64).ravel()
    dist_coeffs = np.zeros(5, dtype=np.float64) if dist is None else dist

    proj, _ = cv2.projectPoints(pts3, rvec, tvec, K, dist_coeffs)
    proj = proj.reshape(-1, 2)
    errs = np.linalg.norm(proj - pts2, axis=1)

    return ReprojectionReport(
        rmse_px=float(np.sqrt(np.mean(errs ** 2))),
        mean_px=float(np.mean(errs)),
        max_px=float(np.max(errs)),
        num_points=len(errs),
    )


def check_calibration_drift(
    points_3d: np.ndarray,
    expected_z_mm: float,
    max_drift_mm: float = 0.20,
) -> DriftCheckResult:
    """Check if reconstructed reference plane has drifted beyond tolerance."""
    z_vals = points_3d[..., 2]
    valid = np.isfinite(z_vals)
    errs = z_vals[valid] - expected_z_mm
    rmse = float(np.sqrt(np.mean(errs ** 2)))
    mean_err = float(np.mean(np.abs(errs)))
    return DriftCheckResult(
        passed=rmse <= max_drift_mm,
        mean_error_mm=mean_err,
        rmse_mm=rmse,
        max_drift_mm=max_drift_mm,
    )
