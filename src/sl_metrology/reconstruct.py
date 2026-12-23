"""Phase 4: Structured-light 3D triangulation from unwrapped phase."""

from dataclasses import dataclass
import numpy as np

from .synthetic import CalibrationParams


@dataclass
class ReconstructionResult:
    """Reconstructed 3D point cloud and depth map."""
    points_mm: np.ndarray    # (H, W, 3) float64, NaN where invalid
    depth_mm: np.ndarray     # (H, W) float64, NaN where invalid
    valid_mask: np.ndarray   # (H, W) bool


def triangulate_phase(
    unwrapped_phase: np.ndarray,
    valid_mask: np.ndarray,
    calib: CalibrationParams,
    fringe_period_px: float,
    direction: str = "vertical",
) -> ReconstructionResult:
    """Triangulate 3D points (in camera frame, mm) from unwrapped phase."""
    H, W = unwrapped_phase.shape
    u = np.arange(W, dtype=np.float64)[None, :]
    v = np.arange(H, dtype=np.float64)[:, None]

    fx_c, fy_c = calib.K_cam[0, 0], calib.K_cam[1, 1]
    cx_c, cy_c = calib.K_cam[0, 2], calib.K_cam[1, 2]
    xn = (u - cx_c) / fx_c
    yn = (v - cy_c) / fy_c

    # Projector pixel coordinate from unwrapped phase
    coord_p = unwrapped_phase * (fringe_period_px / (2.0 * np.pi))

    R = calib.R_proj
    t = calib.t_proj

    if direction == "vertical":
        xp = (coord_p - calib.K_proj[0, 2]) / calib.K_proj[0, 0]
        r_row = R[0]
        t_val = t[0]
    else:
        xp = (coord_p - calib.K_proj[1, 2]) / calib.K_proj[1, 1]
        r_row = R[1]
        t_val = t[1]

    r3 = R[2]
    r_dot_d = r_row[0] * xn + r_row[1] * yn + r_row[2]
    r3_dot_d = r3[0] * xn + r3[1] * yn + r3[2]

    denom = xp * r3_dot_d - r_dot_d
    numer = t_val - xp * t[2]

    safe_mask = valid_mask & (np.abs(denom) > 1e-6)
    Z = np.full((H, W), np.nan, dtype=np.float64)
    Z[safe_mask] = numer[safe_mask] / denom[safe_mask]

    # Reject non-physical depths
    safe_mask &= np.isfinite(Z) & (Z > 10.0) & (Z < 5000.0)
    Z[~safe_mask] = np.nan

    X = xn * Z
    Y = yn * Z
    points = np.stack([X, Y, Z], axis=-1)

    return ReconstructionResult(
        points_mm=points,
        depth_mm=Z,
        valid_mask=safe_mask,
    )
