"""Synthetic structured-light scene renderer with known 3D ground truth."""

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple
import cv2
import numpy as np

from .config import SystemConfig
from .patterns import PatternSequence


DefectType = Literal["dent", "bump", "scratch", "warp"]


@dataclass
class DefectSpec:
    """Ground-truth defect specification in millimeters."""
    defect_type: DefectType
    cx_mm: float
    cy_mm: float
    width_mm: float
    length_mm: float
    depth_mm: float  # positive = bump (+Z toward camera? No: +Z is away from camera, so dent = +depth_mm, bump = -depth_mm)
    angle_deg: float = 0.0


@dataclass
class CalibrationParams:
    """Camera and projector intrinsics and extrinsics (camera = world frame)."""
    K_cam: np.ndarray
    K_proj: np.ndarray
    R_proj: np.ndarray  # X_proj = R_proj @ X_cam + t_proj
    t_proj: np.ndarray


@dataclass
class SyntheticScene:
    """Rendered synthetic structured-light capture with exact ground truth."""
    psp_images: List[np.ndarray]
    gray_images: List[np.ndarray]
    gray_inv_images: List[np.ndarray]
    white_image: np.ndarray
    black_image: np.ndarray
    depth_gt_mm: np.ndarray          # (H, W) float64
    depth_ref_mm: np.ndarray         # (H, W) float64 (defect-free reference surface)
    points_gt_mm: np.ndarray         # (H, W, 3) float64
    valid_mask: np.ndarray           # (H, W) bool (inside projector FOV)
    defect_gt_mask: np.ndarray       # (H, W) bool (|Z_gt - Z_ref| > 0.05 mm)
    calib: CalibrationParams
    defects: List[DefectSpec] = field(default_factory=list)


def build_calibration_from_config(cfg: SystemConfig) -> CalibrationParams:
    """Build ideal camera-projector calibration from SystemConfig."""
    K_cam = np.array([
        [cfg.camera.fx, 0.0, cfg.camera.cx],
        [0.0, cfg.camera.fy, cfg.camera.cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    K_proj = np.array([
        [cfg.projector.fx, 0.0, cfg.projector.cx],
        [0.0, cfg.projector.fy, cfg.projector.cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    # Projector at (B, 0, 0) in camera frame, toe-in toward (0, 0, Z0)
    B = cfg.geometry.baseline_mm
    Z0 = cfg.geometry.working_distance_mm
    theta = np.arctan2(B, Z0)  # positive angle

    # Rotate camera frame by -theta around Y so projector Z-axis points to (0, 0, Z0)
    c, s = np.cos(theta), np.sin(theta)
    R_proj = np.array([
        [c, 0.0, s],
        [0.0, 1.0, 0.0],
        [-s, 0.0, c],
    ], dtype=np.float64)
    cam_pos_proj_origin = np.array([B, 0.0, 0.0], dtype=np.float64)
    t_proj = -R_proj @ cam_pos_proj_origin

    return CalibrationParams(K_cam=K_cam, K_proj=K_proj, R_proj=R_proj, t_proj=t_proj)


def evaluate_surface_z(
    X: np.ndarray,
    Y: np.ndarray,
    z0_mm: float,
    defects: List[DefectSpec],
    include_defects: bool = True,
) -> np.ndarray:
    """Evaluate surface depth Z(X, Y) in mm. +Z is away from camera (dent > 0, bump < 0)."""
    Z = np.full_like(X, z0_mm, dtype=np.float64)
    if not include_defects:
        return Z

    for d in defects:
        dx = X - d.cx_mm
        dy = Y - d.cy_mm
        rad = np.deg2rad(d.angle_deg)
        xr = dx * np.cos(rad) + dy * np.sin(rad)
        yr = -dx * np.sin(rad) + dy * np.cos(rad)

        sign = -1.0 if d.defect_type == "bump" else 1.0
        if d.defect_type in ("dent", "bump"):
            sx = max(d.width_mm / 2.355, 1e-6)
            sy = max(d.length_mm / 2.355, 1e-6)
            Z += sign * d.depth_mm * np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2))
        elif d.defect_type == "scratch":
            sx = max(d.width_mm / 2.355, 1e-6)
            half_len = d.length_mm / 2.0
            in_len = np.clip(1.0 - np.maximum(np.abs(yr) - half_len, 0.0) / sx, 0.0, 1.0)
            Z += d.depth_mm * np.exp(-0.5 * (xr / sx) ** 2) * in_len
        elif d.defect_type == "warp":
            # Smooth global/local quadratic bow
            rx = max(d.width_mm / 2.0, 1e-6)
            ry = max(d.length_mm / 2.0, 1e-6)
            r2 = (xr / rx) ** 2 + (yr / ry) ** 2
            Z += d.depth_mm * np.exp(-r2) * (1.0 - 0.5 * r2)

    return Z


def render_synthetic_scene(
    cfg: SystemConfig,
    patterns: PatternSequence,
    defects: Optional[List[DefectSpec]] = None,
    albedo: float = 0.85,
    ambient: float = 10.0,
    noise_std: float = 1.5,
    seed: Optional[int] = 42,
) -> SyntheticScene:
    """Render a full structured-light capture sequence with known ground truth."""
    defects = defects or []
    calib = build_calibration_from_config(cfg)
    H, W = cfg.camera.height, cfg.camera.width
    z0 = cfg.geometry.working_distance_mm

    u = np.arange(W, dtype=np.float64)[None, :]
    v = np.arange(H, dtype=np.float64)[:, None]
    xn = (u - cfg.camera.cx) / cfg.camera.fx
    yn = (v - cfg.camera.cy) / cfg.camera.fy

    # Fixed-point ray-surface intersection: Z = f(xn * Z, yn * Z)
    Z_gt = np.full((H, W), z0, dtype=np.float64)
    for _ in range(5):
        X_gt = xn * Z_gt
        Y_gt = yn * Z_gt
        Z_gt = evaluate_surface_z(X_gt, Y_gt, z0, defects, include_defects=True)

    X_gt = xn * Z_gt
    Y_gt = yn * Z_gt
    points_gt = np.stack([X_gt, Y_gt, Z_gt], axis=-1)

    Z_ref = evaluate_surface_z(X_gt, Y_gt, z0, defects, include_defects=False)
    defect_gt_mask = np.abs(Z_gt - Z_ref) > 0.05

    # Project 3D points into projector image plane
    pts_flat = points_gt.reshape(-1, 3).T  # (3, N)
    pts_proj = calib.R_proj @ pts_flat + calib.t_proj[:, None]
    px_proj = calib.K_proj @ pts_proj
    up = (px_proj[0] / px_proj[2]).reshape(H, W).astype(np.float32)
    vp = (px_proj[1] / px_proj[2]).reshape(H, W).astype(np.float32)

    valid_mask = (
        (up >= 0.0)
        & (up <= cfg.projector.width - 1.0)
        & (vp >= 0.0)
        & (vp <= cfg.projector.height - 1.0)
    )

    rng = np.random.default_rng(seed)
    gamma = cfg.projector.gamma

    def _capture(pattern: np.ndarray) -> np.ndarray:
        pat_lin = (pattern.astype(np.float32) / 255.0) ** gamma
        sampled = cv2.remap(
            pat_lin,
            up,
            vp,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        img = ambient + albedo * 255.0 * sampled
        if noise_std > 0.0:
            img = img + rng.normal(0.0, noise_std, size=img.shape)
        return np.clip(np.rint(img), 0, 255).astype(np.uint8)

    return SyntheticScene(
        psp_images=[_capture(p) for p in patterns.psp_patterns],
        gray_images=[_capture(p) for p in patterns.gray_patterns],
        gray_inv_images=[_capture(p) for p in patterns.gray_inv_patterns],
        white_image=_capture(patterns.white_pattern),
        black_image=_capture(patterns.black_pattern),
        depth_gt_mm=Z_gt,
        depth_ref_mm=Z_ref,
        points_gt_mm=points_gt,
        valid_mask=valid_mask,
        defect_gt_mask=defect_gt_mask,
        calib=calib,
        defects=defects,
    )
