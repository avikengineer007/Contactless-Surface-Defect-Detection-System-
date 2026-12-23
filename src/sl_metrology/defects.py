"""Phase 5: Reference plane fitting, deviation map, clustering, and geometric defect measurement."""

from dataclasses import dataclass
from typing import List, Literal, Tuple
import cv2
import numpy as np

from .config import ToleranceConfig


Verdict = Literal["PASS", "REJECT", "RESCAN"]


@dataclass
class MeasuredDefect:
    """Geometric measurements for a single detected defect."""
    defect_id: int
    defect_type: str
    depth_mm: float      # peak |deviation| in mm
    signed_depth_mm: float
    length_mm: float
    width_mm: float
    area_mm2: float
    position_mm: Tuple[float, float]


@dataclass
class InspectionResult:
    """Full inspection outcome for a scanned part."""
    verdict: Verdict
    confidence: float
    deviation_map_mm: np.ndarray
    defects: List[MeasuredDefect]
    valid_ratio: float


def fit_reference_plane(points_mm: np.ndarray, valid_mask: np.ndarray, n_iters: int = 3) -> Tuple[np.ndarray, float]:
    """Fit a robust plane n . X + d = 0 using trimmed SVD."""
    pts = points_mm[valid_mask]
    if len(pts) < 100:
        raise ValueError("Not enough valid points to fit reference plane")

    # Subsample for speed
    step = max(1, len(pts) // 20000)
    sub = pts[::step]
    inliers = np.ones(len(sub), dtype=bool)

    normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    d = 0.0
    for _ in range(n_iters):
        p_in = sub[inliers]
        centroid = np.mean(p_in, axis=0)
        _, _, vt = np.linalg.svd(p_in - centroid, full_matrices=False)
        normal = vt[-1]
        if normal[2] < 0:
            normal = -normal
        d = -float(np.dot(normal, centroid))
        dist = np.abs(sub @ normal + d)
        mad = np.median(dist) * 1.4826
        thresh = max(3.0 * mad, 0.15)
        inliers = dist <= thresh

    return normal, d


def inspect_surface(
    points_mm: np.ndarray,
    valid_mask: np.ndarray,
    tolerances: ToleranceConfig,
    rescan_required: bool = False,
) -> InspectionResult:
    """Detect, classify, and measure surface defects using geometric rules."""
    valid_ratio = float(np.mean(valid_mask))
    if rescan_required or np.sum(valid_mask) < 500:
        return InspectionResult(
            verdict="RESCAN",
            confidence=0.0,
            deviation_map_mm=np.full(valid_mask.shape, np.nan, dtype=np.float64),
            defects=[],
            valid_ratio=valid_ratio,
        )

    normal, d = fit_reference_plane(points_mm, valid_mask)
    dev_map = np.full(valid_mask.shape, np.nan, dtype=np.float64)
    dev_map[valid_mask] = points_mm[valid_mask] @ normal + d

    # Thresholding
    defect_mask = np.zeros(valid_mask.shape, dtype=np.uint8)
    above = valid_mask & (np.abs(dev_map) >= tolerances.min_defect_depth_mm)
    defect_mask[above] = 255

    # Connected components clustering
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(defect_mask, connectivity=8)

    # Estimate mm/pixel scale at center
    pts_valid = points_mm[valid_mask]
    z_med = float(np.median(pts_valid[:, 2]))
    # Approximate pixel pitch from neighboring valid pixels
    dx_med = float(np.nanmedian(np.abs(np.diff(points_mm[:, :, 0], axis=1))))
    dy_med = float(np.nanmedian(np.abs(np.diff(points_mm[:, :, 1], axis=0))))
    px_area_mm2 = dx_med * dy_med if np.isfinite(dx_med * dy_med) else (z_med / 2400.0) ** 2

    measured: List[MeasuredDefect] = []
    for lbl in range(1, num_labels):
        area_px = int(stats[lbl, cv2.CC_STAT_AREA])
        if area_px < tolerances.min_cluster_pixels:
            continue

        comp_mask = labels == lbl
        comp_pts = points_mm[comp_mask]
        comp_dev = dev_map[comp_mask]

        # Signed peak deviation
        idx_max = int(np.argmax(np.abs(comp_dev)))
        signed_depth = float(comp_dev[idx_max])
        abs_depth = abs(signed_depth)

        # Length & width via PCA of (X, Y)
        xy = comp_pts[:, :2]
        xy_c = xy - np.mean(xy, axis=0)
        if len(xy) >= 3:
            cov = np.cov(xy_c.T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            proj = xy_c @ eigvecs
            span0 = float(np.ptp(proj[:, 0]))
            span1 = float(np.ptp(proj[:, 1]))
            length_mm = max(span0, span1)
            width_mm = min(span0, span1)
        else:
            length_mm = float(np.ptp(xy[:, 0]))
            width_mm = float(np.ptp(xy[:, 1]))

        if max(length_mm, width_mm) < tolerances.min_defect_width_mm:
            continue

        area_mm2 = float(area_px * px_area_mm2)
        cx_mm, cy_mm = float(np.mean(xy[:, 0])), float(np.mean(xy[:, 1]))

        # Geometric classification
        aspect = length_mm / max(width_mm, 1e-6)
        if signed_depth < 0:
            dtype = "bump"
        elif area_mm2 > tolerances.max_defect_area_mm2 * 2.0 and aspect < 2.5:
            dtype = "warp"
        elif aspect >= 3.0:
            dtype = "scratch"
        else:
            dtype = "dent"

        measured.append(
            MeasuredDefect(
                defect_id=len(measured) + 1,
                defect_type=dtype,
                depth_mm=abs_depth,
                signed_depth_mm=signed_depth,
                length_mm=length_mm,
                width_mm=width_mm,
                area_mm2=area_mm2,
                position_mm=(cx_mm, cy_mm),
            )
        )

    verdict: Verdict = "REJECT" if len(measured) > 0 else "PASS"
    confidence = float(np.clip(valid_ratio, 0.0, 1.0))

    return InspectionResult(
        verdict=verdict,
        confidence=confidence,
        deviation_map_mm=dev_map,
        defects=measured,
        valid_ratio=valid_ratio,
    )
