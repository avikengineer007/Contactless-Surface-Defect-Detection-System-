"""Phase 3 tests: reprojection error report and calibration drift check."""

from pathlib import Path
import numpy as np

from sl_metrology.calibration import check_calibration_drift, compute_reprojection_error
from sl_metrology.config import load_config
from sl_metrology.patterns import generate_patterns
from sl_metrology.synthetic import render_synthetic_scene


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "default_config.yaml"


def test_reprojection_error_synthetic():
    cfg = load_config(CONFIG_PATH)
    seq = generate_patterns(
        width=cfg.projector.width,
        height=cfg.projector.height,
        psp_steps=cfg.patterns.psp_steps,
        fringe_period_px=cfg.patterns.fringe_period_px,
        gray_bits=cfg.patterns.gray_bits,
    )
    scene = render_synthetic_scene(cfg, seq, defects=[], noise_std=0.0, seed=0)

    H, W = cfg.camera.height, cfg.camera.width
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    pts_2d = np.stack([u, v], axis=-1)[::20, ::20]
    pts_3d = scene.points_gt_mm[::20, ::20]

    report = compute_reprojection_error(pts_3d, pts_2d, scene.calib.K_cam)
    assert report.rmse_px < 1e-6
    assert report.max_px < 1e-5


def test_calibration_drift_check():
    pts = np.zeros((100, 100, 3), dtype=np.float64)
    pts[..., 2] = 380.05
    ok = check_calibration_drift(pts, expected_z_mm=380.0, max_drift_mm=0.20)
    assert ok.passed

    pts[..., 2] = 380.50
    bad = check_calibration_drift(pts, expected_z_mm=380.0, max_drift_mm=0.20)
    assert not bad.passed
