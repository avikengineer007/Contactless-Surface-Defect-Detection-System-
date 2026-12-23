"""Phase 4 tests: 3D reconstruction accuracy against ground truth."""

from pathlib import Path
import numpy as np

from sl_metrology.config import load_config
from sl_metrology.decoder import decode_patterns
from sl_metrology.patterns import generate_patterns
from sl_metrology.reconstruct import triangulate_phase
from sl_metrology.synthetic import DefectSpec, render_synthetic_scene


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "default_config.yaml"


def test_reconstruction_accuracy_rmse():
    cfg = load_config(CONFIG_PATH)
    seq = generate_patterns(
        width=cfg.projector.width,
        height=cfg.projector.height,
        psp_steps=cfg.patterns.psp_steps,
        fringe_period_px=cfg.patterns.fringe_period_px,
        gray_bits=cfg.patterns.gray_bits,
        direction=cfg.patterns.direction,
    )
    defects = [
        DefectSpec(defect_type="dent", cx_mm=0.0, cy_mm=0.0, width_mm=2.5, length_mm=2.5, depth_mm=0.5),
        DefectSpec(defect_type="bump", cx_mm=-25.0, cy_mm=15.0, width_mm=3.0, length_mm=3.0, depth_mm=0.7),
    ]
    scene = render_synthetic_scene(cfg, seq, defects=defects, noise_std=1.5, seed=42)
    decoded = decode_patterns(scene.psp_images, scene.gray_images, scene.gray_inv_images, cfg.masking)
    recon = triangulate_phase(
        decoded.unwrapped_phase,
        decoded.valid_mask & scene.valid_mask,
        scene.calib,
        cfg.patterns.fringe_period_px,
        cfg.patterns.direction,
    )

    err = recon.depth_mm[recon.valid_mask] - scene.depth_gt_mm[recon.valid_mask]
    rmse_mm = float(np.sqrt(np.mean(err ** 2)))
    assert rmse_mm < cfg.tolerances.depth_rmse_max_mm, f"RMSE {rmse_mm:.4f} mm exceeds 0.20 mm"
