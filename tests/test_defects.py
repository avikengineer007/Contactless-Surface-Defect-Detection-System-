"""Phase 5 tests: defect detection, classification, and geometric measurement."""

from pathlib import Path
import numpy as np

from sl_metrology.config import load_config
from sl_metrology.decoder import decode_patterns
from sl_metrology.defects import inspect_surface
from sl_metrology.patterns import generate_patterns
from sl_metrology.reconstruct import triangulate_phase
from sl_metrology.synthetic import DefectSpec, render_synthetic_scene


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "default_config.yaml"


def test_detect_dent_and_bump():
    cfg = load_config(CONFIG_PATH)
    seq = generate_patterns(
        width=cfg.projector.width,
        height=cfg.projector.height,
        psp_steps=cfg.patterns.psp_steps,
        fringe_period_px=cfg.patterns.fringe_period_px,
        gray_bits=cfg.patterns.gray_bits,
    )
    defects = [
        DefectSpec(defect_type="dent", cx_mm=0.0, cy_mm=0.0, width_mm=3.0, length_mm=3.0, depth_mm=0.7),
        DefectSpec(defect_type="bump", cx_mm=20.0, cy_mm=10.0, width_mm=3.0, length_mm=3.0, depth_mm=0.6),
    ]
    scene = render_synthetic_scene(cfg, seq, defects=defects, noise_std=1.5, seed=10)
    decoded = decode_patterns(scene.psp_images, scene.gray_images, scene.gray_inv_images, cfg.masking)
    recon = triangulate_phase(
        decoded.unwrapped_phase,
        decoded.valid_mask & scene.valid_mask,
        scene.calib,
        cfg.patterns.fringe_period_px,
        cfg.patterns.direction,
    )
    result = inspect_surface(recon.points_mm, recon.valid_mask, cfg.tolerances, decoded.rescan_required)

    assert result.verdict == "REJECT"
    assert len(result.defects) == 2
    types = {d.defect_type for d in result.defects}
    assert types == {"dent", "bump"}


def test_clean_plate_passes():
    cfg = load_config(CONFIG_PATH)
    seq = generate_patterns(
        width=cfg.projector.width,
        height=cfg.projector.height,
        psp_steps=cfg.patterns.psp_steps,
        fringe_period_px=cfg.patterns.fringe_period_px,
        gray_bits=cfg.patterns.gray_bits,
    )
    scene = render_synthetic_scene(cfg, seq, defects=[], noise_std=1.5, seed=11)
    decoded = decode_patterns(scene.psp_images, scene.gray_images, scene.gray_inv_images, cfg.masking)
    recon = triangulate_phase(
        decoded.unwrapped_phase,
        decoded.valid_mask & scene.valid_mask,
        scene.calib,
        cfg.patterns.fringe_period_px,
        cfg.patterns.direction,
    )
    result = inspect_surface(recon.points_mm, recon.valid_mask, cfg.tolerances, decoded.rescan_required)

    assert result.verdict == "PASS"
    assert len(result.defects) == 0
