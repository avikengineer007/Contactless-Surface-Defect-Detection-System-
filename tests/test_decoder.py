"""Phase 2 tests: pattern decoding, masking, and phase unwrapping."""

from pathlib import Path
import numpy as np

from sl_metrology.config import load_config
from sl_metrology.decoder import decode_patterns
from sl_metrology.patterns import generate_patterns
from sl_metrology.synthetic import DefectSpec, render_synthetic_scene


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "default_config.yaml"


def test_decode_synthetic_phase():
    cfg = load_config(CONFIG_PATH)
    seq = generate_patterns(
        width=cfg.projector.width,
        height=cfg.projector.height,
        psp_steps=cfg.patterns.psp_steps,
        fringe_period_px=cfg.patterns.fringe_period_px,
        gray_bits=cfg.patterns.gray_bits,
        direction=cfg.patterns.direction,
    )
    defects = [DefectSpec(defect_type="dent", cx_mm=0.0, cy_mm=0.0, width_mm=4.0, length_mm=4.0, depth_mm=0.8)]
    scene = render_synthetic_scene(cfg, seq, defects=defects, noise_std=1.0, seed=1)

    decoded = decode_patterns(
        scene.psp_images,
        scene.gray_images,
        scene.gray_inv_images,
        cfg.masking,
        gamma=1.0,
    )

    assert not decoded.rescan_required
    assert decoded.valid_mask.mean() > 0.70

    # Unwrapped phase should be monotonically increasing along X on valid pixels
    mid_row = cfg.camera.height // 2
    valid_row = decoded.valid_mask[mid_row] & scene.valid_mask[mid_row]
    phase_row = decoded.unwrapped_phase[mid_row, valid_row]
    assert np.all(np.diff(phase_row) > -0.2)


def test_rescan_on_dark_or_saturated_scene():
    cfg = load_config(CONFIG_PATH)
    seq = generate_patterns(
        width=cfg.projector.width,
        height=cfg.projector.height,
        psp_steps=cfg.patterns.psp_steps,
        fringe_period_px=cfg.patterns.fringe_period_px,
        gray_bits=cfg.patterns.gray_bits,
        direction=cfg.patterns.direction,
    )
    # Very low albedo -> low modulation -> should trigger RESCAN
    scene = render_synthetic_scene(cfg, seq, albedo=0.02, ambient=2.0, noise_std=1.0, seed=2)
    decoded = decode_patterns(
        scene.psp_images,
        scene.gray_images,
        scene.gray_inv_images,
        cfg.masking,
    )
    assert decoded.rescan_required
    assert decoded.invalid_ratio > cfg.masking.max_invalid_ratio_rescan
