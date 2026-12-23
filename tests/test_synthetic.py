"""Phase 1 tests: config, pattern generation, and synthetic scene renderer."""

from pathlib import Path
import numpy as np

from sl_metrology.config import load_config
from sl_metrology.patterns import generate_patterns
from sl_metrology.synthetic import DefectSpec, render_synthetic_scene


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "default_config.yaml"


def test_load_config():
    cfg = load_config(CONFIG_PATH)
    assert cfg.camera.width == 1280
    assert cfg.projector.gamma == 2.2
    assert cfg.tolerances.depth_rmse_max_mm == 0.20


def test_pattern_generation():
    seq = generate_patterns(width=1280, height=720, psp_steps=4, fringe_period_px=32.0, gray_bits=6)
    assert len(seq.psp_patterns) == 4
    assert len(seq.gray_patterns) == 6
    assert len(seq.gray_inv_patterns) == 6
    assert seq.white_pattern.min() == 255
    assert seq.black_pattern.max() == 0

    # Complementary Gray patterns must sum to 255 everywhere
    for g, gi in zip(seq.gray_patterns, seq.gray_inv_patterns):
        assert np.all(g.astype(np.int32) + gi.astype(np.int32) == 255)


def test_synthetic_scene_ground_truth():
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
        DefectSpec(defect_type="dent", cx_mm=0.0, cy_mm=0.0, width_mm=4.0, length_mm=4.0, depth_mm=0.8),
        DefectSpec(defect_type="bump", cx_mm=20.0, cy_mm=-10.0, width_mm=3.0, length_mm=3.0, depth_mm=0.6),
    ]
    scene = render_synthetic_scene(cfg, seq, defects=defects, noise_std=0.0, seed=0)

    assert len(scene.psp_images) == 4
    assert scene.depth_gt_mm.shape == (cfg.camera.height, cfg.camera.width)
    assert scene.valid_mask.mean() > 0.70

    # Check dent (+Z) and bump (-Z) ground truth at center
    deviation = scene.depth_gt_mm - scene.depth_ref_mm
    assert np.isclose(deviation.max(), 0.8, atol=0.02)
    assert np.isclose(deviation.min(), -0.6, atol=0.02)
    assert scene.defect_gt_mask.sum() > 100
