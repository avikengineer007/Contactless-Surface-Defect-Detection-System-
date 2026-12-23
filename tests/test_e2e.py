"""Phase 6 end-to-end acceptance tests."""

from pathlib import Path
import time
import numpy as np

from sl_metrology.config import load_config
from sl_metrology.decoder import decode_patterns
from sl_metrology.defects import inspect_surface
from sl_metrology.patterns import generate_patterns
from sl_metrology.reconstruct import triangulate_phase
from sl_metrology.synthetic import DefectSpec, render_synthetic_scene


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "default_config.yaml"


def _run_pipeline(cfg, seq, defects, seed):
    scene = render_synthetic_scene(cfg, seq, defects=defects, noise_std=1.5, seed=seed)
    decoded = decode_patterns(scene.psp_images, scene.gray_images, scene.gray_inv_images, cfg.masking)
    recon = triangulate_phase(
        decoded.unwrapped_phase,
        decoded.valid_mask & scene.valid_mask,
        scene.calib,
        cfg.patterns.fringe_period_px,
        cfg.patterns.direction,
    )
    result = inspect_surface(recon.points_mm, recon.valid_mask, cfg.tolerances, decoded.rescan_required)
    return scene, recon, result


def test_acceptance_targets():
    cfg = load_config(CONFIG_PATH)
    seq = generate_patterns(
        width=cfg.projector.width,
        height=cfg.projector.height,
        psp_steps=cfg.patterns.psp_steps,
        fringe_period_px=cfg.patterns.fringe_period_px,
        gray_bits=cfg.patterns.gray_bits,
        direction=cfg.patterns.direction,
    )

    # 1. Runtime < 10s + Depth RMSE < 0.2 mm + 0.5mm x 2.0mm defect detection
    t0 = time.perf_counter()
    defects = [DefectSpec(defect_type="dent", cx_mm=0.0, cy_mm=0.0, width_mm=2.0, length_mm=2.0, depth_mm=0.5)]
    scene, recon, result = _run_pipeline(cfg, seq, defects, seed=100)
    elapsed = time.perf_counter() - t0

    rmse = float(np.sqrt(np.mean((recon.depth_mm[recon.valid_mask] - scene.depth_gt_mm[recon.valid_mask]) ** 2)))
    assert elapsed < 10.0, f"Runtime {elapsed:.2f}s >= 10s"
    assert rmse < 0.20, f"Depth RMSE {rmse:.4f}mm >= 0.20mm"
    assert result.verdict == "REJECT"
    assert len(result.defects) == 1

    # 2. Repeatability over 20 scans of the same part (and 0% false reject on clean)
    depths = []
    for i in range(20):
        _, _, res = _run_pipeline(cfg, seq, defects, seed=200 + i)
        assert res.verdict == "REJECT"
        assert len(res.defects) >= 1
        depths.append(res.defects[0].depth_mm)
    assert np.std(depths) < 0.05

    # 3. False reject rate < 5% over 20 clean scans
    false_rejects = 0
    for i in range(20):
        _, _, res = _run_pipeline(cfg, seq, [], seed=300 + i)
        if res.verdict != "PASS":
            false_rejects += 1
    assert false_rejects / 20.0 < 0.05
