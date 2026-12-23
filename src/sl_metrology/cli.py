"""Phase 6: Rich CLI for structured light inspection."""

import argparse
import time
from pathlib import Path
from rich.console import Console

from .config import load_config
from .decoder import decode_patterns
from .defects import inspect_surface
from .patterns import generate_patterns
from .reconstruct import triangulate_phase
from .report import print_inspection_report, save_heatmap
from .synthetic import DefectSpec, render_synthetic_scene


def run_demo(config_path: str, heatmap_out: str) -> None:
    console = Console()
    t0 = time.perf_counter()
    cfg = load_config(config_path)
    seq = generate_patterns(
        width=cfg.projector.width,
        height=cfg.projector.height,
        psp_steps=cfg.patterns.psp_steps,
        fringe_period_px=cfg.patterns.fringe_period_px,
        gray_bits=cfg.patterns.gray_bits,
        direction=cfg.patterns.direction,
    )
    defects = [
        DefectSpec(defect_type="dent", cx_mm=-15.0, cy_mm=0.0, width_mm=2.5, length_mm=2.5, depth_mm=0.55),
        DefectSpec(defect_type="bump", cx_mm=20.0, cy_mm=10.0, width_mm=3.0, length_mm=3.0, depth_mm=0.65),
        DefectSpec(defect_type="scratch", cx_mm=0.0, cy_mm=-15.0, width_mm=2.0, length_mm=12.0, depth_mm=0.50, angle_deg=25.0),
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
    result = inspect_surface(recon.points_mm, recon.valid_mask, cfg.tolerances, decoded.rescan_required)
    elapsed = time.perf_counter() - t0

    out_file = save_heatmap(result.deviation_map_mm, heatmap_out)
    print_inspection_report(result, elapsed, console=console)
    console.print(f"Heatmap saved to: {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Structured Light Surface Defect Detection CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run synthetic inspection demo")
    demo_p.add_argument("--config", default="config/default_config.yaml")
    demo_p.add_argument("--heatmap", default="output/heatmap.png")

    args = parser.parse_args()
    if args.command == "demo":
        run_demo(args.config, args.heatmap)


if __name__ == "__main__":
    main()
