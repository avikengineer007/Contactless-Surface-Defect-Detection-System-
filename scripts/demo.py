"""Standalone demo script for Phase 6."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sl_metrology.cli import run_demo

if __name__ == "__main__":
    cfg = Path(__file__).resolve().parents[1] / "config" / "default_config.yaml"
    out = Path(__file__).resolve().parents[1] / "output" / "demo_heatmap.png"
    run_demo(str(cfg), str(out))
