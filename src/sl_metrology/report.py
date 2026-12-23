"""Phase 6: Rich terminal report and deviation heatmap export."""

from pathlib import Path
import cv2
import numpy as np
from rich.console import Console
from rich.table import Table

from .defects import InspectionResult


def save_heatmap(deviation_map_mm: np.ndarray, out_path: str | Path, vmin: float = -1.0, vmax: float = 1.0) -> Path:
    """Save a colorized deviation heatmap PNG."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    norm = np.clip((deviation_map_mm - vmin) / (vmax - vmin), 0.0, 1.0)
    norm = np.nan_to_num(norm, nan=0.5)
    gray = (norm * 255.0).astype(np.uint8)
    color = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
    color[~np.isfinite(deviation_map_mm)] = (40, 40, 40)
    cv2.imwrite(str(out), color)
    return out


def print_inspection_report(result: InspectionResult, elapsed_s: float, console: Console | None = None) -> None:
    """Print PASS/REJECT/RESCAN report with Rich."""
    console = console or Console()
    color = {"PASS": "green", "REJECT": "red", "RESCAN": "yellow"}[result.verdict]
    console.print(f"\n[bold {color}]VERDICT: {result.verdict}[/bold {color}]  "
                  f"(Confidence: {result.confidence * 100:.1f}%, Valid: {result.valid_ratio * 100:.1f}%, "
                  f"Time: {elapsed_s:.2f}s)")

    if not result.defects:
        console.print("No defects exceeding tolerance.")
        return

    table = Table(title="Detected Defects")
    table.add_column("ID", justify="right")
    table.add_column("Type")
    table.add_column("Depth/Height (mm)", justify="right")
    table.add_column("Length (mm)", justify="right")
    table.add_column("Width (mm)", justify="right")
    table.add_column("Area (mm^2)", justify="right")
    table.add_column("Position (X, Y mm)", justify="right")

    for d in result.defects:
        table.add_row(
            str(d.defect_id),
            d.defect_type,
            f"{d.depth_mm:.3f}",
            f"{d.length_mm:.2f}",
            f"{d.width_mm:.2f}",
            f"{d.area_mm2:.2f}",
            f"({d.position_mm[0]:.1f}, {d.position_mm[1]:.1f})",
        )
    console.print(table)
