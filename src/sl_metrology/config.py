"""YAML configuration loader for structured light metrology."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict
import yaml


@dataclass
class CameraConfig:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    exposure_us: int
    gain: float


@dataclass
class ProjectorConfig:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    gamma: float
    latency_ms: int


@dataclass
class GeometryConfig:
    working_distance_mm: float
    baseline_mm: float
    fov_width_mm: float
    fov_height_mm: float


@dataclass
class PatternConfig:
    psp_steps: int
    fringe_period_px: float
    gray_bits: int
    direction: str


@dataclass
class MaskingConfig:
    min_modulation: float
    max_intensity: float
    min_intensity: float
    max_invalid_ratio_rescan: float


@dataclass
class ToleranceConfig:
    depth_rmse_max_mm: float
    min_defect_depth_mm: float
    min_defect_width_mm: float
    max_defect_depth_mm: float
    max_defect_area_mm2: float
    min_cluster_pixels: int


@dataclass
class SystemConfig:
    camera: CameraConfig
    projector: ProjectorConfig
    geometry: GeometryConfig
    patterns: PatternConfig
    masking: MaskingConfig
    tolerances: ToleranceConfig


def load_config(path: str | Path) -> SystemConfig:
    """Load and validate system configuration from a YAML file."""
    with open(path, "r", encoding="utf-8") as f:
        raw: Dict[str, Any] = yaml.safe_load(f)

    return SystemConfig(
        camera=CameraConfig(**raw["camera"]),
        projector=ProjectorConfig(**raw["projector"]),
        geometry=GeometryConfig(**raw["geometry"]),
        patterns=PatternConfig(**raw["patterns"]),
        masking=MaskingConfig(**raw["masking"]),
        tolerances=ToleranceConfig(**raw["tolerances"]),
    )
