"""Structured light pattern generator: Gray code + N-step sinusoidal phase shifting."""

from dataclasses import dataclass
from typing import List
import numpy as np


@dataclass
class PatternSequence:
    """Container for generated projector patterns (uint8, 0..255)."""
    psp_patterns: List[np.ndarray]
    gray_patterns: List[np.ndarray]
    gray_inv_patterns: List[np.ndarray]
    white_pattern: np.ndarray
    black_pattern: np.ndarray


def _binary_to_gray(n: np.ndarray) -> np.ndarray:
    """Convert integer array to Gray code."""
    return n ^ (n >> 1)


def generate_patterns(
    width: int,
    height: int,
    psp_steps: int = 4,
    fringe_period_px: float = 32.0,
    gray_bits: int = 6,
    direction: str = "vertical",
) -> PatternSequence:
    """Generate N-step sinusoidal PSP patterns and complementary Gray-code patterns.

    Args:
        width: Projector width in pixels.
        height: Projector height in pixels.
        psp_steps: Number of phase-shifting steps (e.g. 4).
        fringe_period_px: Sinusoidal fringe period in projector pixels.
        gray_bits: Number of Gray-code bit planes.
        direction: 'vertical' (fringes vary along X) or 'horizontal' (vary along Y).
    """
    if psp_steps < 3:
        raise ValueError("psp_steps must be >= 3")
    if direction not in ("vertical", "horizontal"):
        raise ValueError("direction must be 'vertical' or 'horizontal'")

    if direction == "vertical":
        coord = np.arange(width, dtype=np.float64)[None, :]
        coord_2d = np.broadcast_to(coord, (height, width))
    else:
        coord = np.arange(height, dtype=np.float64)[:, None]
        coord_2d = np.broadcast_to(coord, (height, width))

    # 1. N-step sinusoidal phase-shifting patterns
    psp_patterns: List[np.ndarray] = []
    phase_base = 2.0 * np.pi * coord_2d / fringe_period_px
    for k in range(psp_steps):
        shift = 2.0 * np.pi * k / psp_steps
        img = 127.5 + 127.5 * np.cos(phase_base + shift)
        psp_patterns.append(np.clip(np.rint(img), 0, 255).astype(np.uint8))

    # 2. Complementary Gray-code patterns aligned with fringe periods
    period_idx = np.floor(coord_2d / fringe_period_px).astype(np.int64)
    gray_vals = _binary_to_gray(period_idx)

    gray_patterns: List[np.ndarray] = []
    gray_inv_patterns: List[np.ndarray] = []
    for b in range(gray_bits - 1, -1, -1):
        bit = ((gray_vals >> b) & 1).astype(np.uint8) * 255
        inv_bit = 255 - bit
        gray_patterns.append(bit)
        gray_inv_patterns.append(inv_bit)

    white_pattern = np.full((height, width), 255, dtype=np.uint8)
    black_pattern = np.zeros((height, width), dtype=np.uint8)

    return PatternSequence(
        psp_patterns=psp_patterns,
        gray_patterns=gray_patterns,
        gray_inv_patterns=gray_inv_patterns,
        white_pattern=white_pattern,
        black_pattern=black_pattern,
    )
