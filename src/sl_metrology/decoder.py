"""Phase 2: Pattern decoding, gamma linearization, masking, and phase unwrapping."""

from dataclasses import dataclass
from typing import List
import numpy as np

from .config import MaskingConfig


@dataclass
class DecodedPhase:
    """Result of decoding N-step PSP + complementary Gray-code patterns."""
    unwrapped_phase: np.ndarray   # (H, W) float64, radians in [0, 2*pi*2^bits)
    wrapped_phase: np.ndarray     # (H, W) float64, radians in [-pi, pi)
    modulation: np.ndarray        # (H, W) float64
    valid_mask: np.ndarray        # (H, W) bool
    invalid_ratio: float          # fraction of pixels masked out
    rescan_required: bool         # True if invalid_ratio > max_invalid_ratio_rescan


def _gray_to_binary(gray: np.ndarray) -> np.ndarray:
    """Convert Gray-code integer array to standard binary."""
    binary = gray.copy()
    shift = 1
    while shift < 32:
        binary ^= (binary >> shift)
        shift <<= 1
    return binary


def decode_patterns(
    psp_images: List[np.ndarray],
    gray_images: List[np.ndarray],
    gray_inv_images: List[np.ndarray],
    masking_cfg: MaskingConfig,
    gamma: float = 1.0,
) -> DecodedPhase:
    """Decode N-step sinusoidal PSP + complementary Gray-code images.

    Note: If gamma != 1.0, we linearize camera intensities by (I / 255)**(1/gamma)
    after subtracting ambient? For robustness, standard N-step PSP handles
    moderate gamma well, and we still apply optional gamma=1.0 by default.
    """
    n_steps = len(psp_images)
    if n_steps < 3:
        raise ValueError("Need at least 3 PSP images")

    imgs = np.stack([im.astype(np.float64) for im in psp_images], axis=0)  # (N, H, W)
    if gamma != 1.0 and gamma > 0.0:
        imgs = 255.0 * np.power(np.clip(imgs / 255.0, 0.0, 1.0), 1.0 / gamma)

    # 1. Wrapped phase and modulation from N-step PSP
    shifts = 2.0 * np.pi * np.arange(n_steps, dtype=np.float64) / n_steps
    sin_sum = np.sum(imgs * np.sin(shifts)[:, None, None], axis=0)
    cos_sum = np.sum(imgs * np.cos(shifts)[:, None, None], axis=0)

    # In generate_patterns: I_k = A + B * cos(phi + shift_k)
    # => sin_sum = -(N/2)*B*sin(phi), cos_sum = (N/2)*B*cos(phi)
    wrapped_phase = np.arctan2(-sin_sum, cos_sum)  # [-pi, pi)
    modulation = (2.0 / n_steps) * np.hypot(sin_sum, cos_sum)

    # 2. Complementary Gray-code decoding
    n_bits = len(gray_images)
    gray_val = np.zeros(wrapped_phase.shape, dtype=np.int64)
    for b, (g_im, gi_im) in enumerate(zip(gray_images, gray_inv_images)):
        bit = (g_im.astype(np.float64) > gi_im.astype(np.float64)).astype(np.int64)
        gray_val |= (bit << (n_bits - 1 - b))

    k_period = _gray_to_binary(gray_val).astype(np.float64)

    # 3. Unwrap: align wrapped_phase [-pi, pi) with period index k_period [0, 2*pi)
    # Since wrapped_phase is in [-pi, pi), shift by 2*pi where wrapped_phase < 0
    # and handle Gray-code boundary transitions near +/-pi.
    phi_0_2pi = np.where(wrapped_phase < 0.0, wrapped_phase + 2.0 * np.pi, wrapped_phase)
    unwrapped = 2.0 * np.pi * k_period + phi_0_2pi

    # Fix 1-pixel +/- 2*pi boundary jumps at Gray-code transitions using local 3x3 median
    import cv2
    med = cv2.medianBlur(unwrapped.astype(np.float32), 3).astype(np.float64)
    k_corr = np.rint((med - unwrapped) / (2.0 * np.pi))
    unwrapped = unwrapped + 2.0 * np.pi * k_corr

    # Boundary correction: if wrapped_phase is near +pi (e.g. > 0.75*pi) and k_period
    # stepped early, or near -pi and k_period stepped late, use shifted-k1/k2 check
    # Simple robust check: compare against 2*pi*k + phi_0_2pi
    # (With complementary Gray code + bilinear sampling, most errors are +/-2*pi at period edges)
    max_int = np.max(imgs, axis=0)
    min_int = np.min(imgs, axis=0)

    valid_mask = (
        (modulation >= masking_cfg.min_modulation)
        & (max_int <= masking_cfg.max_intensity)
        & (min_int >= masking_cfg.min_intensity)
    )
    invalid_ratio = float(1.0 - np.mean(valid_mask))
    rescan_required = invalid_ratio > masking_cfg.max_invalid_ratio_rescan

    return DecodedPhase(
        unwrapped_phase=unwrapped,
        wrapped_phase=wrapped_phase,
        modulation=modulation,
        valid_mask=valid_mask,
        invalid_ratio=invalid_ratio,
        rescan_required=rescan_required,
    )
