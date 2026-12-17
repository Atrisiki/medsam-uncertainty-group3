"""Shared image and ground-truth box transforms for all ETIS conditions."""

from __future__ import annotations

import numpy as np
from PIL import Image

MODEL_SIZE = (1024, 1024)


def mask_bbox(mask: np.ndarray) -> np.ndarray:
    """Tight xyxy box enclosing all positive pixels, excluding right/bottom."""
    if mask.ndim != 2:
        raise ValueError("Expected an H x W mask")
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if not rows.size:
        raise ValueError("Cannot derive a box from an empty mask")
    return np.array([cols[0], rows[0], cols[-1] + 1, rows[-1] + 1], dtype=np.float32)


def scale_bbox(box, source_hw, target_hw=MODEL_SIZE) -> np.ndarray:
    """Scale xyxy edges between two (height, width) spaces without rounding."""
    h, w = source_hw
    th, tw = target_hw
    coords = np.asarray(box, dtype=np.float64)
    if min(h, w, th, tw) <= 0 or coords.shape != (4,):
        raise ValueError("Expected positive dimensions and four coordinates")
    x0, y0, x1, y1 = coords
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("Invalid box for the source image")
    return (coords * [tw / w, th / h, tw / w, th / h]).astype(np.float32)


def prepare_input(clean_image: np.ndarray, variant: np.ndarray | None = None) -> np.ndarray:
    """Resize RGB to CHW float32 using only the clean frame's intensity range."""
    image = clean_image if variant is None else variant
    if clean_image.ndim != 3 or clean_image.shape[-1] != 3 or image.shape != clean_image.shape:
        raise ValueError("Expected matching H x W x 3 RGB arrays")
    lo, hi = float(clean_image.min()), float(clean_image.max())
    if not (0 <= lo <= hi <= 255 and 0 <= image.min() and image.max() <= 255):
        raise ValueError("Expected finite image values in [0, 255]")
    # Float channels preserve fractional intensities after contrast compression.
    channels = [
        np.asarray(Image.fromarray(channel.astype(np.float32)).resize(
            MODEL_SIZE[::-1], Image.Resampling.BILINEAR
        ))
        for channel in image.transpose(2, 0, 1)
    ]
    result = np.stack(channels)
    result -= lo
    result /= max(hi - lo, 1e-8)
    return np.clip(result, 0, 1, out=result)
