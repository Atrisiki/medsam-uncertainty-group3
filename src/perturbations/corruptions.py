"""Online image perturbations in original ETIS coordinates, before prepare_input."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import gaussian_filter

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "perturbations.yaml"


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    """Load once per experiment and pass the result to apply_perturbation."""
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def _sample_rng(seed: int, sample_id: str, condition: str, severity: str) -> np.random.Generator:
    """Use a stable sample key independent of call order and the model's RNG."""
    if not isinstance(seed, (int, np.integer)):
        raise ValueError("Expected an integer experiment seed")
    key = json.dumps(
        [int(seed), sample_id, condition, severity], ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    entropy = int.from_bytes(hashlib.sha256(key).digest(), "big")
    return np.random.Generator(np.random.PCG64(entropy))


def _add_gaussian_artifact(
    image: np.ndarray, params: dict, rng: np.random.Generator
) -> np.ndarray:
    """Add a bright Gaussian spot to a private float copy, returning its support."""
    sigma = params["sigma"]
    amplitude = params["amplitude"]
    radius = sigma * params["radius_sigma"]
    if not all(np.isfinite(v) and v > 0 for v in (sigma, amplitude, radius)):
        raise ValueError("Artifact sigma, amplitude and radius must be finite and positive")

    h, w = image.shape[:2]
    # Keep the entire disk inside the frame where possible, even on narrow images.
    mx, my = min(int(radius), (w - 1) // 2), min(int(radius), (h - 1) // 2)
    cx, cy = rng.integers(mx, w - mx), rng.integers(my, h - my)
    y, x = np.ogrid[:h, :w]
    distance_sq = (x - cx) ** 2 + (y - cy) ** 2
    inside = distance_sq <= radius ** 2
    delta = amplitude * np.exp(-distance_sq[inside] / (2 * sigma ** 2))
    image[inside] += delta[:, None] if image.ndim == 3 else delta
    return inside.astype(np.uint8)


def apply_perturbation(
    image: np.ndarray,
    sample_id: str,
    condition: str,
    severity: str = "medium",
    seed: int | None = None,
    *,
    config: dict | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (float32 variant, uint8 artifact mask or None) without changing image.

    Input is an H x W grayscale or H x W x 3 RGB image in [0, 255].
    Use the same experiment seed for every method. Pass the original RGB image
    first and the returned variant second to module A's prepare_input.
    """
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3) or not image.size:
        raise ValueError("Expected a nonempty H x W or H x W x 3 image")
    if image.dtype.kind not in "uif" or not (0 <= image.min() and image.max() <= 255):
        raise ValueError("Expected finite image values in [0, 255]")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("Expected a nonempty sample_id")

    cfg = load_config() if config is None else config
    if condition not in cfg["conditions"]:
        raise ValueError(f"Unknown condition: {condition!r}")
    if severity not in cfg["enabled_severities"]:
        raise ValueError(f"Severity is not enabled: {severity!r}")
    out = image.astype(np.float32, copy=True)
    if condition == "clean":
        return out, None

    params = cfg["conditions"][condition].get(severity)
    if params is None:
        raise ValueError(f"Missing parameters for {condition}/{severity}")
    mask = None
    if condition == "gaussian_artifact":
        if seed is None:
            seed = cfg["seed"]
        rng = _sample_rng(seed, sample_id, condition, severity)
        mask = _add_gaussian_artifact(out, params, rng)
    elif condition == "contrast":
        factor, offset = params["factor"], params["offset"]
        if not (0 <= factor <= 1 and np.isfinite(offset)):
            raise ValueError("Expected contrast factor in [0, 1] and a finite offset")
        out *= factor
        out += offset
    elif condition == "gaussian_blur":
        sigma, size = params["sigma"], params["kernel_size"]
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("Expected a finite positive blur sigma")
        if type(size) is not int or size <= 0 or size % 2 == 0:
            raise ValueError("Expected a positive odd kernel_size")
        # Explicit radius fixes the kernel width. Never blur across RGB channels.
        out = gaussian_filter(out, sigma, radius=size // 2, axes=(0, 1), mode="reflect")
    else:
        raise ValueError(f"Unsupported condition: {condition!r}")
    return np.clip(out, 0, 255, out=out), mask
