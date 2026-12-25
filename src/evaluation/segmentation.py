"""Per-image segmentation metrics in original ETIS pixel coordinates."""

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def _binary(mask):
    mask = np.asarray(mask)
    if mask.ndim != 2 or not mask.size:
        raise ValueError("Expected a non-empty H x W array")
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError("Expected binary labels (0 or 1)")
    return mask.astype(bool, copy=False)


def _hd95(pred, target):
    # Default 2D erosion uses four neighbours and treats outside as background.
    a = pred ^ binary_erosion(pred)
    b = target ^ binary_erosion(target)
    ab = distance_transform_edt(~b)[a]
    ba = distance_transform_edt(~a)[b]
    return float(np.percentile(np.concatenate((ab, ba)), 95))


def segmentation_metrics(pred_mask, gt_mask) -> dict[str, float]:
    """Return Dice, IoU and symmetric surface HD95 (NaN for one empty mask)."""
    pred, target = _binary(pred_mask), _binary(gt_mask)
    if pred.shape != target.shape:
        raise ValueError(f"Mask shape mismatch: {pred.shape} vs {target.shape}")

    p, t = np.count_nonzero(pred), np.count_nonzero(target)
    if not p and not t:
        return {"dice": 1.0, "iou": 1.0, "hd95": 0.0}
    if not p or not t:
        return {"dice": 0.0, "iou": 0.0, "hd95": float("nan")}

    overlap = np.count_nonzero(pred & target)
    return {
        "dice": 2 * overlap / (p + t),
        "iou": overlap / (p + t - overlap),
        "hd95": _hd95(pred, target),
    }
