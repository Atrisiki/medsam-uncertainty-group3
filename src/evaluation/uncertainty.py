"""Image-wise calibration, error detection and risk maps for binary MedSAM outputs."""

from collections import defaultdict
from math import isfinite, isnan, log, nan
from pathlib import Path

import numpy as np

_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "metrics.yaml"
_DIVISORS = {
    "logit_entropy": "ln2",
    "mc_dropout": 0.25,
    "sam_ensemble": 0.25,
    "prompt_voting": "ln2",
}
_GROUP_BY = ("method", "condition", "severity")


def load_metrics_config(path=_CONFIG):
    """Load once in the runner. Reject unsupported changes to the shared protocol."""
    import yaml

    with Path(path).open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict):
        raise ValueError("metrics.yaml must contain a mapping")
    if cfg.get("pixel_scope") != "all_original_pixels":
        raise ValueError("Only full-resolution, all-pixel evaluation is supported")
    expected = {
        "segece": dict(
            confidence="predicted_class",
            n_bins=10,
            binning="equal_width_left_closed_last_inclusive",
            weight="pixel_fraction",
        ),
        "pixel_auroc": dict(
            positive="prediction_error",
            score="raw_uncertainty",
            higher_is_riskier=True,
            tie_credit=0.5,
            single_class="nan_with_reason",
        ),
        "normalization": dict(range=[0.0, 1.0], divisors=_DIVISORS),
        "aggregation": dict(
            unit="image",
            group_by=list(_GROUP_BY),
            reduction="mean_valid_per_metric",
            report_counts=["total", "valid", "missing"],
            all_missing="nan",
        ),
    }
    for section, settings in expected.items():
        if cfg.get(section) != settings:
            raise ValueError(f"{section}: incompatible settings, see docs/metrics.md")
    return cfg


def _array(value, name):
    """Accept NumPy arrays and detached CPU/GPU tensors without importing torch."""
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if str(value.dtype) == "torch.bfloat16":
            value = value.float()
        value = value.numpy()
    a = np.asarray(value)
    if a.ndim != 2 or not a.size or a.dtype.kind not in "buif":
        raise ValueError(f"{name} must be a non-empty numeric H x W array")
    if a.dtype.kind == "f" and not np.isfinite(a).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return a


def _mask(value, name):
    a = _array(value, name)
    if a.dtype.kind == "b":
        return a
    # Accept also 8-bit masks read from PNG. Reject mixtures of 1 and 255.
    if not (np.all((a == 0) | (a == 1)) or np.all((a == 0) | (a == 255))):
        raise ValueError(f"{name} must use binary labels 0/1 or 0/255")
    return a != 0


def _check_shapes(*arrays):
    if any(a.shape != arrays[0].shape for a in arrays[1:]):
        raise ValueError("All maps and masks must have the same original H x W")


def compute_segece(prob_map, pred_mask, gt_mask, n_bins=10):
    """Expected calibration error of the supplied final class, over all H x W pixels."""
    if (
        isinstance(n_bins, bool)
        or not isinstance(n_bins, (int, np.integer))
        or n_bins < 1
    ):
        raise ValueError("n_bins must be a positive integer")
    p = _array(prob_map, "prob_map")
    pred = _mask(pred_mask, "pred_mask")
    gt = _mask(gt_mask, "gt_mask")
    _check_shapes(p, pred, gt)
    if p.min() < 0 or p.max() > 1:
        raise ValueError("prob_map must contain foreground probabilities in [0, 1]")
    p = p.astype(np.result_type(p.dtype, np.float32), copy=False)
    confidence = np.where(pred, p, 1.0 - p).ravel()
    # Interior boundaries go to the bin on the right. 1.0 stays in the last bin.
    edges = (np.arange(1, n_bins) / n_bins).astype(confidence.dtype)
    bins = np.searchsorted(edges, confidence, side="right")
    correct = np.bincount(bins, weights=(pred == gt).ravel(), minlength=n_bins)
    conf_sum = np.bincount(bins, weights=confidence, minlength=n_bins)
    # n_b * |accuracy_b - mean_confidence_b| = |correct_b - sum_confidence_b|.
    return float(np.abs(correct - conf_sum).sum() / p.size)


def compute_pixel_auroc(uncertainty_map, pred_mask, gt_mask):
    """Return (AUROC, reason). Errors are positive, and equal scores get half credit."""
    scores = _array(uncertainty_map, "uncertainty_map")
    pred = _mask(pred_mask, "pred_mask")
    gt = _mask(gt_mask, "gt_mask")
    _check_shapes(scores, pred, gt)
    error = pred != gt
    n_pos = int(np.count_nonzero(error))
    n_neg = error.size - n_pos
    if n_pos == 0:
        return nan, "no_error_pixels"
    if n_neg == 0:
        return nan, "no_correct_pixels"

    # For each error, count correct pixels scoring below it and equal to it.
    # Binary searches avoid a potentially enormous positive-by-negative matrix.
    negatives = np.sort(scores[~error])
    positives = scores[error]
    left = np.searchsorted(negatives, positives, side="left").sum(dtype=np.float64)
    right = np.searchsorted(negatives, positives, side="right").sum(dtype=np.float64)
    return float((left + right) / (2.0 * n_pos * n_neg)), ""


def _divisor(method, config):
    divisors = _DIVISORS if config is None else config["normalization"]["divisors"]
    if method not in divisors:
        raise ValueError(f"Unknown method {method!r}, expected one of {list(divisors)}")
    value = divisors[method]
    return log(2.0) if value == "ln2" else float(value)


def normalize_uncertainty(uncertainty_map, method, *, config=None):
    """Return a new float32 risk map in [0, 1] for heatmaps and region statistics."""
    scores = _array(uncertainty_map, "uncertainty_map")
    scale = _divisor(method, config)
    risk = scores.astype(np.float32, copy=True)
    risk /= scale
    return np.clip(risk, 0.0, 1.0, out=risk)


def evaluate_uncertainty(
    pred_mask,
    prob_map,
    uncertainty_map,
    gt_mask,
    method,
    *,
    config=None,
    return_risk_map=False,
):
    """Compute one row for the experiment runner. Optional risk_map is not a CSV field."""
    _divisor(method, config)
    n_bins = 10 if config is None else config["segece"]["n_bins"]
    pred = _mask(pred_mask, "pred_mask")
    gt = _mask(gt_mask, "gt_mask")
    ece = compute_segece(prob_map, pred, gt, n_bins)
    auc, reason = compute_pixel_auroc(uncertainty_map, pred, gt)
    result = {
        "segece": ece,
        "pixel_auroc": auc,
        "status": "partial" if reason else "ok",
        "error_reason": reason,
    }
    if return_risk_map:
        result["risk_map"] = normalize_uncertainty(
            uncertainty_map, method, config=config
        )
    return result


def summarize_uncertainty(rows, *, config=None):
    """Summarize a single split of dict or csv.DictReader rows, one row per image/group."""
    keys = _GROUP_BY if config is None else tuple(config["aggregation"]["group_by"])
    groups = defaultdict(list)
    seen = set()
    splits = set()
    for row in rows:
        splits.add(row.get("split"))
        if len(splits) > 1:
            raise ValueError("Summarize each split separately")
        group = tuple(row[k] for k in keys)
        sample = (group, row["sample_id"])
        if sample in seen:
            raise ValueError(f"Duplicate sample in one group: {sample}")
        seen.add(sample)
        groups[group].append(row)

    output = []
    for group, entries in groups.items():
        summary = dict(zip(keys, group))
        summary["n_total"] = len(entries)
        for metric in ("segece", "pixel_auroc"):
            values = []
            for row in entries:
                raw = row.get(metric)
                if raw is None or (isinstance(raw, str) and not raw.strip()):
                    continue
                value = float(raw)
                if isnan(value):
                    continue
                if not isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"Invalid {metric} for {row['sample_id']}: {raw}")
                values.append(value)
            summary[metric + "_mean"] = float(np.mean(values)) if values else nan
            summary[metric + "_n_valid"] = len(values)
            summary[metric + "_n_missing"] = len(entries) - len(values)
        output.append(summary)
    return output
