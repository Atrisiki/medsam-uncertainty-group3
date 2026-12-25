"""Exercise G with the A–F modules, real ETIS inputs and one CUDA method per process."""

import argparse
import json
import math
from functools import partial
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from src.data.dataset import ETISDataset
from src.data.preprocess import mask_bbox, prepare_input, scale_bbox
from src.evaluation.benchmark import benchmark_inference, warmup
from src.evaluation.segmentation import segmentation_metrics
from src.inference.logit_entropy import LogitEntropy
from src.inference.mc_dropout import MCDropout
from src.inference.prompt_voting import PromptVoting
from src.inference.sam_ensemble import SAMEnsemble
from src.perturbations.corruptions import apply_perturbation, load_config

METHODS = {
    "logit_entropy": LogitEntropy,
    "mc_dropout": MCDropout,
    "sam_ensemble": SAMEnsemble,
    "prompt_voting": PromptVoting,
}


def boundary(mask):
    # Independent check of erosion and distance transforms on the ETIS predictions.
    padded = np.pad(mask.astype(bool), 1)
    interior = (padded[:-2, 1:-1] & padded[2:, 1:-1]
                & padded[1:-1, :-2] & padded[1:-1, 2:])
    return np.argwhere(mask.astype(bool) & ~interior)


def check_output(output, gt):
    for key in ("pred_mask", "prob_map", "uncertainty_map"):
        if output[key].shape != gt.shape or not np.isfinite(output[key]).all():
            raise ValueError(f"Invalid original-resolution output: {key}")
    pred = output["pred_mask"]
    np.testing.assert_array_equal(pred, output["prob_map"] >= 0.5)
    scores = segmentation_metrics(pred, gt)
    if pred.any() and gt.any():
        a, b = boundary(pred), boundary(gt)
        distances = np.concatenate([cKDTree(a).query(b)[0], cKDTree(b).query(a)[0]])
        np.testing.assert_allclose(scores["hd95"], np.percentile(distances, 95))
        tp = np.count_nonzero(pred & gt)
        errors = np.count_nonzero(pred != gt)
        np.testing.assert_allclose(scores["iou"], tp / (tp + errors))
        np.testing.assert_allclose(scores["dice"], 2 * tp / (2 * tp + errors))
    if math.isnan(scores["hd95"]):
        scores["hd95"] = None
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    manifest = args.config.parent / "splits/smoke.csv"
    samples = ETISDataset(args.data_root, manifest)
    cfg = load_config(args.config.parent / "perturbations.yaml")
    if not len(samples) or set(cfg["conditions"]) != {
        "clean", "gaussian_artifact", "contrast", "gaussian_blur"
    }:
        raise ValueError("Expected smoke samples and all four conditions")

    device = torch.device("cuda:0")
    runner, loading = benchmark_inference(partial(METHODS[args.method], args.config), device=device)
    if runner.device != device or runner.threshold != 0.5:
        raise ValueError("Expected cuda:0 and threshold 0.5")
    print(json.dumps(dict(method=args.method, loading=loading, precision=runner.precision,
                          gpu=torch.cuda.get_device_name(device))), flush=True)

    warmed = False
    for sample in samples:
        size = sample.original_size
        bbox = scale_bbox(mask_bbox(sample.mask), size)
        extra = {}
        if args.method in ("mc_dropout", "prompt_voting"):
            extra["sample_id"] = sample.sample_id
        for condition in cfg["conditions"]:
            variant, _ = apply_perturbation(sample.image, sample.sample_id, condition,
                                            severity="medium", config=cfg)
            image = prepare_input(sample.image, variant)
            if condition == "contrast" and image.std() >= prepare_input(sample.image).std():
                raise ValueError("Contrast attenuation lost during preprocessing")
            infer = partial(runner, image, bbox, size, **extra)
            if not warmed:
                warmup(infer, device=device, runs=5)
                warmed = True
            output, compute = benchmark_inference(infer, device=device)
            if not all(math.isfinite(v) and v > 0 for v in compute.values()):
                raise ValueError(f"Invalid CUDA measurements: {compute}")
            scores = check_output(output, sample.mask)
            print(json.dumps(dict(method=args.method, sample_id=sample.sample_id,
                                  condition=condition, **scores, **compute), allow_nan=False),
                  flush=True)


if __name__ == "__main__":
    main()
