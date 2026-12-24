"""E · 三个固定的 MedSAM ViT-B 成员，逐个前向，再按原图像素聚合。"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Sequence

import torch
import yaml
from torch import nn

from .common import (
    Box, Image, InferenceOutput, decode_logits, encode_image,
    foreground_probability, load_medsam, make_output,
)


@torch.inference_mode()
def member_probabilities(
    models: Sequence[nn.Module], image: Image, bbox_1024: Box,
    original_size: Sequence[int], *, precision: str = "fp32",
) -> torch.Tensor:
    """返回 [3,H,W] 的 float32 概率，供预测和联调检查共用。"""
    if len(models) != 3 or len({id(model) for model in models}) != 3:
        raise ValueError("集成需要三个独立模型")
    if precision not in ("fp32", "fp16", "bf16"):
        raise ValueError("precision 必须为 fp32、fp16 或 bf16")
    maps = []
    for model in models:
        context = nullcontext()
        if precision != "fp32":
            dtype = torch.float16 if precision == "fp16" else torch.bfloat16
            context = torch.autocast(next(model.parameters()).device.type, dtype=dtype)
        with context:
            embedding = encode_image(model, image)
            logits = decode_logits(model, embedding, bbox_1024)
        maps.append(foreground_probability(logits, original_size))
    return torch.stack(maps)


@torch.inference_mode()
def predict_sam_ensemble(
    models: Sequence[nn.Module], image: Image, bbox_1024: Box,
    original_size: Sequence[int], *, threshold: float, precision: str = "fp32",
) -> InferenceOutput:
    maps = member_probabilities(models, image, bbox_1024, original_size, precision=precision)
    variance, mean = torch.var_mean(maps, dim=0, unbiased=False)
    return make_output(mean, variance, threshold)


class SAMEnsemble:
    """与 C 的 LogitEntropy 一样，在构造时加载，逐图调用时不迁移模型。"""

    def __init__(self, experiment_path="configs/experiment.yaml", method_path=None):
        path = Path(experiment_path).resolve()
        root = path.parent.parent
        method_path = Path(method_path) if method_path else path.with_name("sam_ensemble.yaml")
        cfg = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        method = yaml.safe_load(method_path.read_text(encoding="utf-8-sig"))
        if method != {
            "method_id": "sam_ensemble",
            "members": ["seed42", "seed43", "seed44"],
            "loading": "all_resident",
            "reuse_image_embedding": False,
            "aggregation": "mean_probability",
            "uncertainty": "population_variance",
        }:
            raise ValueError(f"成员顺序或集成设置不符合 E 的实验约定，请检查 {method_path}")
        self.method_id = method["method_id"]
        self.checkpoint_ids = method["members"]
        self.checkpoints = [
            (root / Path(cfg["checkpoints"][key]).expanduser()).resolve()
            for key in self.checkpoint_ids
        ]
        if len(set(self.checkpoints)) != 3:
            raise ValueError("三个成员不能指向同一个权重文件")
        self.threshold = float(cfg["prediction"]["threshold"])
        self.device = torch.device(cfg["runtime"]["device"])
        self.precision = cfg["runtime"]["precision"]
        if not 0 <= self.threshold <= 1 or self.precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("请检查总配置中的阈值和推理精度")
        self.models = [load_medsam(p, self.device) for p in self.checkpoints]

    def __call__(self, image: Image, bbox_1024: Box, original_size: Sequence[int]) -> InferenceOutput:
        return predict_sam_ensemble(
            self.models, image, bbox_1024, original_size,
            threshold=self.threshold, precision=self.precision,
        )


def check_members(runner, data_root, manifest):
    """只做联调，不用测试图选择权重。每一对成员至少在一张图上有差异。"""
    from itertools import combinations

    from ..data.dataset import ETISDataset
    from ..data.preprocess import mask_bbox, prepare_input, scale_bbox

    differences = {pair: 0.0 for pair in combinations(range(3), 2)}
    for sample in ETISDataset(data_root, manifest):
        box = scale_bbox(mask_bbox(sample.mask), sample.original_size)
        maps = member_probabilities(
            runner.models, prepare_input(sample.image), box, sample.original_size,
            precision=runner.precision,
        )
        if maps.shape != (3, *sample.original_size) or not torch.isfinite(maps).all():
            raise ValueError(f"{sample.sample_id} 概率图尺寸或数值异常")
        for i, j in differences:
            delta = (maps[i] - maps[j]).abs().max().item()
            differences[i, j] = max(differences[i, j], delta)
            print(sample.sample_id, runner.checkpoint_ids[i], runner.checkpoint_ids[j], delta)
    if min(differences.values()) == 0:
        raise ValueError("存在全程输出相同的成员，请核对权重、加载顺序和训练记录")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="核对三个成员的最大逐像素概率差")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest", default="configs/splits/smoke.csv")
    args = parser.parse_args()
    check_members(SAMEnsemble(args.config), args.data_root, args.manifest)
