"""固定基础框，在 MedSAM 掩膜解码器的图像输入上做 MC Dropout。"""
from __future__ import annotations

import hashlib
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

DROP_RATE = 0.1
NUM_SAMPLES = 10


@torch.inference_mode()
def predict_mc_dropout(
    model: nn.Module,
    image: Image,
    bbox_1024: Box,
    original_size: Sequence[int],
    *,
    sample_id: str,
    seed: int,
    threshold: float = 0.5,
    precision: str = "fp32",
) -> InferenceOutput:
    """一次调用完成单图编码、十次随机解码和原图坐标下的聚合。"""
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("需要非空的 sample_id")
    if precision not in ("fp32", "fp16", "bf16") or threshold != 0.5:
        raise ValueError("精度须为 fp32、fp16 或 bf16，前景阈值固定为 0.5")

    device = next(model.parameters()).device
    key = f"mc_dropout:{seed}:{sample_id}".encode("utf-8")
    sample_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    rng = torch.Generator(device=device).manual_seed(sample_seed)

    def autocast():
        if precision == "fp32":
            return nullcontext()
        dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        return torch.autocast(device_type=device.type, dtype=dtype)

    with autocast():
        embedding = encode_image(model, image)

    probabilities = []
    keep = 1.0 - DROP_RATE
    for _ in range(NUM_SAMPLES):
        # 逐元素倒置 Dropout，使用独立生成器，保留原始特征供下次采样。
        mask = torch.empty_like(embedding).bernoulli_(keep, generator=rng)
        dropped = embedding * mask / keep
        with autocast():
            logits = decode_logits(model, dropped, bbox_1024)
        probabilities.append(foreground_probability(logits, original_size))

    variance, mean = torch.var_mean(torch.stack(probabilities), dim=0, unbiased=False)
    if not (variance > 0).any():
        raise RuntimeError(f"{sample_id} 的十次前景概率图未检测到采样差异")
    return make_output(mean, variance, threshold)


class MCDropout:
    """从总配置加载一次 seed42 权重，供逐图计时调用。"""

    def __init__(self, experiment_path="configs/experiment.yaml", method_path=None):
        experiment_path = Path(experiment_path).resolve()
        root = experiment_path.parent.parent
        if method_path is None:
            method_path = experiment_path.with_name("mc_dropout.yaml")
        cfg = yaml.safe_load(experiment_path.read_text(encoding="utf-8-sig"))
        method = yaml.safe_load(Path(method_path).read_text(encoding="utf-8-sig"))
        if method != {
            "method_id": "mc_dropout",
            "dropout_location": "mask_decoder.image_embeddings",
            "dropout_rate": DROP_RATE,
            "num_samples": NUM_SAMPLES,
            "reuse_image_embedding": True,
            "uncertainty": "population_variance",
        }:
            raise ValueError(f"方法配置与 README 的 MC Dropout 设置不符，请检查 {method_path}")

        self.method_id = method["method_id"]
        settings = cfg["methods"][self.method_id]
        self.checkpoint_id = settings["checkpoint"]
        if self.checkpoint_id != "seed42":
            raise ValueError("MC Dropout 固定使用 seed42 权重")
        self.checkpoint = (root / cfg["checkpoints"][self.checkpoint_id]).resolve()
        base = settings.get("base_checkpoint")
        self.base_checkpoint = (root / base).resolve() if base else None
        self.seed = cfg["seed"]
        self.threshold = float(cfg["prediction"]["threshold"])
        self.device = torch.device(cfg["runtime"]["device"])
        self.precision = cfg["runtime"]["precision"]
        self.model = load_medsam(self.checkpoint, self.device, base_checkpoint=self.base_checkpoint)

    def __call__(
        self, image: Image, bbox_1024: Box, original_size: Sequence[int], *, sample_id: str
    ) -> InferenceOutput:
        return predict_mc_dropout(
            self.model, image, bbox_1024, original_size, sample_id=sample_id,
            seed=self.seed, threshold=self.threshold, precision=self.precision,
        )
