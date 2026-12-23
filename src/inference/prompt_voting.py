"""F · 在模型坐标中抖动真值框，在原图坐标中统计前景票数和二元熵。"""
from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import yaml
from torch import nn

from .common import (
    MODEL_SIZE, Box, Image, InferenceOutput, binary_entropy, decode_logits,
    encode_image, foreground_probability, load_medsam, make_output,
)


@dataclass(frozen=True)
class PromptSettings:
    num_prompts: int = 10
    center_jitter_px: float = 16
    size_jitter_fraction: float = 0.08

    def __post_init__(self):
        if type(self.num_prompts) is not int or self.num_prompts < 1:
            raise ValueError("num_prompts 须为正整数")
        if not 0 <= self.center_jitter_px <= MODEL_SIZE:
            raise ValueError("中心偏移须在 [0,1024] 像素内")
        if not 0 <= self.size_jitter_fraction < 1:
            raise ValueError("宽高扰动比例须在 [0,1) 内")


def sample_prompt_boxes(
    bbox_1024: Box, *, sample_id: str, seed: int, settings: PromptSettings = PromptSettings()
) -> np.ndarray:
    """返回 [M,4] float32 框。同一样本跨图像条件共享提示，独立于执行顺序。"""
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("需要非空的 sample_id")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool):
        raise ValueError("实验种子须为整数")
    if isinstance(bbox_1024, torch.Tensor):
        bbox_1024 = bbox_1024.detach().float().cpu().numpy()
    box = np.asarray(bbox_1024, dtype=np.float64)
    if box.shape not in ((4,), (1, 4), (1, 1, 4)):
        raise ValueError("需要一个 xyxy 基础框")
    lo, hi = box.reshape(2, 2)
    if not ((0 <= lo) & (lo < hi) & (hi <= MODEL_SIZE)).all():
        raise ValueError("基础框须在 [0,1024] 内且宽高为正")

    key = json.dumps([int(seed), sample_id, "prompt_voting"], separators=(",", ":"))
    entropy = int.from_bytes(hashlib.sha256(key.encode()).digest(), "big")
    rng = np.random.Generator(np.random.PCG64(entropy))
    center, half = (lo + hi) / 2, (hi - lo) / 2
    boxes = np.empty((settings.num_prompts, 4), dtype=np.float32)
    pending = np.arange(len(boxes))
    # 贴边小框可能完全移出画面。只重采裁剪后退化的框，避免人为添加固定票。
    for _ in range(128):
        noise = rng.uniform(-1, 1, size=(len(pending), 4))
        c = center + noise[:, :2] * settings.center_jitter_px
        r = half * (1 + noise[:, 2:] * settings.size_jitter_fraction)
        clipped = np.clip(np.concatenate((c - r, c + r), axis=1), 0, MODEL_SIZE)
        boxes[pending] = clipped
        invalid = (boxes[pending, :2] >= boxes[pending, 2:]).any(axis=1)
        pending = pending[invalid]
        if not len(pending):
            return boxes
    raise ValueError("无法采到足够的有效提示框，请检查基础框和扰动参数")


@torch.inference_mode()
def predict_prompt_voting(
    model: nn.Module,
    image: Image,
    bbox_1024: Box,
    original_size: Sequence[int],
    *,
    sample_id: str,
    seed: int,
    threshold: float,
    precision: str = "fp32",
    settings: PromptSettings = PromptSettings(),
) -> InferenceOutput:
    """一次编码、M 次单框解码。逐次在原图尺寸判前景，累计硬票。"""
    if not 0 <= threshold <= 1 or precision not in ("fp32", "fp16", "bf16"):
        raise ValueError("请检查前景阈值和推理精度")
    boxes = sample_prompt_boxes(bbox_1024, sample_id=sample_id, seed=seed, settings=settings)
    context = nullcontext()
    if precision != "fp32":
        dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        context = torch.autocast(device_type=next(model.parameters()).device.type, dtype=dtype)

    with context:
        embedding = encode_image(model, image)
        votes = torch.zeros(tuple(original_size), dtype=torch.float32, device=embedding.device)
        for box in boxes:
            logits = decode_logits(model, embedding, box)
            prob = foreground_probability(logits, original_size)
            if not torch.isfinite(prob).all():
                raise ValueError(f"{sample_id} 单框概率含非有限值")
            votes.add_(prob >= threshold)
    # 使用同设备张量做除法，避免 CUDA 将 9/10 算成 9 * float32(0.1)。
    total = votes.new_full((), settings.num_prompts)
    fraction = votes / total
    # H(p) = H(1-p)。由较少的一方算熵，让互补票数在 AUROC 中严格并列。
    minority = torch.minimum(votes, total - votes) / total
    return make_output(fraction, binary_entropy(minority), threshold)


class PromptVoting:
    """按 C 的总配置约定初始化一次。每次调用还需传入当前样本 ID。"""

    def __init__(self, experiment_path="configs/experiment.yaml", method_path=None):
        experiment_path = Path(experiment_path).resolve()
        root = experiment_path.parent.parent
        if method_path is None:
            method_path = experiment_path.with_name("prompt_voting.yaml")
        cfg = yaml.safe_load(experiment_path.read_text(encoding="utf-8-sig"))
        method = yaml.safe_load(Path(method_path).read_text(encoding="utf-8-sig"))
        self.method_id = method["method_id"]
        if (self.method_id != "prompt_voting" or method["coordinate_system"] != "xyxy_1024"
                or method["reuse_image_embedding"] is not True):
            raise ValueError("请检查多提示投票的方法名、框坐标系和图像编码复用设置")
        self.settings = PromptSettings(
            method["num_prompts"], method["center_jitter_px"], method["size_jitter_fraction"]
        )
        entry = cfg["methods"][self.method_id]
        self.checkpoint_id = entry["checkpoint"]
        if self.checkpoint_id != "seed42":
            raise ValueError("多提示投票固定使用 seed42 权重")
        self.checkpoint = (root / cfg["checkpoints"][self.checkpoint_id]).resolve()
        base = entry.get("base_checkpoint")
        self.base_checkpoint = (root / base).resolve() if base else None
        self.seed = cfg["seed"]
        self.threshold = float(cfg["prediction"]["threshold"])
        self.device = torch.device(cfg["runtime"]["device"])
        self.precision = cfg["runtime"]["precision"]
        self.model = load_medsam(self.checkpoint, self.device, base_checkpoint=self.base_checkpoint)

    def __call__(
        self, image: Image, bbox_1024: Box, original_size: Sequence[int], *, sample_id: str
    ) -> InferenceOutput:
        return predict_prompt_voting(
            self.model, image, bbox_1024, original_size, sample_id=sample_id, seed=self.seed,
            threshold=self.threshold, precision=self.precision, settings=self.settings,
        )
