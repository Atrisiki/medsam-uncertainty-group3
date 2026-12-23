"""固定 seed42 的单次前向 Logit 熵基线。"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Sequence

import torch
import yaml
from torch import nn

from .common import (
    Box, Image, InferenceOutput, binary_entropy, decode_logits, encode_image,
    foreground_probability, load_medsam, make_output,
)


@torch.inference_mode()
def predict_logit_entropy(
    model: nn.Module,
    image: Image,
    bbox_1024: Box,
    original_size: Sequence[int],
    *,
    threshold: float,
    precision: str = "fp32",
) -> InferenceOutput:
    """每张图只做一次编码和一次解码。混合精度仅覆盖模型前向。"""
    if precision not in ("fp32", "fp16", "bf16"):
        raise ValueError("precision 必须为 fp32、fp16 或 bf16")
    context = nullcontext()
    if precision != "fp32":
        device_type = next(model.parameters()).device.type
        dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        context = torch.autocast(device_type=device_type, dtype=dtype)
    with context:
        embedding = encode_image(model, image)
        logits = decode_logits(model, embedding, bbox_1024)
    prob = foreground_probability(logits, original_size)
    return make_output(prob, binary_entropy(prob), threshold)


class LogitEntropy:
    """按总配置加载一次，供统一跑批入口逐图调用。"""

    def __init__(self, experiment_path="configs/experiment.yaml", method_path=None):
        experiment_path = Path(experiment_path).resolve()
        root = experiment_path.parent.parent
        if method_path is None:
            method_path = experiment_path.with_name("logit_entropy.yaml")
        cfg = yaml.safe_load(experiment_path.read_text(encoding="utf-8-sig"))
        method = yaml.safe_load(Path(method_path).read_text(encoding="utf-8-sig"))
        # 对固定基线有实质影响的设置逐一校验，避免记录与执行不一致。
        expected = {
            "method_id": "logit_entropy",
            "num_forward_passes": 1,
            "prompt": "base_bbox",
            "activation": "sigmoid",
            "uncertainty": "binary_entropy",
            "log_base": "e",
        }
        if method != expected:
            raise ValueError(f"方法配置与单次前向自然对数熵基线不符，请检查 {method_path}")

        self.method_id = method["method_id"]
        self.checkpoint_id = cfg["methods"][self.method_id]["checkpoint"]
        if self.checkpoint_id != "seed42":
            raise ValueError("Logit 熵基线固定使用 seed42")
        self.checkpoint = (root / cfg["checkpoints"][self.checkpoint_id]).resolve()
        self.threshold = float(cfg["prediction"]["threshold"])
        self.device = torch.device(cfg["runtime"]["device"])
        self.precision = cfg["runtime"]["precision"]
        if not 0 <= self.threshold <= 1 or self.precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("请检查总配置中的前景阈值及推理精度")
        base = cfg["methods"][self.method_id].get("base_checkpoint")
        self.base_checkpoint = (root / base).resolve() if base else None
        self.model = load_medsam(self.checkpoint, self.device, base_checkpoint=self.base_checkpoint)

    def __call__(self, image: Image, bbox_1024: Box, original_size: Sequence[int]) -> InferenceOutput:
        return predict_logit_entropy(
            self.model, image, bbox_1024, original_size,
            threshold=self.threshold, precision=self.precision,
        )


def run_smoke(predict, *, data_root=None, output_dir=None):
    """以 A 的 smoke.csv 和 B 的中档配置检查单图接口，按需保存预测。"""
    import numpy as np
    from ..data.dataset import DEFAULT_ROOT, ETISDataset
    from ..data.preprocess import mask_bbox, prepare_input, scale_bbox
    from ..perturbations.corruptions import apply_perturbation, load_config

    root = Path(__file__).resolve().parents[2]
    samples = ETISDataset(data_root or DEFAULT_ROOT, root / "configs/splits/smoke.csv")
    cfg = load_config()
    for sample in samples:
        size = sample.original_size
        bbox = scale_bbox(mask_bbox(sample.mask), size)
        for condition in cfg["conditions"]:
            variant, region = apply_perturbation(
                sample.image, sample.sample_id, condition, severity="medium", config=cfg
            )
            image = prepare_input(sample.image, variant)
            result = predict(image, bbox, size)
            if any(v.shape != size for v in result.values()):
                raise ValueError(f"{sample.sample_id}/{condition} 的输出与原图未对齐")
            if output_dir is not None:
                dest = Path(output_dir) / sample.sample_id / condition
                dest.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(dest / "prediction.npz", **result)
                if region is not None:
                    np.save(dest / "artifact_mask.npy", region)
            print(sample.sample_id, condition, size, "OK", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="用 A、B 的联调样本检查 Logit 熵基线")
    parser.add_argument("--config", default="configs/experiment.yaml", help="总配置路径")
    parser.add_argument("--data-root", help="ETIS 根目录，默认使用 A 的本地目录")
    parser.add_argument("--output-dir", help="可选的预测保存目录，默认只检查")
    args = parser.parse_args()
    run_smoke(LogitEntropy(args.config), data_root=args.data_root, output_dir=args.output_dir)
