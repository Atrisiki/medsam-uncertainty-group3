"""MedSAM ViT-B 单图推理。上游负责 RGB 预处理和 bbox 坐标转换。"""
from __future__ import annotations

import inspect
import operator
from pathlib import Path
from typing import Mapping, Sequence, TypedDict, Union

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

Image = Union[Tensor, np.ndarray]
Box = Union[Tensor, np.ndarray, Sequence[float]]
MODEL_SIZE = 1024


class InferenceOutput(TypedDict):
    """三张 CPU 数组均按原图 [H, W] 对齐。"""
    pred_mask: np.ndarray        # uint8, 0/1
    prob_map: np.ndarray         # float32, 前景概率或前景票数占比
    uncertainty_map: np.ndarray  # float32, 原始熵或总体方差


def _state_dict(path: Union[str, Path]) -> dict:
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"未找到权重文件 {path}")
    # 兼容指导书中较早的 PyTorch 版本。仅加载来源可信的本地权重。
    options = {"weights_only": True} if "weights_only" in inspect.signature(torch.load).parameters else {}
    state = torch.load(path, map_location="cpu", **options)
    if isinstance(state, Mapping):
        for key in ("model", "state_dict", "model_state_dict", "mask_decoder"):
            if isinstance(state.get(key), Mapping):
                state = state[key]
                break
    if not isinstance(state, Mapping) or not state:
        raise ValueError(f"权重内容不是有效的 state_dict，文件为 {path}")
    if all(k.startswith("module.") for k in state):
        state = {k[7:]: v for k, v in state.items()}
    return state


def load_medsam(checkpoint, device, *, base_checkpoint=None) -> nn.Module:
    """严格加载完整权重，或在指定官方底座上严格加载单独导出的解码器。"""
    from segment_anything import sam_model_registry

    state = _state_dict(checkpoint)
    model = sam_model_registry["vit_b"](checkpoint=None)
    if base_checkpoint is None:
        model.load_state_dict(state, strict=True)
    else:
        model.load_state_dict(_state_dict(base_checkpoint), strict=True)
        if all(k.startswith("mask_decoder.") for k in state):
            state = {k[len("mask_decoder."):]: v for k, v in state.items()}
        model.mask_decoder.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def encode_image(model: nn.Module, image: Image) -> Tensor:
    """输入已经由 A 缩放和归一化，直接编码，避免 SAM 再次预处理。"""
    if model.training:
        raise ValueError("推理前需要调用 model.eval()")
    x = torch.as_tensor(image)
    if x.shape == (MODEL_SIZE, MODEL_SIZE, 3):
        x = x.permute(2, 0, 1)
    if x.ndim == 3:
        x = x.unsqueeze(0)
    if x.shape != (1, 3, MODEL_SIZE, MODEL_SIZE) or not x.is_floating_point():
        raise ValueError("需要单张已归一化的 1024×1024 RGB 浮点图像")
    # A 的 prepare_input 只会输出 [0,1]。误传 B 的 [0,255] 浮点图时及早报错。
    lo, hi = torch.aminmax(x)
    if not (lo >= 0 and hi <= 1):
        raise ValueError("输入须为 [0,1] 内的有限数，请先调用 A 的 prepare_input")
    return model.image_encoder(x.to(next(model.parameters())).contiguous())


@torch.inference_mode()
def decode_logits(model: nn.Module, embedding: Tensor, bbox_1024: Box) -> Tensor:
    """一个图像特征和一个模型坐标 xyxy 框，返回 [1,1,h,w] mask logits。"""
    box = torch.as_tensor(bbox_1024, dtype=torch.float32, device=embedding.device)
    if box.shape not in ((4,), (1, 4), (1, 1, 4)):
        raise ValueError("每次解码只接受一个 xyxy 框")
    box = box.reshape(1, 4)
    if not ((box[:, :2] >= 0) & (box[:, :2] < box[:, 2:]) & (box[:, 2:] <= MODEL_SIZE)).all():
        raise ValueError("bbox_1024 须在 [0,1024] 内并且宽高为正")
    sparse, dense = model.prompt_encoder(points=None, boxes=box, masks=None)
    logits, _ = model.mask_decoder(
        image_embeddings=embedding,
        image_pe=model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=False,
    )
    return logits


def restore_logits(logits: Tensor, original_size: Sequence[int]) -> Tensor:
    """只对 logit 插值。保留 H 或 W 为 1 的空间维度。"""
    h, w = map(operator.index, original_size)
    if h <= 0 or w <= 0 or logits.ndim != 4 or logits.shape[:2] != (1, 1):
        raise ValueError("需要正整数 (H,W) 和形状 [1,1,h,w] 的单掩膜 logit")
    return F.interpolate(logits.float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0]


def foreground_probability(logits: Tensor, original_size: Sequence[int]) -> Tensor:
    """每次采样先恢复原图分辨率，再将 logit 转为前景概率。"""
    return torch.sigmoid(restore_logits(logits, original_size))


def binary_entropy(prob: Tensor) -> Tensor:
    """自然对数二元熵，xlogy 按 0*ln(0)=0 处理端点。"""
    p = prob.float()
    q = 1.0 - p
    return -(torch.xlogy(p, p) + torch.xlogy(q, q))


def make_output(prob: Tensor, uncertainty: Tensor, threshold: float) -> InferenceOutput:
    """四种方法在原图坐标聚合完毕后统一调用，保留未归一化的不确定性。"""
    if not 0 <= threshold <= 1:
        raise ValueError("前景阈值须在 [0,1] 内")
    if prob.ndim != 2 or prob.shape != uncertainty.shape or prob.numel() == 0:
        raise ValueError("概率图和不确定性图须同为原图大小的非空二维数组")
    p = prob.detach().float().cpu().numpy()
    u = uncertainty.detach().float().cpu().numpy()
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("前景概率必须是 [0,1] 内的有限数")
    if not np.isfinite(u).all() or u.min() < 0:
        raise ValueError("不确定性必须是非负有限数")
    return InferenceOutput(
        pred_mask=(p >= threshold).astype(np.uint8),
        prob_map=p,
        uncertainty_map=u,
    )
