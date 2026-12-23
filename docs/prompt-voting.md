# F · 多提示投票熵

方法 ID 为 `prompt_voting`，正式评测固定用 E 的 `seed42` 权重。F 衡量同一张图中，框位置和大小轻微变化时，各像素的分割结论有多一致。全票只说明对这组提示的预测一致，也可能全票预测错误。

## 框坐标与复现

A 从干净图的二值真值生成紧致外接框，采用左闭右开、上闭下开的 `[x0,y0,x1,y1]`。本实验属于**真值框提示下的评测**。设原图高宽为 `(H,W)`，横坐标乘 `1024/W`，纵坐标乘 `1024/H`，保留小数。F 接收已转换的 `bbox_1024`，有效边界为 0 到 1024。

每次从基础框独立生成 10 个提示框。每个框的中心横、纵偏移分别从 ±16 像素内均匀采样，宽、高分别乘以独立均匀采样的 0.92 到 1.08 倍系数。把四条边裁剪到有效范围后，检查 float32 坐标满足 `x0 < x1` 和 `y0 < y1`。若贴边小框完全移出画面，仅重采退化的框，最多尝试 128 轮。基础框不额外投票。

随机种子由 `[实验种子, sample_id, "prompt_voting"]` 的紧凑 JSON 字节串经 SHA-256 派生，使用独立的 NumPy PCG64 生成器。样本顺序不会改变结果。同一样本在干净、高斯伪影、对比度衰减和模糊条件下复用相同的 10 个框，避免比较图像扰动时混入不同的提示扰动。

例如高 600、宽 800 的原图框 `[100,75,700,525]` 转换为 `[128,128,896,896]`。以下调用的前两个框四舍五入到两位小数后为 `[149.85,122.61,874.89,921.07]` 和 `[113.91,117.95,916.61,876.97]`。

```python
from src.inference.prompt_voting import sample_prompt_boxes

boxes = sample_prompt_boxes([128, 128, 896, 896], sample_id="demo", seed=42)
print(boxes[:2].round(2))
```

## 投票与输出

对每个样本的每种图像条件单独编码一次，复用图像特征执行 10 次单框解码。每次先对 mask logit 做双线性插值恢复原图尺寸，再做 sigmoid。单框判定和最终判定读取总配置中的同一个阈值 `t`，统一实验取 0.5。

```text
v = sum(1[sigmoid(resize(logit_i)) >= t] for i in 1..M)
p = v / M
pred_mask = 1[p >= t]
H(p) = -p ln(p) - (1-p) ln(1-p)
```

按 C 的公共接口返回三张 CPU NumPy 数组，形状均为原图 `[H,W]`。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `pred_mask` | uint8 | 背景为 0，前景为 1。10 票中 5 票平局计前景。 |
| `prob_map` | float32 | 前景票数占比，取值为 0、0.1、…、1。SegECE 应注明置信度源自投票比例。 |
| `uncertainty_map` | float32 | 自然对数二元熵。0 票或 10 票时为 0，5 票时为 ln(2)。 |

约定 `0 ln(0) = 0`。利用熵的对称性，按 `min(v, M-v) / M` 计算同一个熵值，使 1 票和 9 票等互补情形在像素 AUROC 排序中严格并列。输出保留原始熵，热力图和区域统计再除以 ln(2)。

## 接入统一推理

需要 C 的 `src/inference/common.py`。单元测试只需要 PyTorch、NumPy、PyYAML。加载 ViT-B 还需匹配的 torchvision 和 segment-anything。使用 A、B 的数据与扰动模块时还需 Pillow ≥9.1、SciPy ≥1.11。

以下为与 C 对齐的 `configs/experiment.yaml` 字段建议，顶层 `seed` 指实验种子。待 I 合入正式配置时核对字段名。相对权重路径从项目根目录解析。若 E 仅导出掩膜解码器，在 `methods.prompt_voting` 下增加指向官方底座的 `base_checkpoint`。

```yaml
seed: 42
checkpoints:
  seed42: ../checkpoints/medsam_etis_seed42.pth
methods:
  prompt_voting:
    checkpoint: seed42
prediction:
  threshold: 0.5
runtime:
  device: cuda:0
  precision: fp32
```

初始化在计时之外完成。每次调用传入 A 的预处理图像、模型坐标框、原图高宽，并额外传入 `sample_id`。G 的计时应覆盖整个调用，包括采样、编码、10 次解码、还原尺寸、投票和输出。

```python
from src.inference.prompt_voting import PromptVoting

runner = PromptVoting("configs/experiment.yaml")
out = runner(image, bbox_1024, original_size, sample_id=sample_id)
```

如果 I 已加载模型，可直接调用 `predict_prompt_voting(model, image, bbox_1024, original_size, sample_id=sample_id, seed=seed, threshold=threshold, precision=precision)`。模型需设为 `eval()`，函数默认采样参数与本分支 YAML 一致。

## 本地检查

在 F 分支根目录执行。若尚未合入 C，以下命令把依赖解到临时目录，保持 F 的提交独立。已合入 C 时可直接运行最后一行。

```bash
deps=$(mktemp -d)
git archive origin/exp/c-logit-baseline src/inference/common.py | tar -xf - -C "$deps"
export PYTHONPATH="$deps${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -s tests -p test_prompt_voting.py -v
```

在包含 A、B、C、F 的联调目录中，先执行 `python scripts/download_data.py` 校验数据，然后运行以下示例。代码默认使用随机初始化的 ViT-B，仅检查接口。获得正式配置和权重后，将模型初始化和 `predict_prompt_voting` 调用替换为上节的 `PromptVoting` 实例及其调用，并让 B 同步使用 `runner.seed`。

```python
import numpy as np
import torch
from segment_anything import sam_model_registry
from src.data.dataset import ETISDataset
from src.data.preprocess import mask_bbox, prepare_input, scale_bbox
from src.perturbations.corruptions import apply_perturbation, load_config
from src.inference.prompt_voting import predict_prompt_voting

torch.manual_seed(123)
device = "cuda:0" if torch.cuda.is_available() else "cpu"
model = sam_model_registry["vit_b"](checkpoint=None).to(device).eval()
cfg = load_config()
for sample in ETISDataset(manifest="configs/splits/smoke.csv"):
    size, sid = sample.original_size, sample.sample_id
    box = scale_bbox(mask_bbox(sample.mask), size)
    for condition in cfg["conditions"]:
        variant, _ = apply_perturbation(sample.image, sid, condition, seed=42, config=cfg)
        image = prepare_input(sample.image, variant)
        out = predict_prompt_voting(model, image, box, size, sample_id=sid, seed=42, threshold=0.5)
        p, u = out["prob_map"], out["uncertainty_map"]
        assert all(v.shape == size for v in out.values())
        np.testing.assert_allclose(10 * p, np.rint(10 * p), atol=1e-6)
        np.testing.assert_array_equal(out["pred_mask"], p >= 0.5)
        assert np.isfinite(u).all() and 0 <= u.min() <= u.max() <= np.log(2) + 1e-6
        assert (u[(p == 0) | (p == 1)] == 0).all()
        print(sid, condition, "OK")
```

## 本地验证记录

- 上游版本为 A `29c486b`、B `daf3bd1`、C `6180085`。环境为 Python 3.10.12、PyTorch 2.8.0+cu128、torchvision 0.23.0、segment-anything 1.0、NumPy 2.2.6，使用 NVIDIA RTX 6000D 和 fp32。
- 8 项 CPU 单元测试通过，覆盖可复现性、边界框、逐票阈值、平票、互补票数、全票零熵、插值顺序、非有限值和总配置接入。
- ETIS 校验通过 196 对图像与掩膜。仅对 `smoke.csv` 中的 `etis-049`、`etis-147`、`etis-022` 做四条件联调，12/12 通过。共 12 次编码、120 次解码。逐像素复核前景票数占比、最终掩膜和熵，三张输出均为 966×1225。
- 测试使用初始化种子 123 的随机 ViT-B，提示采样种子为 42。尚未使用 E 的微调权重和 I 的正式配置，以上检查不用于报告分割性能或正式推理开销。
