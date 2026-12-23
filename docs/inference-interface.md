# C · MedSAM 公共推理与 Logit 熵

适用于 ETIS-LaribPolypDB 二值息肉分割。方法 ID 为 `logit_entropy`，正式评测固定使用 seed42 的 MedSAM ViT-B，单张图像配一个基础框。代码只做推理，无训练、权重更新或随机提示采样。

## 接入总配置

在小组项目根目录运行。使用小组统一的 PyTorch（≥1.12）、匹配的 torchvision、NumPy、PyYAML 和提供 `segment_anything.sam_model_registry["vit_b"]` 的 SAM 或 MedSAM 环境。联调时需合入 A、B 的文件并安装 Pillow ≥9.1、SciPy ≥1.11。保存预览图的示例还使用 Matplotlib。

`configs/logit_entropy.yaml` 只描述方法。下面是 **给 I 的总配置字段建议**，尚未拿到实际 `configs/experiment.yaml`。合并时保留总配置中的其他方法和模块，按实际位置修改权重路径。相对路径从项目根目录解析。

```yaml
checkpoints:
  seed42: ../checkpoints/medsam_etis_seed42.pth
methods:
  logit_entropy:
    checkpoint: seed42
prediction:
  threshold: 0.5
runtime:
  device: cuda:0
  precision: fp32
```

- 默认加载完整模型的 state_dict，支持直接保存或包装在 `model`、`state_dict`、`model_state_dict` 中，允许统一的 `module.` 前缀。仅加载可信文件。若 E 只导出了解码器，则在 `methods.logit_entropy` 内额外指定 `base_checkpoint: ../checkpoints/medsam_vit_b.pth`，先加载同一官方底座，再严格覆盖解码器参数。缺失权重或键名不匹配会报错。
- 固定 `batch_size=1`。精度支持 `fp32`、`fp16`、`bf16`，后两者要求设备支持对应自动混合精度。插值、概率和熵用 float32。CPU 接口自检可将总配置改为 `cpu` 和 `fp32`，正式对比要统一设备和精度。
- 若 I 已有不同的总配置字段，可在 `LogitEntropy.__init__` 调整映射，或直接使用下文的函数入口。实际运行时记录 `runner.checkpoint_id`、`runner.checkpoint`、`runner.base_checkpoint`、`runner.threshold`、`runner.device`、`runner.precision` 及两份生效配置。权重标识与文件内容的对应关系需要与 E 的校验值核对。

## 输入与坐标

| 参数 | 类型和形状 | 约定 |
| --- | --- | --- |
| `image` | NumPy 浮点数组或 torch.Tensor，形状为 `[3,1024,1024]`、`[1,3,1024,1024]` 或 `[1024,1024,3]` | A 已缩放、归一化的 RGB 图像。不会再调用 SAM 的像素归一化或补边。 |
| `bbox_1024` | 一个长度为 4 的序列，或形状为 `[4]`、`[1,4]`、`[1,1,4]` 的数组或张量 | 模型输入坐标 `[x0,y0,x1,y1]`，满足 `0 ≤ x0 < x1 ≤ 1024`、`0 ≤ y0 < y1 ≤ 1024`。 |
| `original_size` | 两个正整数 `(H,W)` | 原图高、宽，等于原始二值真值的二维形状。 |

本版为**真值框提示下的分割评测**。A 的 `mask_bbox` 取全部真值前景的最小外接矩形，左闭右开、上闭下开，不加边距，右下边界为最大前景坐标加 1。`scale_bbox` 将横坐标乘 `1024/W`，纵坐标乘 `1024/H`，保留浮点数。C 直接使用转换后的框。例如原图高 600、宽 800，原框 `[100,75,700,525]` 转为 `[128,128,896,896]`。

I 按 `sample_id` 关联样本、真值、基础框、条件、强度和种子。B 先在原图上生成条件图，再由 A 按干净图的参数归一化。干净、高斯伪影、对比度衰减、模糊共享原图尺寸和同一个基础框，每个条件单独编码。C 不读取真值，不生成或保存扰动输入图。

## 单次前向与输出

模型保持 `eval()`，在 `torch.inference_mode()` 下调用一次图像编码器、一次框提示编码器和一次掩膜解码器，设 `multimask_output=False`。使用掩膜 logit，丢弃解码器的 IoU 估计。先用双线性插值（`align_corners=False`）把 logit 恢复至原图，再逐像素计算

```text
p = sigmoid(logit_original)
pred_mask = 1[p >= threshold]
H(p) = -p ln(p) - (1-p) ln(1-p)
```

熵用自然对数，约定 `0 ln(0) = 0`。当 p 为 0 或 1 时熵为 0，p 为 0.5 时熵为 ln(2) 且按正式阈值判前景。高熵表示预测接近两类的分界，无法单凭熵判断预测是否出错。

四种方法返回同一个字典结构 `InferenceOutput`，所有值均为 CPU 上的 NumPy 数组，原图坐标 `[y,x]`，形状严格为 `[H,W]`。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `pred_mask` | uint8 | 0 是背景，1 是息肉。以最终 `prob_map >= threshold` 生成。 |
| `prob_map` | float32 | 范围 [0,1]。C 为单次前景概率，D、E 为各次前景概率均值，F 为前景票数占比。 |
| `uncertainty_map` | float32 | C、F 为原始二元熵，范围 [0,ln(2)]。D、E 为逐像素总体方差，范围 [0,0.25]。 |

H 计算像素 AUROC 时直接使用原始不确定性。SegECE 按预测类别取置信度，前景取 p，背景取 1−p。J 绘图和分区统计时，熵除以 ln(2)，方差除以 0.25，统一色标 [0,1]。原始浮点图保留完整精度。

## 用 A、B 的 3 张样本联调

准备好上述总配置和 E 的微调权重后，在合并目录运行以下命令。第一条命令会下载或核验已有数据。

```bash
python scripts/download_data.py
python -m src.inference.logit_entropy --config configs/experiment.yaml --output-dir results/smoke/logit_entropy
```

入口 `run_smoke` 读取 A 的 `configs/splits/smoke.csv` 和 B 的 `configs/perturbations.yaml`。每个 ID 跑一次 clean、gaussian_artifact、contrast、gaussian_blur，当前扰动档位为 medium，扰动种子为 42。可用 `--data-root` 指定其他 ETIS 目录。省略 `--output-dir` 时仅做检查，指定后生成 `<输出目录>/<样本ID>/<条件>/prediction.npz`，其中包含三个同名字段。高斯伪影另存 `artifact_mask.npy`。不保存输入图。联调目录中的结果不计入正式汇总。

## 单样本示例与 G 的计时接口

从 `smoke.csv` 取一条记录。以下示例中的 `image`、`bbox_1024` 和 `original_size` 对应上表的三个输入，调用者把 A、B 的实际返回值传给它们。初始化放在逐图计时之外。每次 `runner(...)` 覆盖从已预处理输入到三张图生成的全过程。

```python
from pathlib import Path
import numpy as np
from src.data.dataset import ETISDataset
from src.data.preprocess import mask_bbox, prepare_input, scale_bbox
from src.perturbations.corruptions import apply_perturbation
from src.inference.logit_entropy import LogitEntropy

runner = LogitEntropy("configs/experiment.yaml")

def smoke_one(image, bbox_1024, original_size, output_dir):
    result = runner(image, bbox_1024, original_size)
    assert all(v.shape == tuple(original_size) for v in result.values())
    p = result["prob_map"]
    u = result["uncertainty_map"]
    assert np.array_equal(result["pred_mask"], p >= runner.threshold)
    assert np.isfinite(u).all() and 0 <= u.min() <= u.max() <= np.log(2) + 1e-6

    # 仅用于单样本检查，保存及绘图均在计时之外。
    import matplotlib.pyplot as plt
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "prediction.npz", **result)
    plt.imsave(dest / "mask.png", result["pred_mask"], cmap="gray", vmin=0, vmax=1)
    plt.imsave(dest / "entropy.png", u / np.log(2), cmap="inferno", vmin=0, vmax=1)
    return result

sample = ETISDataset(manifest="configs/splits/smoke.csv")[0]
bbox_1024 = scale_bbox(mask_bbox(sample.mask), sample.original_size)
variant, _ = apply_perturbation(sample.image, sample.sample_id, "clean")
image = prepare_input(sample.image, variant)
result = smoke_one(image, bbox_1024, sample.original_size,
                   f"results/smoke/logit_entropy/{sample.sample_id}/clean")
```

接入 G 时预热放在每种方法的循环外，计时只包裹完整推理调用。以下片段使用上例中的变量。

```python
from src.evaluation.benchmark import warmup, benchmark_inference

def infer():
    return runner(image, bbox_1024, sample.original_size)

warmup(infer, device=runner.device)
result, measurements = benchmark_inference(infer, device=runner.device)
```

如果 I 已在外部读取配置和加载模型，可调用 `predict_logit_entropy(model, image, bbox_1024, original_size, threshold=threshold, precision=precision)`。每张图计时应包含整次函数调用。正式结果由 I 按样本和条件建立索引。

## 公共函数的复用方式

从 `src.inference.common` 导入下列函数。D、E、F 在各自的完整方法入口关闭梯度并沿用统一推理精度。

| 函数 | 用法 |
| --- | --- |
| `load_medsam(checkpoint, device, base_checkpoint=None)` | 返回固定权重的 ViT-B。每个成员只加载一次。 |
| `encode_image(model, image)` | 获取单张图像特征。D 在送入解码器前对该特征做独立 Dropout，F 可为不同框复用该特征。 |
| `decode_logits(model, embedding, bbox_1024)` | 返回单框低分辨率 logit，形状 [1,1,h,w]。 |
| `foreground_probability(logits, original_size)` | 先调用 `restore_logits`，再 sigmoid，得到 [H,W] 的 float32 张量。每次采样单独执行。 |
| `binary_entropy(prob)` | 可用于 C 的单次前景概率及 F 的前景票数占比。 |
| `make_output(prob, uncertainty, threshold)` | 将两张原图大小的 torch 张量转为统一三字段输出。D、E 计算方差时用 `unbiased=False`。 |

## 已验证范围

联调使用 A 的 `29c486b`、B 的 `daf3bd1` 和已校验的 ETIS 数据。环境为 CPU、Python 3.10.1、PyTorch 2.10.0、segment-anything 1.0、NumPy 2.2.5、SciPy 1.15.3、Pillow 11.1.0、PyYAML 6.0.3，精度 fp32。

| 样本 | 通过的条件数 | 原图与三张输出尺寸 | 每个条件的前向次数 |
| --- | ---: | --- | ---: |
| etis-049 | 4/4 | 966×1225 | 1 |
| etis-147 | 4/4 | 966×1225 | 1 |
| etis-022 | 4/4 | 966×1225 | 1 |

本次用随机初始化的 ViT-B（仅接口检查，初始化种子 123）验证数据流，逐组核对固定框、输入预处理、输出尺寸与类型、0.5 阈值、自然对数熵及预测文件读回。三张高斯伪影掩膜均包含 6361 个像素，三张对比度衰减图的标准差均为干净输入的约 0.5 倍。另用可控 logit 检查了插值顺序和熵端点。

尚未获得 E 的 seed42 微调权重和 I 的正式总配置。以上记录仅说明接口检查通过，不代表 ETIS 分割性能或正式算力结果。正式推理需按上方命令加载已核验的微调权重重新运行。
