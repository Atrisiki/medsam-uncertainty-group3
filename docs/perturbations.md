# B · 在线扰动与伪影区域标记

模块 B 在原图坐标系下生成输入。每个条件都从同一张干净图开始，四种推理方法共用该条件的图像、真值和基础框。模块 B 不读取真值，也不改变图像的尺寸或几何位置。

## 独立自测

在仓库根目录执行，使用 Python 3.9 或更高版本。自测只用 CPU，无需数据集或模型权重。

```bash
python -m pip install "numpy>=1.24" "scipy>=1.11" "PyYAML>=6"
```

将以下代码保存为仓库根目录下的临时 Python 脚本运行，或直接粘贴到交互式 Python 中。使用默认配置时，预期输出 `OK 6361`。

```python
import numpy as np
from src.perturbations.corruptions import apply_perturbation

image = np.zeros((128, 160, 3), dtype=np.uint8)
image[64, 80, 0] = 255
clean, _ = apply_perturbation(image, "demo", "clean")
spot, mask = apply_perturbation(image, "demo", "gaussian_artifact")
low, _ = apply_perturbation(image, "demo", "contrast")
blur, _ = apply_perturbation(image, "demo", "gaussian_blur")
again, region = apply_perturbation(image, "demo", "gaussian_artifact", seed=42)

assert np.array_equal(clean, image) and not np.shares_memory(clean, image)
assert np.array_equal(spot, again) and np.array_equal(mask, region)
assert mask.shape == image.shape[:2] and mask.sum() == 6361
assert np.array_equal(spot[mask == 0], image[mask == 0])
assert np.array_equal(low, image * 0.5 + 20)
assert np.count_nonzero(blur[:, :, 0]) == 49 and not blur[:, :, 1:].any()
print("OK", mask.sum())
```

## 接口和默认配置

`apply_perturbation(image, sample_id, condition, severity="medium", seed=None, *, config=None)` 返回 `(variant, artifact_mask)`。

- `image` 为数值范围 [0, 255] 的原图，支持 H×W×3 RGB 或 H×W 灰度。模块 A 读入的 RGB uint8 可直接使用。保留输入通道数，各通道独立处理。`variant` 是同形状的 float32 新数组，裁剪到 [0, 255]，不取整。
- `artifact_mask` 仅在高斯伪影条件下返回，为 H×W 的 uint8 数组，区域内为 1，区域外为 0。其余条件返回 `None`，预测索引的伪影路径留空。可用 `np.save` 保存掩膜，供模块 J 在原图上统计。区域可能与病灶重叠，不按真值扣除。
- `load_config()` 读取 [默认配置](../configs/perturbations.yaml)。跑批时可读一次，通过 `config=cfg` 复用。显式传入的实验 `seed` 优先，省略时用配置中的 42。四种方法应传同一实验种子，不随模型权重或采样次数变动。

| 条件 ID | 中档操作 |
| --- | --- |
| `clean` | 保持原像素，作为唯一干净基线。 |
| `gaussian_artifact` | 叠加一个亮斑，空间标准差 σ = 15 像素，峰值增量 80，截断半径 3σ。 |
| `contrast` | 逐通道计算 `0.5 * image + 20`，例如强度 255 变为 147.5。 |
| `gaussian_blur` | 逐通道高斯滤波，σ = 3 像素，核为 7×7，边缘按 SciPy `reflect` 模式对称延拓。 |

正式条件仅启用 `medium`。若统一增加轻、重档，在 `enabled_severities` 增加档位 ID，并为三种扰动分别填写该档参数。干净基线只运行一次。未启用的档位或缺失的参数不会回退到中档。

### 高斯斑块与掩膜

1. 依次将 `[seed, sample_id, condition, severity]` 编码为紧凑 UTF-8 JSON。取 SHA-256 摘要的大端整数作为本地 NumPy PCG64 的种子。方法名、调用顺序和全局随机状态均不参与。
2. 在原图上先抽列 `cx`、再抽行 `cy`。以左上像素为 (0, 0)，默认分别在 [45, W−46]、[45, H−46] 内均匀抽取整数，使圆盘完整落在图内。若某一轴过短，该轴边距缩至 `(轴长 - 1) // 2`，只保留图内部分。
3. 对每个像素计算 `d² = (x - cx)² + (y - cy)²`。掩膜为 `d² <= (radius_sigma * sigma)²`，包含边界。掩膜内各通道加上相同的 `amplitude * exp(-d² / (2 * sigma²))`，掩膜外增量为零。掩膜按几何范围定义，已饱和的像素即使裁剪后数值不变也属于该区域。

峰值和边界是本模块选定的可配置值。修改后需要记录配置，并为各方法重新生成相同条件的输入。

## 与 A、I 联调

以下示例假设已按 `exp/a-data` 分支的 `docs/data.md` 准备好数据、`src/data` 和 `configs/splits/smoke.csv`。若数据存放在仓库外，可为 `ETISDataset` 指定 `dataset_root`。

```python
from src.data.dataset import ETISDataset
from src.data.preprocess import mask_bbox, prepare_input, scale_bbox
from src.perturbations.corruptions import apply_perturbation, load_config

cfg = load_config()
samples = ETISDataset(manifest="configs/splits/smoke.csv")
for sample in samples:
    box = scale_bbox(mask_bbox(sample.mask), sample.original_size)
    clean_input = prepare_input(sample.image)
    for condition in cfg["conditions"]:
        variant, artifact_mask = apply_perturbation(
            sample.image, sample.sample_id, condition, config=cfg
        )
        model_input = prepare_input(sample.image, variant)
        assert model_input.shape == (3, 1024, 1024)
        if condition == "contrast":
            assert abs(model_input.std() / clean_input.std() - 0.5) < 0.01
        if artifact_mask is not None:
            assert artifact_mask.shape == sample.original_size
        print(sample.sample_id, condition, model_input.shape, box)
```

`prepare_input` 的第一个参数始终是干净 RGB 原图，第二个参数才是当前版本。模块 A 以干净图的强度范围归一化，单独对低对比度图做最小最大归一化会抵消压缩效果。评测时沿用原始 `sample.mask`，伪影掩膜也保留在原图坐标系。

### 联调记录

使用 A 分支 `29c486b` 的三张联调图（966×1225）、种子 42 和默认中档配置。环境为 Python 3.11.8、NumPy 1.26.4、SciPy 1.13.1、PyYAML 6.0.2、Pillow 11.1.0。

| 样本 | 斑块中心 (x, y) | 掩膜像素数 | 预处理后对比度衰减图与干净图的标准差之比 |
| --- | ---: | ---: | ---: |
| etis-049 | (607, 401) | 6361 | 0.5000 |
| etis-147 | (427, 261) | 6361 | 0.5000 |
| etis-022 | (963, 781) | 6361 | 0.5000 |

12 组输入均通过尺寸、值域、重复调用一致性及原图、真值、框不变检查。该记录仅覆盖数据与扰动接口，未进行模型推理。
