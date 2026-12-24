# H · MedSAM 分割校准、错分预警与风险图

本模块按[项目 README](https://github.com/Atrisiki/medsam-uncertainty-group3#readme)的统一设置评估四种推理方法。SegECE 衡量模型声称的置信度与实际正确率相差多少，数值越小越好。像素 AUROC 衡量错分像素能否排在正确像素之前，数值越大越好。风险图用于观察高不确定性集中在哪里。

代码位于 `src/evaluation/uncertainty.py`，正式配置位于 `configs/metrics.yaml`。指标运算依赖 NumPy，读取配置需要 PyYAML。每次跑批开始时调用一次 `load_metrics_config()`，将返回值传给后续函数。该入口会检查配置与本版统一评测规则是否一致。

## 1. 输入与统计范围

一次调用评估一个样本在一种方法、一个条件和一个强度下的输出。四个数组的形状均为原始图像的 `H × W`，可传 NumPy 数组或二维 PyTorch 张量。若推理端保留了批次或通道维，请先选出当前样本及对应通道。张量会脱离计算图并移到 CPU，指标计算和数据传输应放在推理计时结束后。

| 参数 | 含义与检查 |
| --- | --- |
| `pred_mask` | 最终二值预测。沿用推理端 `prob_map >= 0.5` 的判定，模块直接读取预测标签。 |
| `gt_mask` | 同一样本的二值真值。两种掩膜分别支持布尔值、0/1 或 0/255，非零为前景。 |
| `prob_map` | 前景概率或前景票数比例，范围为 [0, 1]。 |
| `uncertainty_map` | 原始熵或总体方差。数值越大，表示越不确定，排序前保留原始精度。 |
| `method` | 使用下表的方法 ID。若总配置采用其他名称，在调用处映射。 |

统计范围固定为整张原图，包含前景和背景。提示框只用于模型推理。病灶边界和伪影区域的子集统计留给案例分析环节。干净图和三类扰动、不同强度均采用此规则。

### 四种方法如何得到置信度与风险

记前景概率或票数比例为 $p$。在四种方法中，预测为前景的像素取置信度 $c=p$，预测为背景的像素取 $c=1-p$。例如，前景概率为 0.08 且预测为背景时，置信度为 0.92。

| 方法 ID | 前景量 $p$ 的来源 | 原始分数 $u$ | 风险图缩放 |
| --- | --- | --- | --- |
| `logit_entropy` | 固定框单次前向，恢复至原尺寸后取 sigmoid | 二元熵 $H(p)$ | $u/\ln 2$ |
| `mc_dropout` | 失活率 0.1，10 次采样的前景概率均值 | 10 次前景概率的总体方差，分母为 10 | $u/0.25$ |
| `sam_ensemble` | 种子 42、43、44 的三个模型的前景概率均值 | 三个模型前景概率的总体方差，分母为 3 | $u/0.25$ |
| `prompt_voting` | 10 个抖动框各自按 0.5 判前景，前景票数除以 10 | 投票比例的二元熵 $H(p)$ | $u/\ln 2$ |

多提示法 5 票对 5 票时预测前景，置信度为 0.5。图表中应标注其置信度来自投票比例。熵使用自然对数，$H(p)=-p\ln p-(1-p)\ln(1-p)$，规定 $0\ln 0=0$。方差使用 $\frac{1}{T}\sum_{t=1}^T(p_t-\bar p)^2$。上游推理模块生成这些原始分数，H 直接读取。

## 2. SegECE 的计算

`compute_segece(prob_map, pred_mask, gt_mask, n_bins=10)` 返回单张图的浮点数。令 $a_i$ 表示像素 $i$ 的预测是否正确，正确取 1，错误取 0。将置信度按 [0, 1] 等宽划入 10 个箱，前九个箱左闭右开，最后一个为 [0.9, 1]。例如 0.6 落入 [0.6, 0.7)，1.0 落入最后一个箱。

令 $B_b$ 为第 $b$ 个箱内的像素集合，$N=H\times W$。先计算每个非空箱的正确率与平均置信度之差的绝对值，再按像素占比加权。

$$
\mathrm{SegECE}=\sum_{b:\,|B_b|>0}\frac{|B_b|}{N}
\left|\frac{\sum_{i\in B_b} a_i}{|B_b|}
-\frac{\sum_{i\in B_b} c_i}{|B_b|}\right|.
$$

代码直接累计各箱的正确像素数和置信度之和，取两者之差的绝对值后求和并除以 $N$。空箱贡献为零。SegECE 越接近 0，分箱校准越好。背景像素较多时，全图校准良好仍可能伴随病灶边界错分。

## 3. 像素 AUROC 与缺失规则

`compute_pixel_auroc(uncertainty_map, pred_mask, gt_mask)` 返回 `(数值, 原因字符串)`。正类是预测错误的像素，包含假阳性与假阴性。负类是预测正确的像素，包含真阳性与真阴性。从两类像素中各随机抽取一个，记其原始不确定性为 $u_+$、$u_-$。

$$
\mathrm{AUROC}=P(u_+>u_-)+\tfrac12 P(u_+=u_-).
$$

实现中先将负类分数排序，再为每个正类分数查找左右插入位置，从而统计严格胜出与并列的次数。AUROC 为 1 表示所有错分像素的得分都更高，0.5 表示两类的排序没有净优势，低于 0.5 提示需要检查分数方向或模型表现。

| 单张图的情况 | `pixel_auroc` | `status` | `error_reason` |
| --- | --- | --- | --- |
| 有正确和错误像素 | 按排序计算 | `ok` | 空字符串 |
| 两类均存在且分数为常量 | 0.5 | `ok` | 空字符串 |
| 全部正确，缺少正类 | `NaN` | `partial` | `no_error_pixels` |
| 全部错误，缺少负类 | `NaN` | `partial` | `no_correct_pixels` |

单类图保留 SegECE 和其他可用指标。若输入为空、尺寸不匹配、含非有限值、概率越界、掩膜编码不合法或方法未知，模块抛出 `ValueError`。跑批端应记录异常原因，将未计算的指标留空，并保留该组合的记录。合并其他模块的状态时保留已有错误。

## 4. 风险图与区域分析

`normalize_uncertainty(uncertainty_map, method, config=cfg)` 返回新建的二维 `float32` 风险图，$r=\mathrm{clip}(u/d,0,1)$，其中 $d$ 为上表中的固定分母。仅显示和区域统计使用此图。AUROC 始终使用原始分数，预测索引中也应保存原始图。

- 每张图的颜色范围固定为 [0, 1]。不做逐图最小值、最大值拉伸，不反转颜色方向。
- 常量图按原公式缩放。例如整张图的方差均为 0.05，所有像素的风险都为 0.2。零图保持为零。
- 熵或方差超过理论范围时，显示值会被裁剪。若大量像素越界，应检查上游的对数底数和方差分母。
- J 可在同一风险图上按区域掩膜统计像素数、均值和分位数。风险值越大表示相对该方法理论上限的不确定性越高。风险值 0.8 不能直接解释为 80% 的错误概率。

## 5. 跑批与汇总示例

在仓库根目录运行以下示例即可检查接口。示例使用四个合成像素，不需要数据集或模型权重。

```python
import numpy as np
from src.evaluation.uncertainty import (
    evaluate_uncertainty, load_metrics_config, summarize_uncertainty,
)

cfg = load_metrics_config("configs/metrics.yaml")
p = np.array([[0.8, 0.4], [0.6, 0.1]])
gt = np.array([[1, 1], [0, 0]])
u = -(p * np.log(p) + (1 - p) * np.log1p(-p))  # 本例中 p 均在 (0, 1)
result = evaluate_uncertainty(
    pred_mask=p >= 0.5, prob_map=p, uncertainty_map=u, gt_mask=gt,
    method="logit_entropy", config=cfg, return_risk_map=True,
)
risk = result.pop("risk_map")
row = dict(sample_id="demo", split="smoke", method="logit_entropy",
           condition="clean", severity="none", **result)
summary = summarize_uncertainty([row], config=cfg)
assert np.isclose(row["segece"], 0.375)
assert row["pixel_auroc"] == 1.0
assert summary[0]["pixel_auroc_n_valid"] == 1
print(row)
```

**手算复核。** 四个像素的预测依次为 1、0、1、0，置信度为 0.8、0.6、0.6、0.9。两个置信度为 0.6 的像素均错分，其余两个均正确。SegECE 为 $(2\times0.6+0.2+0.1)/4=0.375$。两个错分像素的熵都大于两个正确像素的熵，四对比较全部胜出，AUROC 为 1。

**逐样本表。** 正式运行时直接传入四种推理方法返回的三张原尺寸图和对应真值。默认返回 `segece`、`pixel_auroc`、`status`、`error_reason`，可并入 `results/metrics/per_sample.csv`。需要绘图才设置 `return_risk_map=True`，此时先取出 `risk_map` 再写 CSV。示例中的方法名沿用 README 所列配置文件的文件名，条件、强度和状态标识可由跑批端映射。

**按组汇总。** 每次只传一个划分的行记录，按 `method`、`condition`、`severity` 分组。每个 `sample_id` 在组内只占一行。`summarize_uncertainty` 接受字典序列或 `csv.DictReader`，拒绝混合划分和组内重复样本。失败组合也要留行，完全省略的样本无法计入总数。

| 汇总字段 | 统计定义 |
| --- | --- |
| `n_total` | 该组总图像数，包含失败和部分缺失的记录 |
| `segece_mean`、`pixel_auroc_mean` | 各指标分别对有效图像取等权算术平均，不拼接跨图像像素。全部缺失时保留 `NaN`。 |
| `segece_n_valid`、`pixel_auroc_n_valid` | 各指标自己的有效图像数 |
| `segece_n_missing`、`pixel_auroc_n_missing` | 各指标的总数减有效数。`None`、空字段及 `NaN` 计入缺失。 |

将这些字段按三个分组键合入 `results/metrics/summary.csv`。例如一组有 3 张图，一张全对、两张可排序，则 SegECE 的有效数为 3，AUROC 的有效数为 2。方法之间可排序的样本集合可能不同，对比表应同时展示各自的有效数和总数。若另做配对分析，先按样本 ID 取共同有效集合，并单独标明样本数。

## 6. 与 A、C、G、I、J 的接口

在线计算时，推理端返回的字典可直接用 `**prediction` 展开。真值取 A 的 `sample.mask`，使用同一个 `sample_id` 的原始二值掩膜。G 在推理计时结束后计算分割指标，H 同样在计时结束后运行。I 只需在循环外加载一次配置。

```python
from src.evaluation.uncertainty import evaluate_uncertainty, load_metrics_config

cfg = load_metrics_config()

def evaluate_one(prediction, sample, method_id):
    return evaluate_uncertainty(
        **prediction, gt_mask=sample.mask, method=method_id, config=cfg,
    )
```

C 的 `run_smoke` 导出 `<输出目录>/<sample_id>/<condition>/prediction.npz`，文件内只有 `pred_mask`、`prob_map` 和 `uncertainty_map`。其中掩膜为 `uint8` 的 0/1 数组，两张浮点图均为 `float32`。离线检查沿用 A 的清单加载真值。高斯伪影目录中的 `artifact_mask.npy` 只标记伪影区域，不能作为分割真值。

下面的例子需要合入 A 的数据读取模块和 B 的配置，并已生成 C 的预测文件。在仓库根目录执行，按实际位置调整 `pred_root` 和数据根目录。缺文件时保留样本、方法、条件、档位和失败原因。若已有上游异常，I 应保留原来的状态和原因。

```python
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import yaml

from src.data.dataset import ETISDataset
from src.evaluation.uncertainty import (
    evaluate_uncertainty, load_metrics_config, summarize_uncertainty,
)

cfg = load_metrics_config()
dataset = ETISDataset("data/ETIS-LaribPolypDB", "configs/splits/smoke.csv")
pred_root = Path("results/smoke/logit_entropy")
conditions = yaml.safe_load(Path("configs/perturbations.yaml").read_text("utf-8"))["conditions"]
rows = []
for i, record in enumerate(dataset.records):
    try:
        gt = dataset[i].mask
    except (OSError, ValueError) as exc:
        gt = None
        gt_error = str(exc)
    for condition in conditions:
        row = dict(sample_id=record.sample_id, split="smoke", method="logit_entropy",
                   condition=condition, severity="none" if condition == "clean" else "medium")
        path = pred_root / record.sample_id / condition / "prediction.npz"
        try:
            if gt is None:
                raise ValueError(gt_error)
            with np.load(path, allow_pickle=False) as pred:
                row.update(evaluate_uncertainty(
                    pred["pred_mask"], pred["prob_map"], pred["uncertainty_map"],
                    gt, row["method"], config=cfg,
                ))
        except (OSError, EOFError, BadZipFile, ValueError, TypeError, KeyError) as exc:
            row.update(segece=None, pixel_auroc=None, status="failed", error_reason=str(exc))
        rows.append(row)

summary = summarize_uncertainty(rows, config=cfg)
for group in summary:
    print(group)
```

B 的四个条件 ID 为 `clean`、`gaussian_artifact`、`contrast`、`gaussian_blur`。调用 B 的扰动函数时，四者均传入当前启用的 `medium`。上例写表时用 `none` 标识唯一的干净基线，其余写 `medium`。正式记录以 I 的统一字段约定为准。A 的联调样本虽来自测试集，联调输出仍单独标为 `smoke`，避免与正式测试重复统计。

J 从预测索引读取原始不确定性图，调用 `normalize_uncertainty(raw, method_id, config=cfg)` 即可获得风险图。绘图设置 `vmin=0, vmax=1`，不要对已经归一化的风险图再次缩放。

## 7. 接口验证范围

验证使用 A（`29c486b`）的三条联调索引、B（`daf3bd1`）的四类条件，以及 C（`6180085`）、D（`35dd1e8`）、F（`b9935c1`）和 G（`65b827b`）的接口。测试输入为合成的 966×1225 图像和掩膜。模型由 CPU 测试替身提供可控输出，没有加载训练权重。

- C、D、F 分别调用分支上的推理函数，各检查 12 组输入。三张输出均与真值同尺寸，H 可直接接收，结果可与 G 的字段合并。
- 另用三张合成概率图的均值和总体方差检查集成方法的 12 组接口。该检查未执行 E 的模型推理。
- 对 48 组输入分别复算分箱校准误差、基于秩和的像素 AUROC 与固定尺度风险图。秩和参照使用双精度计数，避免大图像素对数超出单精度的整数精确范围。

这些检查只验证接口和计算。正式实验由 I 使用统一配置及微调权重另行执行，合成数据不得计入正式结果。
