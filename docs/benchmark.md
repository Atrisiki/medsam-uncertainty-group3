# G · 分割指标与单图推理测量

## 接入跑批

分割指标依赖 NumPy 和 SciPy。GPU 测量另需支持 CUDA 的 PyTorch。
在仓库根目录执行 `python -m unittest discover -s tests -v` 可运行测试。

下面假设方法返回字典，`infer` 已绑定模型、预处理后的图像和基础框。
每个方法在同一设备上独立运行，先预热，再对每张图调用一次测量函数。

```python
from src.evaluation.benchmark import benchmark_inference, warmup
from src.evaluation.segmentation import segmentation_metrics

device = "cuda:0"  # 实际跑批读取总配置
warmup(warmup_infer, device=device, runs=5)

# 逐图设置随机种子，构建当前样本的 infer 后执行
output, compute = benchmark_inference(infer, device=device)
pred = output["pred_mask"]
if hasattr(pred, "detach"):
    pred = pred.detach().cpu().numpy()
row = {**segmentation_metrics(pred, sample.mask), **compute}
```

在下一张图前释放上一张图的 GPU 输出引用。异常由跑批层记录到
`status` 和 `error_reason`，保留样本 ID 和条件，避免用零填充失败项。

## 分割指标

输入为原图尺寸相同的二维数组，1 表示息肉，0 表示背景。预测取各方法最终
`prob_map >= 0.5`，真值直接使用数据加载器的二值掩膜。评测函数不缩放图像。

设 P、T 为预测和真值的前景像素集合，计数单位为像素。

- Dice = 2|P ∩ T| / (|P| + |T|)，IoU = |P ∩ T| / |P ∪ T|。两者无量纲，越高越好。
- HD95 越低越好。以四邻域腐蚀前后的差集为边界，图像外视为背景。
  对每个预测边界像素，计算其中心到最近真值边界像素中心的欧氏距离，再反向计算一次。
  合并两组距离后用线性插值取第 95 百分位，单位为原图像素（px）。

| 情形 | Dice | IoU | HD95 |
| --- | ---: | ---: | ---: |
| 两者均空 | 1 | 1 | 0 |
| 仅一方为空 | 0 | 0 | NaN |

单侧为空时没有可配对的边界。保留该图的 Dice 和 IoU，单独标记 HD95 缺失原因。
汇总 HD95 时仅计算有限值，同时报告有效数和单侧为空的数量，避免漏检被均值掩盖。

## 耗时和峰值显存

正式评测在同一张至少 12 GB 显存的 GPU 上串行运行四种方法。使用总配置的设备和精度，
在运行记录中保存设备编号、`torch.cuda.get_device_name(device)`、PyTorch 和 CUDA 版本、
预热次数、编码复用策略和集成权重驻留方式。CPU 联调传入 `device="cpu"`，显存返回 NaN。

1. 单独记录一次性权重加载的时间和显存。每种方法及配置用代表性输入完整预热 5 次，
   结束后同步 GPU。预热后重新设置正式样本的随机种子，避免影响 Dropout 和提示采样。
2. 每张图完成扰动和预处理后，同步目标 GPU，再调用 `reset_peak_memory_stats`。
   用 `perf_counter` 开始计时。一次调用覆盖图像编码、提示生成、全部采样或集成前向、
   逐图权重迁移、原图尺寸恢复和聚合，直到生成掩膜、概率图和不确定性图。
3. 再次同步目标 GPU 后停止计时，`time_ms` 为墙钟时间（毫秒）。指标计算和结果写盘在计时外。
4. `peak_memory_mb` 取 PyTorch 的 `max_memory_allocated(device) / 2**20`（MiB），
   包含常驻模型和输入，排除分配器未使用的缓存。重置峰值不会释放常驻张量。
   不同方法应分进程运行或先释放无关模型，避免其他方法的权重抬高峰值。

## ETIS-LaribPolypDB 联调

在含 A–G 文件的工作目录运行。G 分支只交付本模块，独立复现时可在一个新的 G 克隆中
按下面的版本提取依赖。先按 A 的说明核验数据，再向 E 取得三份掩膜解码器权重。
数据和权重均保存在仓库外。使用 PyTorch、torchvision、segment-anything、NumPy、
SciPy、Pillow 和 PyYAML。

```bash
set -euo pipefail
git fetch origin
git archive 29c486b src/data configs/splits scripts/download_data.py | tar -xk
git archive daf3bd1 src/perturbations configs/perturbations.yaml | tar -xk
for rev in 6180085 35dd1e8 9f67d7c b9935c1; do
  git archive "$rev" src/inference configs | tar -xk
done
python scripts/download_data.py --root "$DATA"
```

### 从 E 的解码器恢复完整模型

`DATA` 指向包含 images 和 masks 的 ETIS 目录。设置 `BASE` 为官方
`medsam_vit_b.pth` 路径，`DECODERS` 为 E 提供的三个文件所在目录，`OUT` 为仓库外的新目录。
底座 SHA-256 为 `34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74`。
下表校验值对应单独导出的解码器，完整模型的训练信息见
[E 的说明](https://github.com/Atrisiki/medsam-uncertainty-group3/blob/9f67d7c/docs/checkpoints.md)。

| 解码器 | SHA-256 |
| --- | --- |
| `medsam_etis_seed42_decoder.pth` | `151343941c774d37fec57289a0adc15e353e0caddf39175ec9bdddb0a75349e5` |
| `medsam_etis_seed43_decoder.pth` | `48022a0ca92e771908893d8f3a7cee443d65f6814606adffc662e6e036b59853` |
| `medsam_etis_seed44_decoder.pth` | `900181167e0e4dffa54b8823cc098b9d1ed4bdcaa5904fc3d2edea9f829b03e1` |

使用 C 的严格加载接口，仅替换掩膜解码器。保存完整模型供四种方法共用，
这样集成和单模型都可按现有接口加载。保存与校验耗时不计入推理。

```bash
python - "$BASE" "$DECODERS" "$OUT" <<'PYTHON'
import sys
from pathlib import Path
import torch
from src.inference.common import load_medsam

base, decoders, out = map(Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=False)
for seed in (42, 43, 44):
    name = f"medsam_etis_seed{seed}"
    decoder = decoders / f"{name}_decoder.pth"
    model = load_medsam(decoder, "cpu", base_checkpoint=base)
    torch.save(model.state_dict(), out / f"{name}.pth")
PYTHON
```

### 启动联调

下面是本次联调用的 `configs/experiment.yaml`。把示例中的 `checkpoints/` 换成 `OUT` 的绝对路径。
命令中用 `GPU` 指定物理卡，进程内统一为 `cuda:0`。

```yaml
seed: 42
checkpoints:
  seed42: checkpoints/medsam_etis_seed42.pth
  seed43: checkpoints/medsam_etis_seed43.pth
  seed44: checkpoints/medsam_etis_seed44.pth
methods:
  logit_entropy: {checkpoint: seed42}
  mc_dropout: {checkpoint: seed42}
  prompt_voting: {checkpoint: seed42}
prediction: {threshold: 0.5}
runtime: {device: "cuda:0", precision: fp32}
```

```bash
export CUDA_VISIBLE_DEVICES="${GPU:?select a GPU}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
for method in logit_entropy mc_dropout sam_ensemble prompt_voting; do
  python tests/smoke_g_etis.py "$method" --data-root "$DATA" > "$method.jsonl"
done
cat logit_entropy.jsonl mc_dropout.jsonl sam_ensemble.jsonl prompt_voting.jsonl > g_etis.jsonl
python -m src.inference.sam_ensemble --data-root "$DATA"
```

每个进程首先输出一次加载记录，之后每行对应一次完整推理。数据来自 A 的
`smoke.csv`，含 etis-049、etis-147、etis-022。B 提供干净图和三种中档扰动。
四种方法共用原图真值的紧框，经缩放后传入模型。MC Dropout 和多提示投票分别复用
一次图像编码，执行 10 次解码。集成的三个模型同时驻留，分别编码。加载和预热
均不计入单图耗时。最后一条命令单独检查集成成员的概率图差异。

联调只验证接口和测量结果，不用于调参。三张图属于测试集，正式统计时只计入一次。

### 本次运行记录

本次复测使用 E 直接提供的 seed42、43、44 解码器。对照官方底座逐张量检查，
每份完整模型均只有 `mask_decoder` 内的 114 个张量变化，解码器全部 120 个张量
与对应的输入文件一致。Logit 熵、MC Dropout 和多提示投票使用 seed42，
集成使用三份权重。

环境为 NVIDIA RTX 6000D（物理卡 2）、Python 3.10.21、PyTorch 2.10.0+cu128、
torchvision 0.25.0+cu128、CUDA 12.8、segment-anything 1.0、NumPy 1.26.0、
SciPy 1.15.3、Pillow 11.3.0、PyYAML 6.0.3。单图 FP32 推理，GPU 有其他任务，
下列记录用于检查测量流程。正式比较时应在负载稳定的同一设备上重测。

[逐图联调记录](../results/smoke/g_etis.jsonl) 包含 4 条加载记录和 48 条测量记录。
3 张图 × 4 种方法 × 4 类条件均通过，样本组合无重复或缺失。输出均对齐原图
966 × 1225（高 × 宽），预测与 0.5 阈值判定一致。所有 HD95 均有效。
用前景交集和错分像素数复算 Dice、IoU，用独立提取的边界和 KD 树最近邻复算
HD95，逐图结果一致。三张干净图上，集成成员两两之间的概率图均有差异。
按 E 的方法，对每张干净图上各对成员的前景概率图计算逐像素绝对差的最大值。
这 9 个数与 E 文档对应值的最大绝对偏差为 0.00016903。两次运行的硬件和
PyTorch 版本不同，未确认偏差来源。

下表为各方法在三张联调图、四种条件下的 12 次测量中位数，已排除加载和预热。
这些数值只用于复核联调输出，不能据此判断测试集上的方法优劣。

| 方法 | Dice | IoU | HD95 (px) | 单图耗时 (ms) | 峰值显存 (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logit 熵 | 0.9581 | 0.9196 | 7.67 | 179.37 | 2768.71 |
| MC Dropout | 0.9592 | 0.9215 | 7.61 | 229.66 | 2768.71 |
| 集成 SAM | 0.9632 | 0.9290 | 6.56 | 494.69 | 3497.91 |
| 多提示投票 | 0.9571 | 0.9178 | 7.76 | 247.71 | 2768.71 |
