# E · ETIS 解码器微调与三模型集成

**2026-12-24 训练结果**　使用提交 `51ece17`、真值框提示和同一组 137 张训练图，三个种子各独立训练 10 轮。下表为 30 张验证图的逐图平均 Dice，未使用测试集选权重。逐轮记录见 [validation_dice.csv](../results/training/validation_dice.csv)。单模型方法固定用 seed42，集成使用表中全部成员。

训练服务器上，训练账号的 `RUN=/data/$USER/20261224-2113_medsam_etis_s42-44_51ece17`。下表路径相对该目录。其他成员请使用训练账号的共享目录路径，或向 E 取得这三个文件后按 SHA-256 校验。文件仅保存在仓库外，访问需要服务器目录权限。

| 成员 | 运行目录下的完整 state_dict | 最佳轮次 | 验证 Dice | SHA-256 |
| --- | --- | --- | --- | --- |
| seed42 | `checkpoints/medsam_etis_seed42.pth` | 9 | 0.94391081 | `e7f77a3be7de54fd99f63d2602916209830350c247130e80cdc526d4aea1f4ff` |
| seed43 | `checkpoints/medsam_etis_seed43.pth` | 9 | 0.94364529 | `5ccafcd7409383c02ae552b27e49c86cb97a65f7ad1bdd82ead0ed1c28191592` |
| seed44 | `checkpoints/medsam_etis_seed44.pth` | 7 | 0.94383029 | `fe631b879a22a173def4e0700f121ad1c1100d7a7f89515f40f272d0b3d7f9fd` |

**复核结果**　从磁盘严格加载三份完整权重，分别复算 30 张验证图，结果与 CSV 最佳行一致。与初始权重逐张量比对，每个成员均只有 `mask_decoder` 下的 114 个张量发生变化。联调使用 A 的三张干净图，检查原图输出尺寸、均值、总体方差及前景阈值均通过。下表为成员间逐像素概率差绝对值的最大值，仅用于检查成员输出是否有差异。

| 样本 | 42 与 43 | 42 与 44 | 43 与 44 |
| --- | ---: | ---: | ---: |
| etis-049 | 0.815487 | 0.999484 | 0.996223 |
| etis-147 | 0.879416 | 0.904055 | 0.828462 |
| etis-022 | 0.930193 | 0.997745 | 0.982650 |

**运行环境**　单张 NVIDIA RTX PRO 6000 Blackwell Server Edition（物理卡 5），Python 3.9.23、PyTorch 2.7.1+cu128、torchvision 0.22.1+cu128、segment-anything 1.0、NumPy 1.23.5、Pillow 10.3.0、PyYAML 6.0.3。训练配置仅调整本机输入路径。A、C 文件按下方版本放在单独目录，通过 PYTHONPATH 加载。

**输入校验**　本次从 [MedSAM 权重镜像](https://huggingface.co/maregu2023/medsam-2d/tree/8c202e4c85e217b896003461ff2a53efb284b311) 取得原格式文件，MD5 与作者发布值一致，SHA-256 为 `34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74`。从 [ETIS PNG 镜像](https://github.com/nethum529/what_to_freeze/tree/4c5329fbf88415f276c7fddcb3d0b45a86d86428/data/ETIS-LaribPolypDB) 取得的 392 个文件通过了 A 的内容哈希和 196 对样本检查。

## 依赖和输入

从项目根目录执行。使用小组的 Python 3.9+、PyTorch 2.0+ 与匹配的 torchvision、NumPy、PyYAML、Pillow ≥9.1 和提供 `segment_anything.sam_model_registry["vit_b"]` 的 SAM 环境。E 分支按分工复用 A 和 C 的文件。若尚未合入，在干净的 E 工作区执行下列命令获取已对接的版本。`tar -k` 遇到同名文件会保留原件。

```bash
set -euo pipefail
git fetch origin exp/a-data exp/c-logit-baseline
git archive 29c486bc7e604d04544295d1e5e99454b187784e \
  src/data scripts/download_data.py configs/splits docs/data.md | tar -xk
git archive 6180085e028901a4800aa32a7ea5c960d3c9c42c src/inference/common.py | tar -xk
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -p 'test_sam_ensemble.py' -v
```

初始权重使用 [MedSAM 作者发布的 ViT-B v1.0](https://zenodo.org/records/10689643)，文件约 375 MB，发布页 MD5 为 `3bb6db55bd0c9ca30b61248bca72f8d6`。不使用原始 SAM 权重。按 [A 的说明](https://github.com/Atrisiki/medsam-uncertainty-group3/blob/exp/a-data/docs/data.md) 核验 ETIS PNG 版本。已有文件优先复用，可用 `--base-checkpoint` 和 `--data-root` 指定其他位置。

```bash
BASE="$HOME/models/segmenters/medsam_vit_b.pth"
DATA="$HOME/datasets/ETIS-LaribPolypDB"
mkdir -p "$(dirname "$BASE")"
if [ ! -e "$BASE" ]; then
  curl -fL --retry 3 'https://zenodo.org/records/10689643/files/medsam_vit_b.pth?download=1' -o "$BASE"
fi
printf '3bb6db55bd0c9ca30b61248bca72f8d6  %s\n' "$BASE" | md5sum -c -
python scripts/download_data.py --root "$DATA"
```

## 训练和导出

先运行 `nvidia-smi`，在当前 shell 设置 `GPU` 为一张空闲物理卡的编号。脚本只看到逻辑设备 `cuda:0`。每次使用未创建过的仓库外目录。以下示例沿用上面的变量。

```bash
nvidia-smi
: "${GPU:?请先选定一张空闲物理卡并设置 GPU}"
RUN="/data/$USER/$(date +%Y%m%d-%H%M%S)_medsam_etis_$(git rev-parse --short HEAD)"
CUDA_VISIBLE_DEVICES="$GPU" python scripts/finetune_medsam.py \
  --base-checkpoint "$BASE" --data-root "$DATA" --smoke --output "${RUN}_smoke"
```

确认小样本检查成功，并再次确认所选卡空闲后运行正式训练。省略 `--seed` 在一个进程内依次执行 42、43、44 并自动导出。仅重训一个成员时，追加 `--seed 42`、`--seed 43` 或 `--seed 44` 并选新的输出目录。

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES="$GPU" python scripts/finetune_medsam.py \
  --base-checkpoint "$BASE" --data-root "$DATA" --output "$RUN"
sha256sum "$RUN"/checkpoints/medsam_etis_seed{42,43,44}.pth
cat "$RUN/summary/validation_dice.csv"
```

- 小样本模式仅在训练集、验证集各取前两张，跑一个种子一轮，单独写 `summary/smoke.csv`，不导出权重。正式训练用 A 的 137 张训练图和 30 张验证图。联调和测试图不参与选权重。
- 采用真值框提示。A 生成干净 RGB 输入及覆盖全部前景的紧框，缩放到 1024×1024。图像编码器和提示编码器始终冻结并保持 eval。训练时只在内存里缓存固定图像特征、框和标签，三次训练共用。每次重新设置随机种子、加载同一官方完整权重并重建优化器。每轮按种子打乱训练顺序。
- 本版选择 FP32、10 轮、batch size 1、AdamW，学习率 0.0001、权重衰减 0.01。解码器输出的单掩膜 logit 双线性恢复到原尺寸，优化平均 BCEWithLogits 加 soft Dice 损失（分子和分母各加 1）。验证用 sigmoid 概率 ≥0.5 生成二值掩膜，逐图算 Dice 后取算术平均。每个种子保留最高分，平分取最早一轮。
- `summary/run.json` 记录参数、输入哈希、命令、Git 状态、软硬件和种子。另存 `summary/changes.patch` 和 `logs/seed*.log`。正式 CSV 每轮一行，只有最终最佳行的 `is_best=1`，该行附实际导出文件名和 SHA-256。确认三份权重可加载、三个种子各有一个最佳轮次后，将 CSV 同步到 `results/training/validation_dice.csv` 并在上表补齐可访问的仓库外路径与校验值。完整权重合计约 1.13 GB，不提交到 Git。

## 统一推理和计量

沿用 [C 的配置字段](https://github.com/Atrisiki/medsam-uncertainty-group3/blob/exp/c-logit-baseline/docs/inference-interface.md)。I 的总配置尚未发布，以下片段需合入 `configs/experiment.yaml`。将示例目录替换为实际导出位置。相对路径按项目根目录解析。其他三种方法共用 seed42，无需指定解码器底座。

```yaml
checkpoints:
  seed42: ../checkpoints/medsam_etis_seed42.pth
  seed43: ../checkpoints/medsam_etis_seed43.pth
  seed44: ../checkpoints/medsam_etis_seed44.pth
prediction:
  threshold: 0.5
runtime:
  device: cuda:0
  precision: fp32
```

```python
from src.inference.sam_ensemble import SAMEnsemble

runner = SAMEnsemble("configs/experiment.yaml")
result = runner(image, bbox_1024, original_size)
```

构造时一次性加载三个完整模型，以 eval 模式常驻同一设备，单独计量加载。正式推理每张图用同一个预处理输入和模型坐标框，顺序执行三次完整前向，不复用编码，不在设备间迁移模型。用统一预热、同步、峰值重置方式计量整个 `runner(...)`，显存含三份常驻权重。每次先双线性恢复 logit（align_corners=False），再 sigmoid 得到原图概率。输出均为原图 H×W 的 CPU NumPy 数组。

| 字段 | 定义 |
| --- | --- |
| `prob_map` | 三张概率图逐像素算术平均，float32 |
| `pred_mask` | 均值 ≥ 总配置阈值为 1，其他为 0，uint8 |
| `uncertainty_map` | 各概率相对均值的平方差之和除以 3，float32，保留原始总体方差 |

正式评测前运行下面的独立检查。它打印 A 的每张联调图上每对成员的最大绝对概率差。任意一对在全部样本上完全相同即报错。此检查不计入推理耗时。

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES="$GPU" python -m src.inference.sam_ensemble \
  --config configs/experiment.yaml --data-root "$DATA"
```
