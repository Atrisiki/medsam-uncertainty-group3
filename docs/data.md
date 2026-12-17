# A · ETIS 数据与基础提示框

## 使用现有划分

下载 [ETIS-LaribPolypDB 的 PNG 版本](https://www.kaggle.com/datasets/nguyenvoquocduong/etis-laribpolypdb)，解压到仓库旁的 `etis-data`。原始数据留在本地。以下命令都从仓库根目录运行。

```text
../etis-data/
├── images/1.png … 196.png
└── masks/1.png  … 196.png
```

本次下载的 ZIP 的 SHA-256 为 `05c4483010f29fd7d16a83e26612e600266596cf6bc0606779dd64d2bf72e9e4`。验证环境为 Python 3.9.13、NumPy 1.24.3、Pillow 9.2.0。数据模块可在 CPU 上运行。

```bash
python -m pip install "numpy>=1.24" "Pillow>=9.1"
```

直接读取 `configs/splits` 下的清单。路径相对于数据根目录，换机器只需更改根目录。数字文件名去掉前导零和可选的 p 前缀，如 `1.png` 对应 `etis-001`。每行保存 sample_id、image_path、mask_path，联调清单另有 split 列。

| 清单 | 样本数 | 用途 |
| --- | ---: | --- |
| train.csv | 137 | 三次微调共用 |
| val.csv | 30 | 按平均 Dice 选各自的权重 |
| test.csv | 29 | 四种方法统一正式评测 |
| smoke.csv | 3 | test 前三项，依次为 etis-049、etis-147、etis-022，仅检查接口和输出，禁止调参或重复计入总数 |

**划分限制**　本版压缩包只包含图像和掩膜，无法确认视频序列。按图像划分可能使相邻帧跨集合，报告中应注明这一限制，不能宣称序列独立。

## 复现与检查

```bash
python scripts/make_splits.py --root ../etis-data --seed 42 --output ../etis-check
git diff --no-index configs/splits ../etis-check
```

省略 `--output` 会更新仓库中的四份清单。默认检查 196 对文件，逐对解码，遇到缺配、重复 ID、尺寸不匹配或空前景时在写出前停止。已验证 196 对图像与真值均为高 966、宽 1225，三份主清单互斥且覆盖全部 ID。

按 ID 排序后用 Python 的 `random.Random(42).shuffle` 打乱，逐项分给目标数减去当前数量最大的集合。目标比例依次为 70%、15%、15%，并列时依次优先 train、val、test。数据种子始终为 42，训练种子 43、44 沿用同一份清单。

若获得可信的序列映射，准备带表头 `sample_id,sequence_id` 的 CSV，每个样本恰好一行。先在独立目录生成新版本。

```bash
python scripts/make_splits.py --root ../etis-data --sequence-map ../sequences.csv --output ../etis-grouped
```

分组模式先打乱序列，再按组大小降序稳定排序，整组分配并为每个集合保留至少一组。实际比例可能变化，清单增加 sequence_id。采用新划分时需统一替换清单、重新训练并重新评测。

## 预处理与坐标

```python
from src.data.dataset import ETISDataset
from src.data.preprocess import MODEL_SIZE, mask_bbox, prepare_input, scale_bbox

samples = ETISDataset("../etis-data", "configs/splits/smoke.csv")
for sample in samples:
    box = mask_bbox(sample.mask)
    model_box = scale_bbox(box, sample.original_size)
    restored = scale_bbox(model_box, MODEL_SIZE, sample.original_size)
    clean = prepare_input(sample.image)
    contrast = prepare_input(sample.image, sample.image.astype("float32") * 0.5 + 20)
    print(sample.sample_id, sample.original_size, model_box, clean.shape)
```

- 原图为 H×W×3 的 RGB uint8，真值为 H×W 的 uint8。灰度标签 0/1 直接保留，普通 8 位掩膜中大于 127 的像素为前景。评测始终使用原始真值。
- 报告注明**真值框提示下的分割评测**。基础框取全部前景的最小外接矩形，不加边距。左上角为原点，xyxy 采用左闭右开、上闭下开，右下边界为最大前景坐标加 1。原图到模型的 x 乘 1024/W，y 乘 1024/H，反向用倒数，全程保留浮点数。仅多提示方法在模型空间另做抖动。
- 先在原图上施加扰动并裁剪到 [0,255]。把干净原图始终放在第一个参数，扰动图放在第二个参数。按通道浮点双线性直接缩放到 1024×1024，无裁剪或填充。使用干净原图所有通道的最小值 lo 和最大值 hi，计算 `clip((x-lo)/max(hi-lo,1e-8),0,1)`。三张联调图按示例压缩对比度后，标准差均约为干净输入的 0.5 倍。
- 返回 float32 数组，形状为 (3,1024,1024)。推理时用 `torch.from_numpy(clean).unsqueeze(0)` 增加批次维度，框可用 `model_box[None, :]`。不要再做图像归一化。先将预测 logit 双线性恢复至原始 (H,W)，再执行 sigmoid 和概率聚合，统一以大于等于 0.5 判前景。
