# D · MC Dropout

## 推理位置与计时

在项目根目录按 C 的公共接口加载模型。总配置中 `methods.mc_dropout.checkpoint` 固定为 `seed42`，权重路径取自 `checkpoints.seed42`。若仅提供解码器权重，还需指定 `methods.mc_dropout.base_checkpoint`。设备、精度、阈值沿用 C 的总配置字段，实验种子读取顶层 `seed`。

```python
from src.inference.mc_dropout import MCDropout

runner = MCDropout()  # 一次性加载，不计入单图耗时
result = runner(image, bbox_1024, original_size, sample_id=sample_id)
```

对预处理后的单张图像计时，覆盖整个 `runner(...)` 调用。每个条件单独编码一次，十次解码共用同一个 1024 坐标系下的基础框。模型保持 eval，关闭梯度。

唯一启用随机失活的位置是 `src/inference/mc_dropout.py` 中 `predict_mc_dropout` 调用 `decode_logits` 前的图像特征，对应 `mask_decoder.image_embeddings`。每次从原始特征出发，逐元素以 0.1 的概率置零，保留值除以 0.9。提示特征、模型层和权重均保持不变。

## 输出与方差

第 t 次解码得到的 logit 先以双线性插值恢复至原图高宽，再做 sigmoid 得到前景概率 pₜ。三个输出均为原图大小的二维数组。

| 字段 | 逐像素定义 |
| --- | --- |
| `prob_map` | μ = Σ pₜ / 10，float32 |
| `pred_mask` | μ ≥ 0.5 时为 1，否则为 0，uint8 |
| `uncertainty_map` | Σ (pₜ − μ)² / 10，float32 总体方差，保留原值 |

## 随机状态与复现检查

将 `mc_dropout:{seed}:{sample_id}` 按 UTF-8 编码，取 SHA-256 摘要前 8 字节的大端整数初始化当前设备的独立生成器。每次单图调用初始化一次，连续抽取十个掩膜。同一样本跨条件使用相同的随机序列。若整张图所有像素的概率方差均为零，入口报错并给出样本 ID。

在 PyTorch 2.5.0、CPU、fp32 下用模拟模型和全一输入检查，实验种子为 42，样本标识为 `etis-049`。单次调用编码 1 次、解码 10 次，恢复至 13×17 后最大概率方差约为 0.01140。均值和总体方差与 NumPy 独立计算结果在绝对误差 1e-6 和 1e-7 内一致，阈值掩膜一致。重复调用的三个输出逐元素相同，CPU 全局随机状态未改变。

真实 MedSAM 权重和 ETIS 样本尚未验证。联调时固定权重、设备、软件环境、精度与实验种子，对 `smoke.csv` 每个样本的干净图及三种中档扰动分别用相同输入和基础框调用两次，检查每次存在非零方差、三个输出与原图对齐且两次结果一致。
