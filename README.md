# 项目三第三组 · MedSAM 分割不确定性与扰动鲁棒性实验

本项目比较 MC Dropout、集成 SAM、Logit 熵和多提示投票熵四种像素不确定性估计方法。四种方法使用同一批评测样本，分别在干净、高斯伪影、对比度衰减和模糊四种条件下运行。本轮分工覆盖实验假设、数据、代码、评测、实验图表和复现说明。文献综述和课堂汇报 PPT 后续另行分工。

建议先用 **ETIS-LaribPolypDB** 完成二值息肉分割实验，数据集由全组在开工时确认。按课程要求使用已微调的 MedSAM 权重，实验阶段固定权重。E 在开工时确认是否有 3 份可用的独立微调 checkpoint。若缺少权重，由 E 向老师确认集成方案的处理方式，其余模块照常推进。

## 1. 成员与交付分支

仓库建议命名为 `medsam-uncertainty-group3`，默认分支为 `main`。建库后将本文中的 `YOUR-GITHUB-USERNAME` 全部替换为仓库所有者的 GitHub 用户名。若更改仓库名，也同步替换链接和命令中的仓库名。每个分支首次推送后，对应链接即可访问。成员验收时提交 **PR 链接和成果路径**，合并后的成果统一从 `main` 查看。

| 成员 | 负责模块 | GitHub 交付分支 | 首轮验收人 |
| --- | --- | --- | --- |
| A | 数据划分、预处理与基础 bbox | [exp/a-data](https://github.com/YOUR-GITHUB-USERNAME/medsam-uncertainty-group3/tree/exp/a-data) | C |
| B | 在线扰动与伪影区域标记 | [exp/b-perturbations](https://github.com/YOUR-GITHUB-USERNAME/medsam-uncertainty-group3/tree/exp/b-perturbations) | I |
| C | MedSAM 公共推理与 Logit 熵 | [exp/c-logit-baseline](https://github.com/YOUR-GITHUB-USERNAME/medsam-uncertainty-group3/tree/exp/c-logit-baseline) | D |
| D | MC Dropout | [exp/d-mc-dropout](https://github.com/YOUR-GITHUB-USERNAME/medsam-uncertainty-group3/tree/exp/d-mc-dropout) | C |
| E | 集成 SAM 与 checkpoint 来源 | [exp/e-sam-ensemble](https://github.com/YOUR-GITHUB-USERNAME/medsam-uncertainty-group3/tree/exp/e-sam-ensemble) | C |
| F | 多提示投票熵 | [exp/f-prompt-voting](https://github.com/YOUR-GITHUB-USERNAME/medsam-uncertainty-group3/tree/exp/f-prompt-voting) | C |
| G | 分割指标与算力测量 | [exp/g-segmentation-metrics](https://github.com/YOUR-GITHUB-USERNAME/medsam-uncertainty-group3/tree/exp/g-segmentation-metrics) | I |
| H | SegECE、像素 AUROC 与归一化 | [exp/h-uncertainty-metrics](https://github.com/YOUR-GITHUB-USERNAME/medsam-uncertainty-group3/tree/exp/h-uncertainty-metrics) | G |
| I | 联调、正式跑批与结果发布 | [exp/i-experiment-runner](https://github.com/YOUR-GITHUB-USERNAME/medsam-uncertainty-group3/tree/exp/i-experiment-runner) | K |
| J | 案例图与分区域统计 | [exp/j-case-analysis](https://github.com/YOUR-GITHUB-USERNAME/medsam-uncertainty-group3/tree/exp/j-case-analysis) | B |
| K | 实验假设、定量图表与假设校验 | [exp/k-result-analysis](https://github.com/YOUR-GITHUB-USERNAME/medsam-uncertainty-group3/tree/exp/k-result-analysis) | H |

## 2. 各成员任务与验收

以下路径为本项目约定的交付位置。代码放 `src/` 和 `scripts/`，配置放 `configs/`，可提交的小型结果放 `results/`，实验说明放 `docs/`。

| 成员 | 要完成的任务 | 要交付的东西 | 交接与验收 |
| --- | --- | --- | --- |
| **A** | 配对图像和真值掩膜，固定随机种子生成 train、val、test 索引。实现预处理、1024×1024 输入和基础 bbox 生成，记录提示框来源与坐标规则。 | `src/data/`、`configs/splits/`、`docs/data.md` | 向 B、C、F、I 提供样本 ID、原图尺寸、图像、真值、bbox 及坐标变换信息。验收时检查划分无重叠，图像、真值与 bbox 对齐，同一配置能复现索引。 |
| **B** | 在线生成高斯伪影、对比度衰减和模糊。统一扰动参数和随机种子规则，记录高斯伪影的位置与区域。 | `src/perturbations/`、`configs/perturbations.yaml`、`docs/perturbations.md` | 向 I 提供按样本 ID、扰动条件和种子复现同一张图的接口，向 J 提供与原图对齐的伪影区域标记。验收时检查干净与扰动图一一对应，扰动保持图像尺寸与标注坐标。 |
| **C** | 加载固定的 MedSAM 权重，封装公共前向推理与尺寸恢复流程。实现单次推理的 Logit 熵基线。 | `src/inference/common.py`、`src/inference/logit_entropy.py`、`docs/inference-interface.md` | 向 D、E、F 提供模型加载和推理接口，向 H、I 提供标准输出。验收时用同一小样本确认预测掩膜、概率图和不确定性图均与原图同尺寸。 |
| **D** | 在推理期间启用 Dropout，按指导书配置采样，记录插入位置、Dropout 率、采样次数、种子和采用的不确定性统计量。 | `src/inference/mc_dropout.py`、`configs/mc_dropout.yaml`、`docs/mc-dropout.md` | 按 C 的接口向 I 提供方法入口。验收时检查随机采样确有变化，固定种子可以复现输出，记录的方法配置与实际运行一致。 |
| **E** | 确认 3 份独立微调的 checkpoint，记录来源和获取方式。实现集成概率均值和像素方差。 | `src/inference/sam_ensemble.py`、`configs/sam_ensemble.yaml`、`docs/checkpoints.md` | 按 C 的接口向 I 提供方法入口，向 G 说明实际模型加载方式及计入测量的资源。验收时检查模型来源、加载配置和输出可追溯。若权重缺失，在 Issue 中登记缺项与实验影响。 |
| **F** | 以 A 提供的基础 bbox 为起点，生成多组扰动提示，计算像素前景投票比例和投票熵，记录扰动幅度和种子。 | `src/inference/prompt_voting.py`、`configs/prompt_voting.yaml`、`docs/prompt-voting.md` | 按 C 的接口向 H、I 交付输出并说明概率图的定义。验收时检查提示框有效、采样可复现，且相同像素上的一致投票对应零投票熵。 |
| **G** | 实现 Dice、IoU、HD95。统一单图推理时间、峰值显存的测量范围，记录设备、预热、计时与显存统计口径。 | `src/evaluation/segmentation.py`、`src/evaluation/benchmark.py`、`docs/benchmark.md` | 向 I 提供可批量调用的接口。验收时核对空掩膜等边界情况、指标单位，以及四种方法的算力统计使用同一口径。 |
| **H** | 实现 SegECE、像素 AUROC 和不确定性归一化。确定 SegECE 的置信度定义、分箱、像素统计范围，以及 AUROC 只有单类像素时的记录方式。 | `src/evaluation/uncertainty.py`、`configs/metrics.yaml`、`docs/metrics.md` | 向 C–F 说明概率与风险分数的字段要求，向 I 交付统一评测接口。验收时检查 SegECE 使用约定的预测置信度，AUROC 用不确定性分数识别错分像素，缺失值与有效分数可区分。 |
| **I** | 整合 A–H 的模块，用少量样本验通四种方法和四类输入。统一正式跑批，保留逐样本结果、汇总表、配置和运行版本。 | `scripts/run_experiment.py`、`configs/experiment.yaml`、`results/metrics/per_sample.csv`、`results/metrics/summary.csv`、`docs/reproduce.md`、`docs/run-record.md` | 向 J 提供预测产物位置及索引，向 K 提供统一指标表。验收时核对预期的 16 组方法与条件组合、样本 ID 配对、失败项和复现命令。缺失组合记录实际原因。 |
| **J** | 按失败模式选取典型案例，对照原图、真值、预测掩膜和四种热力图。比较同一样本扰动前后的变化，统计病灶边界、伪影区与背景的均值和分位数。 | `scripts/plot_cases.py`、`results/cases/`、`docs/case-analysis.md` | 使用 I 的统一预测和 B 的伪影区域标记。验收时检查图中标注样本 ID、方法和条件，记录选样依据并统一可比图的色标。 |
| **K** | 正式实验前确认可检验的假设与判定指标。基于 I 的结果制作方法对比、扰动前后变化和算力开销图表，逐条核对假设。 | `docs/hypotheses.md`、`docs/hypothesis-check.md`、`scripts/plot_summary.py`、`results/summary/` | 前置假设先开 PR，正式实验后再提交图表和校验结论。验收时核对表图与原始汇总表一致，写清指标方向、变化计算方式和每条结论的证据。 |

## 3. 联调顺序与数据约定

1. **开工。** A 先给出几个可用于联调的样本和固定 bbox。C 先给出公共接口和 Logit 熵基线。E 并行确认集成权重，K 在正式跑批前提交假设和判定规则。
2. **单模块验收。** B、D–H 按约定交接口和样例。C–F 每种方法统一接收图像和基础 bbox，输出原图尺寸的 `pred_mask`、`prob_map`、`uncertainty_map`。各方法的概率图含义由方法负责人写清，由 H 确认如何转换为 SegECE 所需置信度。F 在自己的模块内生成多组提示。
3. **小样本联调。** I 用同一批样本跑通方法与扰动组合。确保同一个 `sample_id` 在不同条件下可配对，四种方法在同一扰动条件下读到同一张图。I 负责定位失败步骤，各模块负责人修复自己的代码。
4. **正式跑批。** I 使用验收通过的提交统一生成结果，记录提交号、数据划分、checkpoint 标识、随机种子、软硬件环境、参数与失败项。逐样本表至少包含 `sample_id`、`split`、`method`、`condition`、`severity`、`dice`、`iou`、`hd95`、`segece`、`pixel_auroc`、`time_ms`、`peak_memory_mb` 和 `status`。汇总表注明有效样本量与指标汇总口径，额外强度档位按实验计划加入。
5. **结果验收。** J 以 I 的预测产物制图，K 以同一次运行的指标表做定量分析。I 在 `docs/reproduce.md` 记录真实的安装、权重配置、运行和出图命令，并在本 README 增加复现入口链接。

原始数据集、模型权重、完整预测缓存和环境密钥存放在仓库外。仓库内提交获取说明、版本或校验信息，以及允许共享的小型结果。开始跑批前，在 `.gitignore` 中加入本地数据、权重和运行缓存目录。`results/` 保留可评审的实验成果。

## 4. 建立 GitHub 仓库并邀请成员

### 仓库管理员操作

1. 打开 [GitHub 新建仓库](https://github.com/new)。选择自己的账号作为 Owner，仓库名填写 `medsam-uncertainty-group3`。建议选 **Private**，开启 **Add README**，可同时选择 Python `.gitignore`，然后创建仓库。确认默认分支为 `main`。 [GitHub 建库文档](https://docs.github.com/en/repositories/creating-and-managing-repositories/creating-a-new-repository)
2. 编辑 GitHub 上的 `README.md`，粘贴本文，替换仓库所有者和仓库名，提交到 `main` 作为初始版本。
3. 在仓库打开 **Settings → Collaborators → Add people**，按 GitHub 用户名邀请其余成员。成员接受邀请后即可访问并推送自己的分支。 [GitHub 邀请协作者文档](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/inviting-collaborators-to-a-personal-repository)
4. 把仓库首页链接、成员代号和分支表发到小组群。建议在 **Issues** 为 A–K 各建一个任务并指派负责人，由管理员或指定合并人合并通过评审的 PR。若套餐支持，可为 `main` 开启分支保护并要求 PR 审核。 [GitHub 分支保护文档](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches)

### 小组成员操作

接受邀请后，首次把仓库克隆到电脑。下面以 A 为例，其余成员使用表中的分支名。将 `YOUR-GITHUB-USERNAME` 换成仓库所有者用户名，HTTPS 登录时按 Git 提示完成 GitHub 认证。

```powershell
git clone https://github.com/YOUR-GITHUB-USERNAME/medsam-uncertainty-group3.git
cd medsam-uncertainty-group3
git switch main
git pull --ff-only origin main
git switch -c exp/a-data
```

完成修改后，检查状态并提交自己的成果。以下路径对应 A 的交付物。

```powershell
git status --short
git add -- src/data/ configs/splits/ docs/data.md
git diff --cached --stat
git commit -m "A: 完成数据划分、预处理与基础提示框"
git push -u origin exp/a-data
```

GitHub 页面点击 **Compare & pull request**，确认 **base 为 `main`**，**compare 为自己的交付分支**。标题示例为 `[A] 数据划分与预处理`。PR 正文列明交付路径、运行与验证方法、验证结果、后续需要接入的人。有对应 Issue 时可在最终交付 PR 写 `Closes #编号`。按分工表请同学评审，修改后继续推送同一分支，PR 会自动更新。 [GitHub 创建 PR 文档](https://docs.github.com/en/pull-requests/how-tos/create-pull-requests/creating-a-pull-request)

如果接手的是已有远端分支，先执行 `git fetch origin`，再用 `git switch --track origin/exp/a-data` 建立本地跟踪分支。若自己已有该本地分支，直接 `git switch exp/a-data`。若一个任务分阶段交付且前一阶段已合并，下一阶段从最新 `main` 开分支，可沿用成员前缀并加上阶段后缀，例如 K 的 `exp/k-result-analysis-final`。把后续 PR 链接补到对应 Issue。

### 提交与合并约定

- `main` 保存已评审成果。平时在自己的分支提交，跨成员文件先和负责人约定修改范围。公共推理接口由 C 维护，评测与跑批接口分别由 G、H、I 维护。
- 每个 PR 聚焦一项可验收的改动。评审人按上表验证输入输出和运行说明，通过后由管理员或指定合并人合并。其他成员通过更新 `main` 获取已验收的依赖。
- 任务卡贴上 PR 链接、成果路径和复现命令。遇到权重缺失、接口变更或正式跑批失败时，在对应 Issue 写明影响和待解决事项，方便下游成员继续工作。
