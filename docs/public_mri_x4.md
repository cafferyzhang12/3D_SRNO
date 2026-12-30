# IXI T2 与 fastMRI Knee 单对比度 ×4 实验

每个数据集分别初始化 V6 GeometricFlowSR25D。保留局部二阶几何、条件流匹配、两步确定性读出和细节监督。训练全参数，从零拟合新数据的 TRAIN 几何和归一化统计。两个数据集都不导入旧队列的权重或选择阈值。每个作业只训练主模型，使用三张 A800，验证和测试均关闭 TTA。

## 实验协议

| 项目 | IXI T2 | fastMRI Knee |
|---|---|---|
| 原始数据 | [IXI T2](https://brain-development.org/ixi-dataset/) 的原生轴向 NIfTI | [NYU fastMRI](https://fastmri.med.nyu.edu/) 单线圈 HDF5 的 `reconstruction_esc` |
| 选择 | 每位受试者一例。要求 256×256，轴向，至少 100 层 | 保留非脂抑 PD、320×320，排除其他序列 |
| 划分 | 按受试者约 70% / 20% / 10%，种子 42 | 官方 train 内约 90% / 10% 训练和验证。官方有真值的 val 作为独立论文测试集，排除官方隐藏真值 test |
| 预处理 | 全体积 N4ITK、SynthStrip v1 去颅骨，再取中央 100 层 | 保留整例实值幅度图 |
| 归一化 | 每个保留体积单独 min-max 到 [0,1] | 同左 |
| HR → LR | 256² → 64²，PyTorch 抗混叠 bicubic，align_corners 关闭 | 320² → 80²，实值周期傅里叶重采样，折叠新 Nyquist 频率 |
| 训练 | 7 层及 5 层整幅，初始每卡 batch 32 | 7 层及 5 层整幅，初始每卡 batch 24，关闭改变采样相位的翻转增强 |

IXI 使用 3 倍缩小网格、200 bins 的 Otsu 前景和四级 N4。将估计的偏场应用回原始网格。SynthStrip 在 1 mm LIA 网格预测有符号距离，回到原始坐标后按 1 mm 阈值、最大连通域及填洞确定脑区。预处理权重仅生成脑掩膜。超分辨率网络始终只接收 LR。HR 转 uint16 后模拟 LR，输出范围截断到 [0,1] 并四舍五入到 uint16。记录截断比例。

fastMRI 优先使用 `subjects.csv`（两列 `filename,subject_id`）或文件内受试者信息。缺少身份映射时会警告并按文件名分组，仅能证明扫描文件不交叉。检查 `protocol.json` 的 `subject_sources` 后再描述划分单位。该实验模拟图像域超分辨率，未从原始复数多线圈测量进行加速重建。

### 比较范围

- [CHARMS，数据准备与表 3](https://www.mdpi.com/1424-8220/26/2/738) 使用相同的主要 IXI 预处理步骤、放大倍数和受试者划分比例。未核实其具体病例名单、插值库、掩膜、评价窗口和平均方式。结果适合在列明差异后对照，不能仅据绝对数值宣称同榜领先。
- [Partial Diffusion Models，表 I 和 IV](https://kaizhao.net/publications/tmi2025mri.pdf) 的 fastMRI 膝关节实验使用 DICOM、不同划分和 k 空间零填充。这里是单线圈 HDF5 幅度图降采样，轴向尺寸相同不保证任务一致。
- 严格同协议比较需要相同的受试者、HR 预处理、LR 合成、指标实现和汇总规则。保留原始协议、逐例标识和逐例分数便于核对。

## 运行

使用带有工程依赖和预先验证的感知特征权重的 `fundiff` 环境。额外 Python 包见 `pyproject.toml` 的 `public` 选项。也可将仅预处理需要的 SimpleITK 和 nipreps-synthstrip 安装到项目的 `tmp/ixi_prep/deps`。集群脚本使用现有的 `.cluster/env.sh`。在登录节点只安装依赖、传输文件、检查元数据和提交作业。所有数据处理、校验、三卡预检、训练及测试都在分配的计算节点执行。

- IXI 源文件为 `$HOME/data/IXI_T2/IXI-T2.tar`，旁边放置本地生成的 `IXI-T2.tar.sha256`。将 [SynthStrip 官方主模型 v1](https://surfer.nmr.mgh.harvard.edu/docs/synthstrip/) 放在项目的 `cache/public/synthstrip.1.pt`。加载前核验摘要。
- fastMRI 需要研究者取得授权。原始单线圈文件目录为 `$HOME/data/fastMRI_Knee/singlecoil_train` 和 `$HOME/data/fastMRI_Knee/singlecoil_val`。不得将数据、签名链接、身份映射或实验缓存提交到代码仓库。
- 每次提交指定一个未使用的运行名。下列命令是两个独立的实验入口，分别在数据准备完毕时执行。

```bash
bash scripts/submit_mri_public.sh ixi_t2 ixi_t2_x4_01
bash scripts/submit_mri_public.sh fastmri_knee fastmri_knee_x4_01
```

每次作业先核验 GPU 和数据，生成配对集到对应数据目录的 `xy4/<run>`。中间缓存位于项目 `tmp/<run>` 和 `tmp/j<job>`。保留正在使用的缓存直至作业完成。预检以两阶段实际输入编译并反向传播，要求几何、流和细化模块梯度有效、整组验证完成、每卡显存预留不超过 68 GiB。若超限则按候选列表降低 batch。

训练第 1 阶段 12 轮，每轮采样 73,728 个整幅片组，第 2 阶段 6 轮，每轮 36,864 个。每个数据集按其自身全部 VAL 的 SSIM 选 EMA，依次以更小的 LPIPS、FID 和更高的 PSNR 打破平局。只在训练结束后评估一次完整留出集。训练清单只含 TRAIN/VAL，完整清单由训练前的 SHA-256 锁定，测试前核对病例身份、切片数及文件元数据。

### IXI T2 高频修正实验

第三个参数指定已完成的 IXI 运行。下面的命令会创建新运行，复用锁定的病例、配对图和训练集缓存。提交前保留旧运行目录以及 `tmp/<旧运行名>/train_cache`。

```bash
bash scripts/submit_mri_public.sh ixi_t2 ixi_detail_01 ixi_t2_x4_a101e81
```

新运行以 `configs/mri_ixi_detail_transport.yaml` 覆盖旧配置，重新拟合训练集几何并从头训练，保持两阶段采样预算和验证选模规则。旧模型权重不参与训练。几何拟合的采样点一半均匀选取，一半按低分辨率梯度强度加权。根据低分辨率图的结构张量和二阶导数预测高频，在两次提升至高分辨率网格时只修正每个 4×4 块的均值，保留其余 15 个 Haar 系数。第一步学习路径中点，第二步读取实际中点、方向曲率及越界反馈，学习修正剩余误差。

训练和推理都执行 24 次带加速的范围与观测交替校正。最后的范围限制可能改变高频并留下观测残差。训练记录 `bounded_lr_mae` 和 `bounded_lr_peak`，同时在最终重建上监督前景强边缘的强度与有向梯度、纹理结构和对比度。`transport_nmse_gain` 为正说明当前批次在最终范围校正前的高频坐标误差从中点到终点有所降低。它不能替代留出集指标。

测试后，`test/central_slices/` 保存各病例中央切片，`test/comparison.json` 对相同协议和病例的两次结果做配对比较。病例级区间按受试者重采样。全图合并 PSNR 与病例平均 PSNR 的统计口径不同。测试比较只用于报告，不能回选权重。

### IXI T2 两尺度细节恢复

在已完成的高频修正实验上指定第四个参数 `pyramid`。启动脚本从上轮配置读取配对图和训练缓存所属运行名。比较对象仍是第三个参数指定的实验。下例要求保留初次实验的配对图、训练缓存和上一轮的协议与测试报告。

```bash
bash scripts/submit_mri_public.sh ixi_t2 ixi_pyr_01 ixi_detail_ce6dccd pyramid
```

- `configs/mri_ixi_pyramid.yaml` 在上轮配置基础上从头训练。保留相同的病例、退化算子、两步求解、验证选模和独立测试流程。每个训练病例沿深度分三段，每段取连续七层，按每段 64 个位置拟合几何，每例共 192 个。几何拟合与训练均不读 TEST 图像。
- 流宽度从 48 增到 64，第二步将流形坐标解码为物理 Haar 系数。先修正含 DC 在内编号为 1、4、5 的三个细节带（从 0 编号且排除 DC），再把剩余十二个方向分量换到四个 2×2 子块上细化。相邻层匹配在 LR 上进行，允许 ±1 个像素的平移。特征差按局部匹配质量加权，保留本层回退项，避免直接拷贝相邻层的高频系数。
- 在最终重建上增加非强边缘前景的归一化平方误差，以及预测和真值相邻层差分之间的误差。前者沿深度使用带下限的 Hann 权重。后者保留真值中组织的真实层间变化。原有强边缘、纹理与观测监督继续生效。
- 新训练为 16 + 8 轮，三卡每卡 32 组，合计 15,360 步。预检按阶段选择编码器激活重算策略，保持每步 96 组。任何一张卡峰值预留显存超过 68 GiB 都会触发重试或停止。第二阶段有足够余量时会试测仅对高分辨率细化模块重算，按吞吐量选择。记录每个阶段的实测配置与显存，预检权重不参与训练。
- `pyramid_gain` 表示两尺度修正前后、最终范围校正前的高频 NMSE 差。`bounded_step_gain` 比较同一训练样本的中点与终点都经过范围和观测校正后的图像 MSE，每卡每步取第一组。`bounded_midpoint_mse` 记录对应中点误差。正收益表示误差降低。训练诊断无法单独证明测试集上的因果贡献。

相较前一轮，模型和训练预算均有变化。最终配对报告衡量整个方案的变化。复用同一测试集进行迭代时，应披露这个事实，另用未参与开发的独立数据确认泛化能力。

### IXI T2 重叠 Haar 细节恢复与观测校正

上一轮 `ixi_pyr_eab23b1` 的 58 例测试中，12 个细尺度频带合计占全图平方误差约 50.9%。以该轮 EMA 复查 4 例验证数据，每例 3 个相互重叠的五层窗口，共 60 次切片预测、36 张不同切片。最细对角分量的均方根幅度约为真值的 68%，但与真值的归一化内积仅约为 0.64。把这部分预测统一放大 10% 会使对应误差上升约 1.8%。这些片段用于定位问题，不能代替整套验证或独立测试。

运行下列命令可复用原始配对数据、病例划分与上轮训练日程。主模型从头训练，预检权重和上轮权重均不参与初始化。

```bash
bash scripts/submit_mri_public.sh ixi_t2 ixi_phase_01 ixi_pyr_eab23b1 phase ixi_t2_x4_a101e81
```

- `configs/mri_ixi_phase.yaml` 启用重叠 Haar 修正。两步几何流与两尺度输出保留。新分支读取已包含低频基底的实际重建、LR 编码特征和局部流形上下文，在所有有效 2×2 窗口的四种起点上预测带符号的水平、垂直和对角修正。局部结构张量引导方向门控，并将二阶导数分解到沿组织和跨组织的方向。三层门控卷积融合邻域和相邻切片，空白区域由 LR 支持度抑制。
- 合成时用分析算子的转置叠加各窗口的贡献，按四重重叠缩放。再从修正量中减掉经 bicubic 降采样及其右逆还原的部分。这样在限制灰度范围之前，修正量对 LR 线性观测近似为零。各阶段均使用整幅图，训练和推理共用这一读出过程。
- 对 12 个细节带按 TRAIN 标准差做有上限的加权。四种起点分别计算带符号的误差，避免窗口数量影响权重。用局部预测与真值细节的内积衡量对比度不足，只惩罚沿真值方向的缺失量，和真值无关的能量无法直接降低该项。原有图像误差和频带误差继续约束过冲。
- 旧解在上述验证片段上约 97% 的绝对回投误差落在 LR 小于 0.001 的位置。加入裁剪后和最终输出上超过半个 16 位灰阶的误差监督。校正器先保留 24 次迭代的解，再追加 16 次，逐切片比较。只有平均绝对误差降低且最大绝对误差不增加，才采用新解。这个保证只适用于同一输入的两次求解。小样本上单独更换求解器，平均误差从 5.76e-7 下降到 6.59e-8，最大误差从 2.48e-4 下降到 6.83e-5，逐片平均 PSNR 下降约 0.0024 dB。
- 流模块包含新分支，学习率统一取主学习率的 1.1 倍。保持每卡 32 组与 15,360 次更新。三卡预检分别测量两个阶段的显存与吞吐，显存紧张时增加编码器重算组数。正式训练日志的 `phase_prior_mse` 与 `phase_mse_gain` 测量同一个训练样本在修正前后经过相同最终校正的差异，正增益表示改善。`dc_clip_mae` 表示直接裁剪后的误差，`bounded_lr_mae` 与 `bounded_lr_peak` 是校正后结果。正式日志只记录主进程的抽样值，选模仅依据验证集。

## 结果阅读

每次作业的 `runs/mri/v6/<run>/` 保存这些记录。

- `protocol.json` 和 `cohorts.json` 记录划分、排除项、观察算子和病例分组。
- `selected.json` 与 `formal.yaml` 记录硬件预检、实际 batch 和训练超参数。预计小时数不含排队、准备和最终 TEST。
- `history.json` 记录训练和验证。`best.pt` 为选中权重。`test/test.json` 保存 TEST 覆盖范围、指标及逐病例明细。
- `psnr` 用全体像素的合并 MSE 计算。`mean_slice_psnr` 和 `case_macro_psnr` 分别逐片和逐例平均。SSIM 使用单位动态范围，报告切片均值和病例宏平均。背景像素包含在全图指标中。完全一致的切片单独计数，计算逐片 PSNR 时 MSE 下限为 1e-30。
- 模型对整幅图使用与合成数据相同的可分离算子及其右逆，饱和 LR 使用单侧约束。原始配置执行八次范围裁剪和观测校正，最后一次裁剪可能留下误差。`observation_mean_abs_error`、`observation_max_abs_error` 在实际保存的重建图上复核。半个 16 位灰阶是量化参考，不代表对最终误差的硬上限。

## 数据及工具署名

IXI 数据来自 [IXI – Information eXtraction from Images，EPSRC GR/S21533/02](https://brain-development.org/ixi-dataset/)，适用 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)。使用 [Hoopes 等，SynthStrip，NeuroImage 2022](https://surfer.nmr.mgh.harvard.edu/docs/synthstrip/) 及 [NiPreps 的 PyTorch 模型实现](https://github.com/nipreps/synthstrip)。fastMRI 数据的使用和署名须遵守 [NYU fastMRI 数据协议](https://fastmri.med.nyu.edu/)。
