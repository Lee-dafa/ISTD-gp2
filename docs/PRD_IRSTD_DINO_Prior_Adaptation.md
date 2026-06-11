# 大模型驱动的红外小目标检测系统 PRD

## 1. 文档信息

- 项目名称：基于 DINOv2 与红外先验适配的红外小目标检测
- 项目类型：本科毕业设计 / 科研原型系统
- 核心任务：红外小目标分割检测
- 当前阶段：网络结构设计与最小可运行 baseline 搭建前
- 文档版本：v0.1
- 更新时间：2026-05-08

## 2. 项目背景

红外小目标检测是红外搜索与跟踪、无人机预警、远距离弱目标感知等场景中的关键任务。该任务通常面临目标尺寸极小、纹理信息弱、信噪比低、背景复杂、目标形态不稳定等问题。

传统 IRSTD 网络通常依赖 CNN 局部卷积建模，在局部纹理和细节恢复方面具有优势，但存在以下不足：

- 感受野有限，难以充分建模长距离背景关系；
- 泛化能力较弱，跨场景、跨数据集表现容易下降；
- 对复杂云层、海面、地面杂波等背景适应性不足；
- 深层下采样过程中，小目标特征容易被削弱或丢失。

视觉基础模型如 DINOv2 具有较强的特征表达能力、全局建模能力和自然图像先验，但其训练数据主要来自自然图像，不能直接适应红外小目标检测任务。因此，本项目的核心科研问题是：

> 如何利用红外物理先验引导视觉基础模型完成红外领域适配，使 DINOv2 更关注红外异常区域，从而提升红外小目标检测性能？

## 3. 产品目标

本项目目标是构建一个以 DINOv2 为主干、以红外先验为适配引导的小目标检测框架，实现从红外图像到目标分割掩码的端到端训练与推理。

核心目标：

- 搭建可训练、可验证、可扩展的 IRSTD 检测代码框架；
- 实现 `DINOv2Encoder + Decoder` 的最小 baseline；
- 设计红外先验模块，提取局部对比度、亮度异常和背景抑制响应；
- 设计先验引导融合模块，将红外先验注入 DINOv2 特征；
- 在 IRSTD 数据集上完成对比实验和消融实验；
- 为后续 SAM prompt 精修模块预留接口。

## 4. 非目标范围

当前阶段不优先追求以下内容：

- 不从零训练视觉基础模型；
- 不将 SAM 作为第一阶段核心模块；
- 不优先实现复杂多模型集成；
- 不以工程部署、边缘端加速为主要目标；
- 不把论文创新点放在单纯替换解码器或堆叠模块上。

SAM 模块在本项目中定位为第四阶段扩展实验，不作为主干创新的必要组成部分。

## 5. 核心论文假设

本项目的主要研究假设如下：

1. DINOv2 的全局语义特征可以弥补传统 IRSTD 网络全局建模能力不足的问题。
2. 红外物理先验可以缓解自然图像基础模型与红外图像之间的领域差异。
3. 使用红外先验对 DINOv2 特征进行空间或通道重标定，可以使模型更加关注红外异常区域。
4. 多尺度小目标解码器可以恢复 DINOv2 patch-level 特征中丢失的空间细节。
5. DINOv2 检测结果可以进一步转化为 prompt，为 SAM 精修提供候选区域。

## 6. 总体技术路线

系统整体采用双分支适配结构：

1. 输入红外图像；
2. DINOv2 分支提取全局特征和长程依赖；
3. 红外先验分支提取局部对比度、亮度异常、背景抑制等先验响应；
4. Prior-Guided Fusion 模块将先验信息注入 DINOv2 特征；
5. 小目标解码器恢复高分辨率预测图；
6. 输出红外小目标分割 mask；
7. 可选地将预测结果转化为点、框或 mask prompt，输入 SAM 进行精修。

建议论文中的主线表述为：

> 本文提出一种红外先验引导的视觉基础模型适配框架，通过局部物理先验对 DINOv2 全局特征进行重标定，使自然图像基础模型能够适应红外小目标检测任务。

## 7. 阶段规划

### 7.1 第一阶段：最小可运行 baseline

目标：完成从数据读取到训练推理的最小闭环。

模块链路：

```text
Dataset -> DINOv2Encoder -> SimpleDecoder -> train.py
```

功能要求：

- 支持红外图像和二值 mask 成对读取；
- 支持训练集、验证集划分；
- 支持 DINOv2 作为 frozen encoder；
- 支持简单上采样解码器；
- 支持 BCE、Dice 或 BCE + Dice 损失；
- 支持保存权重、日志和预测可视化结果；
- 支持基础指标统计。

验收标准：

- 能在一个 IRSTD 数据集上完成完整训练；
- 训练 loss 可以正常下降；
- 能输出预测 mask；
- 能计算 IoU、nIoU、F1 等基础指标。

### 7.2 第二阶段：加入红外先验适配

目标：实现论文核心创新模块。

模块链路：

```text
Dataset
  -> DINOv2Encoder
  -> LocalContrastPrior
  -> PriorGuidedFusion
  -> SimpleDecoder
  -> train.py
```

建议实现的红外先验：

- 局部对比度先验：中心区域与邻域背景差异；
- 亮度异常先验：目标相对背景的显著响应；
- 背景抑制先验：利用平滑或形态学操作估计背景并相减；
- 梯度/边缘先验：突出目标周围微弱突变；
- 多尺度先验：使用不同窗口大小适应不同目标尺度。

融合方式建议：

- prior-guided spatial attention；
- prior-guided channel gating；
- DINO 特征与 prior feature concat 后卷积融合；
- CNN local branch 与 DINO global branch 双分支融合；
- adapter 风格轻量参数适配。

验收标准：

- 相比第一阶段 baseline，指标有可解释提升；
- 能可视化 prior map；
- 能证明 prior 对目标区域有更强响应；
- 能完成至少一组消融实验。

### 7.3 第三阶段：增强解码器

目标：提升小目标细节恢复能力。

模块链路：

```text
Dataset
  -> DINOv2Encoder
  -> LocalContrastPrior
  -> PriorGuidedFusion
  -> DNANet-style Decoder
  -> train.py
```

设计方向：

- 引入多尺度特征融合；
- 引入密集连接，减少小目标特征丢失；
- 引入轻量注意力模块，提高小目标响应；
- 保持解码器服务于主线创新，避免喧宾夺主。

验收标准：

- 相比 SimpleDecoder 指标提升；
- 小目标漏检率下降；
- 边界或目标区域预测更完整；
- 参数量和推理速度保持在可接受范围内。

### 7.4 第四阶段：大模型扩展与 SAM 精修

目标：探索 DINOv2 检测结果与 SAM prompt learning/refinement 的结合。

模块链路：

```text
DINOv2 + Prior Detection
  -> Prompt Generator
  -> SAM Refinement
  -> Refined Mask
```

候选 prompt 形式：

- 根据预测 mask 生成 bounding box；
- 根据高响应区域生成 positive point；
- 根据背景区域生成 negative point；
- 使用粗分割 mask 作为 mask prompt。

定位：

- 作为扩展实验或未来工作；
- 不作为毕设主线必须完成的模块；
- 若时间充足，可验证 SAM 对红外小目标边界精修是否有效。

## 8. 功能需求

### 8.1 数据集模块

需求编号：FR-DATA-001

系统应支持 IRSTD 数据集读取，包括红外图像、二值标签、文件名索引和基础增强。

基本功能：

- 图像读取；
- mask 读取；
- resize 或 crop；
- normalization；
- train/val/test split；
- 可选数据增强：翻转、旋转、随机裁剪、亮度扰动。

### 8.2 DINOv2 编码器模块

需求编号：FR-ENC-001

系统应支持加载 DINOv2 作为图像编码器，输出 patch-level 特征。

基本功能：

- 支持 frozen DINOv2；
- 支持后续 adapter fine-tuning；
- 支持不同模型规模配置；
- 输出适配解码器的 feature map。

### 8.3 红外先验模块

需求编号：FR-PRIOR-001

系统应实现红外物理先验提取模块，输出与输入图像空间对齐的 prior map。

基本功能：

- 局部对比度计算；
- 背景估计与背景抑制；
- 多尺度 prior 融合；
- prior map 归一化；
- prior map 可视化保存。

### 8.4 先验引导融合模块

需求编号：FR-FUSION-001

系统应实现将红外先验注入 DINOv2 特征的融合模块。

基本功能：

- 支持 prior map 下采样到 DINO 特征尺度；
- 支持空间注意力或通道门控；
- 支持与 DINO feature 融合；
- 支持消融开关。

### 8.5 解码器模块

需求编号：FR-DEC-001

系统应支持从融合后的特征恢复高分辨率分割 mask。

基本功能：

- 第一阶段支持 SimpleDecoder；
- 第三阶段支持 DNANet-style Decoder；
- 支持多尺度上采样；
- 输出与标签尺寸一致的 prediction mask。

### 8.6 训练与评估模块

需求编号：FR-TRAIN-001

系统应提供完整训练、验证、测试流程。

基本功能：

- 支持配置化训练；
- 支持 loss 选择；
- 支持 checkpoint 保存；
- 支持 best model 保存；
- 支持日志记录；
- 支持指标计算；
- 支持预测图保存。

### 8.7 可视化模块

需求编号：FR-VIS-001

系统应支持保存模型预测和中间响应图。

基本功能：

- 原图；
- GT mask；
- predicted mask；
- prior map；
- overlay 图；
- failure case 可视化。

## 9. 非功能需求

可复现性：

- 所有实验应通过配置文件管理；
- 固定随机种子；
- 保存训练日志和模型配置；
- 输出实验结果表格。

可扩展性：

- encoder、prior、fusion、decoder 应模块化；
- 支持后续替换 backbone；
- 支持加入 SAM refinement；
- 支持多数据集实验。

可解释性：

- 必须能展示 prior map；
- 必须能展示先验引导前后的响应变化；
- 消融实验应能说明每个模块的贡献。

## 10. 实验设计

### 10.1 主对比实验

建议对比方法：

- 传统 baseline：UNet、DNANet、ACM、ISNet 等；
- 基础模型 baseline：DINOv2 + SimpleDecoder；
- 本文方法：DINOv2 + PriorGuidedFusion + Decoder。

### 10.2 消融实验

必要消融：

- without DINOv2；
- DINOv2 + SimpleDecoder；
- DINOv2 + Decoder，但不加入 prior；
- DINOv2 + LocalContrastPrior；
- DINOv2 + PriorGuidedFusion；
- frozen DINOv2 vs adapter fine-tuning；
- 不同 prior 类型对比；
- 不同 fusion 位置对比；
- SimpleDecoder vs DNANet-style Decoder。

### 10.3 可视化实验

建议展示：

- prior map 是否突出小目标；
- DINOv2 baseline 的漏检或误检案例；
- 加入 prior 后的响应变化；
- 复杂背景下的鲁棒性对比；
- SAM 精修前后效果对比。

## 11. 评价指标

核心指标：

- IoU / mIoU；
- nIoU；
- F1-score；
- Precision；
- Recall；
- Pd；
- Fa。

辅助指标：

- 参数量；
- FPS；
- 推理时间；
- 显存占用。

## 12. 推荐目录结构

```text
IRSTD_DINO_Project/
  configs/
    baseline_dinov2.yaml
    prior_fusion.yaml
    dnanet_decoder.yaml
  datasets/
    irstd_dataset.py
    transforms.py
  models/
    encoders/
      dinov2_encoder.py
    priors/
      local_contrast_prior.py
    fusion/
      prior_guided_fusion.py
    decoders/
      simple_decoder.py
      dnanet_decoder.py
    irstd_dino_model.py
  utils/
    losses.py
    metrics.py
    visualization.py
    logger.py
  train.py
  test_dataset.py
  requirements.txt
  docs/
    PRD_IRSTD_DINO_Prior_Adaptation.md
```

## 13. 里程碑计划

### M1：Baseline 跑通

交付物：

- Dataset；
- DINOv2Encoder；
- SimpleDecoder；
- train.py；
- 基础训练日志；
- baseline 结果表。

完成标准：

- 代码可完整训练；
- 能保存预测结果；
- 有第一版指标。

### M2：红外先验模块完成

交付物：

- LocalContrastPrior；
- prior map 可视化；
- prior 与目标区域响应分析。

完成标准：

- prior map 对小目标有明显响应；
- 能接入训练流程。

### M3：先验引导融合完成

交付物：

- PriorGuidedFusion；
- prior-guided DINOv2 模型；
- 消融实验结果。

完成标准：

- 相比 baseline 有指标提升；
- 消融实验能支撑论文创新点。

### M4：增强解码器完成

交付物：

- DNANet-style Decoder；
- 多尺度特征融合；
- 与 SimpleDecoder 的对比结果。

完成标准：

- 小目标检测性能进一步提升；
- 模型复杂度可接受。

### M5：SAM 扩展实验

交付物：

- Prompt Generator；
- SAM refinement demo；
- 精修前后对比图。

完成标准：

- 若效果有效，作为扩展实验写入论文；
- 若效果一般，作为未来工作讨论。

## 14. 风险与应对

风险 1：DINOv2 对红外小目标直接迁移效果不佳。

应对：

- 冻结 backbone，先验证特征可用性；
- 加入红外 prior 引导；
- 使用 adapter 或轻量 fine-tuning；
- 与 CNN local branch 结合。

风险 2：小目标在 DINOv2 patch 特征中被弱化。

应对：

- 使用较高输入分辨率；
- 设计多尺度 decoder；
- 保留浅层或局部 CNN 分支；
- prior map 在高分辨率空间提供目标提示。

风险 3：红外先验过强导致误检复杂背景。

应对：

- 使用可学习融合，而不是硬阈值；
- 引入多尺度 prior；
- 使用 negative sample 和复杂背景增强；
- 在消融中分析误检来源。

风险 4：SAM 对红外小目标不稳定。

应对：

- 将 SAM 定位为扩展模块；
- 不依赖 SAM 支撑主线创新；
- 只在 DINOv2 结果较可靠时生成 prompt。

## 15. 论文创新点建议

建议最终论文将创新点凝练为三点：

1. 提出一种面向红外小目标检测的视觉基础模型适配框架，将 DINOv2 的全局表达能力引入 IRSTD 任务。
2. 设计红外物理先验模块，利用局部对比度、亮度异常和背景抑制响应刻画红外小目标的显著特征。
3. 设计先验引导融合模块，通过红外先验对 DINOv2 特征进行空间或通道重标定，缓解自然图像基础模型与红外图像之间的领域差异。

可选扩展创新点：

- 构建 DINOv2 检测结果到 SAM prompt 的转换机制，探索基础检测模型与通用分割模型的协同精修。

## 16. 当前推荐执行顺序

短期优先级：

1. 完成 Dataset；
2. 完成 DINOv2Encoder；
3. 完成 SimpleDecoder；
4. 跑通第一版 train.py；
5. 得到 DINOv2 baseline；
6. 再加入 LocalContrastPrior；
7. 最后实现 PriorGuidedFusion。

当前最重要原则：

> 先跑通，再做强；先证明红外先验对 DINOv2 有用，再扩展复杂解码器和 SAM。

