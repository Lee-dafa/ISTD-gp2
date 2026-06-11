# 大模型驱动的红外小目标检测项目需求文档

## 1. 项目定位

本项目面向红外小目标检测任务，目标是构建一个以视觉基础模型为核心、以红外物理先验为引导的检测与分割框架。论文题目可围绕“大模型驱动的红外小目标检测”展开，核心思想是：

```text
视觉基础模型具备强通用表征能力，但直接迁移到红外小目标检测时会受到领域差异、目标极小、边界弱和背景复杂等问题影响。
因此，需要设计红外先验引导的适配模块，使 DINOv2 / SAM 等大模型更关注红外异常区域，并提升小目标分割质量。
```

项目主线不应表述为简单堆叠 DINOv2、SAM、DNANet 等模型，而应表述为：

```text
红外先验提示的大模型适配框架。
```

## 2. 核心问题

红外小目标检测存在以下难点：

- 目标尺寸极小，在深层低分辨率特征中容易消失。
- 目标纹理弱，边界模糊，容易被复杂背景淹没。
- 红外图像与自然图像存在明显领域差异，DINOv2、SAM 等自然图像基础模型不能直接充分适应。
- SAM 属于 promptable segmentation 模型，需要可靠的点、框或 mask prompt 才能稳定发挥作用。

因此，本项目需要解决的问题是：

```text
如何利用红外先验引导视觉基础模型完成红外领域适配，使大模型能够更稳定地检测和分割红外小目标。
```

## 3. 总体网络设计

推荐主网络命名：

```text
Infrared Prior Prompted Foundation Network, IPPF-Net
红外先验提示的大模型适配网络
```

整体结构如下：

```text
Infrared Image
   |
   |--> DINOv2 Encoder
   |      提取大模型全局语义特征
   |
   |--> Infrared Prior Generator, IPG
   |      生成红外小目标先验图
   |
   |--> Local Detail Branch
          提取高分辨率局部细节

DINO feature + prior map
   -> Prior-Guided Adapter, PGA
   -> adapted foundation feature

adapted feature + local detail feature
   -> Detail-Aware Tiny Target Decoder
   -> coarse mask + edge map

coarse mask / prior map
   -> Automatic Prompt Generator
   -> point / box / mask prompt

image + prompt
   -> SAM / SAM2 Refiner
   -> refined mask
```

## 4. 模块设计与作用

### 4.1 DINOv2 Encoder

作用：

- 作为视觉基础模型分支，提供强全局表征能力。
- 弥补传统 CNN 在长程依赖和全局上下文建模上的不足。
- 在主方法中作为大模型驱动的核心来源。

建议设置：

```text
输入:  [B, 3, H, W]
输出:  [B, C, Hf, Wf]
策略:  默认冻结 DINOv2 参数，只训练后续 adapter 和 decoder
```

设计动机：

```text
DINOv2 从大规模自然图像中学习到通用视觉表征，但红外小目标与自然图像目标差异较大，因此需要后续红外先验适配模块进行领域引导。
```

### 4.2 Infrared Prior Generator, IPG

作用：

- 从红外图像中生成小目标先验图。
- 显式建模红外小目标的局部异常、局部高对比度特性。
- 为后续特征适配和 prompt 生成提供目标候选区域。

推荐实现：

```text
RGB / gray image
 -> multi-scale local contrast
 -> robust normalization
 -> learnable scale fusion
 -> prior map
```

输入输出：

```text
输入: prior image [B, 1, H, W]
输出: prior map   [B, 1, H, W]
```

说明：

```text
IPG 只负责产生红外先验图，本身不直接改变网络特征。
它必须与 PGA 组合使用，才能对网络中间特征产生作用。
```

### 4.3 Prior-Guided Adapter, PGA

作用：

- 将 IPG 生成的 prior map 注入到 DINOv2 或 CNN 特征中。
- 对特征进行空间引导、通道重标定或残差调制。
- 增强疑似小目标区域的响应，抑制复杂背景和噪声。

基本形式：

```text
feature F + prior P -> adapted feature F'
```

推荐结构：

```text
prior P
 -> resize to feature size
 -> shallow conv projection
 -> spatial / channel gate
 -> residual modulation
 -> feature refinement
```

输出：

```text
F' = PGA(F, P)
```

论文表述：

```text
PGA 是本文的核心适配模块，用于将红外物理先验注入基础模型特征，实现自然图像大模型向红外小目标检测任务的轻量适配。
```

### 4.4 IPGFA: Infrared Prior-Guided Feature Adaptation Module

为了避免概念混乱，建议把 IPG 和 PGA 组合命名为：

```text
IPGFA, Infrared Prior-Guided Feature Adaptation Module
红外先验引导特征适配模块
```

组成：

```text
IPG: image -> prior P
PGA: feature F + prior P -> adapted feature F'
```

主网络中：

```text
DINOv2 feature Fd + prior P -> adapted foundation feature Fd'
```

插入其他网络时：

```text
CNN feature Fc + prior P -> adapted CNN feature Fc'
```

关键说明：

```text
插入其他网络的是完整 IPGFA，也就是 IPG + PGA。
不是单独插入 IPG。
```

### 4.5 Local Detail Branch

作用：

- 补偿 DINOv2 patch token 特征空间分辨率较低的问题。
- 保留红外小目标的局部亮点、边缘和形状细节。
- 为 decoder 提供高分辨率细节补充。

推荐结构：

```text
image
 -> Conv stem
 -> stride 2 conv
 -> stride 4 conv
 -> local detail feature
```

输入输出：

```text
输入: [B, 3, H, W]
输出: [B, Cl, H/4, W/4]
```

设计动机：

```text
DINOv2 的特征偏全局，且 patch size 较大。红外小目标可能只有几个像素，因此需要轻量 CNN 分支保留局部高频信息。
```

### 4.6 Detail-Aware Tiny Target Decoder

作用：

- 将适配后的大模型特征恢复为像素级分割结果。
- 融合 Local Detail Branch 的高分辨率局部细节。
- 输出粗分割 mask，并可增加边缘辅助输出。

推荐结构：

```text
adapted feature
 -> channel projection
 -> multi-scale context block
 -> dense feature reuse
 -> progressive upsampling refinement
 -> local detail fusion
 -> prediction head
```

输出：

```text
mask_logits: [B, 1, H, W]
edge_logits: [B, 1, H, W], training only
```

说明：

```text
当前项目中的 DNANet-style Decoder 可以作为该模块的实现基础。
论文中建议弱化“直接使用 DNANetDecoder”的表述，强调其承担的是小目标解码、细节恢复和多尺度上下文聚合功能。
```

### 4.7 Automatic Prompt Generator

作用：

- 将粗分割结果或 prior map 转换为 SAM / SAM2 可用的 prompt。
- 解决 SAM 不能直接无提示稳定分割红外小目标的问题。

可生成的 prompt：

```text
point prompt: 取 coarse mask 或 prior map 的峰值点
box prompt: 由 coarse mask 连通域生成 bounding box
mask prompt: 将 coarse mask 作为 mask prompt
hybrid prompt: point + box 或 box + mask
```

输入输出：

```text
输入: coarse mask / prior map
输出: point / box / mask prompt
```

### 4.8 SAM / SAM2 Refiner

作用：

- 作为 promptable segmentation foundation model，对粗分割结果进行精修。
- 在可靠 prompt 引导下改善边界质量和目标完整性。

推荐使用方式：

```text
image + generated prompt -> SAM / SAM2 -> refined mask
```

不推荐方式：

```text
直接用 SAM mask decoder 粗暴替代小目标 decoder。
```

原因：

```text
SAM mask decoder 依赖 image embedding、prompt embedding 和位置编码。
它更适合 prompt 引导下的分割精修，而不是直接承担红外小目标检测头。
```

## 5. 主网络训练与推理流程

### 5.1 训练流程

```text
image, mask
   |
   |--> DINOv2 Encoder -> foundation feature
   |--> IPG -> prior map
   |--> Local Detail Branch -> local feature

foundation feature + prior map -> PGA -> adapted feature
adapted feature + local feature -> Tiny Target Decoder
   |
   |--> mask_logits
   |--> edge_logits

loss = segmentation loss + edge auxiliary loss
```

推荐损失：

```text
L_seg  = BCEWithLogitsLoss + DiceLoss
L_edge = BCEWithLogitsLoss(edge_logits, edge_targets)
L_total = L_seg + lambda_edge * L_edge
```

### 5.2 推理流程

```text
image
 -> DINOv2 + IPGFA + Local Detail Branch + Decoder
 -> coarse mask
 -> Prompt Generator
 -> SAM / SAM2 Refiner
 -> final mask
```

推理时 edge head 可关闭，仅保留 mask 输出。

## 6. 插入其他网络的方式

为了证明 IPGFA 不只对本文主网络有效，需要将其插入到其他红外小目标检测网络中。

### 6.1 统一插入形式

原始网络：

```text
image -> Encoder -> feature F -> Decoder -> mask
```

加入 IPGFA 后：

```text
image -> Encoder -> feature F ----------------\
                                               -> PGA -> feature F' -> Decoder -> mask
image -> IPG -> prior P ----------------------/
```

### 6.2 推荐插入位置

首选：

```text
Encoder 最深层特征 / bottleneck 之后，Decoder 之前
```

原因：

- 改动最小。
- 不同网络之间更容易统一。
- 便于公平比较。
- 适合 DNANet、UNet、ACM、ISNet 等多种结构。

可选：

```text
skip connection 处插入，用于增强高分辨率浅层特征。
decoder 输出前插入，用于最终预测前重标定。
```

### 6.3 是否需要同时插入大模型

不需要。

泛化实验的目标是证明：

```text
IPGFA 作为红外先验引导特征适配模块，可以提升不同网络的特征表达能力。
```

因此在 DNANet、UNet、ACM、ISNet 上插入 IPGFA 时，可以不加入 DINOv2 或 SAM。

如果需要额外证明“大模型特征增强传统网络”，可作为扩展实验：

```text
image -> traditional encoder -> CNN feature Fc
image -> DINOv2 Encoder -> foundation feature Fd
image -> IPG -> prior P

Fd + P -> PGA -> adapted foundation feature Fd'
Fc + Fd' -> feature fusion -> traditional decoder -> mask
```

该实验工作量较大，不建议作为基础必做项。

## 7. 消融实验设计

### 7.1 主网络逐步消融

推荐实验序列：

```text
A0: CNN baseline
A1: DINOv2 + simple decoder
A2: DINOv2 + prior direct multiply
A3: DINOv2 + IPGFA
A4: DINOv2 + IPGFA + Local Detail Branch
A5: DINOv2 + IPGFA + Local Detail Branch + edge auxiliary loss
A6: A5 + SAM / SAM2 prompt refinement
```

目的：

```text
逐步证明大模型特征、红外先验适配、局部细节补偿、边缘监督和 SAM 精修分别带来的贡献。
```

### 7.2 IPG 模块消融

```text
B0: no prior
B1: single-scale local contrast prior
B2: multi-scale local contrast prior
B3: multi-scale prior + robust normalization
B4: multi-scale prior + learnable scale weights
```

验证点：

- 多尺度是否优于单尺度。
- 鲁棒归一化是否能减小异常噪声影响。
- 可学习尺度权重是否能自动选择更适合小目标的尺度。

### 7.3 PGA 模块消融

```text
C0: no adapter
C1: prior direct multiply
C2: spatial gate only
C3: channel gate only
C4: spatial + channel gate
C5: bidirectional residual modulation
```

验证点：

- 直接相乘是否不如可学习适配。
- 空间和通道引导分别贡献多少。
- 双向调制是否能同时增强目标和抑制背景。

### 7.4 Local Detail Branch 消融

```text
D0: no local detail branch
D1: local branch fused at early decoder stage
D2: local branch fused at middle decoder stage
D3: local branch fused at late decoder stage
```

验证点：

- 高分辨率局部细节是否改善小目标召回和边界质量。
- 最优融合位置在哪里。

### 7.5 Edge Auxiliary Loss 消融

```text
E0: no edge auxiliary loss
E1: edge width = 3
E2: edge width = 5
E3: different edge loss weights
```

验证点：

- 边缘辅助监督是否改善目标边界。
- 边缘宽度和损失权重对性能的影响。

### 7.6 SAM / SAM2 精修消融

```text
F0: no SAM refinement
F1: SAM with point prompt
F2: SAM with box prompt
F3: SAM with mask prompt
F4: SAM with point + box prompt
F5: SAM2 with best prompt setting
```

验证点：

- 自动 prompt 是否能让 SAM 在红外小目标上发挥作用。
- 哪种 prompt 对小目标更稳定。
- SAM / SAM2 精修是否真正提升分割质量，而不是只增加复杂度。

### 7.7 DINOv2 训练策略消融

```text
G0: DINOv2 frozen
G1: train adapter only
G2: fine-tune last block
G3: fine-tune all DINOv2
```

建议：

```text
优先采用 frozen DINOv2 + trainable adapter。
全量微调显存和数据需求较高，可作为补充实验。
```

## 8. 对比实验设计

### 8.1 传统红外小目标检测网络

建议对比：

```text
UNet
DNANet
ACM
ISNet
UIUNet
```

### 8.2 大模型 baseline

建议对比：

```text
DINOv2 + simple decoder
DINOv2 + FPN-style decoder
SAM zero-shot
SAM with generated box prompt
SAM2 with generated prompt
```

### 8.3 本文方法

```text
DINOv2 + IPGFA + Detail-Aware Tiny Target Decoder
DINOv2 + IPGFA + Detail-Aware Tiny Target Decoder + SAM refinement
```

## 9. 泛化实验设计

将 IPGFA 插入不同网络，验证模块通用性。

实验形式：

```text
UNet
UNet + IPGFA

DNANet
DNANet + IPGFA

ACM
ACM + IPGFA

ISNet
ISNet + IPGFA
```

统一插入位置：

```text
encoder bottleneck 后，decoder 前
```

评价目标：

```text
如果多个网络加入 IPGFA 后均有提升，则说明本文模块具有跨网络泛化能力，而不是只对主网络有效。
```

## 10. 评价指标

建议报告以下指标：

```text
IoU
nIoU
F1-score
Precision
Recall
Pd
Fa
ROC / AUC
Params
FLOPs
FPS
```

其中：

- IoU / nIoU 用于衡量分割重叠质量。
- F1、Precision、Recall 用于衡量检测和分割综合性能。
- Pd / Fa 是红外小目标检测常用指标，适合体现漏检和虚警情况。
- Params、FLOPs、FPS 用于说明模型复杂度和实用性。

## 11. 推荐论文故事线

论文可按以下逻辑展开：

```text
1. 红外小目标检测难点：小、弱、暗、背景复杂。
2. 传统 CNN 网络局部建模强，但全局表达不足。
3. DINOv2 / SAM 等视觉基础模型具备强通用表征和分割能力。
4. 直接迁移大模型到红外小目标检测存在领域差异和 prompt 缺失问题。
5. 本文提出红外先验提示的大模型适配框架。
6. 通过 IPG 显式建模红外局部异常先验。
7. 通过 PGA 将红外先验注入 DINOv2 特征，实现基础模型领域适配。
8. 通过局部细节分支和小目标解码器恢复空间细节。
9. 通过自动 prompt 生成驱动 SAM / SAM2 精修分割结果。
10. 通过消融实验和跨网络插入实验验证各模块有效性和泛化性。
```

## 12. 阶段性开发计划

### 阶段一：主网络收束

目标：

```text
完成 DINOv2 + IPGFA + Local Detail Branch + Tiny Target Decoder 的统一主网络。
```

任务：

- 统一模型命名与配置。
- 将 IPG 和 PGA 封装为独立模块。
- 保留当前 DNANet-style decoder 作为 Tiny Target Decoder 实现基础。
- 规范输出：`mask_logits`、可选 `edge_logits`、可选 `prior_map`。

### 阶段二：消融实验实现

目标：

```text
支持通过配置快速切换模块开关。
```

任务：

- 支持关闭 IPGFA。
- 支持 prior direct multiply。
- 支持关闭 Local Detail Branch。
- 支持关闭 edge auxiliary loss。
- 支持不同 prior 尺度和 PGA 结构。

### 阶段三：SAM / SAM2 精修

目标：

```text
实现 coarse mask 到 prompt 的自动生成，并调用 SAM / SAM2 进行 refinement。
```

任务：

- 实现 point prompt 生成。
- 实现 box prompt 生成。
- 实现 mask prompt 生成。
- 对比不同 prompt 设置。

### 阶段四：跨网络泛化验证

目标：

```text
将 IPGFA 插入 UNet、DNANet、ACM、ISNet 等网络，验证模块有效性。
```

任务：

- 统一 IPGFA 插入接口。
- 优先插入 encoder bottleneck 后。
- 保持原网络其他部分不变。
- 对比原网络与 `原网络 + IPGFA`。

## 13. 最终交付内容

代码交付：

```text
主网络 IPPF-Net
IPGFA 独立模块
Tiny Target Decoder
Prompt Generator
SAM / SAM2 refinement pipeline
消融实验配置
跨网络插入实验代码
训练、推理、评估脚本
```

论文交付：

```text
完整方法框架图
IPGFA 模块图
Prompt refinement 流程图
主实验对比表
消融实验表
跨网络泛化实验表
可视化结果图
失败案例分析
```

## 14. 关键结论预期

预期论文能够证明：

```text
1. DINOv2 大模型特征能够提升红外小目标检测的全局表达能力。
2. 直接使用大模型并不充分，红外先验适配是必要的。
3. IPGFA 能有效增强疑似小目标区域、抑制复杂背景。
4. Local Detail Branch 能补偿大模型低分辨率 patch 特征造成的小目标细节损失。
5. 自动 prompt 能让 SAM / SAM2 更好地服务红外小目标分割精修。
6. IPGFA 插入不同网络后仍能提升性能，说明该模块具有泛化性。
```
