# 基于红外先验提示的视觉基础模型适配网络用于红外小目标检测

## 摘要

红外小目标检测在远距离预警、海空监视和精确制导等场景中具有重要应用价值。然而，红外小目标通常具有尺寸小、纹理弱、边界模糊、信噪比低以及背景复杂等特点，使得传统卷积神经网络难以同时兼顾全局上下文建模与局部细节恢复。近年来，DINOv2、SAM 等视觉基础模型在自然图像表征学习和通用分割任务中展现出强大的泛化能力，但其预训练数据主要来自自然图像，直接迁移到红外小目标检测任务时仍存在明显领域差异。

为此，本文提出一种红外先验提示的视觉基础模型适配网络，称为 IPPF-Net。该方法以 DINOv2 作为基础模型编码器提取全局语义特征，并设计红外先验引导特征适配模块 IPGFA，将红外小目标的局部对比先验注入基础模型特征，从而引导大模型更加关注红外异常区域。进一步地，本文引入局部细节补偿分支以弥补 DINOv2 patch-level 特征空间分辨率不足的问题，并设计细节感知小目标解码器恢复像素级预测结果。训练阶段引入边缘辅助监督，以增强模型对弱边界小目标的轮廓感知能力。对于后续精修阶段，本文可将粗分割结果转化为自动 prompt，引导 SAM 或 SAM2 进一步优化目标边界。

通过主网络消融实验、模块内部消融实验以及跨网络泛化实验，本文方法能够系统验证红外先验适配模块对视觉基础模型迁移和传统网络特征增强的有效性。

**关键词：** 红外小目标检测；视觉基础模型；DINOv2；SAM；红外先验；特征适配；小目标分割

## 1. 引言

红外小目标检测旨在从复杂红外背景中准确定位并分割弱小目标。与常规目标检测任务相比，红外小目标通常只占据图像中极少数像素，缺少明显纹理和结构信息，且容易受到云层、海杂波、地物边缘和传感器噪声等干扰。因此，该任务不仅要求模型具备对微弱局部异常的敏感性，还要求模型能够利用全局上下文抑制背景虚警。

传统红外小目标检测网络多基于卷积神经网络构建。CNN 具有较强的局部建模能力，在边缘、亮点和局部纹理恢复方面具有优势，但其全局上下文建模能力有限。视觉基础模型如 DINOv2 通过大规模自监督学习获得了强通用表征能力，能够提供丰富的全局语义信息。然而，由于 DINOv2 主要从自然图像中学习表征，其特征响应并不天然适配红外成像机制。红外图像中目标的显著性更多来自局部辐射差异和局部对比异常，而非自然图像中的颜色、纹理和语义轮廓。

另一方面，SAM 作为通用可提示分割模型，在自然图像中具有较强的交互式分割能力。但 SAM 的 mask decoder 依赖点、框或 mask prompt。对于红外小目标任务，如果缺乏可靠 prompt，SAM 难以直接稳定地发现极小目标。因此，更合理的策略是先由红外小目标检测网络生成粗分割结果或候选区域，再将其转化为 prompt，引导 SAM 进行边界精修。

基于上述分析，本文提出红外先验提示的大模型适配框架。该框架的核心思想是：利用 DINOv2 提供全局基础特征，利用红外物理先验显式提示疑似小目标区域，并通过先验引导适配模块实现自然图像基础模型向红外小目标检测任务的轻量适配。

本文主要贡献如下：

1. 提出一种红外先验提示的视觉基础模型适配网络 IPPF-Net，将 DINOv2 的全局表征能力引入红外小目标检测任务。
2. 设计红外先验引导特征适配模块 IPGFA，由红外先验生成器 IPG 和先验引导适配器 PGA 组成，用于将红外局部异常先验注入基础模型特征。
3. 引入局部细节补偿分支和细节感知小目标解码器，以缓解 DINOv2 patch-level 特征对小目标空间细节表达不足的问题。
4. 引入边缘辅助监督和可选的 SAM prompt refinement 策略，提升小目标边界质量和分割完整性。
5. 设计主网络消融实验和跨网络插入实验，验证 IPGFA 模块的有效性和泛化能力。

## 2. 方法概述

给定输入红外图像：

```text
I ∈ R^{3×H×W}
```

本文首先使用 DINOv2 编码器提取视觉基础模型特征：

```text
F_D = Φ_DINO(I)
```

其中：

```text
F_D ∈ R^{C×H_f×W_f}
```

同时，红外先验生成器从输入图像中提取局部对比先验：

```text
P = Ψ_IPG(I)
```

其中：

```text
P ∈ [0,1]^{1×H×W}
```

随后，先验引导适配器将红外先验注入 DINOv2 特征：

```text
F_A = A_PGA(F_D, P)
```

局部细节分支提取高分辨率局部特征：

```text
F_L = B_LDB(I)
```

最后，细节感知小目标解码器输出分割 logits：

```text
S = D_TTD(F_A, F_L)
```

预测概率图为：

```text
M_pred = σ(S)
```

整体流程可表示为：

```text
image
  -> DINOv2 Encoder -> foundation feature
  -> IPGFA -> adapted foundation feature
  -> Local Detail Branch -> local detail feature
  -> Tiny Target Decoder -> coarse mask
  -> optional Prompt Generator -> SAM / SAM2 refinement
```

## 3. 红外先验引导特征适配模块

### 3.1 模块定义

本文的核心模块为红外先验引导特征适配模块：

```text
IPGFA: Infrared Prior-Guided Feature Adaptation Module
```

该模块由两个子模块组成：

```text
IPG: Infrared Prior Generator
PGA: Prior-Guided Adapter
```

其通用形式为：

```text
P = Ψ_IPG(I)
```

```text
F' = A_PGA(F, P)
```

其中，`F` 可以是 DINOv2 特征，也可以是 CNN 网络中的中间特征。因此，IPGFA 不仅可以用于本文主网络中的基础模型适配，也可以插入 DNANet、UNet、ACM、ISNet 等传统网络中，用于验证模块的跨网络泛化能力。

在本文主网络中：

```text
F = F_D
```

在跨网络泛化实验中：

```text
F = F_CNN
```

## 4. 红外先验生成器 IPG

红外小目标往往表现为局部背景中的异常亮点或局部对比度突变。基于这一物理特性，本文设计多尺度局部对比先验生成器，从图像空间显式提取红外异常响应。

首先，将输入 RGB 图像转换为灰度图：

```text
I_g = 0.299 I_R + 0.587 I_G + 0.114 I_B
```

对于每个局部窗口尺度 `k`，使用平均池化估计局部背景：

```text
B_k = AvgPool_k(I_g)
```

然后计算像素与局部背景之间的局部对比：

```text
C_k = |I_g - B_k|
```

为了降低极端噪声和异常响应对归一化的影响，本文采用鲁棒归一化：

```text
Ĉ_k = clamp((C_k - Q_low(C_k)) / (Q_high(C_k) - Q_low(C_k) + ε), 0, 1)
```

其中，`Q_low` 和 `Q_high` 分别表示低分位数和高分位数，`ε` 为避免除零的常数项。

对于多尺度先验，使用可学习尺度权重进行融合：

```text
α_k = softmax(w_k)
```

```text
P = Norm(Σ_k α_k Ĉ_k)
```

最终得到红外先验图：

```text
P ∈ [0,1]^{1×H×W}
```

该先验图表示每个像素属于红外局部异常区域的置信程度，可作为后续大模型特征适配和 SAM prompt 生成的空间提示。

## 5. 先验引导适配器 PGA

由于 DINOv2 主要在自然图像上预训练，其特征响应并不天然关注红外小目标区域。为缓解自然图像基础模型与红外小目标检测之间的领域差异，本文设计先验引导适配器，将红外局部对比先验注入 DINOv2 特征。

首先，将高分辨率先验图调整到特征图尺寸：

```text
P_f = Resize(P, H_f, W_f)
```

然后通过轻量卷积生成特征调制门控：

```text
G = Conv_{1×1}(ReLU(BN(Conv_{3×3}(P_f))))
```

本文采用双向残差调制方式：

```text
F_A = F_D ⊙ (1 + λ · tanh(G))
```

其中：

```text
λ = sigmoid(β)
```

`β` 为可学习参数，`⊙` 表示逐元素乘法。

最后，通过卷积细化适配后的特征：

```text
F_A = Refine(F_A)
```

与简单的 prior 直接相乘相比，PGA 具有两个优势：

1. PGA 使用可学习门控生成特征调制权重，而不是固定地增强所有 prior 高响应区域。
2. `tanh` 形式允许模型同时增强目标相关响应并抑制背景干扰，而残差结构能够保留 DINOv2 原始基础特征，避免破坏预训练表征。

因此，PGA 可以被视为一种面向红外领域的轻量级基础模型适配器。

## 6. 局部细节补偿分支

DINOv2 的输出为 patch-level 特征，空间分辨率相对较低。例如，当输入尺寸为 `512×512` 且 patch size 为 14 时，DINOv2 特征图尺寸约为 `37×37`。对于仅占少数像素的红外小目标而言，目标响应可能在低分辨率 token 特征中被弱化。

为此，本文引入局部细节补偿分支：

```text
F_L = B_LDB(I)
```

该分支由轻量卷积层构成，可表示为：

```text
F_L = Conv_{s=2}(Conv_{s=2}(Conv(I)))
```

其输出为 stride 4 的高分辨率局部特征：

```text
F_L ∈ R^{C_l×H/4×W/4}
```

该分支主要保留红外图像中的局部亮点、边缘、纹理突变和小目标形状信息，与 DINOv2 的全局语义特征形成互补。

## 7. 细节感知小目标解码器

为了将低分辨率基础模型特征恢复为像素级预测，本文设计细节感知小目标解码器。该解码器结合多尺度上下文聚合、稠密特征复用、逐级上采样和局部细节融合。

首先，将适配后的基础模型特征投影到统一通道维度：

```text
F_0 = Conv_{1×1}(F_A)
```

随后使用多尺度空洞卷积聚合上下文：

```text
F_c = Conv_{1×1}([Conv_{d=1}(F_0), Conv_{d=2}(F_0), Conv_{d=3}(F_0)])
```

其中，`[·]` 表示通道维拼接。

为了增强弱小目标特征复用，采用稠密卷积块：

```text
F_d = DenseBlock(F_c)
```

并使用残差连接保留输入特征：

```text
F_d = Proj(F_d) + F_0
```

然后通过逐级上采样恢复空间分辨率：

```text
F_u^{i+1} = UpRefine(F_u^i)
```

在上采样过程中，将局部细节特征融合进解码器：

```text
F_u = Conv_{1×1}([F_u, Resize(F_L)])
```

最终输出分割 logits：

```text
S = Conv_{1×1}(F_u)
```

该解码器的作用是将 DINOv2 的全局基础特征、红外先验适配特征和局部细节特征转化为高分辨率小目标分割结果。

## 8. 边缘辅助监督

红外小目标边界通常较弱，仅依赖区域分割损失可能导致预测结果边界模糊或目标形状不完整。为增强模型对目标轮廓的感知能力，本文引入边缘辅助监督。

给定二值标注 mask `Y`，通过形态学梯度生成边缘标签：

```text
Y_edge = Dilate(Y) - Erode(Y)
```

主分割损失采用 BCE 和 Dice 损失组合：

```text
L_seg = L_BCE(S, Y) + L_Dice(S, Y)
```

边缘预测 logits 记为 `E`，边缘辅助损失为：

```text
L_edge = L_BCE(E, Y_edge)
```

最终训练目标为：

```text
L = L_seg + λ_edge L_edge
```

其中，`λ_edge` 为边缘损失权重。边缘辅助头仅在训练阶段使用，推理阶段可以只保留主分割输出。

## 9. SAM Prompt 精修策略

SAM 属于 promptable segmentation foundation model，其分割能力依赖点、框或 mask prompt。对于红外小目标检测任务，直接使用 SAM 进行无提示分割并不稳定。因此，本文不直接使用 SAM 替代小目标解码器，而是将主网络预测结果转化为自动 prompt，引导 SAM 进行精修。

给定主网络粗预测概率图：

```text
M_pred = σ(S)
```

可以生成以下 prompt：

点 prompt：

```text
p_point = argmax(M_pred)
```

框 prompt：

```text
b_box = BBox(CC(M_pred))
```

mask prompt：

```text
p_mask = M_pred
```

其中，`CC(·)` 表示连通域分析，`BBox(·)` 表示根据候选连通域生成外接矩形框。

SAM 精修过程可表示为：

```text
M_ref = SAM(I, prompt)
```

该策略中，IPPF-Net 负责发现红外小目标并生成可靠提示，SAM 负责在 prompt 引导下进一步优化边界质量。

## 10. 实验设计

### 10.1 主网络逐步消融

为验证各模块贡献，本文设计如下主网络消融实验：

| 编号 | 方法 | IPG | PGA | Local Detail | Edge Aux |
|---|---|---|---|---|---|
| A0 | DINOv2 + TinyTargetDecoder | - | - | - | - |
| A1 | A0 + prior direct multiply | ✓ | Direct | - | - |
| A2 | A0 + IPGFA | ✓ | ✓ | - | - |
| A3 | A2 + Local Detail Branch | ✓ | ✓ | ✓ | - |
| A4 | A3 + Edge Auxiliary Loss | ✓ | ✓ | ✓ | ✓ |

该组实验用于验证：

1. 红外先验是否有效。
2. 可学习 PGA 是否优于简单 direct multiply。
3. 局部细节分支是否改善小目标细节恢复。
4. 边缘辅助监督是否改善边界质量。

### 10.2 IPG 内部消融

为验证红外先验生成方式的有效性，可设计如下实验：

| 编号 | 设置 |
|---|---|
| B0 | no prior |
| B1 | single-scale prior |
| B2 | multi-scale prior |
| B3 | multi-scale prior + robust normalization |
| B4 | multi-scale prior + robust normalization + learnable weights |

该组实验用于分析不同尺度、归一化方式和可学习尺度融合对红外小目标检测性能的影响。

### 10.3 PGA 内部消融

为证明 PGA 并非简单的先验相乘，可设计如下实验：

| 编号 | 设置 |
|---|---|
| C0 | no adapter |
| C1 | prior direct multiply |
| C2 | residual gate |
| C3 | bidirectional residual gate |

该组实验用于验证可学习先验调制和双向残差调制的有效性。

### 10.4 跨网络泛化实验

为了验证 IPGFA 不是仅对本文主网络有效，可将其插入其他红外小目标检测网络：

```text
Original:
image -> Encoder -> F -> Decoder -> mask

With IPGFA:
image -> Encoder -> F ----------------\
                                       -> PGA -> F' -> Decoder -> mask
image -> IPG -> prior P --------------/
```

推荐插入位置为 encoder bottleneck 之后、decoder 之前。

实验可设置为：

| 网络 | 对比 |
|---|---|
| UNet | UNet vs UNet + IPGFA |
| DNANet | DNANet vs DNANet + IPGFA |
| ACM | ACM vs ACM + IPGFA |
| ISNet | ISNet vs ISNet + IPGFA |

若多个网络加入 IPGFA 后均获得性能提升，则说明该模块具有较好的通用性和迁移能力。

## 11. 评价指标

本文主要采用以下指标评价模型性能：

IoU：

```text
IoU = TP / (TP + FP + FN)
```

F1：

```text
Precision = TP / (TP + FP)
Recall = TP / (TP + FN)
F1 = 2 · Precision · Recall / (Precision + Recall)
```

检测概率 Pd：

```text
Pd = N_detected / N_total
```

虚警率 Fa：

```text
Fa = N_false_positive_pixels / N_total_pixels
```

此外，可进一步报告 ROC 曲线、AUC 和 Pd-Fa 曲线，以更全面分析模型在不同阈值下的检测性能。

## 12. 结论

本文提出一种红外先验提示的视觉基础模型适配网络 IPPF-Net，用于解决 DINOv2、SAM 等自然图像基础模型直接迁移到红外小目标检测任务时存在的领域差异和小目标细节缺失问题。通过设计红外先验生成器 IPG 和先验引导适配器 PGA，本文将红外局部对比先验注入基础模型特征，使 DINOv2 更关注红外异常区域。局部细节补偿分支和细节感知小目标解码器进一步提升了小目标空间细节恢复能力。边缘辅助监督增强了模型对弱边界目标的轮廓感知能力。最后，自动 prompt 生成策略为 SAM 精修提供了可行路径。

整体而言，本文方法不仅构建了一个以视觉基础模型为核心的红外小目标检测框架，也提供了一个可插入其他网络的红外先验适配模块，为大模型在红外感知任务中的轻量适配提供了一种有效思路。
