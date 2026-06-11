# 网络实现说明文档

## 1. 当前项目状态

本项目当前已经完成红外小目标检测网络的基础框架搭建，包含：

- 数据集读取模块；
- DINOv2 编码器；
- 红外局部对比度先验模块；
- 先验引导融合模块；
- SimpleDecoder baseline；
- DNANet-style Decoder；
- PriorGuidedModel 主模型；
- 训练脚本。

当前主模型结构为：

```text
image -> DINOv2Encoder -> feature
image -> LocalContrastPrior -> prior
feature + prior -> PriorGuidedFusion
fused feature -> DNANetDecoder -> mask logits
```

## 2. 文件与模块对应关系

### 2.1 数据集模块

文件：

```text
datasets/irstd_dataset.py
```

功能：

- 读取数据集根目录下的 `images/` 和 `masks/`；
- image 读取为 RGB 三通道；
- mask 读取为单通道；
- mask 转换为 `0/1`；
- image 和 mask resize 到 `512x512`；
- 返回 `image, mask, filename`。

输出格式：

```text
image: [3, 512, 512]
mask:  [1, 512, 512]
filename: str
```

数据集要求：

```text
dataset/
  images/
  masks/
```

### 2.2 数据读取测试脚本

文件：

```text
test_dataset.py
```

功能：

- 测试 Dataset 是否能正常读取；
- 打印数据集大小；
- 打印 `image.shape`；
- 打印 `mask.shape`；
- 打印 `filename`。

运行示例：

```bash
python test_dataset.py --root dataset
```

### 2.3 DINOv2 编码器

文件：

```text
models/dinov2_encoder.py
```

类名：

```python
DINOv2Encoder
```

功能：

- 使用 `torch.hub` 加载 `dinov2_vits14`；
- 冻结 DINOv2 全部参数；
- 输入 RGB 图像；
- 输出 DINOv2 patch feature map；
- 自动处理输入尺寸不能被 patch size 整除的问题。

输入：

```text
[B, 3, H, W]
```

输出：

```text
[B, 384, ceil(H/14), ceil(W/14)]
```

例如输入为 `512x512` 时：

```text
输入: [B, 3, 512, 512]
内部 padding 到: [B, 3, 518, 518]
输出 feature: [B, 384, 37, 37]
```

### 2.4 红外局部对比度先验模块

文件：

```text
models/local_contrast_prior.py
```

类名：

```python
LocalContrastPrior
```

功能：

- 输入灰度红外图像；
- 使用局部平均池化估计背景；
- 计算像素与局部背景之间的差异；
- 生成局部对比度先验图；
- 将 prior map 归一化到 `0~1`。

输入：

```text
[B, 1, H, W]
```

输出：

```text
[B, 1, H, W]
```

默认模式：

```python
LocalContrastPrior(kernel_size=7, contrast_mode="abs")
```

可选模式：

```python
LocalContrastPrior(kernel_size=7, contrast_mode="positive")
```

### 2.5 先验引导融合模块

文件：

```text
models/prior_guided_fusion.py
```

类名：

```python
PriorGuidedFusion
```

功能：

- 将高分辨率 prior map 下采样到 DINOv2 feature 尺寸；
- 使用 prior 生成 feature-level gate；
- 对 DINOv2 feature 进行先验引导调制；
- 输出融合后的 feature。

输入：

```text
feature: [B, 384, Hf, Wf]
prior:   [B, 1, H, W]
```

输出：

```text
fused_feature: [B, 384, Hf, Wf]
```

### 2.6 SimpleDecoder

文件：

```text
models/simple_decoder.py
```

类名：

```python
SimpleDecoder
```

功能：

- 第一阶段 baseline 解码器；
- 使用多层 `Conv + BN + ReLU`；
- 最后上采样回输入图像大小；
- 输出单通道 mask logits。

输入：

```text
[B, 384, Hf, Wf]
```

输出：

```text
[B, 1, H, W]
```

### 2.7 DNANet-style Decoder

文件：

```text
models/dnanet_decoder.py
```

类名：

```python
DNANetDecoder
```

功能：

- 当前 PriorGuidedModel 默认使用的 decoder；
- 参考 DNANet 的思想；
- 使用多层卷积块；
- 使用 dense feature reuse；
- 使用多尺度空洞卷积上下文融合；
- 使用逐级上采样 refinement；
- 最终输出单通道 mask logits。

输入：

```text
[B, 384, Hf, Wf]
```

输出：

```text
[B, 1, H, W]
```

### 2.8 BaselineModel

文件：

```text
models/baseline_model.py
```

类名：

```python
BaselineModel
```

结构：

```text
image -> DINOv2Encoder -> SimpleDecoder -> mask logits
```

用途：

- 第一阶段最小可运行 baseline；
- 用于和后续 prior-guided 模型进行消融对比。

### 2.9 PriorGuidedModel

文件：

```text
models/prior_model.py
```

类名：

```python
PriorGuidedModel
```

结构：

```text
image -> DINOv2Encoder -> feature
image -> RGB to Gray -> LocalContrastPrior -> prior
feature + prior -> PriorGuidedFusion
fused feature -> DNANetDecoder -> mask logits
```

当前说明：

- 这是当前项目的主模型；
- 默认 decoder 已经从 `SimpleDecoder` 切换为 `DNANetDecoder`；
- 支持返回 prior map，用于可视化分析。

调用方式：

```python
from models.prior_model import PriorGuidedModel

model = PriorGuidedModel()
pred = model(image)
```

如果需要同时返回 prior：

```python
pred, prior = model(image, return_prior=True)
```

### 2.10 训练脚本

文件：

```text
train.py
```

功能：

- 加载 `IRSTDDataset`；
- 加载 `PriorGuidedModel`；
- 使用 `BCEWithLogitsLoss`；
- 使用 `AdamW`；
- 支持 CUDA；
- 每个 epoch 打印 loss；
- 每隔若干 epoch 保存 checkpoint。

当前训练参数：

```text
DINOv2Encoder: 冻结
LocalContrastPrior: 无可学习参数
PriorGuidedFusion: 训练
DNANetDecoder: 训练
```

## 3. 整体网络结构

当前主网络结构如下：

```text
RGB image [B, 3, 512, 512]
        |
        |-----------------------> DINOv2Encoder
        |                         输出 feature [B, 384, 37, 37]
        |
        |-> RGB to Gray
             |
             v
        LocalContrastPrior
             |
             v
        prior [B, 1, 512, 512]
             |
             v
feature + prior -> PriorGuidedFusion
             |
             v
fused feature [B, 384, 37, 37]
             |
             v
DNANetDecoder
             |
             v
mask logits [B, 1, 512, 512]
```

说明：

- 输入图像固定 resize 到 `512x512`；
- DINOv2 ViT-S/14 的 patch size 为 `14`；
- `512` 不能被 `14` 整除，所以 encoder 内部会 padding 到 `518x518`；
- 因此 DINOv2 feature map 空间尺寸为 `37x37`；
- decoder 最终会将预测结果上采样回 `512x512`。

## 4. 训练参数说明

训练命令示例：

```bash
python train.py --data-root dataset --epochs 50 --batch-size 2 --lr 1e-4
```

常用参数：

```text
--data-root       数据集路径，必须包含 images/ 和 masks/
--epochs          训练轮数
--batch-size      batch size
--lr              学习率
--weight-decay    AdamW 权重衰减
--save-dir        权重保存目录
--save-interval   每隔多少 epoch 保存一次
--device          auto / cpu / cuda / cuda:0
--num-workers     DataLoader 线程数
```

### 4.1 数据路径

默认数据路径：

```bash
python train.py
```

等价于：

```bash
python train.py --data-root dataset
```

如果数据集放在其他目录：

```bash
python train.py --data-root D:\datasets\NUDT-SIRST
```

该目录必须满足：

```text
D:\datasets\NUDT-SIRST\
  images/
  masks/
```

### 4.2 batch size

如果显存不足，优先减小 batch size：

```bash
python train.py --batch-size 1
```

当前 DINOv2 冻结，只训练 fusion 和 decoder，但 DNANet-style Decoder 比 SimpleDecoder 更重，显存占用会比 baseline 更高。

### 4.3 学习率

默认学习率：

```bash
--lr 1e-4
```

如果 loss 下降太慢，可以尝试：

```bash
python train.py --lr 3e-4
```

如果训练不稳定，可以尝试：

```bash
python train.py --lr 5e-5
```

### 4.4 保存间隔

默认每 5 个 epoch 保存一次：

```bash
python train.py --save-interval 5
```

保存路径默认为：

```text
checkpoints/
```

当前 PriorGuidedModel 权重文件命名为：

```text
prior_guided_epoch_005.pth
prior_guided_epoch_010.pth
...
```

checkpoint 中保存：

```text
epoch
loss
fusion_state_dict
decoder_state_dict
optimizer_state_dict
```

## 5. 当前是否支持推理验证

目前项目还没有完整的推理验证功能。

已经具备：

```text
test_dataset.py: 测试数据是否能正常读取
train.py: 训练模型并保存权重
```

尚未实现：

```text
predict.py: 加载权重，对图片推理，保存预测 mask / overlay
utils/metrics.py: 计算 IoU、F1、Precision、Recall 等指标
utils/visualization.py: 保存 prior map、预测图、叠加图
```

因此，当前状态是：

```text
可以训练；
可以保存权重；
还不能系统推理和验证；
还不能自动计算 IoU/F1 等指标。
```

## 6. 下一步建议

推荐下一步优先实现：

1. `predict.py`

   加载训练好的 checkpoint，对测试图像进行推理，保存：

   ```text
   predicted mask
   prior map
   overlay image
   ```

2. `utils/metrics.py`

   实现：

   ```text
   IoU
   F1-score
   Precision
   Recall
   ```

3. `utils/visualization.py`

   实现预测结果和 prior map 的可视化保存。

完成这些之后，就可以开始进行论文中的对比实验和消融实验。

