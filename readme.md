# DBNet++ 铭牌文本检测模型训练框架

一个基于改进 DBNet++ 模型的铭牌文本检测训练框架，支持预训练和微调两阶段训练流程，使用 ICDAR2015 文字数据与建筑设备金属铭牌背景融合生成合成数据。

## 📋 项目简介

本项目实现了一个改进的 DBNet++ 模型，用于铭牌文本检测任务。主要特点：

- **改进的 DBNet++ 架构**：包含可变形卷积（LDConv）、自适应空间融合（ASF）、倾斜校正等特性
- **两阶段训练**：预训练（合成数据）+ 微调（真实铭牌数据）
- **数据融合**：ICDAR2015 文字与金属铭牌背景纹理融合生成合成数据
- **完整的训练框架**：基于 MMDetection，支持实验跟踪、早停、渐进解冻等高级功能

## ✨ 主要特性

- ✅ 自定义 DBNet++ 模型（可变形卷积、ASF模块、倾斜校正）
- ✅ 两阶段训练流程（预训练 + 微调）
- ✅ 文本背景融合数据集生成
- ✅ 渐进式解冻策略
- ✅ 分层学习率优化
- ✅ 早停机制
- ✅ 实验跟踪与可视化
- ✅ 支持多 GPU 训练

## 🛠️ 环境要求

- Python >= 3.7
- PyTorch >= 1.13.0
- CUDA >= 11.0 (推荐)
- 8GB+ GPU 显存

## 📦 安装步骤

### 1. 克隆项目

```bash
git clone <your-repo-url>
cd model_training
```

### 2. 创建虚拟环境

```bash
conda create -n dbnet_pp python=3.8
conda activate dbnet_pp
```

### 3. 安装依赖

```bash
pip install -r requirement.txt
```

### 4. 安装 MMDetection（如果使用标准 DBNet）

如果您需要使用 MMDetection 的标准 DBNet，请按照 [MMDetection 官方文档](https://mmdetection.readthedocs.io/) 安装。

## 📁 项目结构

```
model_training/
├── configs/                    # 配置文件目录
│   └── textdet/dbnet/
│       ├── dbnet_pp_pretrain.py    # DBNet++ 预训练配置
│       ├── dbnet_pp_finetune.py    # DBNet++ 微调配置
│       ├── dbnet_fusion_pretrain.py # 标准 DBNet 预训练配置
│       └── dbnet_fewshot_finetune.py # 标准 DBNet 微调配置
├── datasets/                   # 数据集实现
│   ├── __init__.py             # 数据集注册
│   ├── nameplate_dataset.py    # 铭牌数据集
│   └── text_background_fusion.py # 文本背景融合数据集
├── models/                     # 模型实现
│   ├── dbnet_pp.py            # DBNet++ 模型（已注册到 MMDetection）
│   └── progressive_unfreeze.py # 渐进解冻策略
├── tools/                      # 工具脚本
│   ├── train.py               # 统一训练入口（MMDetection）
│   ├── test.py                # 测试脚本
│   ├── evaluate.py            # 评估脚本
│   ├── visualize.py           # 可视化工具
│   ├── data_preparation.py    # 数据准备工具
│   └── extract_backgrounds.py # 背景提取工具
├── utils/                      # 工具模块
│   ├── early_stopping.py      # 早停机制
│   ├── layer_wise_optimizer.py # 分层优化器
│   ├── logger.py              # 实验跟踪
│   └── training_utils.py      # 训练工具
├── scripts/                    # 脚本目录
│   └── run_experiment.py      # 批量实验运行器
├── experiments/                # 实验结果目录
├── train.py                    # 原始训练脚本（独立使用）
├── requirement.txt            # 依赖列表
└── readme.md                  # 本文档
```

## 📊 数据准备

### 1. ICDAR2015 数据

下载 ICDAR2015 数据集并放置在 `data/icdar2015/` 目录下：

```
data/
└── icdar2015/
    ├── images/
    └── annotations/
        └── instances_test.json
```

### 2. 铭牌数据

准备铭牌数据集，使用 `tools/data_preparation.py` 转换为 COCO 格式：

```bash
python tools/data_preparation.py
```

数据应放置在：

```
data/
└── nameplate/
    ├── images/
    └── annotations/
        ├── instances_train.json
        ├── instances_val.json
        └── instances_test.json
```

### 3. 背景纹理数据（可选）

使用 `tools/extract_backgrounds.py` 从铭牌图像中提取背景纹理：

```bash
python tools/extract_backgrounds.py
```

## 🚀 使用方法

### 方式一：使用统一训练流程（推荐）

#### 预训练阶段

使用 DBNet++ 模型进行预训练：

```bash
python tools/train.py configs/textdet/dbnet/dbnet_pp_pretrain.py \
    --work-dir work_dirs/dbnet_pp_pretrain \
    --experiment dbnet_pp_pretrain \
    --gpu-ids 0 \
    --deterministic
```

或使用标准 DBNet 模型：

```bash
python tools/train.py configs/textdet/dbnet/dbnet_fusion_pretrain.py \
    --work-dir work_dirs/dbnet_pretrain \
    --experiment dbnet_pretrain \
    --gpu-ids 0
```

#### 微调阶段

加载预训练权重进行微调：

```bash
python tools/train.py configs/textdet/dbnet/dbnet_pp_finetune.py \
    --work-dir work_dirs/dbnet_pp_finetune \
    --experiment dbnet_pp_finetune \
    --load-from work_dirs/dbnet_pp_pretrain/latest.pth \
    --gpu-ids 0 \
    --deterministic
```

#### 恢复训练

如果训练中断，可以从 checkpoint 恢复：

```bash
python tools/train.py configs/textdet/dbnet/dbnet_pp_finetune.py \
    --work-dir work_dirs/dbnet_pp_finetune \
    --resume-from work_dirs/dbnet_pp_finetune/checkpoints/checkpoint_epoch_0100.pth \
    --gpu-ids 0
```

### 方式二：使用原始训练脚本

如果您想使用根目录下的原始 `train.py` 进行训练：

```python
# 在 Python 中直接调用
from train import train_model

# 从头训练
train_model()

# 加载预训练权重微调
train_model(pretrained_path='dbnet++_epoch100.pth')

# 冻结 backbone 微调
train_model(pretrained_path='dbnet++_epoch100.pth', freeze_backbone=True)
```

或在命令行中修改 `train.py` 的 `__main__` 部分后运行：

```bash
python train.py
```

### 批量实验

使用批量实验运行器：

```bash
python scripts/run_experiment.py \
    --experiments exp1 exp2 exp3 \
    --configs configs/textdet/dbnet/dbnet_pp_pretrain.py \
              configs/textdet/dbnet/dbnet_pp_finetune.py \
              configs/textdet/dbnet/dbnet_custom.py \
    --gpu-ids 0 1 2
```

## 🧪 测试与评估

### 测试模型

```bash
python tools/test.py
```

或指定配置和权重：

```python
from tools.test import NameplateTester

tester = NameplateTester(
    config_path='configs/textdet/dbnet/dbnet_test.py',
    checkpoint_path='work_dirs/dbnet_pp_finetune/best_model.pth'
)

# 评估
results = tester.evaluate(metrics=['bbox', 'proposal'])

# 可视化
tester.visualize_predictions(num_samples=5)
```

### 评估指标

模型评估使用以下指标：
- **Hmean**: 文本检测的 F1 分数
- **Precision**: 精确率
- **Recall**: 召回率
- **IoU**: 交并比

## ⚙️ 配置说明

### DBNet++ 模型配置

在配置文件中可以调整以下参数：

```python
model = dict(
    type='DBNetPlusPlus',
    backbone_name='resnet18',  # 可选: 'resnet18', 'resnet34', 'resnet50'
    tilt_correction=True,      # 是否启用倾斜校正
    ...
)
```

### 训练超参数

- **学习率**: 预训练 1e-4，微调 1e-5
- **批次大小**: 根据 GPU 显存调整 `samples_per_gpu`
- **训练轮数**: 预训练 200 epochs，微调 800 epochs
- **早停**: patience=20-30

### 数据增强

预训练阶段使用基础增强（Flip, Resize），微调阶段增加更多增强（Rotate, ColorJitter）。

## 📈 实验结果

实验结果会自动保存在：
- `work_dirs/<experiment_name>/` - 训练输出
- `experiments/<experiment_name>/` - 实验记录和可视化

查看训练曲线：

```bash
tensorboard --logdir work_dirs/
```

## 🔧 高级功能

### 渐进式解冻

在配置中启用渐进解冻策略：

```python
# 在模型中使用
from models.progressive_unfreeze import ProgressiveUnfreeze

unfreeze_manager = ProgressiveUnfreeze(model)
unfreeze_manager.set_epoch(epoch)
```

### 分层学习率

不同层使用不同学习率：

```python
from utils.layer_wise_optimizer import create_layer_wise_optimizer

optimizer = create_layer_wise_optimizer(model, base_lr=1e-4)
```

### 早停机制

自动监控验证指标并早停：

```python
custom_hooks = [
    dict(
        type='EarlyStoppingHook',
        patience=30,
        monitor='val_hmean-iou',
        rule='greater'
    )
]
```

## 📝 开发说明

### 添加新模型

1. 在 `models/` 目录下创建新模型文件
2. 使用 `@DETECTORS.register_module()` 注册
3. 在配置文件中添加 `custom_imports`

### 添加新数据集

1. 在 `datasets/` 目录下实现数据集类
2. 在 `datasets/__init__.py` 中注册
3. 在配置文件中使用 `type='YourDataset'`

## ❓ 常见问题

### Q1: 导入错误 "NameplateDataset not found"

**A**: 确保 `datasets/nameplate_dataset.py` 已实现并正确注册。检查 `datasets/__init__.py` 中的导入。

### Q2: 模型构建失败

**A**: 检查配置文件中 `custom_imports` 是否正确，确保所有模块路径正确。

### Q3: CUDA out of memory

**A**: 减小 `samples_per_gpu` 或使用更小的模型（如 resnet18）。

### Q4: 训练损失不下降

**A**: 
- 检查数据格式是否正确
- 调整学习率
- 检查数据增强是否过度
- 验证标注质量

### Q5: 如何从原始 train.py 的权重转换到 MMDetection 格式

**A**: 需要手动映射权重键名，或使用转换脚本（需要根据实际模型结构编写）。

## 📚 相关文档

- [MMDetection 文档](https://mmdetection.readthedocs.io/)
- [训练指南](TRAINING_GUIDE.md)
- [实验模板](experiments/experiment_template/)

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

[请根据实际情况添加许可证信息]

## 👥 作者

[您的姓名/组织]

---

**注意**: 如果遇到问题，请先查看 [常见问题](#常见问题) 部分，或提交 Issue。


使用玩具数据集的基本步骤和注意事项：
创建玩具集：从你的合成数据中，精挑细选 10-20张 图片和标注。

格式转换：将这10-20个样本的标注，手动或写一个极简脚本，转换成MMOCR支持的格式（如 icdar2015）。

配置与试跑：修改MMOCR的配置文件，将数据路径指向你这个微型数据集。尝试运行训练脚本。

可视化验证（关键步骤！）：在运行训练前，先用MMOCR提供的工具或自己写脚本，把这10张图片和它们对应的标注框/文本画出来。确保在图上显示的框和文本是正确的。这一步能避免你浪费99%的调试时间。

迭代调试：根据命令行报错或可视化结果，修复数据路径、标注格式、张量维度等问题，直到训练能开始并顺利跑完几个epoch。