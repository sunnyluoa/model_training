# 训练流程集成指南

本文档说明如何将根目录下的 `train.py`（包含自定义 DBNet++ 模型）融入到统一的训练流程中。

## 📋 项目结构

```
model_training/
├── train.py                    # 根目录的原始训练脚本（自定义 DBNet++）
├── tools/
│   └── train.py               # MMDetection 统一训练入口
├── models/
│   └── dbnet_pp.py            # 提取并注册的 DBNet++ 模型
├── datasets/
│   ├── __init__.py            # 数据集注册文件
│   ├── nameplate_dataset.py   # 铭牌数据集（您已实现）
│   └── text_background_fusion.py  # 文本背景融合数据集（您已实现）
└── configs/textdet/dbnet/
    ├── dbnet_pp_pretrain.py   # DBNet++ 预训练配置
    └── dbnet_pp_finetune.py   # DBNet++ 微调配置
```

## 🚀 使用方法

### 方式一：使用 MMDetection 统一训练流程（推荐）

#### 1. 预训练阶段（使用 DBNet++ 模型）

```bash
python tools/train.py configs/textdet/dbnet/dbnet_pp_pretrain.py \
    --work-dir work_dirs/dbnet_pp_pretrain \
    --experiment dbnet_pp_pretrain \
    --gpu-ids 0 \
    --deterministic
```

#### 2. 微调阶段（使用预训练权重）

```bash
python tools/train.py configs/textdet/dbnet/dbnet_pp_finetune.py \
    --work-dir work_dirs/dbnet_pp_finetune \
    --experiment dbnet_pp_finetune \
    --load-from work_dirs/dbnet_pp_pretrain/latest.pth \
    --gpu-ids 0 \
    --deterministic
```

### 方式二：使用原始 train.py（独立训练）

如果您想继续使用根目录下的原始 `train.py` 进行训练：

```python
# 在 train.py 中调用
from train import train_model

# 从头训练
train_model()

# 微调预训练模型
train_model(pretrained_path='dbnet++_epoch100.pth')

# 冻结backbone微调
train_model(pretrained_path='dbnet++_epoch100.pth', freeze_backbone=True)
```

## 🔧 关键集成点

### 1. 模型注册

`models/dbnet_pp.py` 中的 `DBNetPlusPlus` 已经注册到 MMDetection：

```python
@DETECTORS.register_module()
class DBNetPlusPlus(SingleStageDetector):
    ...
```

### 2. 数据集注册

在 `datasets/__init__.py` 中自动注册：

```python
from .nameplate_dataset import NameplateDataset
DATASETS.register_module()(NameplateDataset)

from .text_background_fusion import TextBackgroundFusionDataset
DATASETS.register_module()(TextBackgroundFusionDataset)
```

### 3. 配置文件中的 custom_imports

所有配置文件都包含 `custom_imports` 确保模块被正确加载：

```python
custom_imports = dict(
    imports=[
        'models.dbnet_pp',
        'datasets.nameplate_dataset',
        'datasets.text_background_fusion',
        'utils.early_stopping'
    ],
    allow_failed_imports=False
)
```

## 📝 数据集要求

确保您的数据集实现符合以下接口：

### NameplateDataset
- 继承自 `mmdet.datasets.CustomDataset` 或 `mmdet.datasets.Dataset`
- 返回格式：`{'img': tensor, 'gt_bboxes': tensor, 'gt_labels': tensor}`

### TextBackgroundFusionDataset
- 参数：`icdar_data_path`, `nameplate_backgrounds`, `num_samples`
- 返回格式：同上

## ⚙️ 配置说明

### DBNet++ 模型配置

```python
model = dict(
    type='DBNetPlusPlus',
    backbone=None,              # 使用torch hub方式
    backbone_name='resnet18',   # 可选: resnet18/34/50
    tilt_correction=True,       # 启用倾斜校正
    ...
)
```

### 数据增强配置

预训练阶段使用基础增强：
- RandomFlip
- Resize
- Normalize

微调阶段增加更多增强：
- RandomRotate
- ColorJitter
- 等

## 🔍 训练监控

训练过程中会：
1. 自动记录实验配置到 `experiments/<experiment_name>/`
2. 保存训练曲线和指标
3. 支持早停机制
4. 定期保存 checkpoint

## ❗ 注意事项

1. **数据集路径**：确保 `data_root` 配置正确
2. **模型兼容性**：根目录 `train.py` 的模型权重格式与 MMDetection 格式不同，需要转换
3. **内存管理**：根据GPU显存调整 `samples_per_gpu`
4. **学习率**：预训练使用较大学习率（1e-4），微调使用较小学习率（1e-5）

## 🐛 常见问题

### Q: 导入错误 "NameplateDataset not found"
A: 确保 `datasets/nameplate_dataset.py` 已实现并正确注册

### Q: 模型构建失败
A: 检查 `custom_imports` 配置是否正确，确保所有模块路径正确

### Q: 训练时损失不下降
A: 检查数据格式是否正确，确保标注格式匹配模型期望

## 📚 相关文件

- `models/dbnet_pp.py`: DBNet++ 模型实现
- `tools/train.py`: 统一训练入口
- `utils/early_stopping.py`: 早停机制
- `utils/logger.py`: 实验跟踪


