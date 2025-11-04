# 数据规范化检查清单

本文档说明当前项目中数据规范化的实现情况。

## ✅ 已实现的规范化

### 1. 图像读入与颜色空间统一

**位置**: MMDetection Pipeline (`LoadImageFromFile`)

**实现**:
- ✅ BGR→RGB 转换（`color_type='color'` 自动处理）
- ✅ HWC 格式（OpenCV 默认）
- ✅ 数据类型：读取时为 uint8

**代码位置**: 
```python
# configs/textdet/dbnet/dbnet_toy_dataset.py
dict(type='LoadImageFromFile', color_type='color')
```

### 2. 尺寸与对齐

**位置**: MMDetection Pipeline (`Resize`, `Pad`)

**实现**:
- ✅ Resize 到指定尺寸（保持宽高比）
- ✅ Pad 到 32 的倍数（`size_divisor=32`）

**代码位置**:
```python
dict(type='Resize', img_scale=(640, 640), keep_ratio=True),
dict(type='Pad', size_divisor=32),  # 确保能被32整除
```

### 3. 标注一致性

**位置**: MMDetection Pipeline (`LoadAnnotations`, `Resize`, `Pad`)

**实现**:
- ✅ 标注与图像同步变换（MMDetection 自动处理）
- ⚠️ **注意**: DBNet 需要概率图（shrink_map/threshold_map），当前配置是 bbox 格式
  - 如果需要使用概率图，需要：
    1. 在数据集中生成 shrink_map 和 threshold_map
    2. 使用 MMOCR 的 DBNet pipeline（包含 `GenerateTextSeg` transform）

**代码位置**:
```python
dict(type='LoadAnnotations', with_bbox=True),
# 标注会在 Resize 和 Pad 时自动同步变换
```

### 4. 数据类型转换

**位置**: MMDetection Pipeline (`Normalize`, `DefaultFormatBundle`)

**实现**:
- ✅ HWC→CHW 转换（`DefaultFormatBundle` 自动处理）
- ✅ uint8→float32 转换（归一化后）
- ✅ 归一化到 [0, 1] 范围（`Normalize` transform）

**代码位置**:
```python
dict(type='Normalize', 
     mean=[123.675, 116.28, 103.53], 
     std=[58.395, 57.12, 57.375]),  # ImageNet 归一化
dict(type='DefaultFormatBundle'),  # HWC→CHW, 类型转换
```

### 5. 数据类型规范

**最终输出格式**:
- ✅ `img`: torch.Tensor, shape=(C, H, W), dtype=float32, 范围[0, 1]
- ✅ `gt_bboxes`: torch.Tensor, shape=(N, 4), dtype=float32
- ✅ `gt_labels`: torch.Tensor, shape=(N,), dtype=int64

## ⚠️ 需要注意的要点

### 1. DBNet 的特殊需求

DBNet 通常需要：
- **概率图 (shrink_map)**: 文本区域的收缩概率图
- **阈值图 (threshold_map)**: 用于阈值分割的图

如果您的数据集只有 bbox 标注，需要：
1. 使用 MMOCR 的 pipeline（包含 `GenerateTextSeg`）
2. 或在数据集中手动生成这些图

### 2. 数据验证

在训练前，务必：
1. ✅ 使用 `tools/visualize_dataset.py` 可视化数据
2. ✅ 检查标注框是否正确
3. ✅ 确认数据格式匹配

### 3. 错误处理

当前配置中，MMDetection 会自动处理：
- 图像读取失败
- 标注格式错误
- 尺寸不匹配

但建议在数据集中添加额外的验证：
```python
def __getitem__(self, idx):
    # 读取图像
    img = cv2.imread(img_path)
    if img is None:
        return None  # 跳过无效样本
    
    # 读取标注并验证
    ann = self.load_annotation(ann_path)
    if not self.validate_annotation(ann):
        return None  # 跳过无效标注
    
    # 应用 pipeline
    ...
```

## 📋 完整 Pipeline 流程

```
原始图像 (BGR, HWC, uint8)
    ↓
LoadImageFromFile
    ↓
RGB, HWC, uint8
    ↓
LoadAnnotations
    ↓
加载标注 (bbox/polygon)
    ↓
Resize (保持宽高比)
    ↓
图像和标注同步缩放
    ↓
Pad (填充到32的倍数)
    ↓
图像和标注同步填充
    ↓
Normalize (归一化)
    ↓
float32, 范围[0, 1]
    ↓
DefaultFormatBundle
    ↓
HWC → CHW
    ↓
Collect
    ↓
最终输出: {
    'img': Tensor(C, H, W), float32,
    'gt_bboxes': Tensor(N, 4), float32,
    'gt_labels': Tensor(N,), int64
}
```

## 🔧 如何验证规范化

### 1. 可视化验证

```bash
python tools/visualize_dataset.py --data-dir data/toy_dataset_icdar --max-samples 20
```

### 2. 数据加载测试

```python
from mmcv import Config
from mmdet.datasets import build_dataset

cfg = Config.fromfile('configs/textdet/dbnet/dbnet_toy_dataset.py')
dataset = build_dataset(cfg.data.train)

# 测试加载一个样本
sample = dataset[0]
print(f"Image shape: {sample['img'].data.shape}")  # 应该是 (C, H, W)
print(f"Image dtype: {sample['img'].data.dtype}")  # 应该是 float32
print(f"Bboxes shape: {sample['gt_bboxes'].data.shape}")
print(f"Labels shape: {sample['gt_labels'].data.shape}")
```

### 3. 训练前检查

运行训练时会自动检查：
- 数据格式是否正确
- 维度是否匹配
- 类型是否正确

## 📝 总结

**当前状态**: ✅ 所有必要的规范化都已包含在 MMDetection Pipeline 中

**不需要额外代码**: MMDetection 的 `DefaultFormatBundle` 会自动处理所有格式转换

**需要做的**:
1. ✅ 确保数据集格式正确（使用可视化工具验证）
2. ✅ 如果使用 DBNet，考虑添加概率图生成（或使用 MMOCR pipeline）
3. ✅ 在训练前运行可视化验证

