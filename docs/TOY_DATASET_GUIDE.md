# 玩具数据集快速验证指南

本指南帮助您使用 10-20 张精选图片快速验证训练流程，避免浪费时间在调试数据格式上。

## 📋 完整流程

### 步骤 1: 创建玩具数据集

从您的合成数据中精挑细选 10-20 张图片和标注：

```bash
python tools/create_toy_dataset.py \
    --source-dir data/your_synthetic_data \
    --output-dir data/toy_dataset \
    --num-samples 15
```

**输出**:
- `data/toy_dataset/images/` - 精选的图片
- `data/toy_dataset/annotations/` - 对应的标注文件
- `data/toy_dataset/index.json` - 索引文件

### 步骤 2: 转换为 ICDAR2015 格式

将玩具数据集转换为 MMOCR/MMDetection 支持的格式：

```bash
python tools/convert_to_icdar2015.py \
    --source-dir data/toy_dataset \
    --output-dir data/toy_dataset_icdar
```

**输出**:
- `data/toy_dataset_icdar/images/` - 图片
- `data/toy_dataset_icdar/annotations/` - ICDAR2015 格式标注
  - `*.txt` - ICDAR2015 文本格式
  - `*.json` - JSON 格式
  - `instances_train.json` - COCO 格式（用于 MMDetection）

### 步骤 3: 可视化验证（关键！）

**在训练前必须执行这一步！** 可视化图片和标注，确保格式正确：

```bash
# 单个样本可视化
python tools/visualize_dataset.py \
    --data-dir data/toy_dataset_icdar \
    --output-dir visualizations \
    --max-samples 20

# 网格可视化（所有样本在一张图上）
python tools/visualize_dataset.py \
    --data-dir data/toy_dataset_icdar \
    --output-dir visualizations \
    --max-samples 20 \
    --grid
```

**检查要点**:
- ✅ 图片能正常显示
- ✅ 标注框位置正确（绿色框）
- ✅ 多边形标注正确（红色框，如果有）
- ✅ 没有明显的标注错误

**如果发现问题**:
- 标注框位置不对 → 检查标注格式转换
- 图片显示异常 → 检查图片路径和格式
- 缺少标注 → 检查标注文件是否存在

### 步骤 4: 配置训练

使用已创建的玩具数据集配置：

```python
# configs/textdet/dbnet/dbnet_toy_dataset.py
# 已配置好所有规范化步骤
```

**关键配置**:
- 数据路径: `data/toy_dataset_icdar/`
- 批量大小: `samples_per_gpu=2`（小批量）
- Epoch 数: `max_epochs=10`（快速验证）

### 步骤 5: 运行训练

```bash
python tools/train.py configs/textdet/dbnet/dbnet_toy_dataset.py \
    --work-dir work_dirs/toy_experiment \
    --experiment toy_experiment \
    --gpu-ids 0 \
    --deterministic
```

**预期结果**:
- ✅ 训练能正常开始
- ✅ 没有数据加载错误
- ✅ Loss 能正常计算（可能不下降，因为是玩具数据）
- ✅ 能完成至少 1 个 epoch

### 步骤 6: 迭代调试

根据错误信息修复问题：

**常见错误与解决方案**:

1. **`KeyError: 'img'`**
   - 原因: Pipeline 配置问题
   - 解决: 检查 `Collect` 中的 `keys` 是否正确

2. **`ValueError: invalid bbox`**
   - 原因: 标注格式错误
   - 解决: 检查标注文件，确保 bbox 坐标正确

3. **`RuntimeError: CUDA out of memory`**
   - 原因: 批量太大或图片太大
   - 解决: 减小 `samples_per_gpu` 或 `img_scale`

4. **`TypeError: expected Tensor`**
   - 原因: 数据类型不匹配
   - 解决: 检查 Pipeline 是否正确转换类型

## 🔍 数据规范化检查

所有规范化步骤都已包含在配置文件的 Pipeline 中：

### ✅ 已实现的规范化

1. **图像读入与颜色空间统一**
   ```python
   dict(type='LoadImageFromFile', color_type='color')  # BGR→RGB
   ```

2. **尺寸与对齐**
   ```python
   dict(type='Resize', img_scale=(640, 640), keep_ratio=True),
   dict(type='Pad', size_divisor=32),  # 填充到32的倍数
   ```

3. **标注一致性**
   - MMDetection 自动同步变换标注

4. **数据类型转换**
   ```python
   dict(type='Normalize', mean=[...], std=[...]),  # 归一化
   dict(type='DefaultFormatBundle'),  # HWC→CHW, float32
   ```

详细说明请查看: [规范化检查清单](NORMALIZATION_CHECKLIST.md)

## 📊 数据格式要求

### 输入格式

**图片**:
- 格式: JPG/PNG
- 位置: `data/toy_dataset_icdar/images/`

**标注** (COCO 格式):
```json
{
  "images": [
    {
      "id": 1,
      "file_name": "image001.jpg",
      "width": 640,
      "height": 480
    }
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "bbox": [x, y, w, h],
      "area": w * h,
      "segmentation": [[x1, y1, x2, y2, ...]],
      "iscrowd": 0
    }
  ],
  "categories": [
    {"id": 1, "name": "text"}
  ]
}
```

### 输出格式（模型输入）

经过 Pipeline 后，数据格式为：
```python
{
    'img': Tensor,        # shape: (C, H, W), dtype: float32
    'gt_bboxes': Tensor,  # shape: (N, 4), dtype: float32
    'gt_labels': Tensor   # shape: (N,), dtype: int64
}
```

## ⚠️ 注意事项

1. **数据量**: 玩具数据集只有 10-20 张，训练效果不会好，仅用于验证流程
2. **过拟合**: 小数据集容易过拟合，这是正常的
3. **Loss 不下降**: 正常，因为数据太少
4. **验证集**: 玩具数据集可以训练集和验证集用同一个文件

## ✅ 成功标准

完成以下检查项，说明训练流程正常：

- [ ] 玩具数据集创建成功
- [ ] 格式转换成功
- [ ] 可视化验证通过（标注正确）
- [ ] 训练能正常启动（无报错）
- [ ] 能完成至少 1 个 epoch
- [ ] Loss 能正常计算（无论是否下降）
- [ ] 能保存 checkpoint

## 🚀 下一步

验证成功后，可以：
1. 使用完整数据集训练
2. 调整超参数
3. 添加更多数据增强
4. 尝试不同的模型配置

## 📝 快速命令汇总

```bash
# 1. 创建玩具数据集
python tools/create_toy_dataset.py --source-dir data/synthetic --output-dir data/toy_dataset --num-samples 15

# 2. 转换为 ICDAR2015 格式
python tools/convert_to_icdar2015.py --source-dir data/toy_dataset --output-dir data/toy_dataset_icdar

# 3. 可视化验证
python tools/visualize_dataset.py --data-dir data/toy_dataset_icdar --max-samples 20 --grid

# 4. 训练
python tools/train.py configs/textdet/dbnet/dbnet_toy_dataset.py --work-dir work_dirs/toy --experiment toy --gpu-ids 0
```

## ❓ 问题排查

如果遇到问题，按顺序检查：

1. **数据是否存在**: 检查 `data/toy_dataset_icdar/` 目录
2. **标注格式**: 使用可视化工具验证
3. **配置路径**: 检查配置文件中的数据路径
4. **Pipeline**: 检查 Pipeline 配置是否正确
5. **模型**: 检查模型配置是否正确

更多问题请查看 [规范化检查清单](NORMALIZATION_CHECKLIST.md)

