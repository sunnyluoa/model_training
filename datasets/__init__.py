"""
数据集模块
确保 NameplateDataset 和 TextBackgroundFusionDataset 可以被正确导入
"""
from mmdet.datasets import DATASETS

# 尝试导入自定义数据集
try:
    from .nameplate_dataset import NameplateDataset
    DATASETS.register_module()(NameplateDataset)
except ImportError:
    print("⚠️ 警告: NameplateDataset 未找到，请确保已实现")

try:
    from .text_background_fusion import TextBackgroundFusionDataset
    DATASETS.register_module()(TextBackgroundFusionDataset)
except ImportError:
    print("⚠️ 警告: TextBackgroundFusionDataset 未找到，请确保已实现")

__all__ = ['NameplateDataset', 'TextBackgroundFusionDataset']


