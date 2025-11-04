# models/progressive_unfreeze.py
import torch
import torch.nn as nn
from mmcv.runner import BaseModule
from collections import OrderedDict


class ProgressiveUnfreeze(BaseModule):
    """
    渐进式解冻策略实现
    """

    def __init__(self, model, unfreeze_schedule=None):
        super().__init__()
        self.model = model
        self.unfreeze_schedule = unfreeze_schedule or {
            'backbone.layer1': 0,  # 第0轮解冻
            'backbone.layer2': 5,  # 第5轮解冻
            'backbone.layer3': 10,  # 第10轮解冻
            'backbone.layer4': 15,  # 第15轮解冻
        }
        self.current_epoch = 0

        # 初始冻结所有backbone层
        self._freeze_all_backbone()

    def _freeze_all_backbone(self):
        """冻结所有骨干网络参数"""
        for name, param in self.model.named_parameters():
            if 'backbone' in name:
                param.requires_grad = False
                print(f'❄️ 冻结: {name}')
            else:
                param.requires_grad = True
                print(f'🔥 可训练: {name}')

    def set_epoch(self, epoch):
        """设置当前epoch并应用解冻策略"""
        self.current_epoch = epoch
        self._apply_unfreeze_schedule()

    def _apply_unfreeze_schedule(self):
        """根据当前epoch应用解冻计划"""
        for layer_pattern, unlock_epoch in self.unfreeze_schedule.items():
            if self.current_epoch == unlock_epoch:
                self._unfreeze_layer(layer_pattern)

    def _unfreeze_layer(self, layer_pattern):
        """解冻特定层"""
        unfrozen_count = 0
        for name, param in self.model.named_parameters():
            if layer_pattern in name and not param.requires_grad:
                param.requires_grad = True
                unfrozen_count += 1
                print(f'🎯 Epoch {self.current_epoch}: 解冻 {name}')

        if unfrozen_count > 0:
            print(f'🚀 Epoch {self.current_epoch}: 已解冻 {layer_pattern} 的 {unfrozen_count} 个参数')

    def get_trainable_params(self):
        """获取当前可训练参数信息"""
        trainable_params = []
        frozen_params = []

        for name, param in self.model.named_parameters():
            if param.requires_grad:
                trainable_params.append((name, param.numel()))
            else:
                frozen_params.append((name, param.numel()))

        total_trainable = sum(p[1] for p in trainable_params)
        total_frozen = sum(p[1] for p in frozen_params)
        total_params = total_trainable + total_frozen

        print(f'📊 参数统计: 可训练 {total_trainable:,} | 冻结 {total_frozen:,} | 总计 {total_params:,}')

        return {
            'trainable': trainable_params,
            'frozen': frozen_params,
            'trainable_count': total_trainable,
            'frozen_count': total_frozen,
            'trainable_ratio': total_trainable / total_params
        }


class LayerWiseOptimizer:
    """
    分层学习率优化器
    """

    def __init__(self, base_lr=0.001):
        self.base_lr = base_lr
        self.layer_multipliers = {
            # backbone层 - 小学习率
            'backbone.layer1': 0.1,
            'backbone.layer2': 0.2,
            'backbone.layer3': 0.5,
            'backbone.layer4': 1.0,
            # 颈部网络 - 中等学习率
            'neck': 2.0,
            # 检测头 - 大学习率
            'bbox_head': 3.0,
            'mask_head': 3.0,
        }

    def get_parameter_groups(self, model):
        """获取分层参数组"""
        parameter_groups = []

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            # 查找匹配的层模式
            lr_multiplier = 1.0
            for pattern, multiplier in self.layer_multipliers.items():
                if pattern in name:
                    lr_multiplier = multiplier
                    break

            parameter_groups.append({
                'params': param,
                'lr': self.base_lr * lr_multiplier,
                'lr_multiplier': lr_multiplier,
                'name': name,
                'param_shape': param.shape
            })

        # 打印分层学习率配置
        self._print_layer_config(parameter_groups)

        return parameter_groups

    def _print_layer_config(self, parameter_groups):
        """打印分层学习率配置"""
        print('🎯 分层学习率配置:')
        layer_groups = {}

        for group in parameter_groups:
            layer_type = 'other'
            for pattern in self.layer_multipliers.keys():
                if pattern in group['name']:
                    layer_type = pattern
                    break

            if layer_type not in layer_groups:
                layer_groups[layer_type] = []
            layer_groups[layer_type].append(group)

        for layer_type, groups in layer_groups.items():
            total_params = sum(g['params'].numel() for g in groups)
            avg_lr = sum(g['lr'] for g in groups) / len(groups)
            print(f'  {layer_type:20} | LR: {avg_lr:.2e} | 参数: {total_params:,}')


class FineTuneScheduler:
    """
    微调调度器 - 结合渐进解冻和分层学习率
    """

    def __init__(self, model, optimizer, total_epochs):
        self.model = model
        self.optimizer = optimizer
        self.total_epochs = total_epochs

        self.progressive_unfreeze = ProgressiveUnfreeze(model)
        self.layer_wise_optimizer = LayerWiseOptimizer()

    def step(self, epoch):
        """每个epoch开始时调用"""
        # 应用渐进解冻
        self.progressive_unfreeze.set_epoch(epoch)

        # 更新分层学习率
        self._update_layer_wise_lr(epoch)

        # 打印训练状态
        self._print_training_status(epoch)

    def _update_layer_wise_lr(self, epoch):
        """更新分层学习率"""
        param_groups = self.layer_wise_optimizer.get_parameter_groups(self.model)

        # 更新优化器的参数组
        self.optimizer.param_groups = []
        for group in param_groups:
            self.optimizer.add_param_group({
                'params': group['params'],
                'lr': group['lr']
            })

    def _print_training_status(self, epoch):
        """打印训练状态"""
        param_info = self.progressive_unfreeze.get_trainable_params()

        print(f'\n📈 Epoch {epoch}/{self.total_epochs} 训练状态:')
        print(f'  可训练参数比例: {param_info["trainable_ratio"]:.1%}')
        print(f'  当前学习率范围: {min(pg["lr"] for pg in self.optimizer.param_groups):.2e} ~ '
              f'{max(pg["lr"] for pg in self.optimizer.param_groups):.2e}')


# 在MMDetection中注册自定义模块
from mmdet.models import DETECTORS
from mmdet.models.detectors import SingleStageDetector


@DETECTORS.register_module()
class DBNetWithProgressiveUnfreeze(SingleStageDetector):
    """支持渐进解冻的DBNet"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.progressive_unfreeze = None
        self.finetune_scheduler = None

    def init_weights(self):
        """初始化权重"""
        super().init_weights()
        print('✅ DBNetWithProgressiveUnfreeze 初始化完成')

    def setup_finetune(self, optimizer, total_epochs):
        """设置微调策略"""
        self.progressive_unfreeze = ProgressiveUnfreeze(self)
        self.finetune_scheduler = FineTuneScheduler(self, optimizer, total_epochs)
        print('🎯 渐进式微调策略已设置')

    def train(self, mode=True):
        """训练模式设置"""
        super().train(mode)
        return self


def create_progressive_optimizer(model, base_lr=0.001, optimizer_type='SGD'):
    """
    创建支持渐进解冻的优化器
    """
    layer_optimizer = LayerWiseOptimizer(base_lr=base_lr)
    param_groups = layer_optimizer.get_parameter_groups(model)

    if optimizer_type == 'SGD':
        optimizer = torch.optim.SGD(
            [{'params': group['params'], 'lr': group['lr']} for group in param_groups],
            momentum=0.9,
            weight_decay=0.0001
        )
    elif optimizer_type == 'AdamW':
        optimizer = torch.optim.AdamW(
            [{'params': group['params'], 'lr': group['lr']} for group in param_groups],
            weight_decay=0.01
        )
    else:
        raise ValueError(f'不支持的优化器类型: {optimizer_type}')

    return optimizer


# 使用示例
if __name__ == '__main__':
    # 示例用法
    print('🔧 ProgressiveUnfreeze 模块测试')


    # 模拟一个模型
    class MockModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 64, 3, padding=1),
                nn.Conv2d(64, 128, 3, padding=1),
                nn.Conv2d(128, 256, 3, padding=1),
            )
            self.neck = nn.Conv2d(256, 512, 1)
            self.bbox_head = nn.Linear(512, 10)


    model = MockModel()
    unfreeze_manager = ProgressiveUnfreeze(model)

    # 测试不同epoch的解冻状态
    for epoch in [0, 5, 10, 15]:
        unfreeze_manager.set_epoch(epoch)
        unfreeze_manager.get_trainable_params()