# utils/early_stopping.py
import numpy as np
import torch
import os


class EarlyStopping:
    """
    早停机制实现
    """

    def __init__(self, patience=10, verbose=False, delta=0,
                 monitor='val_loss', mode='min', save_path='checkpoints'):
        """
        参数:
            patience: 在停止前等待的epoch数
            verbose: 是否打印早停信息
            delta: 认为有改善的最小变化
            monitor: 监控的指标名称
            mode: 'min' 或 'max'
            save_path: 模型保存路径
        """
        self.patience = patience
        self.verbose = verbose
        self.delta = delta
        self.monitor = monitor
        self.mode = mode
        self.save_path = save_path

        os.makedirs(save_path, exist_ok=True)

        if mode == 'min':
            self.best_score = np.inf
            self.compare = lambda x, y: x < y - self.delta
        else:  # mode == 'max'
            self.best_score = -np.inf
            self.compare = lambda x, y: x > y + self.delta

        self.counter = 0
        self.early_stop = False
        self.best_epoch = -1

    def __call__(self, score, model, epoch):
        """
        检查是否应该早停
        """
        if self.compare(score, self.best_score):
            self.save_checkpoint(score, model, epoch)
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            if self.verbose:
                print(f'🎯 最佳模型更新! {self.monitor}: {score:.6f}')
        else:
            self.counter += 1
            if self.verbose:
                print(f'⏳ 早停计数器: {self.counter}/{self.patience}')

            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print('🛑 触发早停!')

        return self.early_stop

    def save_checkpoint(self, score, model, epoch):
        """保存模型checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'best_score': score,
            'monitor': self.monitor,
            'mode': self.mode
        }

        filename = f'best_model_epoch_{epoch}_{self.monitor}_{score:.4f}.pth'
        filepath = os.path.join(self.save_path, filename)
        torch.save(checkpoint, filepath)

        # 同时保存一个固定的best_model.pth
        torch.save(checkpoint, os.path.join(self.save_path, 'best_model.pth'))

        if self.verbose:
            print(f'💾 模型已保存: {filepath}')

    def load_best_model(self, model):
        """加载最佳模型"""
        checkpoint_path = os.path.join(self.save_path, 'best_model.pth')
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f'✅ 加载最佳模型 (epoch {checkpoint["epoch"]}, {self.monitor}: {checkpoint["best_score"]:.4f})')
            return checkpoint['epoch'], checkpoint['best_score']
        else:
            print('❌ 未找到最佳模型文件')
            return -1, None


# MMDetection钩子集成
from mmcv.runner import HOOKS, Hook


@HOOKS.register_module()
class EarlyStoppingHook(Hook):
    """MMDetection早停钩子"""

    def __init__(self, patience=10, monitor='val_hmean-iou', rule='greater', **kwargs):
        self.patience = patience
        self.monitor = monitor
        self.rule = rule
        self.early_stopping = EarlyStopping(
            patience=patience,
            monitor=monitor,
            mode='max' if rule == 'greater' else 'min',
            verbose=True
        )

    def after_train_epoch(self, runner):
        """每个训练epoch后调用"""
        # 从runner中获取当前指标
        if hasattr(runner, 'logger_buffer'):
            metrics = runner.logger_buffer.output
            if self.monitor in metrics:
                score = metrics[self.monitor]

                # 检查是否应该早停
                if self.early_stopping(score, runner.model, runner.epoch):
                    runner.should_stop = True
                    print('🛑 训练因早停而终止')


# 使用示例
def setup_early_stopping(cfg):
    """设置早停配置"""
    early_stop_config = dict(
        type='EarlyStoppingHook',
        patience=cfg.get('early_stop_patience', 20),
        monitor=cfg.get('early_stop_monitor', 'val_hmean-iou'),
        rule=cfg.get('early_stop_rule', 'greater')
    )

    if 'custom_hooks' not in cfg:
        cfg.custom_hooks = []
    cfg.custom_hooks.append(early_stop_config)

    return cfg