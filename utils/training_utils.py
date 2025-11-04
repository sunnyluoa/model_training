# utils/training_utils.py
import math
import torch
from torch.optim.lr_scheduler import _LRScheduler


class WarmupCosineLR(_LRScheduler):
    """
    带热身的余弦退火学习率调度器
    """

    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr_ratio=0.01, last_epoch=-1):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr_ratio = min_lr_ratio
        super(WarmupCosineLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            # 线性热身
            alpha = self.last_epoch / self.warmup_epochs
            return [base_lr * alpha for base_lr in self.base_lrs]
        else:
            # 余弦退火
            progress = (self.last_epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            return [base_lr * (self.min_lr_ratio + (1 - self.min_lr_ratio) * cosine_decay)
                    for base_lr in self.base_lrs]


class LayerWiseLRScheduler:
    """
    分层学习率调度器
    """

    def __init__(self, optimizer, layer_lr_multipliers):
        self.optimizer = optimizer
        self.layer_lr_multipliers = layer_lr_multipliers
        self.initial_lrs = [group['lr'] for group in optimizer.param_groups]

    def step(self, epoch):
        """更新各层学习率"""
        for i, group in enumerate(self.optimizer.param_groups):
            base_lr = self.initial_lrs[i]
            multiplier = 1.0

            # 根据参数名称确定学习率倍数
            for layer_pattern, mult in self.layer_lr_multipliers.items():
                if layer_pattern in group['name']:
                    multiplier = mult
                    break

            # 应用学习率
            group['lr'] = base_lr * multiplier

        return [group['lr'] for group in self.optimizer.param_groups]


def create_lr_scheduler(optimizer, cfg):
    """
    创建学习率调度器
    """
    lr_config = cfg.lr_config

    if lr_config.policy == 'step':
        from torch.optim.lr_scheduler import StepLR
        scheduler = StepLR(
            optimizer,
            step_size=lr_config.step[0] if isinstance(lr_config.step, list) else lr_config.step,
            gamma=0.1
        )
    elif lr_config.policy == 'cosine':
        scheduler = WarmupCosineLR(
            optimizer,
            warmup_epochs=lr_config.warmup_iters,
            total_epochs=cfg.runner.max_epochs,
            min_lr_ratio=0.01
        )
    else:
        from torch.optim.lr_scheduler import LambdaLR
        scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0)

    return scheduler


def plot_lr_schedule(scheduler, total_epochs, save_path='lr_schedule.png'):
    """
    绘制学习率变化曲线
    """
    import matplotlib.pyplot as plt

    lrs = []
    for epoch in range(total_epochs):
        lrs.append(scheduler.get_last_lr()[0])
        scheduler.step()

    plt.figure(figsize=(10, 6))
    plt.plot(range(total_epochs), lrs)
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Schedule')
    plt.grid(True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()