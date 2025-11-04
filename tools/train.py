# train.py
import os
import torch
import argparse
import time
from mmcv import Config
from mmdet.datasets import build_dataset
from mmdet.models import build_detector
from mmdet.apis import train_detector, single_gpu_test
from mmcv.runner import get_dist_info, init_dist

from utils.logger import ExperimentTracker
from utils.early_stopping import EarlyStopping, setup_early_stopping
from utils.training_utils import create_lr_scheduler, LayerWiseLRScheduler
from utils.layer_wise_optimizer import create_layer_wise_optimizer


def parse_args():
    parser = argparse.ArgumentParser(description='训练铭牌文本检测模型')
    parser.add_argument('config', help='配置文件路径')
    parser.add_argument('--work-dir', help='工作目录')
    parser.add_argument('--resume-from', help='从checkpoint恢复训练')
    parser.add_argument('--load-from', help='加载预训练模型')
    parser.add_argument('--gpu-ids', type=int, nargs='+', help='使用的GPU ID')
    parser.add_argument('--experiment', default='default_experiment', help='实验名称')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--deterministic', action='store_true', help='是否使用确定性算法')

    args = parser.parse_args()
    return args


def setup_environment(args):
    """设置训练环境"""
    # 设置随机种子
    if args.deterministic:
        torch.manual_seed(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # 设置GPU
    if args.gpu_ids is not None:
        gpu_ids = args.gpu_ids
    else:
        gpu_ids = range(1) if torch.cuda.is_available() else []

    return gpu_ids


def build_model_and_data(cfg, gpu_ids):
    """构建模型和数据集"""
    # 构建模型
    model = build_detector(
        cfg.model,
        train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg')
    )

    # 构建数据集
    datasets = [build_dataset(cfg.data.train)]

    # 如果有验证集，也构建
    if 'val' in cfg.data:
        val_dataset = build_dataset(cfg.data.val)
    else:
        val_dataset = None

    print(f"✅ 模型和数据集构建完成")
    print(f"📊 训练集大小: {len(datasets[0])}")
    if val_dataset:
        print(f"📊 验证集大小: {len(val_dataset)}")

    return model, datasets, val_dataset


def main():
    """主训练函数"""
    args = parse_args()

    # 加载配置
    cfg = Config.fromfile(args.config)

    # 设置工作目录
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = f'work_dirs/{args.experiment}'

    os.makedirs(cfg.work_dir, exist_ok=True)

    # 设置环境
    gpu_ids = setup_environment(args)

    # 初始化实验跟踪器
    tracker = ExperimentTracker(args.experiment)

    # 记录配置和超参数
    tracker.log_config(cfg._cfg_dict)
    tracker.log_hyperparameters({
        "config_file": args.config,
        "work_dir": cfg.work_dir,
        "gpu_ids": gpu_ids,
        "seed": args.seed,
        "deterministic": args.deterministic
    })

    # 构建模型和数据集
    model, datasets, val_dataset = build_model_and_data(cfg, gpu_ids)

    # 加载预训练权重
    if args.load_from:
        print(f"📥 加载预训练权重: {args.load_from}")
        checkpoint = torch.load(args.load_from, map_location='cpu')
        if 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'], strict=False)
        else:
            model.load_state_dict(checkpoint, strict=False)

    # 设置早停
    cfg = setup_early_stopping(cfg)

    # 开始训练
    print("🚀 开始训练...")
    start_time = time.time()

    train_detector(
        model=model,
        dataset=datasets,
        cfg=cfg,
        distributed=len(gpu_ids) > 1,
        validate=True,
        timestamp=None,
        meta=dict()
    )

    training_time = time.time() - start_time
    print(f"✅ 训练完成! 总时长: {training_time:.2f} 秒")

    # 保存最终模型
    final_model_path = os.path.join(cfg.work_dir, 'final_model.pth')
    torch.save(model.state_dict(), final_model_path)
    print(f"💾 最终模型已保存: {final_model_path}")

    # 完成实验记录
    tracker.complete_experiment({
        "training_time": training_time,
        "final_model_path": final_model_path,
        "total_epochs": cfg.runner.max_epochs
    })


if __name__ == '__main__':
    main()