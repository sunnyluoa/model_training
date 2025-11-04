# utils/logger.py
import json
import os
import pandas as pd
import torch
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np


class ExperimentTracker:
    """
    完整的实验跟踪系统
    """

    def __init__(self, experiment_name, log_dir="experiments"):
        self.experiment_name = experiment_name
        self.log_dir = os.path.join(log_dir, experiment_name)
        self.start_time = datetime.now()

        # 创建实验目录
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(os.path.join(self.log_dir, "checkpoints"), exist_ok=True)
        os.makedirs(os.path.join(self.log_dir, "visualizations"), exist_ok=True)

        # 初始化日志文件
        self.metrics_file = os.path.join(self.log_dir, "metrics.csv")
        self.config_file = os.path.join(self.log_dir, "config.json")
        self.hparams_file = os.path.join(self.log_dir, "hparams.json")

        # 记录实验开始信息
        self.experiment_info = {
            "name": experiment_name,
            "start_time": self.start_time.isoformat(),
            "status": "running"
        }

        print(f"🔬 实验 '{experiment_name}' 开始于 {self.start_time}")

    def log_config(self, config_dict):
        """记录实验配置"""
        with open(self.config_file, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)
        print("✅ 实验配置已保存")

    def log_hyperparameters(self, hparams_dict):
        """记录超参数"""
        # 添加计算信息
        hparams_dict.update({
            "gpu_count": torch.cuda.device_count(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "timestamp": datetime.now().isoformat()
        })

        with open(self.hparams_file, 'w', encoding='utf-8') as f:
            json.dump(hparams_dict, f, indent=2, ensure_ascii=False)
        print("✅ 超参数已保存")

    def log_metrics(self, epoch, metrics_dict):
        """记录训练指标"""
        metrics_dict["epoch"] = epoch
        metrics_dict["timestamp"] = datetime.now().isoformat()
        metrics_dict["experiment"] = self.experiment_name

        # 保存到CSV
        df = pd.DataFrame([metrics_dict])
        if os.path.exists(self.metrics_file):
            existing_df = pd.read_csv(self.metrics_file)
            df = pd.concat([existing_df, df], ignore_index=True)
        df.to_csv(self.metrics_file, index=False)

        # 打印关键指标
        if "train_loss" in metrics_dict and "val_loss" in metrics_dict:
            print(f"📊 Epoch {epoch:3d} | Train Loss: {metrics_dict['train_loss']:.4f} | "
                  f"Val Loss: {metrics_dict['val_loss']:.4f} | "
                  f"LR: {metrics_dict.get('lr', 0):.2e}")

    def save_checkpoint(self, model, optimizer, scheduler, epoch, metrics):
        """保存模型checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'metrics': metrics,
            'experiment_name': self.experiment_name
        }

        checkpoint_path = os.path.join(self.log_dir, "checkpoints", f"checkpoint_epoch_{epoch:04d}.pth")
        torch.save(checkpoint, checkpoint_path)

        # 同时保存最新和最佳模型
        torch.save(checkpoint, os.path.join(self.log_dir, "checkpoints", "latest.pth"))

        # 如果是最佳模型，也单独保存
        if metrics.get('is_best', False):
            torch.save(checkpoint, os.path.join(self.log_dir, "checkpoints", "best_model.pth"))
            print(f"🎯 最佳模型已保存 (Epoch {epoch})")

    def plot_training_curves(self):
        """绘制训练曲线"""
        if not os.path.exists(self.metrics_file):
            return

        df = pd.read_csv(self.metrics_file)

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # 损失曲线
        if 'train_loss' in df.columns:
            axes[0, 0].plot(df['epoch'], df['train_loss'], label='Train Loss')
        if 'val_loss' in df.columns:
            axes[0, 0].plot(df['epoch'], df['val_loss'], label='Val Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        # 学习率曲线
        if 'lr' in df.columns:
            axes[0, 1].plot(df['epoch'], df['lr'])
            axes[0, 1].set_title('Learning Rate Schedule')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Learning Rate')
            axes[0, 1].grid(True)

        # 准确率曲线 (如果有)
        accuracy_metrics = [col for col in df.columns if 'accuracy' in col.lower() or 'hmean' in col]
        for metric in accuracy_metrics[:2]:  # 最多显示两个准确率指标
            axes[1, 0].plot(df['epoch'], df[metric], label=metric)
        if accuracy_metrics:
            axes[1, 0].set_title('Accuracy Metrics')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Score')
            axes[1, 0].legend()
            axes[1, 0].grid(True)

        # 其他自定义指标
        other_metrics = [col for col in df.columns if
                         col not in ['epoch', 'timestamp', 'experiment', 'train_loss', 'val_loss',
                                     'lr'] + accuracy_metrics]
        for metric in other_metrics[:4]:  # 最多显示4个其他指标
            axes[1, 1].plot(df['epoch'], df[metric], label=metric)
        if other_metrics:
            axes[1, 1].set_title('Other Metrics')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Value')
            axes[1, 1].legend()
            axes[1, 1].grid(True)

        plt.tight_layout()
        plot_path = os.path.join(self.log_dir, "visualizations", "training_curves.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"📈 训练曲线已保存: {plot_path}")

    def complete_experiment(self, final_metrics=None):
        """标记实验完成"""
        self.experiment_info.update({
            "end_time": datetime.now().isoformat(),
            "status": "completed",
            "duration": str(datetime.now() - self.start_time),
            "final_metrics": final_metrics or {}
        })

        # 更新实验信息
        info_file = os.path.join(self.log_dir, "experiment_info.json")
        with open(info_file, 'w', encoding='utf-8') as f:
            json.dump(self.experiment_info, f, indent=2, ensure_ascii=False)

        # 生成训练曲线
        self.plot_training_curves()

        print(f"✅ 实验 '{self.experiment_name}' 完成!")
        print(f"⏱️  总时长: {self.experiment_info['duration']}")

        return self.experiment_info


# 实验模板
class ExperimentTemplate:
    """实验模板生成器"""

    @staticmethod
    def create_experiment_template(exp_name, config):
        """创建实验模板"""
        template_dir = f"experiments/{exp_name}"
        os.makedirs(template_dir, exist_ok=True)

        # 创建配置文件
        config_path = os.path.join(template_dir, "config.yaml")
        with open(config_path, 'w') as f:
            f.write("# 实验配置\n")
            for key, value in config.items():
                f.write(f"{key}: {value}\n")

        # 创建命令文件
        command_path = os.path.join(template_dir, "command.txt")
        with open(command_path, 'w') as f:
            f.write(f"python train.py --config configs/textdet/dbnet/dbnet_fusion_pretrain.py "
                    f"--work-dir work_dirs/{exp_name}\n")

        # 创建实验笔记
        notes_path = os.path.join(template_dir, "notes.md")
        with open(notes_path, 'w') as f:
            f.write(f"# 实验: {exp_name}\n\n")
            f.write("## 实验目的\n\n")
            f.write("## 关键配置\n\n")
            f.write("## 预期结果\n\n")
            f.write("## 实际结果\n\n")
            f.write("## 分析总结\n\n")

        print(f"📁 实验模板已创建: {template_dir}")