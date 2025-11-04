# tools/test.py
import os
import torch
import json
import numpy as np
from mmcv import Config
from mmdet.datasets import build_dataloader, build_dataset
from mmdet.models import build_detector
from mmdet.apis import single_gpu_test
from mmcv.parallel import MMDataParallel
import matplotlib.pyplot as plt
import cv2


class NameplateTester:
    """
    铭牌文本检测测试器
    """

    def __init__(self, config_path, checkpoint_path):
        self.cfg = Config.fromfile(config_path)
        self.checkpoint_path = checkpoint_path
        self.model = None
        self.test_dataset = None

    def setup_model(self):
        """设置模型"""
        # 构建模型
        self.model = build_detector(self.cfg.model)

        # 加载训练好的权重
        checkpoint = torch.load(self.checkpoint_path, map_location='cpu')
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        self.model.load_state_dict(state_dict, strict=False)
        self.model = MMDataParallel(self.model, device_ids=[0])
        self.model.eval()
        print("✅ 模型加载完成")

    def setup_dataset(self):
        """设置测试数据集"""
        self.test_dataset = build_dataset(self.cfg.data.test)
        print(f"✅ 测试集加载完成: {len(self.test_dataset)} 张图片")

    def evaluate(self, metrics=['bbox']):
        """评估模型性能"""
        self.setup_model()
        self.setup_dataset()

        # 构建数据加载器
        data_loader = build_dataloader(
            self.test_dataset,
            samples_per_gpu=1,
            workers_per_gpu=2,
            dist=False,
            shuffle=False
        )

        # 运行测试
        print("🚀 开始测试...")
        results = single_gpu_test(self.model, data_loader)

        # 计算评估指标
        eval_results = self.test_dataset.evaluate(
            results,
            metric=metrics,
            classwise=True
        )

        # 保存评估结果
        result_file = 'test_results.json'
        with open(result_file, 'w') as f:
            json.dump(eval_results, f, indent=2)

        print("📊 测试结果:")
        for metric, value in eval_results.items():
            if isinstance(value, dict):
                for k, v in value.items():
                    print(f"  {k}: {v:.4f}")
            else:
                print(f"  {metric}: {value:.4f}")

        return eval_results

    def visualize_predictions(self, num_samples=5):
        """可视化预测结果"""
        if self.test_dataset is None:
            self.setup_dataset()

        indices = np.random.choice(len(self.test_dataset), num_samples, replace=False)

        fig, axes = plt.subplots(2, num_samples, figsize=(4 * num_samples, 8))
        if num_samples == 1:
            axes = axes.reshape(2, 1)

        for i, idx in enumerate(indices):
            # 获取数据
            data = self.test_dataset[idx]
            img = data['img'].data.numpy().transpose(1, 2, 0)
            img = (img * np.array([58.395, 57.12, 57.375]) + np.array([123.675, 116.28, 103.53])).astype(np.uint8)

            # 真实标注
            gt_bboxes = data['gt_bboxes'].data.numpy()

            # 在第一个子图显示真实标注
            ax1 = axes[0, i]
            ax1.imshow(img)
            for bbox in gt_bboxes:
                x, y, w, h = bbox
                rect = plt.Rectangle((x, y), w, h, fill=False, edgecolor='green', linewidth=2)
                ax1.add_patch(rect)
            ax1.set_title(f'真实标注 (样本 {idx})')
            ax1.axis('off')

            # 在第二个子图显示预测结果
            ax2 = axes[1, i]
            ax2.imshow(img)
            # 这里需要添加预测框的可视化
            ax2.set_title(f'预测结果 (样本 {idx})')
            ax2.axis('off')

        plt.tight_layout()
        plt.savefig('prediction_visualization.png', dpi=150, bbox_inches='tight')
        plt.show()


def main():
    """主测试函数"""
    config_path = 'configs/textdet/dbnet/dbnet_test.py'
    checkpoint_path = 'work_dirs/dbnet_nameplate_final.pth'

    tester = NameplateTester(config_path, checkpoint_path)

    # 运行评估
    results = tester.evaluate(metrics=['bbox', 'proposal'])

    # 可视化一些预测结果
    tester.visualize_predictions(num_samples=3)


if __name__ == '__main__':
    main()