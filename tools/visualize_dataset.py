"""
数据集可视化验证工具
在训练前可视化图片和标注，确保数据格式正确
"""
import os
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from typing import List, Dict, Tuple
import argparse


class DatasetVisualizer:
    """数据集可视化器"""
    
    def __init__(self, data_dir: str, output_dir: str = 'visualizations'):
        """
        参数:
            data_dir: 数据集目录
            output_dir: 可视化结果输出目录
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def load_annotation(self, ann_path: Path) -> Dict:
        """加载标注文件"""
        if ann_path.suffix == '.json':
            with open(ann_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            raise ValueError(f"不支持的标注格式: {ann_path.suffix}")
    
    def parse_bboxes(self, ann_data: Dict) -> List[Tuple[int, int, int, int]]:
        """解析bboxes（返回 [x, y, w, h] 格式）"""
        bboxes = []
        
        if 'annotations' in ann_data:
            for ann in ann_data['annotations']:
                if 'bbox' in ann:
                    bbox = ann['bbox']
                    if len(bbox) == 4:
                        bboxes.append(tuple(bbox))
        elif 'bboxes' in ann_data:
            for bbox in ann_data['bboxes']:
                if len(bbox) == 4:
                    bboxes.append(tuple(bbox))
        
        return bboxes
    
    def parse_polygons(self, ann_data: Dict) -> List[np.ndarray]:
        """解析polygons（返回多边形点集）"""
        polygons = []
        
        if 'annotations' in ann_data:
            for ann in ann_data['annotations']:
                if 'segmentation' in ann:
                    seg = ann['segmentation']
                    if isinstance(seg, list) and len(seg) > 0:
                        # 可能是多边形点集
                        if isinstance(seg[0], list):
                            for poly in seg:
                                if len(poly) >= 6:  # 至少3个点
                                    polygons.append(np.array(poly).reshape(-1, 2))
        elif 'polys' in ann_data:
            for poly in ann_data['polys']:
                if len(poly) >= 6:
                    polygons.append(np.array(poly).reshape(-1, 2))
        
        return polygons
    
    def visualize_sample(self, img_path: Path, ann_path: Path, 
                        save_path: Path, show_polygons: bool = True):
        """可视化单个样本"""
        # 读取图片
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"❌ 无法读取图片: {img_path}")
            return False
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]
        
        # 读取标注
        try:
            ann_data = self.load_annotation(ann_path)
        except Exception as e:
            print(f"❌ 无法读取标注: {ann_path}, 错误: {e}")
            return False
        
        # 创建图形
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        ax.imshow(img_rgb)
        ax.set_title(f'{img_path.name}\n尺寸: {w}x{h}', fontsize=12)
        
        # 绘制bboxes
        bboxes = self.parse_bboxes(ann_data)
        for idx, (x, y, w_box, h_box) in enumerate(bboxes):
            rect = patches.Rectangle(
                (x, y), w_box, h_box,
                linewidth=2, edgecolor='green', facecolor='none'
            )
            ax.add_patch(rect)
            ax.text(x, y-5, f'B{idx}', color='green', fontsize=8, 
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        
        # 绘制polygons
        if show_polygons:
            polygons = self.parse_polygons(ann_data)
            for idx, poly in enumerate(polygons):
                poly_patch = patches.Polygon(
                    poly, closed=True,
                    linewidth=2, edgecolor='red', facecolor='none'
                )
                ax.add_patch(poly_patch)
                # 标注多边形中心
                center = poly.mean(axis=0)
                ax.text(center[0], center[1], f'P{idx}', color='red', fontsize=8,
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        
        ax.axis('off')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✅ 已保存: {save_path.name}")
        return True
    
    def visualize_all(self, max_samples: int = 20):
        """可视化所有样本"""
        # 查找图片和标注
        images_dir = self.data_dir / 'images'
        annotations_dir = self.data_dir / 'annotations'
        
        if not images_dir.exists():
            print(f"❌ 错误: 图片目录不存在: {images_dir}")
            return
        
        image_files = sorted(list(images_dir.glob('*.jpg')) + 
                           list(images_dir.glob('*.png')) +
                           list(images_dir.glob('*.jpeg')))
        
        if len(image_files) == 0:
            print(f"❌ 错误: 未找到图片文件")
            return
        
        print(f"📊 找到 {len(image_files)} 张图片")
        print(f"🎨 开始可视化（最多 {min(max_samples, len(image_files))} 张）...\n")
        
        success_count = 0
        for idx, img_path in enumerate(image_files[:max_samples]):
            # 查找对应的标注
            ann_name = img_path.stem + '.json'
            ann_path = annotations_dir / ann_name
            
            if not ann_path.exists():
                # 尝试其他可能的名称
                possible_names = [
                    img_path.stem + '_gt.json',
                    img_path.stem + '.txt',
                ]
                ann_path = None
                for name in possible_names:
                    candidate = annotations_dir / name
                    if candidate.exists():
                        ann_path = candidate
                        break
                
                if ann_path is None:
                    print(f"⚠️  跳过 {img_path.name}: 未找到标注文件")
                    continue
            
            save_path = self.output_dir / f'{img_path.stem}_vis.png'
            if self.visualize_sample(img_path, ann_path, save_path):
                success_count += 1
        
        print(f"\n✅ 完成！成功可视化 {success_count}/{min(max_samples, len(image_files))} 张图片")
        print(f"📁 结果保存在: {self.output_dir}")
    
    def create_grid_visualization(self, max_samples: int = 12):
        """创建网格可视化（所有样本在一张图上）"""
        images_dir = self.data_dir / 'images'
        annotations_dir = self.data_dir / 'annotations'
        
        image_files = sorted(list(images_dir.glob('*.jpg')) + 
                           list(images_dir.glob('*.png')))[:max_samples]
        
        if len(image_files) == 0:
            print("❌ 未找到图片")
            return
        
        # 计算网格布局
        cols = 4
        rows = (len(image_files) + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(16, 4*rows))
        if rows == 1:
            axes = axes.reshape(1, -1)
        
        for idx, img_path in enumerate(image_files):
            row, col = idx // cols, idx % cols
            ax = axes[row, col] if rows > 1 else axes[col]
            
            # 读取图片
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # 读取标注
            ann_name = img_path.stem + '.json'
            ann_path = annotations_dir / ann_name
            if ann_path.exists():
                try:
                    ann_data = self.load_annotation(ann_path)
                    bboxes = self.parse_bboxes(ann_data)
                    
                    # 绘制bboxes
                    for x, y, w, h in bboxes:
                        rect = patches.Rectangle(
                            (x, y), w, h,
                            linewidth=1.5, edgecolor='lime', facecolor='none'
                        )
                        ax.add_patch(rect)
                except:
                    pass
            
            ax.imshow(img_rgb)
            ax.set_title(f'{img_path.name}', fontsize=8)
            ax.axis('off')
        
        # 隐藏多余的子图
        for idx in range(len(image_files), rows * cols):
            row, col = idx // cols, idx % cols
            ax = axes[row, col] if rows > 1 else axes[col]
            ax.axis('off')
        
        plt.tight_layout()
        grid_path = self.output_dir / 'dataset_grid.png'
        plt.savefig(grid_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✅ 网格可视化已保存: {grid_path}")


def main():
    parser = argparse.ArgumentParser(description='可视化数据集')
    parser.add_argument('--data-dir', type=str, required=True,
                        help='数据集目录')
    parser.add_argument('--output-dir', type=str, default='visualizations',
                        help='输出目录')
    parser.add_argument('--max-samples', type=int, default=20,
                        help='最大样本数')
    parser.add_argument('--grid', action='store_true',
                        help='创建网格可视化')
    
    args = parser.parse_args()
    
    visualizer = DatasetVisualizer(args.data_dir, args.output_dir)
    
    if args.grid:
        visualizer.create_grid_visualization(args.max_samples)
    else:
        visualizer.visualize_all(args.max_samples)


if __name__ == '__main__':
    main()

