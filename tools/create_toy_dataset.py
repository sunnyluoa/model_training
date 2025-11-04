"""
创建玩具数据集工具
从合成数据中精挑细选 10-20 张图片和标注，用于快速验证训练流程
"""
import os
import json
import shutil
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple


class ToyDatasetCreator:
    """玩具数据集创建器"""
    
    def __init__(self, 
                 source_data_dir: str,
                 output_dir: str = 'data/toy_dataset',
                 num_samples: int = 15):
        """
        参数:
            source_data_dir: 源数据目录（包含合成图片和标注）
            output_dir: 输出目录
            num_samples: 要选择的样本数量（10-20）
        """
        self.source_data_dir = Path(source_data_dir)
        self.output_dir = Path(output_dir)
        self.num_samples = num_samples
        
        # 创建输出目录
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / 'images').mkdir(exist_ok=True)
        (self.output_dir / 'annotations').mkdir(exist_ok=True)
        
    def find_all_images(self, image_extensions=['.jpg', '.jpeg', '.png', '.bmp']):
        """查找所有图片文件"""
        image_files = []
        for ext in image_extensions:
            image_files.extend(list(self.source_data_dir.rglob(f'*{ext}')))
            image_files.extend(list(self.source_data_dir.rglob(f'*{ext.upper()}')))
        return sorted(image_files)
    
    def find_corresponding_annotation(self, image_path: Path) -> Path:
        """查找对应的标注文件"""
        # 尝试多种可能的标注文件格式
        base_name = image_path.stem
        possible_names = [
            base_name + '.json',
            base_name + '.txt',
            base_name + '_gt.json',
            base_name + '.xml',
        ]
        
        # 在多个可能的位置查找
        search_dirs = [
            self.source_data_dir,
            image_path.parent,
            self.source_data_dir / 'annotations',
            self.source_data_dir / 'labels',
        ]
        
        for search_dir in search_dirs:
            for name in possible_names:
                ann_path = search_dir / name
                if ann_path.exists():
                    return ann_path
        
        return None
    
    def validate_image(self, image_path: Path) -> Tuple[bool, str]:
        """验证图片是否有效"""
        try:
            img = cv2.imread(str(image_path))
            if img is None:
                return False, "无法读取图片"
            if img.size == 0:
                return False, "图片为空"
            h, w = img.shape[:2]
            if h < 32 or w < 32:
                return False, f"图片尺寸过小: {w}x{h}"
            if h > 5000 or w > 5000:
                return False, f"图片尺寸过大: {w}x{h}"
            return True, "OK"
        except Exception as e:
            return False, f"验证失败: {str(e)}"
    
    def validate_annotation(self, ann_path: Path) -> Tuple[bool, str, Dict]:
        """验证标注是否有效"""
        if ann_path is None:
            return False, "未找到标注文件", None
        
        try:
            if ann_path.suffix == '.json':
                with open(ann_path, 'r', encoding='utf-8') as f:
                    ann_data = json.load(f)
            else:
                # 其他格式需要相应解析
                return False, f"不支持的标注格式: {ann_path.suffix}", None
            
            # 检查是否有有效的标注
            if isinstance(ann_data, dict):
                # 检查是否有bboxes或polygons
                has_annotations = False
                if 'annotations' in ann_data and len(ann_data['annotations']) > 0:
                    has_annotations = True
                elif 'bboxes' in ann_data and len(ann_data['bboxes']) > 0:
                    has_annotations = True
                elif 'polys' in ann_data and len(ann_data['polys']) > 0:
                    has_annotations = True
                
                if not has_annotations:
                    return False, "标注文件为空", None
                
                return True, "OK", ann_data
            else:
                return False, "标注格式不正确", None
                
        except Exception as e:
            return False, f"解析标注失败: {str(e)}", None
    
    def select_best_samples(self, image_files: List[Path]) -> List[Tuple[Path, Path, Dict]]:
        """选择最佳样本"""
        valid_samples = []
        
        print(f"🔍 开始筛选 {len(image_files)} 张图片...")
        
        for img_path in image_files:
            # 验证图片
            img_valid, img_msg = self.validate_image(img_path)
            if not img_valid:
                print(f"  ❌ 跳过 {img_path.name}: {img_msg}")
                continue
            
            # 查找并验证标注
            ann_path = self.find_corresponding_annotation(img_path)
            ann_valid, ann_msg, ann_data = self.validate_annotation(ann_path)
            if not ann_valid:
                print(f"  ❌ 跳过 {img_path.name}: {ann_msg}")
                continue
            
            valid_samples.append((img_path, ann_path, ann_data))
            print(f"  ✅ 有效样本: {img_path.name}")
            
            if len(valid_samples) >= self.num_samples:
                break
        
        print(f"\n📊 共找到 {len(valid_samples)} 个有效样本")
        return valid_samples[:self.num_samples]
    
    def copy_samples(self, samples: List[Tuple[Path, Path, Dict]]):
        """复制样本到输出目录"""
        print(f"\n📦 开始复制 {len(samples)} 个样本...")
        
        image_list = []
        annotation_list = []
        
        for idx, (img_path, ann_path, ann_data) in enumerate(samples):
            # 复制图片
            new_img_name = f"toy_{idx:03d}{img_path.suffix}"
            new_img_path = self.output_dir / 'images' / new_img_name
            shutil.copy2(img_path, new_img_path)
            
            # 复制并重命名标注
            new_ann_name = f"toy_{idx:03d}.json"
            new_ann_path = self.output_dir / 'annotations' / new_ann_name
            
            # 更新标注文件中的图片路径
            if isinstance(ann_data, dict):
                ann_data['image_name'] = new_img_name
                if 'file_name' in ann_data:
                    ann_data['file_name'] = new_img_name
            
            with open(new_ann_path, 'w', encoding='utf-8') as f:
                json.dump(ann_data, f, indent=2, ensure_ascii=False)
            
            image_list.append(new_img_name)
            annotation_list.append(new_ann_name)
            
            print(f"  ✅ 已复制: {new_img_name}")
        
        # 创建索引文件
        index_file = self.output_dir / 'index.json'
        with open(index_file, 'w', encoding='utf-8') as f:
            json.dump({
                'num_samples': len(samples),
                'images': image_list,
                'annotations': annotation_list,
                'source_dir': str(self.source_data_dir)
            }, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ 玩具数据集已创建: {self.output_dir}")
        print(f"   📁 图片: {len(image_list)} 张")
        print(f"   📄 标注: {len(annotation_list)} 个")
        return self.output_dir
    
    def create(self):
        """创建玩具数据集的主流程"""
        print("=" * 60)
        print("🎯 创建玩具数据集")
        print("=" * 60)
        
        # 查找所有图片
        image_files = self.find_all_images()
        if len(image_files) == 0:
            print(f"❌ 错误: 在 {self.source_data_dir} 中未找到图片文件")
            return None
        
        print(f"📂 源数据目录: {self.source_data_dir}")
        print(f"📊 找到 {len(image_files)} 张图片")
        
        # 选择最佳样本
        samples = self.select_best_samples(image_files)
        
        if len(samples) == 0:
            print("❌ 错误: 没有找到有效的样本")
            return None
        
        if len(samples) < 10:
            print(f"⚠️  警告: 只找到 {len(samples)} 个有效样本，建议至少10个")
        
        # 复制样本
        output_dir = self.copy_samples(samples)
        
        print("\n" + "=" * 60)
        print("✅ 完成！")
        print("=" * 60)
        
        return output_dir


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='创建玩具数据集')
    parser.add_argument('--source-dir', type=str, required=True,
                        help='源数据目录（包含合成图片和标注）')
    parser.add_argument('--output-dir', type=str, default='data/toy_dataset',
                        help='输出目录（默认: data/toy_dataset）')
    parser.add_argument('--num-samples', type=int, default=15,
                        help='样本数量（默认: 15）')
    
    args = parser.parse_args()
    
    creator = ToyDatasetCreator(
        source_data_dir=args.source_dir,
        output_dir=args.output_dir,
        num_samples=args.num_samples
    )
    
    creator.create()


if __name__ == '__main__':
    main()

