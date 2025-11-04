"""
将数据集转换为 ICDAR2015 格式
用于兼容 MMOCR 的训练流程
"""
import os
import json
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import argparse


class ICDAR2015Converter:
    """ICDAR2015 格式转换器"""
    
    def __init__(self, source_dir: str, output_dir: str = 'data/toy_dataset_icdar'):
        """
        参数:
            source_dir: 源数据目录
            output_dir: 输出目录
        """
        self.source_dir = Path(source_dir)
        self.output_dir = Path(output_dir)
        
        # 创建输出目录结构
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / 'images').mkdir(exist_ok=True)
        (self.output_dir / 'annotations').mkdir(exist_ok=True)
    
    def load_annotation(self, ann_path: Path) -> Dict:
        """加载标注文件"""
        with open(ann_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def parse_annotations(self, ann_data: Dict) -> List[Dict]:
        """解析标注，返回 ICDAR2015 格式"""
        annotations = []
        
        # 处理不同的标注格式
        if 'annotations' in ann_data:
            for ann in ann_data['annotations']:
                # 尝试提取多边形或bbox
                if 'segmentation' in ann:
                    # 多边形格式
                    seg = ann['segmentation']
                    if isinstance(seg, list) and len(seg) > 0:
                        if isinstance(seg[0], list):
                            # 多个多边形
                            for poly_points in seg:
                                if len(poly_points) >= 6:
                                    poly = np.array(poly_points).reshape(-1, 2)
                                    annotations.append({
                                        'polygon': poly.tolist(),
                                        'text': ann.get('text', ''),
                                        'ignore': ann.get('ignore', False)
                                    })
                        else:
                            # 单个多边形
                            if len(seg) >= 6:
                                poly = np.array(seg).reshape(-1, 2)
                                annotations.append({
                                    'polygon': poly.tolist(),
                                    'text': ann.get('text', ''),
                                    'ignore': ann.get('ignore', False)
                                })
                
                elif 'bbox' in ann:
                    # Bbox 格式，转换为多边形
                    x, y, w, h = ann['bbox']
                    poly = [
                        [x, y],
                        [x + w, y],
                        [x + w, y + h],
                        [x, y + h]
                    ]
                    annotations.append({
                        'polygon': poly,
                        'text': ann.get('text', ''),
                        'ignore': ann.get('ignore', False)
                    })
        
        elif 'polys' in ann_data:
            # 直接的多边形列表
            for poly_points in ann_data['polys']:
                if len(poly_points) >= 6:
                    poly = np.array(poly_points).reshape(-1, 2)
                    annotations.append({
                        'polygon': poly.tolist(),
                        'text': '',
                        'ignore': False
                    })
        
        elif 'bboxes' in ann_data:
            # 直接的bbox列表
            for bbox in ann_data['bboxes']:
                x, y, w, h = bbox
                poly = [
                    [x, y],
                    [x + w, y],
                    [x + w, y + h],
                    [x, y + h]
                ]
                annotations.append({
                    'polygon': poly,
                    'text': '',
                    'ignore': False
                })
        
        return annotations
    
    def convert_to_icdar_line(self, polygon: List[List[float]], text: str = '') -> str:
        """将多边形转换为 ICDAR2015 文本行格式
        
        ICDAR2015 格式:
        x1,y1,x2,y2,x3,y3,x4,y4,transcription
        """
        if len(polygon) < 4:
            return None
        
        # 确保是4个点的多边形
        if len(polygon) > 4:
            # 取前4个点
            polygon = polygon[:4]
        
        # 展平坐标
        coords = []
        for point in polygon:
            coords.extend([str(int(point[0])), str(int(point[1]))])
        
        # 组合成 ICDAR2015 格式
        line = ','.join(coords) + ',' + text
        return line
    
    def convert_dataset(self):
        """转换整个数据集"""
        images_dir = self.source_dir / 'images'
        annotations_dir = self.source_dir / 'annotations'
        
        if not images_dir.exists():
            print(f"❌ 错误: 图片目录不存在: {images_dir}")
            return
        
        image_files = sorted(list(images_dir.glob('*.jpg')) + 
                           list(images_dir.glob('*.png')) +
                           list(images_dir.glob('*.jpeg')))
        
        print(f"📊 找到 {len(image_files)} 张图片")
        print(f"🔄 开始转换...\n")
        
        all_annotations = []
        converted_count = 0
        
        for img_path in image_files:
            # 查找标注文件
            ann_name = img_path.stem + '.json'
            ann_path = annotations_dir / ann_name
            
            if not ann_path.exists():
                print(f"⚠️  跳过 {img_path.name}: 未找到标注")
                continue
            
            try:
                # 复制图片
                new_img_path = self.output_dir / 'images' / img_path.name
                import shutil
                shutil.copy2(img_path, new_img_path)
                
                # 读取并转换标注
                ann_data = self.load_annotation(ann_path)
                annotations = self.parse_annotations(ann_data)
                
                # 转换为 ICDAR2015 格式
                icdar_lines = []
                for ann in annotations:
                    line = self.convert_to_icdar_line(
                        ann['polygon'],
                        ann.get('text', '')
                    )
                    if line:
                        icdar_lines.append(line)
                
                # 保存为 ICDAR2015 格式的 txt 文件
                txt_path = self.output_dir / 'annotations' / (img_path.stem + '.txt')
                with open(txt_path, 'w', encoding='utf-8') as f:
                    f.write('\n'.join(icdar_lines))
                
                # 同时保存 JSON 格式（用于MMOCR）
                json_path = self.output_dir / 'annotations' / (img_path.stem + '.json')
                json_data = {
                    'file_name': img_path.name,
                    'annotations': annotations
                }
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(json_data, f, indent=2, ensure_ascii=False)
                
                all_annotations.append({
                    'image': img_path.name,
                    'annotations': annotations
                })
                
                converted_count += 1
                print(f"  ✅ {img_path.name}: {len(annotations)} 个标注")
                
            except Exception as e:
                print(f"  ❌ {img_path.name}: 转换失败 - {e}")
                continue
        
        # 创建总体的标注文件（COCO格式，用于MMDetection）
        coco_format = {
            'images': [],
            'annotations': [],
            'categories': [{'id': 1, 'name': 'text'}]
        }
        
        ann_id = 1
        for img_idx, data in enumerate(all_annotations):
            # 读取图片获取尺寸
            img_path = self.output_dir / 'images' / data['image']
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            h, w = img.shape[:2]
            
            # 添加图片信息
            coco_format['images'].append({
                'id': img_idx + 1,
                'file_name': data['image'],
                'width': w,
                'height': h
            })
            
            # 添加标注信息
            for ann in data['annotations']:
                poly = np.array(ann['polygon'])
                x_min, y_min = poly.min(axis=0)
                x_max, y_max = poly.max(axis=0)
                w_box = x_max - x_min
                h_box = y_max - y_min
                
                coco_format['annotations'].append({
                    'id': ann_id,
                    'image_id': img_idx + 1,
                    'category_id': 1,
                    'bbox': [float(x_min), float(y_min), float(w_box), float(h_box)],
                    'area': float(w_box * h_box),
                    'segmentation': [ann['polygon']],
                    'iscrowd': 0
                })
                ann_id += 1
        
        # 保存 COCO 格式标注
        coco_path = self.output_dir / 'annotations' / 'instances_train.json'
        with open(coco_path, 'w', encoding='utf-8') as f:
            json.dump(coco_format, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ 转换完成！")
        print(f"   📁 输出目录: {self.output_dir}")
        print(f"   📊 成功转换: {converted_count}/{len(image_files)} 张")
        print(f"   📄 COCO格式标注: {coco_path}")
        
        return self.output_dir


def main():
    parser = argparse.ArgumentParser(description='转换为 ICDAR2015 格式')
    parser.add_argument('--source-dir', type=str, required=True,
                        help='源数据目录')
    parser.add_argument('--output-dir', type=str, default='data/toy_dataset_icdar',
                        help='输出目录')
    
    args = parser.parse_args()
    
    converter = ICDAR2015Converter(args.source_dir, args.output_dir)
    converter.convert_dataset()


if __name__ == '__main__':
    main()

