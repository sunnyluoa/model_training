# tools/data_preparation.py
import os
import json
import cv2
import numpy as np
from PIL import Image
import shutil
from sklearn.model_selection import train_test_split


class NameplateDataPreprocessor:
    """
    铭牌数据预处理类
    """

    def __init__(self, data_root='data/nameplate'):
        self.data_root = data_root
        self.images_dir = os.path.join(data_root, 'images')
        self.annotations_dir = os.path.join(data_root, 'annotations')

        # 创建目录
        os.makedirs(self.images_dir, exist_ok=True)
        os.makedirs(self.annotations_dir, exist_ok=True)

    def convert_to_coco_format(self, raw_annotations, train_ratio=0.8, val_ratio=0.1):
        """
        将原始标注转换为COCO格式
        """
        # COCO格式模板
        coco_format = {
            "images": [],
            "annotations": [],
            "categories": [{"id": 1, "name": "text"}]
        }

        image_id = 1
        annotation_id = 1

        # 处理每个图像
        for img_file, annotations in raw_annotations.items():
            # 读取图像获取尺寸
            img_path = os.path.join(self.images_dir, img_file)
            if not os.path.exists(img_path):
                continue

            img = cv2.imread(img_path)
            if img is None:
                continue

            height, width = img.shape[:2]

            # 添加图像信息
            image_info = {
                "id": image_id,
                "file_name": img_file,
                "height": height,
                "width": width
            }
            coco_format["images"].append(image_info)

            # 添加标注信息
            for ann in annotations:
                bbox = ann['bbox']  # [x, y, w, h]
                segmentation = ann.get('segmentation', [])

                annotation = {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": bbox,
                    "area": bbox[2] * bbox[3],
                    "segmentation": segmentation,
                    "iscrowd": 0
                }
                coco_format["annotations"].append(annotation)
                annotation_id += 1

            image_id += 1

        # 划分训练/验证/测试集
        images = coco_format["images"]
        train_val, test = train_test_split(images, test_size=1 - train_ratio - val_ratio, random_state=42)
        train, val = train_test_split(train_val, test_size=val_ratio / (train_ratio + val_ratio), random_state=42)

        # 保存划分后的标注
        self._save_split_annotations(coco_format, train, val, test)

        return coco_format

    def _save_split_annotations(self, coco_data, train_images, val_images, test_images):
        """
        保存划分后的标注文件
        """

        def create_split_data(images):
            image_ids = [img['id'] for img in images]
            annotations = [ann for ann in coco_data['annotations'] if ann['image_id'] in image_ids]

            return {
                "images": images,
                "annotations": annotations,
                "categories": coco_data["categories"]
            }

        # 保存训练集
        with open(os.path.join(self.annotations_dir, 'instances_train.json'), 'w') as f:
            json.dump(create_split_data(train_images), f, indent=2)

        # 保存验证集
        with open(os.path.join(self.annotations_dir, 'instances_val.json'), 'w') as f:
            json.dump(create_split_data(val_images), f, indent=2)

        # 保存测试集
        with open(os.path.join(self.annotations_dir, 'instances_test.json'), 'w') as f:
            json.dump(create_split_data(test_images), f, indent=2)

        print(f"数据划分完成:")
        print(f"  训练集: {len(train_images)} 张图片")
        print(f"  验证集: {len(val_images)} 张图片")
        print(f"  测试集: {len(test_images)} 张图片")

    def analyze_dataset(self):
        """
        分析数据集统计信息
        """
        stats = {
            'total_images': 0,
            'total_annotations': 0,
            'avg_annotations_per_image': 0,
            'bbox_statistics': {
                'min_width': float('inf'),
                'max_width': 0,
                'min_height': float('inf'),
                'max_height': 0,
                'avg_area': 0
            }
        }

        annotation_files = [
            'instances_train.json',
            'instances_val.json',
            'instances_test.json'
        ]

        all_areas = []

        for ann_file in annotation_files:
            ann_path = os.path.join(self.annotations_dir, ann_file)
            if not os.path.exists(ann_path):
                continue

            with open(ann_path, 'r') as f:
                data = json.load(f)

            stats['total_images'] += len(data['images'])
            stats['total_annotations'] += len(data['annotations'])

            for ann in data['annotations']:
                bbox = ann['bbox']
                width, height = bbox[2], bbox[3]
                area = width * height
                all_areas.append(area)

                # 更新统计
                stats['bbox_statistics']['min_width'] = min(stats['bbox_statistics']['min_width'], width)
                stats['bbox_statistics']['max_width'] = max(stats['bbox_statistics']['max_width'], width)
                stats['bbox_statistics']['min_height'] = min(stats['bbox_statistics']['min_height'], height)
                stats['bbox_statistics']['max_height'] = max(stats['bbox_statistics']['max_height'], height)

        if all_areas:
            stats['bbox_statistics']['avg_area'] = np.mean(all_areas)
            stats['avg_annotations_per_image'] = stats['total_annotations'] / stats['total_images']

        return stats


if __name__ == "__main__":
    preprocessor = NameplateDataPreprocessor()

    # 这里需要根据您的实际数据格式进行调整
    # raw_annotations = 您的原始标注数据
    # coco_data = preprocessor.convert_to_coco_format(raw_annotations)

    stats = preprocessor.analyze_dataset()
    print("数据集统计信息:")
    print(json.dumps(stats, indent=2))