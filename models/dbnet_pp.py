"""
改进的 DBNet++ 模型实现
从根目录 train.py 提取并注册到 MMDetection 框架
"""
import torch
import torch.nn as nn
import torchvision
import cv2
import numpy as np
from albumentations import ToGray
from albumentations.pytorch import ToTensorV2
import torchvision.transforms as transforms

from mmcv.runner import BaseModule
from mmdet.models import DETECTORS, build_backbone
from mmdet.models.detectors import SingleStageDetector


class LDConv(nn.Module):
    """可变形卷积层"""
    
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.offset_conv = nn.Conv2d(
            in_channels, 2 * kernel_size * kernel_size,
            kernel_size=3, padding=1
        )
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel_size, stride=stride,
            padding=padding
        )
    
    def forward(self, x):
        offsets = self.offset_conv(x)
        return torchvision.ops.deform_conv2d(
            x, offsets, self.conv.weight, self.conv.bias,
            stride=self.conv.stride, padding=self.conv.padding
        )


class TiltCorrection(nn.Module):
    """倾斜校正模块"""
    
    def __init__(self, enable=True):
        super().__init__()
        self.enable = enable
        if not enable:
            return
        
        self.grayscale = ToGray(always_apply=True)
        self.binarize = transforms.Compose([
            transforms.ToTensor()
        ])

    def perspective_transform(self, image, corners):
        """透视变换"""
        rect = cv2.minAreaRect(corners)
        box = cv2.boxPoints(rect)
        box = np.int0(box)

        width = int(rect[1][0])
        height = int(rect[1][1])
        src_pts = box.astype("float32")
        dst_pts = np.array([
            [0, height - 1],
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1]
        ], dtype="float32")
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(image, M, (width, height))
        return warped

    def forward(self, x):
        """前向传播"""
        if not self.enable:
            return x
            
        batch_imgs = []
        for img in x:
            img_np = img.permute(1, 2, 0).cpu().numpy() * 255
            img_np = img_np.astype(np.uint8)

            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            processed = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

            contours, _ = cv2.findContours(processed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) == 0:
                batch_imgs.append(img)
                continue
                
            largest_contour = max(contours, key=cv2.contourArea)
            rect = cv2.minAreaRect(largest_contour)
            box = cv2.boxPoints(rect)

            corrected = self.perspective_transform(img_np, box)
            corrected_tensor = transforms.ToTensor()(corrected)
            batch_imgs.append(corrected_tensor)

        return torch.stack(batch_imgs).to(x.device)


class ASF(nn.Module):
    """自适应空间融合模块"""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(out_channels, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, features):
        concat_features = torch.cat(features, dim=1)
        attention = self.spatial_attention(self.conv(concat_features))
        return sum([f * a for f, a in zip(features, attention.chunk(len(features), dim=1))])


class FPN(nn.Module):
    """特征金字塔网络"""
    
    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()

        for in_channels in in_channels_list:
            self.lateral_convs.append(
                nn.Conv2d(in_channels, out_channels, 1)
            )
            self.fpn_convs.append(
                nn.Sequential(
                    LDConv(out_channels, out_channels, 3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.GELU()
                )
            )

        # ASF模块
        self.asf = ASF(out_channels * len(in_channels_list), out_channels)

    def forward(self, inputs):
        laterals = [conv(inputs[i]) for i, conv in enumerate(self.lateral_convs)]
        used_backbone_levels = len(laterals)
        
        for i in range(used_backbone_levels - 1, 0, -1):
            laterals[i - 1] += nn.functional.interpolate(
                laterals[i], scale_factor=2, mode='nearest'
            )

        fpn_features = [
            self.fpn_convs[i](laterals[i])
            for i in range(used_backbone_levels)
        ]

        fused = self.asf(fpn_features)
        return fused


@DETECTORS.register_module()
class DBNetPlusPlus(SingleStageDetector):
    """
    改进的 DBNet++ 模型
    支持倾斜校正、可变形卷积、自适应空间融合等特性
    """
    
    def __init__(self,
                 backbone,
                 neck=None,
                 bbox_head=None,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 init_cfg=None,
                 tilt_correction=True,
                 backbone_name='resnet18'):
        """
        参数:
            backbone: 骨干网络配置（MMDetection格式）
            neck: 颈部网络配置
            bbox_head: 检测头配置
            tilt_correction: 是否启用倾斜校正
            backbone_name: 如果使用torch hub加载，指定backbone名称
        """
        super().__init__(
            backbone=backbone,
            neck=neck,
            bbox_head=bbox_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            pretrained=pretrained,
            init_cfg=init_cfg
        )
        
        # 如果backbone是torch hub方式，使用自定义实现
        self.use_torch_hub = backbone is None
        
        if self.use_torch_hub:
            self.tilt_correction = TiltCorrection(enable=tilt_correction)
            
            # 从torch hub加载backbone
            base = torch.hub.load('pytorch/vision', backbone_name, pretrained=True)
            self.stage1 = nn.Sequential(*list(base.children())[:4])
            self.stage2 = base.layer1
            self.stage3 = base.layer2
            self.stage4 = base.layer3
            self.stage5 = base.layer4
            
            # FPN
            self.fpn = FPN([64, 128, 256, 512], 256)
            
            # 检测头
            self.binarize = nn.Sequential(
                LDConv(256, 256),
                nn.BatchNorm2d(256),
                nn.GELU(),
                nn.ConvTranspose2d(256, 256, 2, 2),
                nn.BatchNorm2d(256),
                nn.GELU(),
                LDConv(256, 1)
            )
            
            self.thresh = nn.Sequential(
                LDConv(256, 256),
                nn.BatchNorm2d(256),
                nn.GELU(),
                nn.ConvTranspose2d(256, 256, 2, 2),
                nn.BatchNorm2d(256),
                nn.GELU(),
                LDConv(256, 1)
            )
    
    def extract_feat(self, img):
        """提取特征"""
        if self.use_torch_hub:
            # 倾斜校正
            img = self.tilt_correction(img)
            
            # 特征提取
            c1 = self.stage1(img)
            c2 = self.stage2(c1)
            c3 = self.stage3(c2)
            c4 = self.stage4(c3)
            c5 = self.stage5(c4)
            
            # FPN
            p2, p3, p4, p5 = self.fpn([c2, c3, c4, c5])
            p2 = nn.functional.interpolate(p2, scale_factor=2, mode='bilinear')
            fuse = p2 + p3 + p4 + p5
            
            return fuse
        else:
            # 使用MMDetection标准backbone
            x = self.backbone(img)
            if self.with_neck:
                x = self.neck(x)
            return x
    
    def forward_train(self, img, img_metas, gt_bboxes, gt_labels, **kwargs):
        """训练前向传播"""
        x = self.extract_feat(img)
        
        if self.use_torch_hub:
            # 自定义head
            binarize_map = self.binarize(x)
            thresh_map = self.thresh(x)
            return {'binarize_map': binarize_map, 'thresh_map': thresh_map}
        else:
            # 使用标准MMDetection head
            losses = self.bbox_head.forward_train(x, img_metas, gt_bboxes, gt_labels, **kwargs)
            return losses
    
    def simple_test(self, img, img_metas, **kwargs):
        """测试前向传播"""
        x = self.extract_feat(img)
        
        if self.use_torch_hub:
            binarize_map = self.binarize(x)
            thresh_map = self.thresh(x)
            # 这里需要后处理得到检测结果
            # 暂时返回原始输出
            return [{'binarize_map': binarize_map, 'thresh_map': thresh_map}]
        else:
            return self.bbox_head.simple_test(x, img_metas, **kwargs)


