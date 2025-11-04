import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

class LDConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.offset_conv = nn.Conv2d(in_channels, 2 * kernel_size * kernel_size,
                                     kernel_size=3, padding=1)
        self.conv = nn.Conv2d(in_channels, out_channels,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding)
    def forward(self, x):
        offsets = self.offset_conv(x)
        return torchvision.ops.deform_conv2d(
            x, offsets, self.conv.weight, self.conv.bias,
            stride=self.conv.stride, padding=self.conv.padding
        )


class TiltCorrection(nn.Module):

    def __init__(self):
        super().__init__()
        self.grayscale = A.ToGray(always_apply=True)
        self.binarize = A.Compose([
            A.ToGray(always_apply=True),
            A.Normalize(mean=(0.485,), std=(0.229,)),
            ToTensorV2()
        ])

    def perspective_transform(self, image, corners):
        rect = cv2.minAreaRect(corners)
        box = cv2.boxPoints(rect)
        box = np.int0(box)

        width = int(rect[1][0])
        height = int(rect[1][1])
        src_pts = box.astype("float32")
        dst_pts = np.array([[0, height - 1],
                            [0, 0],
                            [width - 1, 0],
                            [width - 1, height - 1]], dtype="float32")
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)

        warped = cv2.warpPerspective(image, M, (width, height))
        return warped

    def forward(self, x):
        batch_imgs = []
        for img in x:
            img_np = img.permute(1, 2, 0).cpu().numpy() * 255
            img_np = img_np.astype(np.uint8)

            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            processed = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

            contours, _ = cv2.findContours(processed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            largest_contour = max(contours, key=cv2.contourArea)
            rect = cv2.minAreaRect(largest_contour)
            box = cv2.boxPoints(rect)

            corrected = self.perspective_transform(img_np, box)

            corrected_tensor = transforms.ToTensor()(corrected)
            batch_imgs.append(corrected_tensor)

        return torch.stack(batch_imgs).to(x.device)


class DBNetPlusPlus(nn.Module):

    def __init__(self, backbone='resnet18'):
        super().__init__()
        self.tilt_correction = TiltCorrection()

        base = torch.hub.load('pytorch/vision', backbone, pretrained=True)
        self.stage1 = nn.Sequential(*list(base.children())[:4])
        self.stage2 = base.layer1
        self.stage3 = base.layer2
        self.stage4 = base.layer3
        self.stage5 = base.layer4

        self.fpn = FPN([64, 128, 256, 512], 256)

        self.binarize = nn.Sequential(
            LDConv(256, 256),
            nn.BatchNorm2d(256),
            nn.GELU(),  # 使用GELU激活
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

    def forward(self, x):
        x = self.tilt_correction(x)

        c1 = self.stage1(x)
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)
        c5 = self.stage5(c4)

        p2, p3, p4, p5 = self.fpn([c2, c3, c4, c5])

        p2 = nn.functional.interpolate(p2, scale_factor=2, mode='bilinear')
        fuse = p2 + p3 + p4 + p5

        binarize_map = self.binarize(fuse)
        thresh_map = self.thresh(fuse)
        return binarize_map, thresh_map


class FPN(nn.Module):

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
                laterals[i], scale_factor=2, mode='nearest')

        fpn_features = [self.fpn_convs[i](laterals[i])
                        for i in range(used_backbone_levels)]

        fused = self.asf(fpn_features)
        return fused


class ASF(nn.Module):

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

class TextDataset(Dataset):

    def __init__(self, data_dir, transform=None):
        self.image_dir = os.path.join(data_dir, 'images')
        self.mask_dir = os.path.join(data_dir, 'masks')
        self.image_paths = sorted([os.path.join(self.image_dir, f)
                                   for f in os.listdir(self.image_dir)])
        self.mask_paths = sorted([os.path.join(self.mask_dir, f)
                                  for f in os.listdir(self.mask_dir)])
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = cv2.imread(self.image_paths[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = np.load(self.mask_paths[idx])  # shape: [H, W, 2]
        prob_map = mask[..., 0]
        thresh_map = mask[..., 1]

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        image = transforms.ToTensor()(image)
        prob_map = torch.from_numpy(prob_map).float()
        thresh_map = torch.from_numpy(thresh_map).float()

        return image, (prob_map, thresh_map)


def get_train_transform():
    return A.Compose([
        A.RandomResizedCrop(height=512, width=512, scale=(0.5, 1.0), size=(512, 512)),  # 确保正确传递 size 参数
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

class DBLoss(nn.Module):

    def __init__(self, alpha=1.0, beta=10):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.bce = nn.BCEWithLogitsLoss()
        self.l1 = nn.L1Loss()

    def forward(self, pred, target):
        prob_pred, thresh_pred = pred
        prob_gt, thresh_gt = target

        prob_loss = self.bce(prob_pred, prob_gt)

        thresh_loss = self.l1(thresh_pred, thresh_gt)

        binary_gt = self.kernel(prob_gt, thresh_gt)
        binary_loss = self.bce(prob_pred, binary_gt)

        total_loss = prob_loss + self.alpha * thresh_loss + self.beta * binary_loss
        return total_loss

    def kernel(self, prob, thresh):
        return 1 / (1 + torch.exp(-self.beta * (prob - thresh)))

def train_model(pretrained_path=None, freeze_backbone=False):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    batch_size = 16
    lr = 1e-4
    epochs = 200

    model = DBNetPlusPlus().to(device)
    
    # 加载预训练权重
    if pretrained_path and os.path.exists(pretrained_path):
        print(f"加载预训练模型: {pretrained_path}")
        model.load_state_dict(torch.load(pretrained_path, map_location=device))
        print("预训练模型加载成功！")
    elif pretrained_path:
        print(f"警告: 预训练模型路径不存在: {pretrained_path}")
        print("将从头开始训练...")
    
    # 可选择冻结backbone
    if freeze_backbone:
        print("冻结backbone参数...")
        for param in model.stage1.parameters():
            param.requires_grad = False
        for param in model.stage2.parameters():
            param.requires_grad = False
        for param in model.stage3.parameters():
            param.requires_grad = False
        for param in model.stage4.parameters():
            param.requires_grad = False
        for param in model.stage5.parameters():
            param.requires_grad = False

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5)

    train_set = TextDataset('../train_data/', transform=get_train_transform())
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)

    criterion = DBLoss()

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for images, (prob_maps, thresh_maps) in train_loader:
            images = images.to(device)
            prob_maps = prob_maps.float().to(device)
            thresh_maps = thresh_maps.float().to(device)

            optimizer.zero_grad()
            prob_pred, thresh_pred = model(images)
            loss = criterion((prob_pred, thresh_pred), (prob_maps, thresh_maps))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            running_loss += loss.item()

        epoch_loss = running_loss / len(train_loader)
        scheduler.step(epoch_loss)

        print(f'Epoch [{epoch + 1}/{epochs}] Loss: {epoch_loss:.4f}')

        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), f'dbnet++_epoch{epoch + 1}.pth')


if __name__ == '__main__':
    # 使用示例：
    
    # 1. 从头开始训练
    # train_model()
    
    # 2. 微调预训练模型（不冻结backbone）
    # train_model(pretrained_path='dbnet++_epoch100.pth')
    
    # 3. 微调预训练模型（冻结backbone，只训练检测头）
    # train_model(pretrained_path='dbnet++_epoch100.pth', freeze_backbone=True)
    
    # 默认从头训练
    train_model()