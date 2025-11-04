"""
玩具数据集配置
用于快速验证训练流程，使用 10-20 张精选图片
"""

# 自定义导入
custom_imports = dict(
    imports=[
        'models.dbnet_pp',
        'datasets.nameplate_dataset',
        'datasets.text_background_fusion',
        'utils.early_stopping'
    ],
    allow_failed_imports=False
)

# 模型配置 - 使用 DBNetPlusPlus
model = dict(
    type='DBNetPlusPlus',
    backbone=None,
    backbone_name='resnet18',  # 使用较小的模型加快训练
    tilt_correction=True,
    neck=None,
    bbox_head=None,
    train_cfg=None,
    test_cfg=None
)

# 数据配置 - 玩具数据集
dataset_type = 'NameplateDataset'  # 或根据实际情况使用 TextBackgroundFusionDataset
data_root = 'data/toy_dataset_icdar/'

data = dict(
    samples_per_gpu=2,  # 小批量，适合玩具数据集
    workers_per_gpu=1,   # 减少数据加载开销
    train=dict(
        type=dataset_type,
        ann_file=data_root + 'annotations/instances_train.json',
        img_prefix=data_root + 'images/',
        pipeline=[
            # 1. 图像读入与颜色空间统一
            dict(type='LoadImageFromFile', color_type='color'),  # BGR→RGB, HWC
            
            # 2. 标注加载
            dict(type='LoadAnnotations', with_bbox=True),
            
            # 3. 尺寸与对齐（Resize/Pad 到 32 的倍数）
            dict(type='Resize', img_scale=(640, 640), keep_ratio=True),  # 较小尺寸加快训练
            dict(type='Pad', size_divisor=32),  # 确保能被32整除
            
            # 4. 数据增强（可选，用于验证时可关闭）
            dict(type='RandomFlip', flip_ratio=0.5),
            
            # 5. 归一化（数据类型转换：float32）
            dict(type='Normalize', 
                 mean=[123.675, 116.28, 103.53], 
                 std=[58.395, 57.12, 57.375]),
            
            # 6. 格式转换（HWC→CHW, 类型转换）
            dict(type='DefaultFormatBundle'),  # 自动处理：HWC→CHW, uint8→float32
            
            # 7. 收集需要的字段
            dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels']),
        ]),
    val=dict(
        type=dataset_type,
        ann_file=data_root + 'annotations/instances_train.json',  # 玩具集用同一个文件
        img_prefix=data_root + 'images/',
        pipeline=[
            dict(type='LoadImageFromFile', color_type='color'),
            dict(type='LoadAnnotations', with_bbox=True),
            dict(type='Resize', img_scale=(640, 640), keep_ratio=True),
            dict(type='Pad', size_divisor=32),
            dict(type='Normalize', 
                 mean=[123.675, 116.28, 103.53], 
                 std=[58.395, 57.12, 57.375]),
            dict(type='DefaultFormatBundle'),
            dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels']),
        ])
)

# 优化器配置 - 较小学习率
optimizer = dict(type='AdamW', lr=1e-4, weight_decay=1e-4)
optimizer_config = dict(grad_clip=dict(max_norm=5.0))

# 学习率调度器
lr_config = dict(
    policy='ReduceLROnPlateau',
    mode='min',
    factor=0.5,
    patience=3,
    min_lr=1e-6
)

# 训练配置 - 少量epoch快速验证
runner = dict(type='EpochBasedRunner', max_epochs=10)  # 少量epoch验证流程
checkpoint_config = dict(interval=2)
evaluation = dict(interval=2, metric='hmean-iou')

# 日志配置
log_config = dict(
    interval=1,  # 每个epoch都打印
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook')
    ]
)

# 早停（可选）
custom_hooks = [
    dict(type='EarlyStoppingHook', patience=5, monitor='val_hmean-iou', rule='greater')
]

