"""
DBNetPlusPlus 预训练配置
使用自定义的 DBNet++ 模型和文本背景融合数据集
"""

# 自定义导入 - 确保模型和数据集被正确注册
custom_imports = dict(
    imports=[
        'models.dbnet_pp',
        'datasets.nameplate_dataset',
        'datasets.text_background_fusion',
        'utils.early_stopping'
    ],
    allow_failed_imports=False
)

# 模型配置 - 使用自定义的 DBNetPlusPlus
model = dict(
    type='DBNetPlusPlus',
    backbone=None,  # 使用torch hub方式加载
    backbone_name='resnet18',  # 可选: 'resnet18', 'resnet34', 'resnet50'
    tilt_correction=True,  # 启用倾斜校正
    neck=None,
    bbox_head=None,
    train_cfg=None,
    test_cfg=None
)

# 数据配置
dataset_type = 'TextBackgroundFusionDataset'
data_root = 'data/'

data = dict(
    samples_per_gpu=8,
    workers_per_gpu=4,
    train=dict(
        type=dataset_type,
        icdar_data_path=data_root + 'icdar2015',
        nameplate_backgrounds=[],  # 程序自动填充
        num_samples=50000,
        pipeline=[
            dict(type='LoadImageFromFile', color_type='color'),
            dict(type='LoadAnnotations', with_bbox=True),
            dict(type='Resize', img_scale=(1333, 800), keep_ratio=True),
            dict(type='RandomFlip', flip_ratio=0.5),
            dict(type='Normalize', mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375]),
            dict(type='Pad', size_divisor=32),
            dict(type='DefaultFormatBundle'),
            dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels']),
        ]),
    val=dict(
        type='Icdar2015Dataset',
        ann_file=data_root + 'icdar2015/annotations/instances_test.json',
        img_prefix=data_root + 'icdar2015/imgs/',
        pipeline=[
            dict(type='LoadImageFromFile', color_type='color'),
            dict(type='LoadAnnotations', with_bbox=True),
            dict(type='Resize', img_scale=(1333, 800), keep_ratio=True),
            dict(type='Normalize', mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375]),
            dict(type='Pad', size_divisor=32),
            dict(type='DefaultFormatBundle'),
            dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels']),
        ])
)

# 优化器配置
optimizer = dict(type='AdamW', lr=1e-4, weight_decay=1e-4)
optimizer_config = dict(grad_clip=dict(max_norm=5.0))

# 学习率调度器
lr_config = dict(
    policy='ReduceLROnPlateau',
    mode='min',
    factor=0.5,
    patience=5,
    min_lr=1e-6
)

# 训练配置
runner = dict(type='EpochBasedRunner', max_epochs=200)
checkpoint_config = dict(interval=10)
evaluation = dict(interval=10, metric='hmean-iou')

# 日志配置
log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook')
    ]
)

# 自定义钩子
custom_hooks = [
    dict(type='EarlyStoppingHook', patience=30, monitor='val_hmean-iou', rule='greater')
]


