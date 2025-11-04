# dbnet_fusion_pretrain.py
_base_ = [
    '../../_base_/datasets/icdar2015.py', 
    '../../_base_/schedules/schedule_1200e.py',
    '../../_base_/default_runtime.py'
]

# 自定义导入 - 确保数据集和工具被正确注册
custom_imports = dict(
    imports=[
        'datasets.nameplate_dataset',
        'datasets.text_background_fusion',
        'utils.early_stopping'
    ],
    allow_failed_imports=False
)

# 模型配置
model = dict(
    type='DBNet',
    backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=-1,  # 所有层都可训练
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=False,
        style='pytorch',
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
    neck=dict(
        type='FPNC',
        in_channels=[256, 512, 1024, 2048],
        lateral_channels=256),
    bbox_head=dict(
        type='DBHead',
        in_channels=256,
        loss=dict(type='DBLoss', alpha=5.0, beta=10.0, reduction='mean'),
        postprocessor=dict(type='DBPostprocessor', text_repr_type='quad')),
    train_cfg=None,
    test_cfg=None)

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
        ]))

# 优化器配置
optimizer = dict(type='SGD', lr=0.01, momentum=0.9, weight_decay=0.0001)
optimizer_config = dict(grad_clip=None)

# 学习率调度器
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=1000,
    warmup_ratio=0.001,
    step=[800, 1100])

# 训练配置
runner = dict(type='EpochBasedRunner', max_epochs=1200)
checkpoint_config = dict(interval=50)
evaluation = dict(interval=50, metric='hmean-iou')

# 日志配置
log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook')
    ])

# 自定义钩子
custom_hooks = [
    dict(type='EarlyStoppingHook', patience=30, monitor='val_hmean-iou', rule='greater')
]