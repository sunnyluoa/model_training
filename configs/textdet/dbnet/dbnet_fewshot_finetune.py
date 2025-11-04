# dbnet_fewshot_finetune.py
_base_ = './dbnet_fusion_pretrain.py'

# 自定义导入
custom_imports = dict(
    imports=[
        'datasets.nameplate_dataset',
        'datasets.text_background_fusion',
        'utils.early_stopping'
    ],
    allow_failed_imports=False
)

# 修改数据配置
data_root = 'data/nameplate/'

data = dict(
    samples_per_gpu=4,  # 小批量适应小数据
    workers_per_gpu=2,
    train=dict(
        type='NameplateDataset',
        ann_file=data_root + 'annotations/instances_train.json',
        img_prefix=data_root + 'images/',
        pipeline=[
            dict(type='LoadImageFromFile', color_type='color'),
            dict(type='LoadAnnotations', with_bbox=True),
            dict(type='Resize', img_scale=(1333, 800), keep_ratio=True),
            dict(type='RandomFlip', flip_ratio=0.5),
            dict(type='RandomRotate', level=10, max_rotate_angle=30),
            dict(type='ColorJitter', brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            dict(type='Normalize', mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375]),
            dict(type='Pad', size_divisor=32),
            dict(type='DefaultFormatBundle'),
            dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels']),
        ]),
    val=dict(
        type='NameplateDataset',
        ann_file=data_root + 'annotations/instances_val.json',
        img_prefix=data_root + 'images/',
        pipeline=[
            dict(type='LoadImageFromFile', color_type='color'),
            dict(type='LoadAnnotations', with_bbox=True),
            dict(type='Resize', img_scale=(1333, 800), keep_ratio=True),
            dict(type='Normalize', mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375]),
            dict(type='Pad', size_divisor=32),
            dict(type='DefaultFormatBundle'),
            dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels']),
        ]))

# 微调优化器配置
optimizer = dict(type='SGD', lr=0.001, momentum=0.9, weight_decay=0.0001)

# 更频繁的学习率调整
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=0.001,
    step=[200, 400, 600])

# 训练配置
runner = dict(type='EpochBasedRunner', max_epochs=800)
checkpoint_config = dict(interval=10)
evaluation = dict(interval=10, metric='hmean-iou')

# 更严格的早停
custom_hooks = [
    dict(type='EarlyStoppingHook', patience=20, monitor='val_hmean-iou', rule='greater')
]