# configs/textdet/dbnet/dbnet_test.py
_base_ = './dbnet_fewshot_finetune.py'

# 测试模式配置
data = dict(
    test=dict(
        type='NameplateDataset',
        ann_file='data/nameplate/annotations/instances_test.json',
        img_prefix='data/nameplate/images/',
        pipeline=[
            dict(type='LoadImageFromFile', color_type='color'),
            dict(type='LoadAnnotations', with_bbox=True),
            dict(type='Resize', img_scale=(1333, 800), keep_ratio=True),
            dict(type='Normalize', mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375]),
            dict(type='Pad', size_divisor=32),
            dict(type='DefaultFormatBundle'),
            dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels']),
        ]
    )
)

# 测试特定配置
model = dict(
    test_cfg=dict(
        score_thr=0.3,    # 检测得分阈值
        nms_thr=0.5,     # NMS阈值
        max_per_img=100   # 每张图片最大检测数
    )
)

# 评估配置
evaluation = dict(
    interval=1,
    metric=['bbox', 'proposal'],
    classwise=True,
    proposal_nums=[100, 300, 1000],
    iou_thrs=[0.5, 0.75]
)