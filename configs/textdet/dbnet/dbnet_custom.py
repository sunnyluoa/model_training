# configs/textdet/dbnet/dbnet_custom.py
_base_ = './dbnet_fewshot_finetune.py'

# 自定义配置，用于快速实验
# 修改数据路径
data_root = 'data/custom_nameplate/'

data = dict(
    samples_per_gpu=2,  # 小批量用于调试
    workers_per_gpu=1,
    train=dict(
        ann_file=data_root + 'annotations/instances_train.json',
        img_prefix=data_root + 'images/'
    ),
    val=dict(
        ann_file=data_root + 'annotations/instances_val.json',
        img_prefix=data_root + 'images/'
    )
)

# 快速训练配置（用于调试）
runner = dict(type='EpochBasedRunner', max_epochs=50)  # 少量epochs快速验证
checkpoint_config = dict(interval=5)  # 频繁保存checkpoint
evaluation = dict(interval=5)  # 频繁验证

# 简化模型（可选，用于快速迭代）
# model = dict(
#     backbone=dict(depth=18),  # 使用更小的ResNet-18
#     neck=dict(lateral_channels=128)  # 减少通道数
# )