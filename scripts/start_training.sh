#!/bin/bash

# 铭牌文本检测训练启动脚本
# 使用方法: ./scripts/start_training.sh <实验名称> <配置路径>

set -e  # 遇到错误退出

EXP_NAME=${1:-"nameplate_experiment"}
CONFIG_PATH=${2:-"configs/textdet/dbnet/dbnet_fusion_pretrain.py"}
WORK_DIR="work_dirs/${EXP_NAME}"
LOG_FILE="${WORK_DIR}/training.log"

echo "🚀 启动铭牌文本检测训练..."
echo "📝 实验名称: $EXP_NAME"
echo "⚙️  配置文件: $CONFIG_PATH"
echo "📁 工作目录: $WORK_DIR"

# 创建工作目录
mkdir -p $WORK_DIR

# 设置Python路径
export PYTHONPATH=$PYTHONPATH:$(pwd)

# 开始训练
echo "📅 开始时间: $(date)"
echo "📊 训练日志: $LOG_FILE"

python train.py \
    $CONFIG_PATH \
    --work-dir $WORK_DIR \
    --experiment $EXP_NAME \
    --gpu-ids 0 \
    --deterministic \
    2>&1 | tee $LOG_FILE

# 检查训练结果
if [ ${PIPESTATUS[0]} -eq 0 ]; then
    echo "✅ 训练成功完成!"
    echo "📅 结束时间: $(date)"
else
    echo "❌ 训练失败!"
    exit 1
fi