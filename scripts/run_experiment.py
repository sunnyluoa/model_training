# scripts/run_experiment.py
import os
import subprocess
import argparse
from datetime import datetime


def run_experiment(experiment_name, config_path, gpu_id=0, resume=False):
    """运行单个实验"""

    # 构建命令
    cmd = [
        'python', 'tools/train.py',
        config_path,
        '--work-dir', f'work_dirs/{experiment_name}',
        '--experiment', experiment_name,
        '--gpu-ids', str(gpu_id),
        '--deterministic'
    ]

    if resume:
        checkpoint_path = f'work_dirs/{experiment_name}/checkpoints/latest.pth'
        if os.path.exists(checkpoint_path):
            cmd.extend(['--resume-from', checkpoint_path])

    # 执行命令
    print(f"🚀 开始实验: {experiment_name}")
    print(f"📝 命令: {' '.join(cmd)}")
    print(f"⏰ 开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("-" * 60)

    try:
        result = subprocess.run(cmd, check=True)
        print(f"✅ 实验 {experiment_name} 完成!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ 实验 {experiment_name} 失败: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='批量实验运行器')
    parser.add_argument('--experiments', nargs='+', required=True, help='实验名称列表')
    parser.add_argument('--configs', nargs='+', required=True, help='配置文件列表')
    parser.add_argument('--gpu-ids', nargs='+', type=int, default=[0], help='GPU ID列表')
    parser.add_argument('--resume', action='store_true', help='是否恢复训练')

    args = parser.parse_args()

    # 运行每个实验
    results = []
    for i, (exp_name, config_path) in enumerate(zip(args.experiments, args.configs)):
        gpu_id = args.gpu_ids[i % len(args.gpu_ids)]
        success = run_experiment(exp_name, config_path, gpu_id, args.resume)
        results.append((exp_name, success))

    # 输出结果总结
    print("\n" + "=" * 60)
    print("📊 实验总结:")
    for exp_name, success in results:
        status = "✅ 成功" if success else "❌ 失败"
        print(f"  {exp_name}: {status}")


if __name__ == '__main__':
    main()