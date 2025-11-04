# tools/evaluate.py
import json
import os
import numpy as np
import pandas as pd
from datetime import datetime


class ExperimentLogger:
    """
    实验日志记录器
    """

    def __init__(self, log_dir='experiments'):
        self.log_dir = log_dir
        self.experiment_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_dir = f"{log_dir}/exp_{self.experiment_id}"

        os.makedirs(self.experiment_dir, exist_ok=True)

        # 初始化日志文件
        self.log_file = f"{self.experiment_dir}/experiment_log.jsonl"
        self.metrics_file = f"{self.experiment_dir}/metrics.csv"

    def log_config(self, config):
        """记录实验配置"""
        config_file = f"{self.experiment_dir}/config.json"
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)

    def log_metrics(self, epoch, metrics):
        """记录训练指标"""
        metrics['epoch'] = epoch
        metrics['timestamp'] = datetime.now().isoformat()

        # 追加到JSONL文件
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(metrics) + '\n')

        # 更新CSV文件
        df = pd.DataFrame([metrics])
        if os.path.exists(self.metrics_file):
            existing_df = pd.read_csv(self.metrics_file)
            df = pd.concat([existing_df, df], ignore_index=True)
        df.to_csv(self.metrics_file, index=False)

    def log_hyperparameters(self, hyperparams):
        """记录超参数"""
        hp_file = f"{self.experiment_dir}/hyperparameters.json"
        with open(hp_file, 'w') as f:
            json.dump(hyperparams, f, indent=2)