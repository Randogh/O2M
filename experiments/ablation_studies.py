"""消融实验"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.experiment_configs import CONFIG_REGISTRY
from scripts.train import main as train_main
import argparse


def run_ablation_study(study_name: str):
    """运行消融实验"""

    # 消融实验配置
    ablation_configs = {
        'no_topology': 'ablation_no_topology',
        'no_edge': 'ablation_no_edge',
        'no_attention': 'ablation_no_attention',
        'concat_fusion': 'ablation_concat_fusion'
    }

    if study_name not in ablation_configs:
        raise ValueError(f"Unknown ablation study: {study_name}")

    config_name = ablation_configs[study_name]

    # 创建参数
    args = argparse.Namespace(
        config=config_name,
        resume=None,
        device='cuda',
        num_workers=4
    )

    # 运行训练
    train_main(args)


def compare_ablation_results():
    """比较消融实验结果"""
    import json
    import pandas as pd

    results = {}

    # 读取各个实验的结果
    for name, config_name in CONFIG_REGISTRY.items():
        if 'ablation' in name:
            history_path = f'experiments/{config_name}/checkpoints/history.json'
            if os.path.exists(history_path):
                with open(history_path, 'r') as f:
                    history = json.load(f)

                # 提取最佳指标
                val_metrics = history.get('val', {})
                if 'wasserstein' in val_metrics:
                    best_wasserstein = min(val_metrics['wasserstein'])
                    results[name] = {
                        'best_wasserstein': best_wasserstein,
                        'final_wasserstein': val_metrics['wasserstein'][-1]
                    }

    # 创建比较表格
    df = pd.DataFrame(results).T
    print("\nAblation Study Results:")
    print(df)

    # 保存结果
    df.to_csv('experiments/ablation_results.csv')

    return df


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Run ablation studies')
    parser.add_argument('--study', type=str, required=True,
                        choices=['no_topology', 'no_edge', 'no_attention', 'concat_fusion', 'compare'],
                        help='Ablation study to run')

    args = parser.parse_args()

    if args.study == 'compare':
        compare_ablation_results()
    else:
        run_ablation_study(args.study)