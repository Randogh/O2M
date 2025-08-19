#!/usr/bin/env python
"""评估脚本"""
import argparse
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.base_config import ExperimentConfig
from data.dataset import OracleSongtiDataset
from data.transforms import get_val_transform
from models.unet import TopologyGuidedUNet
from models.diffusion import DiffusionProcess
from utils.topology import TopologyFeatureExtractor
from utils.metrics import MetricCalculator
from utils.logger import setup_logger


def evaluate_model(checkpoint_path: str, config_path: str = None):
    """评估模型"""

    # 加载检查点
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # 加载配置
    if config_path:
        config = ExperimentConfig.load(config_path)
    else:
        # 从检查点加载配置
        config_dict = checkpoint['config']
        config = ExperimentConfig(**config_dict)

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 创建模型
    model = TopologyGuidedUNet(config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # 创建扩散过程
    diffusion = DiffusionProcess(
        timesteps=config.model.timesteps,
        beta_schedule=config.model.beta_schedule,
        beta_start=config.model.beta_start,
        beta_end=config.model.beta_end
    )

    # 创建拓扑提取器
    topology_extractor = TopologyFeatureExtractor(
        n_thresholds=config.model.n_thresholds
    )

    # 创建数据集
    test_transform = get_val_transform(config)
    test_dataset = OracleSongtiDataset(
        oracle_dir=config.data.oracle_dir,
        songti_dir=config.data.songti_dir,
        transform=test_transform,
        split='test',
        train_ratio=config.data.train_ratio
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4
    )

    # 创建评估器
    metric_calculator = MetricCalculator(topology_extractor)

    # 评估
    all_metrics = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc='Evaluating'):
            oracle = batch['oracle'].to(device)
            songti = batch['songti'].to(device)

            # 提取拓扑特征
            if config.model.use_topology:
                oracle_topo = topology_extractor.extract_from_batch(oracle)
            else:
                oracle_topo = None

            # 生成
            generated = diffusion.ddim_sample(
                model, oracle, oracle_topo,
                ddim_steps=50,
                device=device,
                progress=False
            )

            # 计算指标
            metrics = metric_calculator.compute_batch_metrics(generated, songti)
            all_metrics.append(metrics)

    # 汇总结果
    final_metrics = {}
    for key in all_metrics[0].keys():
        values = [m[key] for m in all_metrics]
        final_metrics[key] = {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values)
        }

    # 打印结果
    print("\nEvaluation Results:")
    print("=" * 50)
    for metric, stats in final_metrics.items():
        print(f"{metric}:")
        print(f"  Mean: {stats['mean']:.4f} ± {stats['std']:.4f}")
        print(f"  Min: {stats['min']:.4f}, Max: {stats['max']:.4f}")

    # 保存结果
    save_dir = os.path.dirname(checkpoint_path)
    result_path = os.path.join(save_dir, 'evaluation_results.json')
    with open(result_path, 'w') as f:
        json.dump(final_metrics, f, indent=2)

    print(f"\nResults saved to {result_path}")

    return final_metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate trained model')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config file (optional)')

    args = parser.parse_args()

    evaluate_model(args.checkpoint, args.config)