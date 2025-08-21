#!/usr/bin/env python
"""训练脚本"""
import argparse
import torch
import random
import numpy as np
from torch.utils.data import DataLoader

import sys
import os

# 添加项目根目录到Python路径
# 获取当前脚本的目录
script_dir = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录（scripts的父目录）
project_root = os.path.dirname(script_dir)
# 添加到Python路径
sys.path.insert(0, project_root)

from config.base_config import ExperimentConfig

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.experiment_configs import get_config
from data.dataset import OracleSongtiDataset
from data.transforms import get_train_transform, get_val_transform
from models.unet import TopologyGuidedUNet
from models.diffusion import DiffusionProcess
from trainers.diffusion_trainer import DiffusionTrainer
from utils.topology import TopologyFeatureExtractor
from utils.logger import setup_logger


def set_seed(seed):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    parser = argparse.ArgumentParser(description='Train oracle to Songti Model')
    parser.add_argument('--config', type=str, default='base',
                        help='Config name or path')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    args = parser.parse_args()

    # 加载配置
    if os.path.exists(args.config):
        config = ExperimentConfig.load(args.config)
    else:
        config = get_config(args.config)

    # 更新设备和工作线程数
    config.device = args.device
    config.data.num_workers = args.num_workers

    # 设置随机种子
    set_seed(config.seed)

    # 设置日志
    logger = setup_logger(config.log_dir, config.name)
    logger.info(f"Starting experiment: {config.name}")
    logger.info(f"Config: {config}")

    # 保存配置
    config.save()

    # 创建数据集
    train_transform = get_train_transform(config)
    val_transform = get_val_transform(config)

    train_dataset = OracleSongtiDataset(
        oracle_dir=config.data.oracle_dir,
        songti_dir=config.data.songti_dir,
        transform=train_transform,
        split='train',
        train_ratio=config.data.train_ratio,
        seed=config.seed
    )

    val_dataset = OracleSongtiDataset(
        oracle_dir=config.data.oracle_dir,
        songti_dir=config.data.songti_dir,
        transform=val_transform,
        split='val',
        train_ratio=config.data.train_ratio,
        seed=config.seed
    )

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=True
    )

    # 创建模型
    device = torch.device(config.device)
    model = TopologyGuidedUNet(config).to(device)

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

    # 创建训练器
    trainer = DiffusionTrainer(
        model=model,
        diffusion=diffusion,
        train_loader=train_loader,
        val_loader=val_loader,
        topology_extractor=topology_extractor,
        config=config,
        device=device,
        logger=logger
    )

    # 恢复训练
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # 开始训练
    trainer.train()

    # 保存最终模型
    trainer.save_checkpoint(is_best=False, is_final=True)

    logger.info("Training completed!")


if __name__ == '__main__':
    main()