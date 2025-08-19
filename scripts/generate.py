#!/usr/bin/env python
"""生成脚本"""
import argparse
import torch
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image
import numpy as np
from config.base_config import ExperimentConfig
from models.unet import TopologyGuidedUNet
from models.diffusion import DiffusionProcess
from utils.topology import TopologyFeatureExtractor
from data.transforms import get_val_transform


def generate_single(
        oracle_path: str,
        checkpoint_path: str,
        output_path: str,
        config_path: str = None,
        ddim_steps: int = 50
):
    """生成单个样本"""

    # 加载检查点
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # 加载配置
    if config_path:
        config = ExperimentConfig.load(config_path)
    else:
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

    # 加载并预处理甲骨文图像
    oracle_img = Image.open(oracle_path).convert('L')
    transform = get_val_transform(config)
    oracle_tensor = transform(oracle_img).unsqueeze(0).to(device)

    # 提取拓扑特征
    if config.model.use_topology:
        oracle_topo = topology_extractor.extract_from_batch(oracle_tensor)
    else:
        oracle_topo = None

    # 生成
    with torch.no_grad():
        generated = diffusion.ddim_sample(
            model, oracle_tensor, oracle_topo,
            ddim_steps=ddim_steps,
            device=device,
            progress=True
        )

    # 后处理
    generated_img = generated[0, 0].cpu().numpy()

    # 反归一化
    generated_img = (generated_img * config.data.normalize_std) + config.data.normalize_mean
    generated_img = np.clip(generated_img * 255, 0, 255).astype(np.uint8)

    # 保存
    Image.fromarray(generated_img).save(output_path)
    print(f"Generated image saved to {output_path}")


def batch_generate(
        input_dir: str,
        checkpoint_path: str,
        output_dir: str,
        config_path: str = None,
        ddim_steps: int = 50
):
    """批量生成"""

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 获取所有输入图像
    image_files = [f for f in os.listdir(input_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]

    print(f"Found {len(image_files)} images to process")

    for img_file in image_files:
        input_path = os.path.join(input_dir, img_file)
        output_path = os.path.join(output_dir, f"generated_{img_file}")

        print(f"Processing {img_file}...")
        generate_single(input_path, checkpoint_path, output_path, config_path, ddim_steps)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate songti from oracle')
    parser.add_argument('--input', type=str, required=True,
                        help='Input oracle image path or directory')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Model checkpoint path')
    parser.add_argument('--output', type=str, required=True,
                        help='Output path or directory')
    parser.add_argument('--config', type=str, default=None,
                        help='Config file path (optional)')
    parser.add_argument('--ddim_steps', type=int, default=50,
                        help='Number of DDIM sampling steps')
    parser.add_argument('--batch', action='store_true',
                        help='Batch processing mode')

    args = parser.parse_args()

    if args.batch:
        batch_generate(args.input, args.checkpoint, args.output,
                       args.config, args.ddim_steps)
    else:
        generate_single(args.input, args.checkpoint, args.output,
                        args.config, args.ddim_steps)