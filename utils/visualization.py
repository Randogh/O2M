"""可视化工具"""
import matplotlib.pyplot as plt
import numpy as np
import torch
from typing import List, Optional
import seaborn as sns


def save_image_grid(
        oracle_imgs: List[torch.Tensor],
        generated_imgs: List[torch.Tensor],
        target_imgs: List[torch.Tensor],
        chars: List[str],
        save_path: str,
        figsize: tuple = (12, 4)
):
    """保存图像网格"""
    num_samples = len(oracle_imgs)
    fig, axes = plt.subplots(num_samples, 3, figsize=(figsize[0], figsize[1] * num_samples))

    if num_samples == 1:
        axes = axes.reshape(1, -1)

    for i in range(num_samples):
        # 甲骨文
        axes[i, 0].imshow(oracle_imgs[i], cmap='gray')
        axes[i, 0].set_title(f'Oracle: {chars[i]}')
        axes[i, 0].axis('off')

        # 生成结果
        axes[i, 1].imshow(generated_imgs[i], cmap='gray')
        axes[i, 1].set_title('Generated')
        axes[i, 1].axis('off')

        # 目标宋体
        axes[i, 2].imshow(target_imgs[i], cmap='gray')
        axes[i, 2].set_title('Target Songti')
        axes[i, 2].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_training_curves(history: dict, save_path: str):
    """绘制训练曲线"""
    sns.set_style("whitegrid")

    # 计算子图数量
    train_metrics = list(history.get('train', {}).keys())
    val_metrics = list(history.get('val', {}).keys())
    all_metrics = list(set(train_metrics + val_metrics))

    n_metrics = len(all_metrics) + 1  # +1 for learning rate
    n_cols = 2
    n_rows = (n_metrics + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4 * n_rows))
    axes = axes.flatten()

    # 绘制各个指标
    for idx, metric in enumerate(all_metrics):
        ax = axes[idx]

        # 训练曲线
        if metric in history.get('train', {}):
            train_values = history['train'][metric]
            ax.plot(train_values, label=f'Train {metric}', linewidth=2)

        # 验证曲线
        if metric in history.get('val', {}):
            val_values = history['val'][metric]
            val_epochs = list(range(0, len(val_values) * 5, 5))  # 假设每5个epoch验证一次
            ax.plot(val_epochs, val_values, label=f'Val {metric}', linewidth=2, marker='o')

        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric.capitalize())
        ax.set_title(f'{metric.capitalize()} Curve')
        ax.legend()
        ax.grid(True, alpha=0.3)

    # 绘制学习率
    if 'lr' in history:
        ax = axes[len(all_metrics)]
        ax.plot(history['lr'], label='Learning Rate', linewidth=2, color='green')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Learning Rate')
        ax.set_title('Learning Rate Schedule')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')

    # 隐藏多余的子图
    for idx in range(len(all_metrics) + 1, len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def visualize_topology_features(image: np.ndarray, features: np.ndarray, save_path: str):
    """可视化拓扑特征"""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    # 原始图像
    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    # Betti-0曲线
    n_thresholds = len(features) // 2
    thresholds = np.linspace(0.1, 0.9, n_thresholds)
    betti_0 = features[::2]
    betti_1 = features[1::2]

    axes[1].plot(thresholds, betti_0, 'b-', linewidth=2, label='Betti-0')
    axes[1].set_xlabel('Threshold')
    axes[1].set_ylabel('Number')
    axes[1].set_title('Connected Components (Betti-0)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Betti-1曲线
    axes[2].plot(thresholds, betti_1, 'r-', linewidth=2, label='Betti-1')
    axes[2].set_xlabel('Threshold')
    axes[2].set_ylabel('Number')
    axes[2].set_title('Holes (Betti-1)')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def create_interpolation_grid(
        model,
        diffusion,
        oracle1: torch.Tensor,
        oracle2: torch.Tensor,
        topology_extractor,
        n_steps: int = 5,
        device: torch.device = torch.device('cuda')
) -> np.ndarray:
    """创建插值网格"""
    model.eval()

    # 提取拓扑特征
    topo1 = topology_extractor.extract_from_batch(oracle1.unsqueeze(0).to(device))
    topo2 = topology_extractor.extract_from_batch(oracle2.unsqueeze(0).to(device))

    results = []

    with torch.no_grad():
        for alpha in np.linspace(0, 1, n_steps):
            # 插值甲骨文图像
            oracle_interp = (1 - alpha) * oracle1 + alpha * oracle2
            oracle_interp = oracle_interp.unsqueeze(0).to(device)

            # 插值拓扑特征
            topo_interp = (1 - alpha) * topo1 + alpha * topo2

            # 生成
            generated = diffusion.ddim_sample(
                model, oracle_interp, topo_interp,
                ddim_steps=50, device=device, progress=False
            )

            results.append(generated[0, 0].cpu().numpy())

    return np.array(results)