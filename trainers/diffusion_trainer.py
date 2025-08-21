"""扩散模型训练器"""
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
from typing import Dict, Optional
import matplotlib.pyplot as plt
import os

from .base_trainer import BaseTrainer
from models.diffusion import DiffusionProcess, EMA
from losses.combined_loss import CombinedLoss
from utils.metrics import MetricCalculator, MetricTracker
from utils.visualization import save_image_grid, plot_training_curves


class DiffusionTrainer(BaseTrainer):
    """扩散模型训练器"""

    def __init__(
            self,
            model: nn.Module,
            diffusion: DiffusionProcess,
            train_loader: DataLoader,
            val_loader: DataLoader,
            topology_extractor,
            config,
            device: torch.device,
            logger
    ):
        super().__init__(model, train_loader, val_loader, config, device, logger)

        self.diffusion = diffusion
        self.topology_extractor = topology_extractor

        # 损失函数
        self.criterion = CombinedLoss(config, topology_extractor)

        # 评估器
        self.metric_calculator = MetricCalculator(topology_extractor)
        self.metric_tracker = MetricTracker(['wasserstein', 'ssim', 'psnr', 'topology_sim'])

        # EMA
        if config.training.use_ema:
            self.ema = EMA(model, decay=config.training.ema_decay, device=device)
        else:
            self.ema = None

        # 混合精度训练
        if config.training.use_amp:
            self.scaler = torch.cuda.amp.GradScaler()
        else:
            self.scaler = None

        # wasserstein 距离调度
        # Wasserstein距离控制参数
        self.best_wasserstein = float('inf')
        self.wasserstein_patience = 0
        self.wasserstein_threshold = getattr(
            config.training,
            'wasserstein_threshold',
            0.1
        )
        self.wasserstein_history = []
        self.should_stop = False

        # 确保loss_weights是可修改的字典
        self.loss_weights = {
            'noise': config.loss.noise_weight,
            'topology': config.loss.topology_weight_initial,  # 初始值
            'topology_max': config.loss.topology_weight_max,  # 最大值
            'edge': config.loss.edge_weight,
            'perceptual': config.loss.perceptual_weight
        }
        self.loss_config = config.loss

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_dir = os.path.join(
            self.config.log_dir,
            'runs',
            f'{self.config.experiment_name}_{timestamp}'
        )
        os.makedirs(log_dir, exist_ok=True)

        # 初始化 TensorBoard writer
        self.writer = SummaryWriter(log_dir=log_dir)
        self.logger.info(f"TensorBoard日志保存在: {log_dir}")

        # 记录配置信息
        self.writer.add_text('Config', str(self.config), 0)

    def train_epoch(self) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()

        # 更新损失函数的epoch（用于动态权重调整）
        self.criterion.update_epoch(self.current_epoch)

        epoch_losses = {
            'total': [],
            'noise': [],
            'topology': [],
            'edge': [],
            'perceptual': []
        }

        pbar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch}')

        for batch_idx, batch in enumerate(pbar):
            # 1. 准备数据
            oracle = batch['oracle'].to(self.device)  # 甲骨文图像
            songti = batch['songti'].to(self.device)  # 宋体图像（目标）

            # 2. 采样时间步
            batch_size = oracle.shape[0]
            t = torch.randint(0, self.diffusion.timesteps, (batch_size,), device=self.device)

            # 3. 添加噪声到目标图像
            noise = torch.randn_like(songti)
            noisy_songti = self.diffusion.q_sample(songti, t, noise=noise)

            # 4. 前向传播 - 预测噪声
            predicted_noise = self.model(
                noisy_songti,  # 加噪的宋体图像
                t,  # 时间步
                condition=oracle  # 甲骨文条件
            )

            # 5. 计算预测的x_0（用于辅助损失）
            x_0_pred = None
            x_0_target = None

            # 只有在需要辅助损失时才计算x_0
            if (self.loss_config.use_topology_loss or
                    self.loss_config.use_edge_loss or
                    self.loss_config.use_perceptual_loss):
                # 从预测的噪声重建原始图像
                x_0_pred = self.diffusion.predict_x0_from_noise(
                    noisy_songti, t, predicted_noise
                )
                x_0_target = songti  # 目标是原始的宋体图像

            # 6. 使用CombinedLoss计算所有损失
            total_loss, loss_components = self.criterion(
                noise_pred=predicted_noise,
                noise=noise,
                x_0_pred=x_0_pred,
                x_0_target=x_0_target,
                return_components=True
            )

            # 7. 记录各项损失
            for key in epoch_losses.keys():
                if key in loss_components:
                    epoch_losses[key].append(loss_components[key].item())
                else:
                    epoch_losses[key].append(0.0)

            # 8. 反向传播和优化
            self.optimizer.zero_grad()
            total_loss.backward()

            # 梯度裁剪
            if hasattr(self.config.training, 'gradient_clip'):
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.gradient_clip
                )

            self.optimizer.step()

            # 9. EMA更新
            if self.ema is not None:
                self.ema.update()

            # 10. 更新进度条显示
            display_dict = {
                'loss': total_loss.item(),
                'noise': loss_components.get('noise', 0).item()
            }

            # 只显示非零的损失项
            if 'topology' in loss_components and loss_components['topology'] > 0:
                display_dict['topo'] = loss_components['topology'].item()
            if 'edge' in loss_components and loss_components['edge'] > 0:
                display_dict['edge'] = loss_components['edge'].item()

            pbar.set_postfix(display_dict)

            # 11. 定期记录到tensorboard
            if batch_idx % self.config.training.log_interval == 0:
                global_step = self.current_epoch * len(self.train_loader) + batch_idx

                for loss_name, loss_value in loss_components.items():
                    if loss_value > 0:  # 只记录非零损失
                        self.writer.add_scalar(f'Loss/{loss_name}', loss_value.item(), global_step)

                # 记录当前的损失权重
                if batch_idx == 0:  # 每个epoch的第一个batch记录权重
                    self.writer.add_scalar('Weight/noise', self.criterion.noise_weight, self.current_epoch)
                    self.writer.add_scalar('Weight/topology', self.criterion.topology_weight, self.current_epoch)
                    if self.current_epoch >= self.loss_config.edge_start_epoch:
                        self.writer.add_scalar('Weight/edge', self.lcriterion.edge_weight, self.current_epoch)

        # 12. 计算epoch平均损失
        avg_losses = {}
        for key, values in epoch_losses.items():
            if values and any(v > 0 for v in values):  # 有非零值
                avg_losses[key] = sum(values) / len(values)
            else:
                avg_losses[key] = 0.0

        return avg_losses

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """验证"""
        self.model.eval()

        # 应用EMA参数
        if self.ema is not None:
            self.ema.apply_shadow()

        # 随机选择验证样本
        num_samples = min(self.config.training.val_num_samples, len(self.val_loader.dataset))
        val_indices = np.random.choice(len(self.val_loader.dataset), num_samples, replace=False)

        all_metrics = []
        all_wasserstein = []  # 收集Wasserstein距离

        for idx in tqdm(val_indices, desc='Validation'):
            sample = self.val_loader.dataset[idx]
            oracle = sample['oracle'].unsqueeze(0).to(self.device)
            songti = sample['songti'].unsqueeze(0).to(self.device)

            # 提取拓扑特征
            if self.config.model.use_topology:
                oracle_topo = self.topology_extractor.extract_from_batch(oracle)
            else:
                oracle_topo = None

            # 生成样本
            if self.config.training.ddim_steps > 0:
                generated = self.diffusion.ddim_sample(
                    self.model, oracle, oracle_topo,
                    ddim_steps=self.config.training.ddim_steps,
                    device=self.device,
                    progress=False
                )
            else:
                generated = self.diffusion.sample(
                    self.model, oracle, oracle_topo,
                    device=self.device,
                    progress=False
                )

            # 计算指标
            metrics = self.metric_calculator.compute_batch_metrics(generated, songti)
            all_metrics.append(metrics)

            # 计算Wasserstein距离
            with torch.no_grad():
                # 将图像展平为一维分布
                generated_flat = generated.cpu().numpy().flatten()
                songti_flat = songti.cpu().numpy().flatten()

                # 计算Wasserstein距离
                from scipy.stats import wasserstein_distance
                w_dist = wasserstein_distance(generated_flat, songti_flat)
                all_wasserstein.append(w_dist)

        # 恢复原始参数
        if self.ema is not None:
            self.ema.restore()

        # 计算平均指标
        avg_metrics = {}
        for key in all_metrics[0].keys():
            avg_metrics[key] = np.mean([m[key] for m in all_metrics])

        # 添加平均Wasserstein距离
        avg_wasserstein = np.mean(all_wasserstein)
        avg_metrics['wasserstein'] = avg_wasserstein

        # ========== Wasserstein距离控制逻辑 ==========

        # 1. 基于Wasserstein距离动态调整损失权重
        # 基于Wasserstein距离动态调整损失权重
        if hasattr(self, 'best_wasserstein'):
            if avg_wasserstein > self.best_wasserstein * 1.1:  # 性能下降
                self.logger.info(f"Wasserstein距离增大，调整训练策略")

                # 调整CombinedLoss中的权重
                if self.loss_config.use_topology_loss:
                    # 增强拓扑约束
                    new_weight = min(
                        self.criterion.topology_weight * 1.2,
                        self.loss_config.topology_weight_max
                    )
                    self.criterion.topology_weight = new_weight
                    self.logger.info(f"拓扑损失权重调整至: {new_weight:.4f}")

                # 可以调整其他权重
                if self.loss_config.use_edge_loss:
                    self.criterion.edge_weight = min(
                        self.criterion.edge_weight * 1.1,
                        0.5  # 边缘权重上限
                    )

            elif avg_wasserstein < self.best_wasserstein * 0.95:  # 性能改善
                self.logger.info(f"Wasserstein距离改善")

                # 可以适当减少约束
                if self.loss_config.use_topology_loss:
                    new_weight = max(
                        self.criterion.topology_weight * 0.95,
                        self.loss_config.topology_weight_initial
                    )
                    self.criterion.topology_weight = new_weight
                    self.logger.info(f"拓扑损失权重调整至: {new_weight:.4f}")
        else:
            self.best_wasserstein = avg_wasserstein

        # 2. 更新最佳Wasserstein距离
        if avg_wasserstein < self.best_wasserstein:
            self.best_wasserstein = avg_wasserstein
            self.wasserstein_patience = 0

            # 保存当前最佳模型
            self.logger.info(f"新的最佳Wasserstein距离: {avg_wasserstein:.4f}，保存模型")
            checkpoint = {
                'epoch': self.current_epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'best_wasserstein': self.best_wasserstein,
                'metrics': avg_metrics
            }
            torch.save(checkpoint, self.output_dir / 'best_wasserstein_model.pt')
        else:
            self.wasserstein_patience += 1

        # 3. 基于Wasserstein距离的早停
        if hasattr(self.config.training, 'wasserstein_patience'):
            if self.wasserstein_patience >= self.config.training.wasserstein_patience:
                self.logger.warning(f"Wasserstein距离{self.config.training.wasserstein_patience}个epoch未改善，触发早停")
                self.should_stop = True

        # 4. 自适应采样策略
        if hasattr(self.config.training, 'adaptive_sampling') and self.config.training.adaptive_sampling:
            if avg_wasserstein > self.wasserstein_threshold:
                # 距离较大时，增加DDIM步数以提高生成质量
                self.config.training.ddim_steps = min(self.config.training.ddim_steps + 10, 100)
                self.logger.info(f"增加DDIM步数至: {self.config.training.ddim_steps}")
            elif avg_wasserstein < self.wasserstein_threshold * 0.5:
                # 距离较小时，可以减少步数以加快速度
                self.config.training.ddim_steps = max(self.config.training.ddim_steps - 5, 20)
                self.logger.info(f"减少DDIM步数至: {self.config.training.ddim_steps}")

        # 5. 记录Wasserstein距离趋势
        if not hasattr(self, 'wasserstein_history'):
            self.wasserstein_history = []
        self.wasserstein_history.append(avg_wasserstein)

        # 分析趋势（最近5个epoch）
        if len(self.wasserstein_history) >= 5:
            recent_trend = np.polyfit(range(5), self.wasserstein_history[-5:], 1)[0]
            if recent_trend > 0:
                self.logger.warning(f"Wasserstein距离呈上升趋势 (斜率: {recent_trend:.6f})")
                # 可能需要调整训练策略
                if hasattr(self, 'scheduler'):
                    self.scheduler.step()  # 触发学习率衰减

        # ========== 结束Wasserstein控制逻辑 ==========

        # 更新指标跟踪器
        self.metric_tracker.update(avg_metrics, self.current_epoch)

        # 生成样本可视化
        if self.current_epoch % self.config.training.sample_interval == 0:
            self.generate_samples()

        return avg_metrics

    @torch.no_grad()
    def generate_samples(self):
        """生成样本用于可视化"""
        self.model.eval()

        # 应用EMA参数
        if self.ema is not None:
            self.ema.apply_shadow()

        # 随机选择样本
        num_samples = min(self.config.training.sample_num, len(self.val_loader.dataset))
        indices = np.random.choice(len(self.val_loader.dataset), num_samples, replace=False)

        oracle_imgs = []
        generated_imgs = []
        target_imgs = []
        chars = []

        for idx in indices:
            sample = self.val_loader.dataset[idx]
            oracle = sample['oracle'].unsqueeze(0).to(self.device)
            songti = sample['songti'].unsqueeze(0).to(self.device)

            # 提取拓扑特征
            if self.config.model.use_topology:
                oracle_topo = self.topology_extractor.extract_from_batch(oracle)
            else:
                oracle_topo = None

            # 生成
            if self.config.training.ddim_steps > 0:
                generated = self.diffusion.ddim_sample(
                    self.model, oracle, oracle_topo,
                    ddim_steps=self.config.training.ddim_steps,
                    device=self.device,
                    progress=False
                )
            else:
                generated = self.diffusion.sample(
                    self.model, oracle, oracle_topo,
                    device=self.device,
                    progress=False
                )

            oracle_imgs.append(oracle[0, 0].cpu())
            generated_imgs.append(generated[0, 0].cpu())
            target_imgs.append(songti[0, 0].cpu())
            chars.append(sample['glyph_char'])

        # 恢复原始参数
        if self.ema is not None:
            self.ema.restore()

        # 保存图像网格
        save_path = os.path.join(self.config.sample_dir, f'epoch_{self.current_epoch}.png')
        save_image_grid(
            oracle_imgs, generated_imgs, target_imgs,
            chars, save_path
        )

        self.logger.info(f"Saved samples to {save_path}")

    def save_training_curves(self):
        """保存训练曲线"""
        save_path = os.path.join(self.config.checkpoint_dir, 'training_curves.png')
        plot_training_curves(self.history, save_path)
        self.logger.info(f"Saved training curves to {save_path}")