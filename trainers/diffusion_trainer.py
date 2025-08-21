"""扩散模型训练器"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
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
        self.wasserstein_threshold = config.training.get('wasserstein_threshold', 0.1)
        self.wasserstein_history = []
        self.should_stop = False

        # 确保loss_weights是可修改的字典
        self.loss_weights = dict(config.training.loss_weights)

    def train_epoch(self) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()
        self.criterion.update_epoch(self.current_epoch)

        total_loss = 0
        loss_components = {}

        progress_bar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch}')

        for batch_idx, batch in enumerate(progress_bar):
            oracle = batch['oracle'].to(self.device)
            songti = batch['songti'].to(self.device)

            batch_size = oracle.shape[0]

            # 随机时间步
            t = torch.randint(0, self.diffusion.timesteps, (batch_size,), device=self.device)

            # 提取拓扑特征
            if self.config.model.use_topology:
                oracle_topo = self.topology_extractor.extract_from_batch(oracle)
            else:
                oracle_topo = None

            # 前向扩散
            noise = torch.randn_like(songti)
            x_t = self.diffusion.q_sample(songti, t, noise)

            # 混合精度训练
            if self.scaler is not None:
                with torch.cuda.amp.autocast():
                    # 预测噪声
                    noise_pred = self.model(x_t, t, oracle, oracle_topo)

                    # 计算x_0的预测（用于辅助损失）
                    x_0_pred = None
                    if self.current_epoch >= self.config.loss.edge_start_epoch:
                        x_0_pred = self.diffusion.predict_x0_from_noise(x_t, t, noise_pred)

                    # 计算损失
                    loss, losses = self.criterion(noise_pred, noise, x_0_pred, songti)

                # 反向传播
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()

                # 梯度裁剪
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.training.gradient_clip)

                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # 预测噪声
                noise_pred = self.model(x_t, t, oracle, oracle_topo)

                # 计算x_0的预测
                x_0_pred = None
                if self.current_epoch >= self.config.loss.edge_start_epoch:
                    x_0_pred = self.diffusion.predict_x0_from_noise(x_t, t, noise_pred)

                # 计算损失
                loss, losses = self.criterion(noise_pred, noise, x_0_pred, songti)

                # 反向传播
                self.optimizer.zero_grad()
                loss.backward()

                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.training.gradient_clip)

                self.optimizer.step()

            # 更新EMA
            if self.ema is not None:
                self.ema.update()

            # 记录损失
            total_loss += loss.item()
            for key, value in losses.items():
                if key != 'total':
                    if key not in loss_components:
                        loss_components[key] = 0
                    loss_components[key] += value.item()

            # 更新进度条
            progress_bar.set_postfix({
                'loss': loss.item(),
                'noise': losses.get('noise', 0).item(),
                'topo_w': self.criterion.topology_weight
            })

            self.global_step += 1

        # 计算平均损失
        avg_loss = total_loss / len(self.train_loader)
        for key in loss_components:
            loss_components[key] /= len(self.train_loader)

        metrics = {'loss': avg_loss}
        metrics.update(loss_components)

        return metrics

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
        if hasattr(self, 'best_wasserstein'):
            # 如果Wasserstein距离增大，说明生成质量下降
            if avg_wasserstein > self.best_wasserstein * 1.1:  # 增大超过10%
                self.logger.info(
                    f"Wasserstein距离增大 ({self.best_wasserstein:.4f} -> {avg_wasserstein:.4f})，调整训练策略")

                # 增强结构约束
                if self.config.model.use_topology and hasattr(self, 'loss_weights'):
                    self.loss_weights['topology'] = min(self.loss_weights['topology'] * 1.2, 0.2)
                    self.logger.info(f"增加拓扑损失权重至: {self.loss_weights['topology']:.4f}")

                # 降低学习率
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = param_group['lr'] * 0.95
                    self.logger.info(f"降低学习率至: {param_group['lr']:.6f}")

            # 如果Wasserstein距离持续改善
            elif avg_wasserstein < self.best_wasserstein * 0.95:  # 改善超过5%
                self.logger.info(f"Wasserstein距离改善 ({self.best_wasserstein:.4f} -> {avg_wasserstein:.4f})")

                # 可以适当减少约束，让模型更自由地探索
                if self.config.model.use_topology and hasattr(self, 'loss_weights'):
                    self.loss_weights['topology'] = max(self.loss_weights['topology'] * 0.95, 0.01)
                    self.logger.info(f"减少拓扑损失权重至: {self.loss_weights['topology']:.4f}")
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