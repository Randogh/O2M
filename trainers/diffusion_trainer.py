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

        # 恢复原始参数
        if self.ema is not None:
            self.ema.restore()

        # 计算平均指标
        avg_metrics = {}
        for key in all_metrics[0].keys():
            avg_metrics[key] = np.mean([m[key] for m in all_metrics])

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