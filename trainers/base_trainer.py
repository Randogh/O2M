"""基础训练器"""
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Optional, Any
import json
from abc import ABC, abstractmethod


class BaseTrainer(ABC):
    """基础训练器抽象类"""

    def __init__(
            self,
            model: nn.Module,
            train_loader: DataLoader,
            val_loader: DataLoader,
            config: Any,
            device: torch.device,
            logger: Any
    ):
        """
        Args:
            model: 模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            config: 配置对象
            device: 设备
            logger: 日志器
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.logger = logger

        # 训练状态
        self.current_epoch = 0
        self.global_step = 0
        self.best_metric = None
        self.best_epoch = 0

        # 创建优化器
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()

        # 训练历史
        self.history = {
            'train': {},
            'val': {},
            'lr': []
        }

    def _create_optimizer(self) -> torch.optim.Optimizer:
        """创建优化器"""
        config = self.config.training

        if config.optimizer == 'adam':
            return torch.optim.Adam(
                self.model.parameters(),
                lr=config.learning_rate,
                betas=config.adam_betas,
                weight_decay=config.weight_decay
            )
        elif config.optimizer == 'adamw':
            return torch.optim.AdamW(
                self.model.parameters(),
                lr=config.learning_rate,
                betas=config.adam_betas,
                weight_decay=config.weight_decay
            )
        elif config.optimizer == 'sgd':
            return torch.optim.SGD(
                self.model.parameters(),
                lr=config.learning_rate,
                momentum=0.9,
                weight_decay=config.weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {config.optimizer}")

    def _create_scheduler(self) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
        """创建学习率调度器"""
        config = self.config.training

        if config.scheduler == 'cosine':
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=config.num_epochs,
                eta_min=config.min_learning_rate
            )
        elif config.scheduler == 'cosine_restarts':
            return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=10,
                T_mult=2,
                eta_min=config.min_learning_rate
            )
        elif config.scheduler == 'step':
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=30,
                gamma=0.1
            )
        elif config.scheduler == 'plateau':
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=config.scheduler_patience,
                min_lr=config.min_learning_rate
            )
        else:
            return None

    @abstractmethod
    def train_epoch(self) -> Dict[str, float]:
        """训练一个epoch"""
        pass

    @abstractmethod
    def validate(self) -> Dict[str, float]:
        """验证"""
        pass

    def train(self):
        """完整训练流程"""
        self.logger.info("Starting training...")
        self.logger.info(f"Total epochs: {self.config.training.num_epochs}")

        for epoch in range(self.current_epoch, self.config.training.num_epochs):
            self.current_epoch = epoch

            # 训练
            train_metrics = self.train_epoch()
            self._update_history('train', train_metrics)

            # 验证
            if epoch % self.config.training.val_interval == 0:
                val_metrics = self.validate()
                self._update_history('val', val_metrics)

                # 检查最佳模型
                if self._is_best(val_metrics):
                    self.save_checkpoint(is_best=True)
                    self.logger.info(f"New best model at epoch {epoch}")

            # 更新学习率
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    metric = val_metrics.get('loss', train_metrics.get('loss'))
                    self.scheduler.step(metric)
                else:
                    self.scheduler.step()

            # 记录学习率
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['lr'].append(current_lr)

            # 保存检查点
            if epoch % 10 == 0:
                self.save_checkpoint(is_best=False)

            # 打印进度
            self._print_progress(epoch, train_metrics,
                                 val_metrics if epoch % self.config.training.val_interval == 0 else None)

    def _update_history(self, phase: str, metrics: Dict[str, float]):
        """更新训练历史"""
        for key, value in metrics.items():
            if key not in self.history[phase]:
                self.history[phase][key] = []
            self.history[phase][key].append(value)

    def _is_best(self, metrics: Dict[str, float]) -> bool:
        """判断是否是最佳模型"""
        # 使用Wasserstein距离作为主要指标
        metric = metrics.get('wasserstein', metrics.get('loss'))

        if self.best_metric is None:
            self.best_metric = metric
            self.best_epoch = self.current_epoch
            return True

        # Wasserstein距离越小越好
        if metric < self.best_metric:
            self.best_metric = metric
            self.best_epoch = self.current_epoch
            return True

        return False

    def _print_progress(self, epoch: int, train_metrics: Dict[str, float],
                        val_metrics: Optional[Dict[str, float]] = None):
        """打印训练进度"""
        msg = f"Epoch {epoch}/{self.config.training.num_epochs}"

        # 训练指标
        msg += f" | Train: "
        for key, value in train_metrics.items():
            msg += f"{key}={value:.4f} "

        # 验证指标
        if val_metrics is not None:
            msg += f"| Val: "
            for key, value in val_metrics.items():
                msg += f"{key}={value:.4f} "

        # 学习率
        current_lr = self.optimizer.param_groups[0]['lr']
        msg += f"| LR={current_lr:.6f}"

        self.logger.info(msg)

    def save_checkpoint(self, is_best: bool = False, is_final: bool = False):
        """保存检查点"""
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'history': self.history,
            'best_metric': self.best_metric,
            'best_epoch': self.best_epoch,
            'config': self.config.__dict__
        }

        # 保存路径
        if is_final:
            path = os.path.join(self.config.checkpoint_dir, 'final.pth')
        elif is_best:
            path = os.path.join(self.config.checkpoint_dir, 'best.pth')
        else:
            path = os.path.join(self.config.checkpoint_dir, f'epoch_{self.current_epoch}.pth')

        torch.save(checkpoint, path)
        self.logger.info(f"Saved checkpoint to {path}")

        # 保存训练历史
        history_path = os.path.join(self.config.checkpoint_dir, 'history.json')
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)

    def load_checkpoint(self, path: str):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.current_epoch = checkpoint['epoch'] + 1
        self.global_step = checkpoint['global_step']
        self.history = checkpoint['history']
        self.best_metric = checkpoint['best_metric']
        self.best_epoch = checkpoint['best_epoch']

        self.logger.info(f"Loaded checkpoint from {path}")
        self.logger.info(f"Resuming from epoch {self.current_epoch}")