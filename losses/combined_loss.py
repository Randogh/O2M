"""组合损失函数"""
import torch
import torch.nn as nn
from typing import Dict, Optional
from .loss_components import NoiseLoss, TopologyLoss, EdgeLoss, PerceptualLoss


class CombinedLoss(nn.Module):
    """组合损失函数"""

    def __init__(self, config, topology_extractor):
        """
        Args:
            config: 配置对象
            topology_extractor: 拓扑特征提取器
        """
        super().__init__()
        self.config = config
        self.loss_config = config.loss

        # 初始化各个损失组件
        self.noise_loss = NoiseLoss('mse')

        if self.loss_config.use_topology_loss:
            self.topology_loss = TopologyLoss(topology_extractor, 'mse')
        else:
            self.topology_loss = None

        if self.loss_config.use_edge_loss:
            self.edge_loss = EdgeLoss('sobel')
        else:
            self.edge_loss = None

        if self.loss_config.use_perceptual_loss:
            self.perceptual_loss = PerceptualLoss()
        else:
            self.perceptual_loss = None

        # 损失权重
        self.noise_weight = self.loss_config.noise_weight
        self.edge_weight = self.loss_config.edge_weight
        self.perceptual_weight = self.loss_config.perceptual_weight

        # 动态权重
        self.current_epoch = 0
        self.topology_weight = self.loss_config.topology_weight_initial

    def update_epoch(self, epoch: int):
        """更新当前epoch"""
        self.current_epoch = epoch

        # 更新拓扑损失权重
        if self.loss_config.use_topology_loss:
            if epoch < self.loss_config.topology_warmup_epochs:
                self.topology_weight = self.loss_config.topology_weight_initial
            else:
                # 线性增加
                progress = (epoch - self.loss_config.topology_warmup_epochs) / 10.0
                progress = min(progress, 1.0)
                self.topology_weight = self.loss_config.topology_weight_initial + \
                                       progress * (self.loss_config.topology_weight_max -
                                                   self.loss_config.topology_weight_initial)

    def forward(
            self,
            noise_pred: torch.Tensor,
            noise: torch.Tensor,
            x_0_pred: Optional[torch.Tensor] = None,
            x_0_target: Optional[torch.Tensor] = None,
            return_components: bool = True
    ) -> tuple:
        """
        Args:
            noise_pred: 预测的噪声
            noise: 真实噪声
            x_0_pred: 预测的原始图像（用于辅助损失）
            x_0_target: 目标原始图像
            return_components: 是否返回各分量
        """
        losses = {}

        # 噪声预测损失（主要损失）
        noise_loss = self.noise_loss(noise_pred, noise)
        losses['noise'] = noise_loss
        total_loss = self.noise_weight * noise_loss

        # 辅助损失（需要x_0）
        if x_0_pred is not None and x_0_target is not None:

            # 拓扑损失
            if self.topology_loss is not None and self.topology_weight > 0:
                topo_loss = self.topology_loss(x_0_pred, x_0_target)
                losses['topology'] = topo_loss
                total_loss += self.topology_weight * topo_loss

            # 边缘损失
            if self.edge_loss is not None and self.current_epoch >= self.loss_config.edge_start_epoch:
                edge_loss = self.edge_loss(x_0_pred, x_0_target)
                losses['edge'] = edge_loss
                total_loss += self.edge_weight * edge_loss

            # 感知损失
            if self.perceptual_loss is not None and self.perceptual_weight > 0:
                perceptual_loss = self.perceptual_loss(x_0_pred, x_0_target)
                losses['perceptual'] = perceptual_loss
                total_loss += self.perceptual_weight * perceptual_loss

        losses['total'] = total_loss

        if return_components:
            return total_loss, losses
        else:
            return total_loss


class SimpleLoss(nn.Module):
    """简化损失（用于消融实验）"""

    def __init__(self, loss_type: str = 'mse'):
        super().__init__()
        if loss_type == 'mse':
            self.loss_fn = nn.MSELoss()
        elif loss_type == 'l1':
            self.loss_fn = nn.L1Loss()
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.loss_fn(pred, target)