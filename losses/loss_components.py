"""损失函数组件"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import torchvision.models as models


class NoiseLoss(nn.Module):
    """噪声预测损失"""

    def __init__(self, loss_type: str = 'mse'):
        """
        Args:
            loss_type: 损失类型 ('mse', 'l1', 'huber')
        """
        super().__init__()
        self.loss_type = loss_type

        if loss_type == 'mse':
            self.loss_fn = nn.MSELoss()
        elif loss_type == 'l1':
            self.loss_fn = nn.L1Loss()
        elif loss_type == 'huber':
            self.loss_fn = nn.SmoothL1Loss()
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.loss_fn(pred, target)


class TopologyLoss(nn.Module):
    """拓扑保持损失"""

    def __init__(self, topology_extractor, distance_type: str = 'mse'):
        """
        Args:
            topology_extractor: 拓扑特征提取器
            distance_type: 距离类型
        """
        super().__init__()
        self.topology_extractor = topology_extractor
        self.distance_type = distance_type

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # 提取拓扑特征
        pred_topo = self.topology_extractor.extract_from_batch(pred)
        target_topo = self.topology_extractor.extract_from_batch(target)

        if self.distance_type == 'mse':
            return F.mse_loss(pred_topo, target_topo)
        elif self.distance_type == 'l1':
            return F.l1_loss(pred_topo, target_topo)
        elif self.distance_type == 'cosine':
            # 余弦距离
            cosine_sim = F.cosine_similarity(pred_topo, target_topo, dim=1)
            return 1 - cosine_sim.mean()
        else:
            raise ValueError(f"Unknown distance type: {self.distance_type}")


class EdgeLoss(nn.Module):
    """边缘损失（几何结构迁移损失）"""

    def __init__(self, edge_type: str = 'sobel'):
        """
        Args:
            edge_type: 边缘检测类型
        """
        super().__init__()
        self.edge_type = edge_type

        if edge_type == 'sobel':
            # Sobel算子
            self.edge_x = nn.Conv2d(1, 1, 3, padding=1, bias=False)
            self.edge_y = nn.Conv2d(1, 1, 3, padding=1, bias=False)

            sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
            sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)

            self.edge_x.weight.data = sobel_x.view(1, 1, 3, 3)
            self.edge_y.weight.data = sobel_y.view(1, 1, 3, 3)

            # 冻结参数
            for param in self.parameters():
                param.requires_grad = False

        elif edge_type == 'canny':
            # Canny边缘检测（需要额外实现）
            raise NotImplementedError("Canny edge detection not implemented")

    def extract_edges(self, x: torch.Tensor) -> torch.Tensor:
        """提取边缘"""
        if self.edge_type == 'sobel':
            edge_x = self.edge_x(x)
            edge_y = self.edge_y(x)
            edges = torch.sqrt(edge_x ** 2 + edge_y ** 2)
            return edges
        else:
            raise ValueError(f"Unknown edge type: {self.edge_type}")

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_edges = self.extract_edges(pred)
        target_edges = self.extract_edges(target)
        return F.mse_loss(pred_edges, target_edges)


class PerceptualLoss(nn.Module):
    """感知损失"""

    def __init__(self, feature_layers: list = None, weights: list = None):
        """
        Args:
            feature_layers: 要使用的特征层
            weights: 各层权重
        """
        super().__init__()

        # 使用预训练的VGG网络
        vgg = models.vgg16(pretrained=True).features

        # 冻结参数
        for param in vgg.parameters():
            param.requires_grad = False

        # 选择特征层
        if feature_layers is None:
            feature_layers = [3, 8, 15, 22]  # VGG16的不同层

        if weights is None:
            weights = [1.0] * len(feature_layers)

        self.feature_layers = feature_layers
        self.weights = weights

        # 构建特征提取器
        self.feature_extractors = nn.ModuleList()
        last_layer = 0
        for layer_idx in feature_layers:
            self.feature_extractors.append(vgg[last_layer:layer_idx + 1])
            last_layer = layer_idx + 1

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # 如果是单通道，复制为三通道
        if pred.shape[1] == 1:
            pred = pred.repeat(1, 3, 1, 1)
            target = target.repeat(1, 3, 1, 1)

        loss = 0
        x_pred = pred
        x_target = target

        for extractor, weight in zip(self.feature_extractors, self.weights):
            x_pred = extractor(x_pred)
            x_target = extractor(x_target)
            loss += weight * F.mse_loss(x_pred, x_target)

        return loss


class StyleLoss(nn.Module):
    """风格损失"""

    def __init__(self):
        super().__init__()
        self.perceptual = PerceptualLoss()

    def gram_matrix(self, x: torch.Tensor) -> torch.Tensor:
        """计算Gram矩阵"""
        b, c, h, w = x.shape
        features = x.view(b, c, h * w)
        gram = torch.bmm(features, features.transpose(1, 2))
        return gram / (c * h * w)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # 提取特征
        if pred.shape[1] == 1:
            pred = pred.repeat(1, 3, 1, 1)
            target = target.repeat(1, 3, 1, 1)

        loss = 0
        x_pred = pred
        x_target = target

        for extractor in self.perceptual.feature_extractors:
            x_pred = extractor(x_pred)
            x_target = extractor(x_target)

            # 计算Gram矩阵
            gram_pred = self.gram_matrix(x_pred)
            gram_target = self.gram_matrix(x_target)

            loss += F.mse_loss(gram_pred, gram_target)

        return loss