"""拓扑相关模块"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class TopologyFusionModule(nn.Module):
    """拓扑特征融合模块"""

    def __init__(
            self,
            feature_dim: int,
            topology_dim: int = 20,
            fusion_type: str = 'add',
            dropout: float = 0.1
    ):
        """
        Args:
            feature_dim: 特征维度
            topology_dim: 拓扑特征维度
            fusion_type: 融合类型 ('add', 'concat', 'gate')
            dropout: dropout率
        """
        super().__init__()
        self.fusion_type = fusion_type

        if fusion_type == 'add':
            self.topology_proj = nn.Sequential(
                nn.Linear(topology_dim, feature_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(feature_dim // 2, feature_dim)
            )
            self.out_channels = feature_dim

        elif fusion_type == 'concat':
            self.topology_proj = nn.Sequential(
                nn.Linear(topology_dim, feature_dim // 4),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(feature_dim // 4, feature_dim)
            )
            self.fusion_conv = nn.Conv2d(feature_dim * 2, feature_dim, 1)
            self.out_channels = feature_dim

        elif fusion_type == 'gate':
            self.topology_proj = nn.Sequential(
                nn.Linear(topology_dim, feature_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(feature_dim // 2, feature_dim)
            )
            self.gate_proj = nn.Sequential(
                nn.Linear(topology_dim, feature_dim // 2),
                nn.ReLU(),
                nn.Linear(feature_dim // 2, feature_dim),
                nn.Sigmoid()
            )
            self.out_channels = feature_dim
        else:
            raise ValueError(f"Unknown fusion type: {fusion_type}")

    def forward(self, x: torch.Tensor, topology_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) 特征图
            topology_features: (B, topology_dim) 拓扑特征

        Returns:
            融合后的特征图
        """
        B, C, H, W = x.shape

        if self.fusion_type == 'add':
            # 加法融合
            topo_proj = self.topology_proj(topology_features)  # (B, C)
            topo_proj = topo_proj.view(B, C, 1, 1).expand(B, C, H, W)
            return x + topo_proj

        elif self.fusion_type == 'concat':
            # 拼接融合
            topo_proj = self.topology_proj(topology_features)  # (B, C)
            topo_proj = topo_proj.view(B, C, 1, 1).expand(B, C, H, W)
            fused = torch.cat([x, topo_proj], dim=1)
            return self.fusion_conv(fused)

        elif self.fusion_type == 'gate':
            # 门控融合
            topo_proj = self.topology_proj(topology_features)  # (B, C)
            topo_proj = topo_proj.view(B, C, 1, 1).expand(B, C, H, W)

            gate = self.gate_proj(topology_features)  # (B, C)
            gate = gate.view(B, C, 1, 1).expand(B, C, H, W)

            return x * (1 - gate) + topo_proj * gate


class TopologyResidualBlock(nn.Module):
    """带拓扑融合的残差块"""

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            time_emb_dim: int,
            topology_dim: int = 20,
            fusion_type: str = 'add',
            num_groups: int = 8,
            dropout: float = 0.1,
            use_topology: bool = True
    ):
        super().__init__()

        self.use_topology = use_topology

        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

        self.time_emb = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )

        if use_topology:
            self.topology_fusion = TopologyFusionModule(
                out_channels, topology_dim, fusion_type, dropout
            )

        self.norm1 = nn.GroupNorm(num_groups, out_channels)
        self.norm2 = nn.GroupNorm(num_groups, out_channels)

        self.dropout = nn.Dropout(dropout)
        self.activation = nn.SiLU()

        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.shortcut = nn.Identity()

    def forward(
            self,
            x: torch.Tensor,
            t: torch.Tensor,
            topology_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        h = self.conv1(x)
        h = self.norm1(h)
        h = self.activation(h)

        # 时间嵌入
        time_emb = self.time_emb(t)[:, :, None, None]
        h = h + time_emb

        # 拓扑融合
        if self.use_topology and topology_features is not None:
            h = self.topology_fusion(h, topology_features)

        h = self.conv2(h)
        h = self.norm2(h)
        h = self.activation(h)
        h = self.dropout(h)

        return h + self.shortcut(x)