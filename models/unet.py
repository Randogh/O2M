"""U-Net模型实现"""
import torch
import torch.nn as nn
import math
from typing import List, Optional
from .topology_modules import TopologyResidualBlock
from .attention import AttentionBlock


class SinusoidalPositionEmbeddings(nn.Module):
    """正弦位置编码"""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class DownBlock(nn.Module):
    """下采样块"""

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            time_emb_dim: int,
            topology_dim: int,
            num_blocks: int = 2,
            use_attention: bool = False,
            num_heads: int = 4,
            num_groups: int = 8,
            dropout: float = 0.1,
            downsample: bool = True,
            fusion_type: str = 'add',
            use_topology: bool = True
    ):
        super().__init__()

        self.blocks = nn.ModuleList()

        for i in range(num_blocks):
            in_ch = in_channels if i == 0 else out_channels
            self.blocks.append(
                TopologyResidualBlock(
                    in_ch, out_channels, time_emb_dim,
                    topology_dim, fusion_type, num_groups,
                    dropout, use_topology
                )
            )

        if use_attention:
            self.attention = AttentionBlock(
                out_channels, num_heads, num_groups, dropout
            )
        else:
            self.attention = None

        if downsample:
            self.downsample = nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1)
        else:
            self.downsample = None

    def forward(
            self,
            x: torch.Tensor,
            t: torch.Tensor,
            topology_features: Optional[torch.Tensor] = None
    ) -> tuple:
        skip_connections = []

        for block in self.blocks:
            x = block(x, t, topology_features)
            skip_connections.append(x)

        if self.attention is not None:
            x = self.attention(x)
            skip_connections[-1] = x

        if self.downsample is not None:
            x = self.downsample(x)

        return x, skip_connections


class UpBlock(nn.Module):
    """上采样块"""

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            skip_channels: int,
            time_emb_dim: int,
            topology_dim: int,
            num_blocks: int = 2,
            use_attention: bool = False,
            num_heads: int = 4,
            num_groups: int = 8,
            dropout: float = 0.1,
            upsample: bool = True,
            fusion_type: str = 'add',
            use_topology: bool = True
    ):
        super().__init__()

        if upsample:
            self.upsample = nn.ConvTranspose2d(in_channels, in_channels, 4, stride=2, padding=1)
        else:
            self.upsample = None

        self.blocks = nn.ModuleList()

        # 第一个块处理拼接后的特征
        self.blocks.append(
            TopologyResidualBlock(
                in_channels + skip_channels, out_channels, time_emb_dim,
                topology_dim, fusion_type, num_groups,
                dropout, use_topology
            )
        )

        # 其余块
        for _ in range(num_blocks - 1):
            self.blocks.append(
                TopologyResidualBlock(
                    out_channels, out_channels, time_emb_dim,
                    topology_dim, fusion_type, num_groups,
                    dropout, use_topology
                )
            )

        if use_attention:
            self.attention = AttentionBlock(
                out_channels, num_heads, num_groups, dropout
            )
        else:
            self.attention = None

    def forward(
            self,
            x: torch.Tensor,
            skip_connections: List[torch.Tensor],
            t: torch.Tensor,
            topology_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if self.upsample is not None:
            x = self.upsample(x)

        # 拼接跳跃连接
        x = torch.cat([x, skip_connections[-1]], dim=1)
        skip_connections = skip_connections[:-1]

        for i, block in enumerate(self.blocks):
            if i > 0 and i <= len(skip_connections):
                # 如果还有跳跃连接，拼接
                x = torch.cat([x, skip_connections[-i]], dim=1)
            x = block(x, t, topology_features)

        if self.attention is not None:
            x = self.attention(x)

        return x


class TopologyGuidedUNet(nn.Module):
    """拓扑引导的U-Net模型"""

    def __init__(self, config):
        super().__init__()

        self.config = config
        model_config = config.model

        # 时间嵌入
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(model_config.time_dim),
            nn.Linear(model_config.time_dim, model_config.time_dim * 4),
            nn.SiLU(),
            nn.Linear(model_config.time_dim * 4, model_config.time_dim)
        )

        # 输入卷积
        self.conv_in = nn.Conv2d(
            model_config.in_channels * 2,  # 噪声 + 甲骨文
            model_config.base_channels,
            3, padding=1
        )

        # 计算各层通道数
        channels = [model_config.base_channels * m for m in model_config.channel_multipliers]

        # 下采样路径
        self.down_blocks = nn.ModuleList()
        in_ch = model_config.base_channels

        for i, out_ch in enumerate(channels):
            use_attention = (i in model_config.attention_levels)
            downsample = (i < len(channels) - 1)

            self.down_blocks.append(
                DownBlock(
                    in_ch, out_ch,
                    model_config.time_dim,
                    model_config.topology_dim,
                    model_config.num_res_blocks,
                    use_attention,
                    model_config.num_heads,
                    model_config.num_groups,
                    model_config.dropout,
                    downsample,
                    model_config.topology_fusion_type,
                    model_config.use_topology
                )
            )
            in_ch = out_ch

        # 中间块
        self.mid_block = nn.ModuleList([
            TopologyResidualBlock(
                channels[-1], channels[-1],
                model_config.time_dim,
                model_config.topology_dim,
                model_config.topology_fusion_type,
                model_config.num_groups,
                model_config.dropout,
                model_config.use_topology
            ),
            AttentionBlock(
                channels[-1],
                model_config.num_heads,
                model_config.num_groups,
                model_config.dropout
            ),
            TopologyResidualBlock(
                channels[-1], channels[-1],
                model_config.time_dim,
                model_config.topology_dim,
                model_config.topology_fusion_type,
                model_config.num_groups,
                model_config.dropout,
                model_config.use_topology
            )
        ])

        # 上采样路径
        self.up_blocks = nn.ModuleList()
        reversed_channels = list(reversed(channels))

        for i in range(len(reversed_channels)):
            in_ch = reversed_channels[i]
            out_ch = reversed_channels[i + 1] if i < len(reversed_channels) - 1 else model_config.base_channels
            skip_ch = reversed_channels[i]

            use_attention = (len(reversed_channels) - 1 - i) in model_config.attention_levels
            upsample = (i < len(reversed_channels) - 1)

            self.up_blocks.append(
                UpBlock(
                    in_ch, out_ch, skip_ch,
                    model_config.time_dim,
                    model_config.topology_dim,
                    model_config.num_res_blocks,
                    use_attention,
                    model_config.num_heads,
                    model_config.num_groups,
                    model_config.dropout,
                    upsample,
                    model_config.topology_fusion_type,
                    model_config.use_topology
                )
            )

        # 输出卷积
        self.conv_out = nn.Sequential(
            nn.GroupNorm(model_config.num_groups, model_config.base_channels),
            nn.SiLU(),
            nn.Conv2d(model_config.base_channels, model_config.out_channels, 3, padding=1)
        )

    def forward(
            self,
            x: torch.Tensor,
            t: torch.Tensor,
            oracle_img: torch.Tensor,
            topology_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: 噪声图像 (B, C, H, W)
            t: 时间步 (B,)
            oracle_img: 甲骨文图像 (B, C, H, W)
            topology_features: 拓扑特征 (B, topology_dim)
        """
        # 时间嵌入
        t_emb = self.time_mlp(t)

        # 拼接输入
        x = torch.cat([x, oracle_img], dim=1)
        x = self.conv_in(x)

        # 下采样
        skip_connections_list = []
        for down_block in self.down_blocks:
            x, skip_connections = down_block(x, t_emb, topology_features)
            skip_connections_list.append(skip_connections)

        # 中间块
        for layer in self.mid_block:
            if isinstance(layer, AttentionBlock):
                x = layer(x)
            else:
                x = layer(x, t_emb, topology_features)

        # 上采样
        for i, up_block in enumerate(self.up_blocks):
            skip_connections = skip_connections_list[-(i + 1)]
            x = up_block(x, skip_connections, t_emb, topology_features)

        # 输出
        x = self.conv_out(x)

        return x