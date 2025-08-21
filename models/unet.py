"""U-Net模型定义"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, List, Tuple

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

class ConvBlock(nn.Module):
    """卷积块"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: Optional[int] = None,
        topology_dim: Optional[int] = None,
        use_attention: bool = False
    ):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU()
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU()
        )

        # 时间嵌入投影
        if time_emb_dim is not None:
            self.time_mlp = nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_emb_dim, out_channels)
            )
        else:
            self.time_mlp = None

        # 拓扑特征投影
        if topology_dim is not None:
            self.topology_mlp = nn.Sequential(
                nn.Linear(topology_dim, out_channels),
                nn.SiLU()
            )
        else:
            self.topology_mlp = None

        # 残差连接
        if in_channels != out_channels:
            self.residual_conv = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.residual_conv = nn.Identity()

        # 注意力机制
        if use_attention:
            self.attention = SelfAttention(out_channels)
        else:
            self.attention = None

    def forward(
        self,
        x: torch.Tensor,
        time_emb: Optional[torch.Tensor] = None,
        topology_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        h = self.conv1(x)

        # 添加时间嵌入
        if self.time_mlp is not None and time_emb is not None:
            time_emb = self.time_mlp(time_emb)
            h = h + time_emb[:, :, None, None]

        # 添加拓扑特征
        if self.topology_mlp is not None and topology_features is not None:
            topo_emb = self.topology_mlp(topology_features)
            h = h + topo_emb[:, :, None, None]

        h = self.conv2(h)

        # 注意力
        if self.attention is not None:
            h = self.attention(h)

        # 残差连接
        return h + self.residual_conv(x)

class DownBlock(nn.Module):
    """下采样块"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: Optional[int] = None,
        topology_dim: Optional[int] = None,
        use_attention: bool = False,
        downsample: bool = True
    ):
        super().__init__()

        self.conv_block = ConvBlock(
            in_channels, out_channels, time_emb_dim, topology_dim, use_attention
        )

        if downsample:
            self.downsample = nn.Conv2d(out_channels, out_channels, 4, stride=2, padding=1)
        else:
            self.downsample = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        time_emb: Optional[torch.Tensor] = None,
        topology_features: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.conv_block(x, time_emb, topology_features)
        skip = h  # 保存跳跃连接
        h = self.downsample(h)
        return h, skip

class UpBlock(nn.Module):
    """上采样块"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        skip_channels: int,
        time_emb_dim: Optional[int] = None,
        topology_dim: Optional[int] = None,
        use_attention: bool = False,
        upsample: bool = True
    ):
        super().__init__()

        if upsample:
            self.upsample = nn.ConvTranspose2d(in_channels, in_channels, 4, stride=2, padding=1)
        else:
            self.upsample = nn.Identity()

        # 处理跳跃连接后的通道数
        self.conv_block = ConvBlock(
            in_channels + skip_channels, out_channels, time_emb_dim, topology_dim, use_attention
        )

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
        time_emb: Optional[torch.Tensor] = None,
        topology_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = self.upsample(x)

        # 确保尺寸匹配
        if x.shape[2:] != skip.shape[2:]:
            # 调整x的尺寸以匹配skip
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)

        x = torch.cat([x, skip], dim=1)
        x = self.conv_block(x, time_emb, topology_features)
        return x

class SelfAttention(nn.Module):
    """自注意力机制"""

    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.norm = nn.GroupNorm(8, channels)
        self.q = nn.Conv2d(channels, channels, 1)
        self.k = nn.Conv2d(channels, channels, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.proj_out = nn.Conv2d(channels, channels, 1)
        self.scale = channels ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        b, c, h_size, w_size = h.shape

        q = self.q(h)
        k = self.k(h)
        v = self.v(h)

        # Reshape for attention computation
        q = q.reshape(b, c, h_size * w_size).permute(0, 2, 1)  # b, hw, c
        k = k.reshape(b, c, h_size * w_size)  # b, c, hw
        v = v.reshape(b, c, h_size * w_size).permute(0, 2, 1)  # b, hw, c

        # Compute attention
        attn = torch.bmm(q, k) * self.scale
        attn = F.softmax(attn, dim=-1)

        # Apply attention to values
        out = torch.bmm(attn, v)
        out = out.permute(0, 2, 1).reshape(b, c, h_size, w_size)
        out = self.proj_out(out)

        return x + out

class TopologyGuidedUNet(nn.Module):
    """拓扑引导的U-Net"""

    def __init__(self, config):
        super().__init__()

        # 基础配置
        self.in_channels = config.model.in_channels  # 1 for grayscale
        self.out_channels = config.model.out_channels  # 1 for grayscale
        self.base_channels = config.model.base_channels
        self.channel_mult = config.model.channel_mult
        self.num_res_blocks = config.model.num_res_blocks
        self.attention_levels = config.model.attention_levels

        # 时间嵌入
        time_dim = self.base_channels * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(self.base_channels),
            nn.Linear(self.base_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim)
        )

        # 条件编码器（用于甲骨文图像）
        self.condition_encoder = nn.Sequential(
            nn.Conv2d(1, self.base_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(self.base_channels, self.base_channels, 3, padding=1),
            nn.SiLU()
        )

        # 拓扑特征维度
        topology_dim = config.model.topology_dim

        # 构建U-Net
        channels = [self.base_channels * mult for mult in self.channel_mult]

        # 输入卷积
        self.input_conv = nn.Conv2d(
            self.in_channels + self.base_channels,  # 输入 + 条件
            channels[0],
            3,
            padding=1
        )

        # 下采样路径
        self.down_blocks = nn.ModuleList()
        in_ch = channels[0]

        for level, ch in enumerate(channels):
            for _ in range(self.num_res_blocks):
                self.down_blocks.append(
                    DownBlock(
                        in_ch, ch,
                        time_emb_dim=time_dim,
                        topology_dim=topology_dim,
                        use_attention=(level in self.attention_levels),
                        downsample=False
                    )
                )
                in_ch = ch

            # 在每个级别结束时下采样（除了最后一级）
            if level < len(channels) - 1:
                self.down_blocks.append(
                    DownBlock(
                        in_ch, in_ch,
                        time_emb_dim=time_dim,
                        topology_dim=topology_dim,
                        use_attention=False,
                        downsample=True
                    )
                )

        # 中间块
        self.middle_block = nn.ModuleList([
            ConvBlock(in_ch, in_ch, time_dim, topology_dim, use_attention=True),
            ConvBlock(in_ch, in_ch, time_dim, topology_dim, use_attention=False)
        ])

        # 上采样路径
        self.up_blocks = nn.ModuleList()

        for level in reversed(range(len(channels))):
            ch = channels[level]

            # 在每个级别开始时上采样（除了第一级）
            if level < len(channels) - 1:
                self.up_blocks.append(
                    UpBlock(
                        in_ch, ch,
                        skip_channels=ch,  # 来自对应下采样层的跳跃连接
                        time_emb_dim=time_dim,
                        topology_dim=topology_dim,
                        use_attention=False,
                        upsample=True
                    )
                )
                in_ch = ch

            for _ in range(self.num_res_blocks):
                self.up_blocks.append(
                    UpBlock(
                        in_ch, ch,
                        skip_channels=ch,  # 跳跃连接
                        time_emb_dim=time_dim,
                        topology_dim=topology_dim,
                        use_attention=(level in self.attention_levels),
                        upsample=False
                    )
                )
                in_ch = ch

        # 输出卷积
        self.output_conv = nn.Sequential(
            nn.GroupNorm(8, channels[0]),
            nn.SiLU(),
            nn.Conv2d(channels[0], self.out_channels, 3, padding=1)
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor,
        topology_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: 噪声图像 [B, 1, H, W]
            t: 时间步 [B]
            condition: 甲骨文图像 [B, 1, H, W]
            topology_features: 拓扑特征 [B, topology_dim]
        """
        # 时间嵌入
        t_emb = self.time_mlp(t)

        # 条件编码
        cond_emb = self.condition_encoder(condition)

        # 拼接输入和条件
        x = torch.cat([x, cond_emb], dim=1)
        x = self.input_conv(x)

        # 下采样路径（保存跳跃连接）
        skip_connections = []

        for block in self.down_blocks:
            if isinstance(block, DownBlock):
                x, skip = block(x, t_emb, topology_features)
                skip_connections.append(skip)
            else:
                x = block(x, t_emb, topology_features)

        # 中间块
        for block in self.middle_block:
            x = block(x, t_emb, topology_features)

        # 上采样路径（使用跳跃连接）
        skip_connections = skip_connections[::-1]  # 反转列表
        skip_idx = 0

        for block in self.up_blocks:
            if isinstance(block, UpBlock) and skip_idx < len(skip_connections):
                x = block(x, skip_connections[skip_idx], t_emb, topology_features)
                skip_idx += 1
            else:
                # 如果没有跳跃连接，创建一个零张量
                dummy_skip = torch.zeros_like(x)
                x = block(x, dummy_skip, t_emb, topology_features)

        # 输出
        x = self.output_conv(x)
        return x


class SimpleUNet(nn.Module):
    """简化版U-Net（用于调试）"""

    def __init__(self, config):
        super().__init__()

        # 基础配置
        self.base_channels = config.model.base_channels
        time_dim = self.base_channels * 4

        # 时间嵌入
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(self.base_channels),
            nn.Linear(self.base_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim)
        )

        # 条件编码器
        self.condition_encoder = nn.Sequential(
            nn.Conv2d(1, self.base_channels, 3, padding=1),
            nn.SiLU()
        )

        # 简单的编码器-解码器结构
        c = self.base_channels

        # 编码器
        self.enc1 = ConvBlock(1 + c, c * 2, time_dim)
        self.enc2 = ConvBlock(c * 2, c * 4, time_dim)
        self.enc3 = ConvBlock(c * 4, c * 8, time_dim)

        self.down1 = nn.MaxPool2d(2)
        self.down2 = nn.MaxPool2d(2)

        # 中间层
        self.middle = ConvBlock(c * 8, c * 8, time_dim)

        # 解码器
        self.up1 = nn.ConvTranspose2d(c * 8, c * 8, 2, stride=2)
        self.dec1 = ConvBlock(c * 8 + c * 4, c * 4, time_dim)

        self.up2 = nn.ConvTranspose2d(c * 4, c * 4, 2, stride=2)
        self.dec2 = ConvBlock(c * 4 + c * 2, c * 2, time_dim)

        # 输出
        self.output_conv = nn.Conv2d(c * 2, 1, 1)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor,
        topology_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # 时间嵌入
        t_emb = self.time_mlp(t)

        # 条件编码
        cond_emb = self.condition_encoder(condition)

        # 编码器
        x1 = self.enc1(torch.cat([x, cond_emb], dim=1), t_emb)
        x2 = self.enc2(self.down1(x1), t_emb)
        x3 = self.enc3(self.down2(x2), t_emb)

        # 中间层
        m = self.middle(x3, t_emb)

        # 解码器
        d1 = self.dec1(torch.cat([self.up1(m), x2], dim=1), t_emb)
        d2 = self.dec2(torch.cat([self.up2(d1), x1], dim=1), t_emb)

        # 输出
        return self.output_conv(d2)