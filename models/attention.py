"""注意力模块"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


class SelfAttention(nn.Module):
    """自注意力模块"""

    def __init__(
            self,
            channels: int,
            num_heads: int = 4,
            num_groups: int = 8,
            dropout: float = 0.0
    ):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.norm = nn.GroupNorm(num_groups, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj_out = nn.Conv2d(channels, channels, 1)
        self.dropout = nn.Dropout(dropout)

        self.scale = self.head_dim ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        h = self.norm(x)
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=1)

        # 重塑为多头格式
        q = q.view(B, self.num_heads, self.head_dim, H * W)
        k = k.view(B, self.num_heads, self.head_dim, H * W)
        v = v.view(B, self.num_heads, self.head_dim, H * W)

        # 转置以进行注意力计算
        q = q.transpose(-1, -2)  # (B, heads, HW, head_dim)
        k = k.transpose(-1, -2)
        v = v.transpose(-1, -2)

        # 计算注意力
        attn = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # 应用注意力
        out = torch.matmul(attn, v)  # (B, heads, HW, head_dim)
        out = out.transpose(-1, -2).contiguous()  # (B, heads, head_dim, HW)
        out = out.view(B, C, H, W)

        out = self.proj_out(out)

        return x + out


class CrossAttention(nn.Module):
    """交叉注意力模块"""

    def __init__(
            self,
            channels: int,
            context_dim: int,
            num_heads: int = 4,
            num_groups: int = 8,
            dropout: float = 0.0
    ):
        super().__init__()
        self.channels = channels
        self.context_dim = context_dim
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.norm = nn.GroupNorm(num_groups, channels)
        self.q = nn.Conv2d(channels, channels, 1)
        self.kv = nn.Linear(context_dim, channels * 2)
        self.proj_out = nn.Conv2d(channels, channels, 1)
        self.dropout = nn.Dropout(dropout)

        self.scale = self.head_dim ** -0.5

    def forward(
            self,
            x: torch.Tensor,
            context: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) 特征图
            context: (B, context_dim) 上下文向量
        """
        B, C, H, W = x.shape

        h = self.norm(x)
        q = self.q(h)  # (B, C, H, W)

        # 获取键值
        kv = self.kv(context)  # (B, C*2)
        k, v = kv.chunk(2, dim=1)

        # 重塑为多头格式
        q = q.view(B, self.num_heads, self.head_dim, H * W)
        k = k.view(B, self.num_heads, self.head_dim, 1)
        v = v.view(B, self.num_heads, self.head_dim, 1)

        # 转置以进行注意力计算
        q = q.transpose(-1, -2)  # (B, heads, HW, head_dim)
        k = k.transpose(-1, -2)  # (B, heads, 1, head_dim)
        v = v.transpose(-1, -2)  # (B, heads, 1, head_dim)

        # 计算注意力
        attn = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # (B, heads, HW, 1)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # 应用注意力
        out = torch.matmul(attn, v)  # (B, heads, HW, head_dim)
        out = out.transpose(-1, -2).contiguous()  # (B, heads, head_dim, HW)
        out = out.view(B, C, H, W)

        out = self.proj_out(out)

        return x + out


class AttentionBlock(nn.Module):
    """组合注意力块"""

    def __init__(
            self,
            channels: int,
            num_heads: int = 4,
            num_groups: int = 8,
            dropout: float = 0.0,
            use_cross_attention: bool = False,
            context_dim: Optional[int] = None
    ):
        super().__init__()

        self.self_attention = SelfAttention(
            channels, num_heads, num_groups, dropout
        )

        self.use_cross_attention = use_cross_attention
        if use_cross_attention and context_dim is not None:
            self.cross_attention = CrossAttention(
                channels, context_dim, num_heads, num_groups, dropout
            )

    def forward(
            self,
            x: torch.Tensor,
            context: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = self.self_attention(x)

        if self.use_cross_attention and context is not None:
            x = self.cross_attention(x, context)

        return x