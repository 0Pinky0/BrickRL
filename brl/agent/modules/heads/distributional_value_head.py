"""
分布式价值头 (Distributional Value Heads)

支持值分布强化学习，将价值建模为分布而非标量。
主要用于 HL-Gauss 等值分布方法。

参考: https://arxiv.org/abs/2403.03950
"""

import torch
import torch.nn.functional as F
from torch import nn, Tensor


class DistributionalValueHead(nn.Module):
    """
    HL-Gauss 风格的分布式价值头
    
    将价值建模为离散分布，训练时输出 logits，推理时返回期望值。
    
    与标量 ValueHead 的接口兼容：
    - forward() 返回标量价值（推理用）
    - forward_dist() 返回 logits（训练用）
    
    Example:
        head = DistributionalValueHead(128, num_bins=51, min_value=-10, max_value=10)
        
        # 推理时：直接获取标量价值
        value = head(embed)  # shape: [B, ...]
        
        # 训练时：获取 logits 用于计算分布损失
        logits = head.forward_dist(embed)  # shape: [B, ..., num_bins]
    """
    
    def __init__(
            self,
            embed_dim: int,
            num_bins: int = 51,
            min_value: float = -10.0,
            max_value: float = 10.0,
    ):
        """
        Args:
            embed_dim: 输入 embedding 维度
            num_bins: 分布的 bin 数量
            min_value: 价值范围下界
            max_value: 价值范围上界
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.num_bins = num_bins
        self.min_value = min_value
        self.max_value = max_value
        
        self.proj = nn.Linear(embed_dim, num_bins)
        
        # 预计算 bin 中心点（用于从分布恢复期望值）
        support = torch.linspace(min_value, max_value, num_bins + 1)
        bin_centers = (support[:-1] + support[1:]) / 2
        self.register_buffer('bin_centers', bin_centers)
    
    def forward(self, embed: Tensor) -> Tensor:
        """
        前向传播，返回期望价值（标量）
        
        Args:
            embed: 输入 embedding [*, embed_dim]
            
        Returns:
            value: 期望价值 [*]
        """
        logits = self.proj(embed)
        return self.logits_to_value(logits)
    
    def forward_dist(self, embed: Tensor) -> Tensor:
        """
        前向传播，返回分布 logits（用于训练）
        
        Args:
            embed: 输入 embedding [*, embed_dim]
            
        Returns:
            logits: 分布 logits [*, num_bins]
        """
        return self.proj(embed)
    
    def logits_to_value(self, logits: Tensor) -> Tensor:
        """
        从 logits 计算期望价值
        
        Args:
            logits: 分布 logits [*, num_bins]
            
        Returns:
            value: 期望价值 [*]
        """
        probs = F.softmax(logits, dim=-1)
        return (probs * self.bin_centers).sum(dim=-1)
    
    def extra_repr(self) -> str:
        return (f'embed_dim={self.embed_dim}, num_bins={self.num_bins}, '
                f'range=[{self.min_value}, {self.max_value}]')


class ScalarValueHead(nn.Module):
    """
    标量价值头（基准实现）
    
    与 DistributionalValueHead 接口兼容。
    """
    
    def __init__(self, embed_dim: int):
        super().__init__()
        self.proj = nn.Linear(embed_dim, 1)
    
    def forward(self, embed: Tensor) -> Tensor:
        """返回标量价值 [*]"""
        return self.proj(embed).squeeze(-1)
    
    def forward_dist(self, embed: Tensor) -> Tensor:
        """标量头没有分布，返回 None 或抛出异常"""
        raise NotImplementedError(
            "ScalarValueHead does not support distributional output. "
            "Use DistributionalValueHead instead."
        )

