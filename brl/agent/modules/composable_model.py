"""
ComposableModel: 可组合的模型架构

支持三种使用方式：
1. 高级 API: ComposableModel.from_env(env) - 根据环境自动配置
2. 中级 API: ComposableModel(encoder=..., torso=..., heads=...) - 模块化组合
3. 低级 API: 直接使用自定义 nn.Module

架构: Encoder → Torso (可选) → Heads
- Encoder: 将不同模态输入编码为统一的 embedding
- Torso: 可选的中间处理层（如 RNN/Transformer）
- Heads: 将 embedding 映射到目标空间（policy/value/q-value）
"""

from typing import Protocol, runtime_checkable
import torch
from torch import nn


@runtime_checkable
class EncoderProtocol(Protocol):
    """Encoder 协议：将观测编码为 embedding"""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入张量，形状取决于模态 (batch, ..., input_dim)
        Returns:
            embedding: 形状 (batch, ..., embed_dim)
        """
        ...


@runtime_checkable
class TorsoProtocol(Protocol):
    """Torso 协议：处理序列/时间信息（可选）"""
    def forward(self, x: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            x: embedding 输入
            state: 可选的隐状态（用于 RNN）
        Returns:
            output: 处理后的 embedding
            new_state: 更新后的隐状态（无状态模块返回 None）
        """
        ...


@runtime_checkable
class HeadProtocol(Protocol):
    """Head 协议：将 embedding 映射到目标空间"""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ...


class ComposableModel(nn.Module):
    """
    可组合的神经网络模型
    
    支持灵活的 Encoder-Torso-Heads 架构组合。
    
    Examples:
        # 1. 简单 MLP 策略网络
        model = ComposableModel(
            encoder=MLPBlock(obs_dim, 128),
            heads={'policy': DiscretePolicyHead(128, action_dim)}
        )
        
        # 2. Actor-Critic 共享编码器
        model = ComposableModel(
            encoder=SimbaEncoder(obs_dim, 128, block_num=2),
            heads={
                'policy': DiscretePolicyHead(128, action_dim),
                'value': nn.Linear(128, 1)
            }
        )
        
        # 3. 带 RNN 的序列模型
        model = ComposableModel(
            encoder=MLPBlock(obs_dim, 128),
            torso=LSTMTorso(128, 128),
            heads={'policy': DiscretePolicyHead(128, action_dim)}
        )
    """

    def __init__(
            self,
            encoder: nn.Module,
            heads: dict[str, nn.Module] | nn.Module,
            torso: nn.Module | None = None,
    ):
        """
        Args:
            encoder: 编码器模块，将输入转为 embedding
            heads: 输出头字典，或单个输出头
                   - 如果是字典，forward 返回 dict[str, Tensor]
                   - 如果是单个模块，forward 直接返回 Tensor
            torso: 可选的中间处理模块（如 RNN）
        """
        super().__init__()
        self.encoder = encoder
        self.torso = torso
        
        # 处理 heads：支持单个模块或字典
        if isinstance(heads, dict):
            self.heads = nn.ModuleDict(heads)
            self._single_head = False
        else:
            self.heads = heads
            self._single_head = True

    def forward(
            self, 
            x: torch.Tensor, 
            state: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor] | torch.Tensor | tuple:
        """
        前向传播
        
        Args:
            x: 输入张量
            state: 可选的 RNN 隐状态
            
        Returns:
            - 如果 heads 是字典：返回 dict[str, Tensor]
            - 如果 heads 是单个模块：返回 Tensor
            - 如果有 torso 且需要状态：额外返回新状态
        """
        # 1. Encoder
        embed = self.encoder(x)
        
        # 2. Torso (可选)
        new_state = None
        if self.torso is not None:
            result = self.torso(embed, state)
            if isinstance(result, tuple):
                embed, new_state = result
            else:
                embed = result
        
        # 3. Heads
        if self._single_head:
            output = self.heads(embed)
        else:
            output = {name: head(embed) for name, head in self.heads.items()}
        
        # 返回值处理
        if new_state is not None:
            return output, new_state
        return output

    def get_head(self, name: str) -> nn.Module:
        """获取指定名称的 head"""
        if self._single_head:
            raise ValueError("Single head model does not support get_head()")
        return self.heads[name]

    @property
    def head_names(self) -> list[str]:
        """获取所有 head 名称"""
        if self._single_head:
            return []
        return list(self.heads.keys())


class ActorCriticModel(ComposableModel):
    """
    Actor-Critic 模型的便捷封装
    
    固定输出 (logits, value) 元组格式，兼容 PPO/A2C 等算法。
    
    Example:
        model = ActorCriticModel(
            encoder=SimbaEncoder(obs_dim, 128, 2),
            policy_head=DiscretePolicyHead(128, action_dim),
            value_head=nn.Linear(128, 1),
        )
        logits, value = model(obs)
    """
    
    def __init__(
            self,
            encoder: nn.Module,
            policy_head: nn.Module,
            value_head: nn.Module,
            torso: nn.Module | None = None,
    ):
        super().__init__(
            encoder=encoder,
            torso=torso,
            heads={
                'policy': policy_head,
                'value': value_head,
            }
        )
    
    def forward(
            self, 
            x: torch.Tensor, 
            state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            logits: 策略 logits
            value: 状态价值 (squeeze 后)
            [new_state]: 如果有 torso，额外返回新状态
        """
        result = super().forward(x, state)
        
        if isinstance(result, tuple) and not isinstance(result[0], dict):
            # 有状态返回：(output_dict, new_state)
            output, new_state = result
            logits = output['policy']
            value = output['value'].squeeze(-1)
            return logits, value, new_state
        elif isinstance(result, dict):
            # 无状态返回：output_dict
            logits = result['policy']
            value = result['value'].squeeze(-1)
            return logits, value
        else:
            return result


class QValueModel(ComposableModel):
    """
    Q-Value 模型的便捷封装
    
    固定输出 Q 值张量，兼容 DQN 系列算法。
    
    Example:
        model = QValueModel(
            encoder=SimbaEncoder(obs_dim, 128, 2),
            q_head=QHead(128, action_dim, dueling=True),
        )
        q_values = model(obs)
    """
    
    def __init__(
            self,
            encoder: nn.Module,
            q_head: nn.Module,
            torso: nn.Module | None = None,
    ):
        super().__init__(
            encoder=encoder,
            torso=torso,
            heads=q_head,  # 单个 head
        )
    
    def forward(
            self, 
            x: torch.Tensor, 
            state: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            q_values: Q 值张量
            [new_state]: 如果有 torso，额外返回新状态
        """
        return super().forward(x, state)

