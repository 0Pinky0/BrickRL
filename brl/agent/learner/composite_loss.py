"""
CompositeLoss: 可组合的损失函数

支持将多个 LossModule 组合在一起，实现损失函数的复用和灵活配置。

设计理念：
1. 原子化 Loss：每个 LossModule 负责一个独立的损失计算
2. 组合模式：CompositeLoss 将多个原子 Loss 加权组合
3. 预设模板：为常用算法提供预配置的 Loss 组合
"""

import torch
from tensordict import TensorDict
from torch import nn

from brl.agent import BRLAgent
from .objective_base import LossModule


class CompositeLoss(LossModule):
    """
    组合多个 LossModule 的容器
    
    支持：
    - 加权组合多个损失
    - 自动聚合各子损失的输出指标
    - 动态启用/禁用子损失
    
    Examples:
        # 基本用法：加权组合
        loss = CompositeLoss(
            agent,
            losses={
                'policy': (PolicyLoss(agent), 1.0),
                'value': (ValueLoss(agent), 0.5),
                'entropy': (EntropyLoss(agent), 0.01),
            }
        )
        
        # 使用 add_loss 动态添加
        loss = CompositeLoss(agent)
        loss.add_loss('policy', PolicyLoss(agent), weight=1.0)
        loss.add_loss('value', ValueLoss(agent), weight=0.5)
    """
    
    def __init__(
            self,
            agent: BRLAgent,
            losses: dict[str, tuple[LossModule, float]] | None = None,
            reduction: str = 'sum',
    ):
        """
        Args:
            agent: 关联的 Agent
            losses: 损失字典，格式为 {name: (loss_module, weight)}
            reduction: 聚合方式，'sum' 或 'mean'
        """
        super().__init__(agent)
        self._losses = nn.ModuleDict()
        self._weights: dict[str, float] = {}
        self._enabled: dict[str, bool] = {}
        self.reduction = reduction
        
        if losses is not None:
            for name, (loss_module, weight) in losses.items():
                self.add_loss(name, loss_module, weight)
    
    def add_loss(
            self, 
            name: str, 
            loss_module: LossModule, 
            weight: float = 1.0,
            enabled: bool = True,
    ) -> 'CompositeLoss':
        """
        添加一个子损失
        
        Args:
            name: 损失名称（用于输出键前缀）
            loss_module: 损失模块
            weight: 权重系数
            enabled: 是否启用
            
        Returns:
            self，支持链式调用
        """
        self._losses[name] = loss_module
        self._weights[name] = weight
        self._enabled[name] = enabled
        return self
    
    def set_weight(self, name: str, weight: float) -> None:
        """动态调整某个损失的权重"""
        if name not in self._weights:
            raise KeyError(f"Loss '{name}' not found")
        self._weights[name] = weight
    
    def enable(self, name: str) -> None:
        """启用某个损失"""
        if name not in self._enabled:
            raise KeyError(f"Loss '{name}' not found")
        self._enabled[name] = True
    
    def disable(self, name: str) -> None:
        """禁用某个损失"""
        if name not in self._enabled:
            raise KeyError(f"Loss '{name}' not found")
        self._enabled[name] = False
    
    def forward(self, batch: TensorDict) -> dict[str, torch.Tensor]:
        """
        计算组合损失
        
        Returns:
            包含以下键的字典：
            - 'loss': 加权总损失
            - '{name}_loss': 各子损失的原始值
            - '{name}_{key}': 各子损失输出的其他指标
        """
        total_loss = torch.tensor(0.0, device=batch.device)
        outputs: dict[str, torch.Tensor] = {}
        active_count = 0
        
        for name, loss_module in self._losses.items():
            if not self._enabled.get(name, True):
                continue
            
            # 计算子损失
            loss_output = loss_module(batch)
            weight = self._weights.get(name, 1.0)
            
            # 提取主损失
            if isinstance(loss_output, dict):
                sub_loss = loss_output.get('loss', torch.tensor(0.0))
                # 记录所有输出，添加前缀
                for key, value in loss_output.items():
                    if key == 'loss':
                        outputs[f'{name}_loss'] = value
                    else:
                        outputs[f'{name}_{key}'] = value
            else:
                sub_loss = loss_output
                outputs[f'{name}_loss'] = sub_loss
            
            total_loss = total_loss + weight * sub_loss
            active_count += 1
        
        # 聚合
        if self.reduction == 'mean' and active_count > 0:
            total_loss = total_loss / active_count
        
        outputs['loss'] = total_loss
        return outputs
    
    def __repr__(self) -> str:
        lines = [f'{self.__class__.__name__}(']
        for name, loss_module in self._losses.items():
            weight = self._weights.get(name, 1.0)
            enabled = '✓' if self._enabled.get(name, True) else '✗'
            lines.append(f'  [{enabled}] {name} (weight={weight}): {loss_module.__class__.__name__}')
        lines.append(')')
        return '\n'.join(lines)


# ============ 原子化 Loss 组件 ============

class PolicyGradientLoss(LossModule):
    """
    基础策略梯度损失
    
    计算: -E[log π(a|s) * advantage]
    
    可被 A2C/PPO 等算法复用。
    """
    
    def __init__(
            self,
            agent: BRLAgent,
            advantage_key: str = 'advantage',
            normalize_advantage: bool = True,
    ):
        super().__init__(agent)
        self.advantage_key = advantage_key
        self.normalize_advantage = normalize_advantage
    
    def forward(self, batch: TensorDict) -> dict[str, torch.Tensor]:
        """
        期望 batch 包含:
        - 'log_prob': 当前策略下动作的对数概率
        - advantage_key: 优势估计值
        - 'valid' (可选): 有效步的掩码
        """
        log_prob = batch.get('log_prob')
        advantage = batch.get(self.advantage_key)
        valid = batch.get('valid', torch.ones_like(advantage))
        
        if self.normalize_advantage:
            adv_mean = (advantage * valid).sum() / valid.sum().clamp(min=1)
            adv_std = ((advantage - adv_mean).pow(2) * valid).sum() / valid.sum().clamp(min=1)
            advantage = (advantage - adv_mean) / (adv_std.sqrt() + 1e-8)
        
        # 策略梯度损失
        pg_loss = -log_prob * advantage.detach()
        masked_loss = (pg_loss * valid).sum() / valid.sum().clamp(min=1)
        
        return {
            'loss': masked_loss,
            'advantage_mean': (advantage * valid).sum() / valid.sum().clamp(min=1),
        }


class ClippedPolicyLoss(LossModule):
    """
    PPO 风格的裁剪策略损失
    
    计算: -E[min(r*A, clip(r, 1-ε, 1+ε)*A)]
    其中 r = π(a|s) / π_old(a|s)
    """
    
    def __init__(
            self,
            agent: BRLAgent,
            clip_ratio: float = 0.2,
            advantage_key: str = 'advantage',
            normalize_advantage: bool = True,
    ):
        super().__init__(agent)
        self.clip_ratio = clip_ratio
        self.advantage_key = advantage_key
        self.normalize_advantage = normalize_advantage
    
    def forward(self, batch: TensorDict) -> dict[str, torch.Tensor]:
        """
        期望 batch 包含:
        - 'new_log_prob': 当前策略下动作的对数概率
        - 'old_log_prob': 旧策略下动作的对数概率
        - advantage_key: 优势估计值
        - 'valid' (可选): 有效步的掩码
        """
        new_log_prob = batch.get('new_log_prob')
        old_log_prob = batch.get('old_log_prob')
        advantage = batch.get(self.advantage_key)
        valid = batch.get('valid', torch.ones_like(advantage))
        
        if self.normalize_advantage:
            valid_sum = valid.sum().clamp(min=1)
            adv_mean = (advantage * valid).sum() / valid_sum
            adv_var = ((advantage - adv_mean).pow(2) * valid).sum() / valid_sum
            advantage = (advantage - adv_mean) / (adv_var.sqrt() + 1e-8)
        
        # 重要性采样比率
        ratio = torch.exp(new_log_prob - old_log_prob)
        clipped_ratio = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio)
        
        # PPO 裁剪目标
        surr1 = ratio * advantage.detach()
        surr2 = clipped_ratio * advantage.detach()
        policy_loss = -torch.minimum(surr1, surr2)
        
        valid_sum = valid.sum().clamp(min=1)
        masked_loss = (policy_loss * valid).sum() / valid_sum
        
        # 统计信息
        with torch.no_grad():
            clip_frac = ((ratio - clipped_ratio).abs() > 1e-6).float()
            clip_frac = (clip_frac * valid).sum() / valid_sum
            approx_kl = ((ratio - 1) - (new_log_prob - old_log_prob)).pow(2).mean() * 0.5
        
        return {
            'loss': masked_loss,
            'clip_fraction': clip_frac,
            'approx_kl': approx_kl,
            'ratio_mean': (ratio * valid).sum() / valid_sum,
        }


class ValueLoss(LossModule):
    """
    价值函数损失
    
    支持三种损失类型：
    - 'mse': 均方误差损失（默认）
    - 'huber': Huber 损失（对异常值更鲁棒）
    - 'hl_gauss': HL-Gauss 值分布损失（用于分布式价值学习）
    
    使用 hl_gauss 时，需要模型输出 value_logits 而非标量 value。
    可配合 DistributionalValueHead 使用。
    
    Example:
        # 标量价值损失（默认）
        loss = ValueLoss(agent, loss_type='mse')
        
        # 分布式价值损失
        loss = ValueLoss(
            agent, 
            loss_type='hl_gauss',
            num_bins=51,
            min_value=-10.0,
            max_value=10.0,
        )
    """
    
    def __init__(
            self,
            agent: BRLAgent,
            loss_type: str = 'mse',
            huber_delta: float = 1.0,
            value_key: str = 'value',
            target_key: str = 'value_target',
            # HL-Gauss 专用参数
            num_bins: int = 51,
            min_value: float = -10.0,
            max_value: float = 10.0,
            sigma: float = 0.75,
    ):
        super().__init__(agent)
        self.loss_type = loss_type
        self.huber_delta = huber_delta
        self.value_key = value_key
        self.target_key = target_key
        
        # HL-Gauss 损失模块（延迟初始化）
        self._hl_gauss = None
        if loss_type == 'hl_gauss':
            from .utils.hl_gauss import HLGaussLoss
            self._hl_gauss = HLGaussLoss(min_value, max_value, num_bins, sigma)
            self._value_logits_key = value_key + '_logits'
    
    def forward(self, batch: TensorDict) -> dict[str, torch.Tensor]:
        """
        期望 batch 包含:
        
        对于 mse/huber:
        - value_key: 预测的标量价值
        - target_key: 目标价值
        - 'valid' (可选): 有效步的掩码
        
        对于 hl_gauss:
        - value_key + '_logits': 预测的分布 logits [*, num_bins]
        - value_key: 预测的期望价值（用于统计）
        - target_key: 目标价值（标量）
        - 'valid' (可选): 有效步的掩码
        """
        target = batch.get(self.target_key)
        valid = batch.get('valid', torch.ones_like(target))
        valid_sum = valid.sum().clamp(min=1)
        
        if self.loss_type == 'hl_gauss':
            # 分布式损失
            logits = batch.get(self._value_logits_key)
            # HLGaussLoss 期望 target 有额外维度
            loss = self._hl_gauss(logits, target.unsqueeze(-1))
            # 获取期望值用于统计（如果有的话）
            value = batch.get(self.value_key, None)
        else:
            # 标量损失
            value = batch.get(self.value_key)
            if self.loss_type == 'mse':
                loss = (value - target).pow(2)
            elif self.loss_type == 'huber':
                loss = torch.nn.functional.huber_loss(
                    value, target, reduction='none', delta=self.huber_delta
                )
            else:
                raise ValueError(f"Unknown loss_type: {self.loss_type}")
        
        masked_loss = (loss * valid).sum() / valid_sum
        
        # 统计信息
        with torch.no_grad():
            if value is not None:
                value_mean = (value * valid).sum() / valid_sum
                explained_var = 1 - (target - value).var() / (target.var() + 1e-8)
            else:
                value_mean = torch.tensor(0.0)
                explained_var = torch.tensor(0.0)
        
        return {
            'loss': masked_loss,
            'value_mean': value_mean,
            'explained_variance': explained_var,
        }


class EntropyLoss(LossModule):
    """
    熵正则化损失
    
    鼓励策略探索：-E[H(π)]（最小化负熵 = 最大化熵）
    """
    
    def __init__(
            self,
            agent: BRLAgent,
            entropy_key: str = 'entropy',
    ):
        super().__init__(agent)
        self.entropy_key = entropy_key
    
    def forward(self, batch: TensorDict) -> dict[str, torch.Tensor]:
        """
        期望 batch 包含:
        - entropy_key: 策略熵
        - 'valid' (可选): 有效步的掩码
        """
        entropy = batch.get(self.entropy_key)
        valid = batch.get('valid', torch.ones_like(entropy))
        
        valid_sum = valid.sum().clamp(min=1)
        mean_entropy = (entropy * valid).sum() / valid_sum
        
        # 负熵作为损失（最小化 = 最大化熵）
        return {
            'loss': -mean_entropy,
            'entropy': mean_entropy,
        }


# ============ 预设组合 ============

def make_ppo_loss(
        agent: BRLAgent,
        clip_ratio: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        normalize_advantage: bool = True,
        # 分布式价值学习选项
        distributional_value: bool = False,
        value_num_bins: int = 51,
        value_min: float = -10.0,
        value_max: float = 10.0,
        value_sigma: float = 0.75,
) -> CompositeLoss:
    """
    创建 PPO 算法的标准损失组合
    
    Args:
        agent: Agent 实例
        clip_ratio: PPO 裁剪比率
        value_coef: 价值损失系数
        entropy_coef: 熵正则化系数
        normalize_advantage: 是否标准化优势
        distributional_value: 是否使用 HL-Gauss 分布式价值损失
        value_num_bins: 分布的 bin 数量（仅 distributional_value=True 时生效）
        value_min: 价值范围下界（仅 distributional_value=True 时生效）
        value_max: 价值范围上界（仅 distributional_value=True 时生效）
        value_sigma: HL-Gauss sigma 参数（仅 distributional_value=True 时生效）
    
    Returns:
        配置好的 CompositeLoss 实例
        
    Example:
        # 标准 PPO 损失
        loss = make_ppo_loss(agent)
        
        # 使用分布式价值学习
        loss = make_ppo_loss(
            agent,
            distributional_value=True,
            value_num_bins=51,
            value_min=-10.0,
            value_max=10.0,
        )
    """
    # 根据配置选择价值损失类型
    if distributional_value:
        value_loss = ValueLoss(
            agent,
            loss_type='hl_gauss',
            num_bins=value_num_bins,
            min_value=value_min,
            max_value=value_max,
            sigma=value_sigma,
        )
    else:
        value_loss = ValueLoss(agent, loss_type='mse')
    
    return CompositeLoss(
        agent,
        losses={
            'policy': (ClippedPolicyLoss(
                agent, 
                clip_ratio=clip_ratio,
                normalize_advantage=normalize_advantage,
            ), 1.0),
            'value': (value_loss, value_coef),
            'entropy': (EntropyLoss(agent), entropy_coef),
        }
    )


def make_a2c_loss(
        agent: BRLAgent,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        normalize_advantage: bool = True,
        # 分布式价值学习选项
        distributional_value: bool = False,
        value_num_bins: int = 51,
        value_min: float = -10.0,
        value_max: float = 10.0,
        value_sigma: float = 0.75,
) -> CompositeLoss:
    """
    创建 A2C 算法的标准损失组合
    
    Args:
        agent: Agent 实例
        value_coef: 价值损失系数
        entropy_coef: 熵正则化系数
        normalize_advantage: 是否标准化优势
        distributional_value: 是否使用 HL-Gauss 分布式价值损失
        value_num_bins: 分布的 bin 数量
        value_min: 价值范围下界
        value_max: 价值范围上界
        value_sigma: HL-Gauss sigma 参数
    """
    # 根据配置选择价值损失类型
    if distributional_value:
        value_loss = ValueLoss(
            agent,
            loss_type='hl_gauss',
            num_bins=value_num_bins,
            min_value=value_min,
            max_value=value_max,
            sigma=value_sigma,
        )
    else:
        value_loss = ValueLoss(agent, loss_type='mse')
    
    return CompositeLoss(
        agent,
        losses={
            'policy': (PolicyGradientLoss(
                agent,
                normalize_advantage=normalize_advantage,
            ), 1.0),
            'value': (value_loss, value_coef),
            'entropy': (EntropyLoss(agent), entropy_coef),
        }
    )

