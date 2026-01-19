import torch
import torch.nn.functional as F
from tensordict import TensorDict
from torch import nn
from torch.distributions import Categorical

from ...agent.agent_base import BRLAgent
from ...agent.modules.heads import QHead
from ...agent.modules.multiagent.mixer import QMixer
from ...agent.modules.templates import SimbaEncoder
from ...agent.utils import value_transform, value_inv_transform, masked_reduce, lambda_returns, q_at_actions


class QMixModel(nn.Module):
    def __init__(
            self,
            input_dim: int,
            state_dim: int,
            action_dim: int,
            n_agents: int,
            hidden_dim: int = 128,
            mixing_hidden_dim: int = 32,
            hypernet_hidden_dim: int = 64,
            dueling: bool = True,
    ):
        super().__init__()
        self.qnet_encoder = SimbaEncoder(
            input_dim, hidden_dim, 2, tail_layer_norm=True
        )
        self.qnet_rnn = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.qnet_rnn_norm = nn.LayerNorm(hidden_dim)
        self.qnet_head = QHead(hidden_dim, action_dim, dueling)
        self.mixer = QMixer(
            n_agents=n_agents,
            state_shape=state_dim,
            mixing_embed_dim=mixing_hidden_dim,
        )

    def forward_policy(
            self,
            obs: torch.Tensor,
            avail_actions: torch.Tensor,
            qnet_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        qnet_embeds = self.qnet_encoder(obs)
        qnet_rnn_embeds, qnet_state = self.qnet_rnn(qnet_embeds.unsqueeze(1), qnet_state.unsqueeze(0))
        qnet_rnn_embeds = self.qnet_rnn_norm(qnet_rnn_embeds.squeeze(1))
        q_values = self.qnet_head(qnet_rnn_embeds)
        q_values -= (1.0 - avail_actions.float()) * 1e8
        return q_values, qnet_state.squeeze(0)

    def forward(
            self,
            obs: torch.Tensor,
            avail_actions: torch.Tensor,
            qnet_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        qnet_embeds = self.qnet_encoder(obs)
        qnet_rnn_embeds, qnet_state = self.qnet_rnn(qnet_embeds, qnet_state)
        qnet_rnn_embeds = self.qnet_rnn_norm(qnet_rnn_embeds)
        q_values = self.qnet_head(qnet_rnn_embeds)
        q_values -= (1.0 - avail_actions.float()) * 1e8
        return q_values, qnet_state

    def mix(self, agent_qs: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        return self.mixer(agent_qs, states)


class QMixAgent(BRLAgent):

    def __init__(
            self,
            input_dim: int,
            state_dim: int,
            action_dim: int,
            n_agents: int,
            burn_in_length: int,
            worker_num: int,
            hidden_dim: int = 128,
            mixing_hidden_dim: int = 32,
            hypernet_hidden_dim: int = 64,
            dueling: bool = True,
            gamma: float = 0.99,
            lambda_: float = 0.8,
            use_target_network: bool = False,
            use_value_transform: bool = True,
            target_epsilon: float = 0.01,
    ):
        model = QMixModel(
            input_dim=input_dim,
            state_dim=state_dim,
            action_dim=action_dim,
            n_agents=n_agents,
            hidden_dim=hidden_dim,
            mixing_hidden_dim=mixing_hidden_dim,
            hypernet_hidden_dim=hypernet_hidden_dim,
            dueling=dueling,
        )
        self.n_agents = n_agents
        self.rnn_state_dim = hidden_dim
        super().__init__(model)
        self.gamma = gamma
        self.lambda_ = lambda_
        self.use_target_network = use_target_network
        self.use_value_transform = use_value_transform
        self.target_epsilon = target_epsilon
        self.burn_in_length = burn_in_length
        self.worker_num = worker_num

    def get_epsilons(self, batch: TensorDict, eps: float = 0.4, alpha: float = 7.0) -> torch.Tensor:
        worker_ids = batch.get('worker_id')
        eps_tensor = torch.tensor(float(eps), device=worker_ids.device, dtype=torch.float32)
        if self.worker_num > 1:
            worker_scale = worker_ids.float() / (self.worker_num - 1) * alpha
            epsilons = eps_tensor ** (1 + worker_scale)
        else:
            epsilons = eps_tensor.expand_as(worker_ids)
        epsilons = torch.where(worker_ids < 0, 0.0, epsilons)
        return epsilons.unsqueeze(-1).unsqueeze(-1)

    def _q_values(self, batch: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        # [Batch, Agents, ...]
        B, A = batch['observation', 'obs'].shape[:2]
        obs = batch['observation', 'obs'].flatten(0, 1)
        avail_actions = batch['observation', 'avail_actions'].flatten(0, 1)
        qnet_state = batch['qnet_state'].flatten(0, 1)
        q_values, qnet_state = self.model.forward_policy(obs, avail_actions, qnet_state)
        return q_values.reshape(B, A, -1), qnet_state.reshape(B, A, -1)

    def _q_values_seq(self, batch: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, A = batch['observation', 'obs'].shape[:3]
        obs = batch['observation', 'obs'].transpose(1, 2).flatten(0, 1)
        avail_actions = batch['observation', 'avail_actions'].transpose(1, 2).flatten(0, 1)
        qnet_state = (
            batch['qnet_state']
            .transpose(1, 2)
            .flatten(0, 1)
            [:, :1]
            .transpose(0, 1)
            .contiguous()
        )
        q_values, qnet_state = self.model(obs, avail_actions, qnet_state)
        q_values = q_values.reshape(B, A, T, -1).transpose(1, 2)
        return q_values, qnet_state

    @staticmethod
    def get_dist_from_q_values(
            q_values: torch.Tensor,
            epsilons: torch.Tensor | float,
            avail_actions: torch.Tensor | None = None,
    ) -> torch.distributions.Distribution:
        """Epsilon Greedy with optional action mask."""
        num_actions = q_values.shape[-1]
        if avail_actions is None:
            masked_q = q_values
            random_probs = torch.full_like(q_values, 1.0 / num_actions)
        else:
            avail_actions = avail_actions.float()
            masked_q = q_values - (1.0 - avail_actions) * 1e8
            random_probs = avail_actions / avail_actions.sum(dim=-1, keepdim=True).clamp_min(1.0)

        greedy_actions = torch.argmax(masked_q, dim=-1, keepdim=True)
        if not torch.is_tensor(epsilons):
            eps_tensor = torch.tensor(float(epsilons), device=q_values.device, dtype=q_values.dtype)
        else:
            eps_tensor = epsilons.to(device=q_values.device, dtype=q_values.dtype)
        while eps_tensor.ndim < q_values.ndim - 1:
            eps_tensor = eps_tensor.unsqueeze(-1)
        if eps_tensor.ndim == q_values.ndim - 1:
            eps_tensor = eps_tensor.unsqueeze(-1)
        elif eps_tensor.ndim == q_values.ndim and eps_tensor.shape[-1] != 1:
            raise ValueError("epsilons last dim must be 1 for broadcasting")
        eps_tensor = eps_tensor.expand(*q_values.shape[:-1], 1)

        action_probs = eps_tensor * random_probs
        action_probs.scatter_(-1, greedy_actions, 1 - eps_tensor)
        action_probs = action_probs / action_probs.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return Categorical(probs=action_probs)

    def init_extras(self):
        return {
            'qnet_state': torch.zeros((self.n_agents, self.rnn_state_dim), dtype=torch.float32),
        }

    def forward_inference(self, batch: TensorDict, **kwargs):
        epsilons = self.get_epsilons(batch)
        q_values, qnet_state = self._q_values(batch)
        avail_actions = batch['observation', 'avail_actions']
        action_dist = self.get_dist_from_q_values(q_values, epsilons, avail_actions=avail_actions)
        actions = self.sample_actions_from_dist(batch, action_dist)
        return {
            'action': actions,
            'next': {
                'qnet_state': qnet_state,
            }
        }

    @torch.inference_mode()
    def burn_in(self, batch_burn_in: TensorDict) -> torch.Tensor:
        B, T, A = batch_burn_in['observation', 'obs'].shape[:3]
        obs = batch_burn_in['observation', 'obs'].transpose(1, 2).flatten(0, 1)
        avail_actions = batch_burn_in['observation', 'avail_actions'].transpose(1, 2).flatten(0, 1)
        qnet_state = (
            batch_burn_in['qnet_state']
            .transpose(1, 2)
            .flatten(0, 1)
            [:, :1]
            .transpose(0, 1)
            .contiguous()
        )
        _, qnet_state = self.model(obs, avail_actions, qnet_state)
        qnet_state = qnet_state.squeeze(0)
        agent_mask = batch_burn_in['observation', 'avail_agents'][:, -1:]
        valid_mask = batch_burn_in['valid'][:, -1:].unsqueeze(-1)
        burn_in_mask = agent_mask & valid_mask
        burn_in_mask = burn_in_mask.transpose(1, 2).flatten(0, 1)
        qnet_state = torch.where(
            burn_in_mask,
            qnet_state,
            torch.zeros_like(qnet_state),
        )
        return qnet_state.reshape(B, A, -1)

    def forward_train(self, batch: TensorDict, **kwargs):
        if self.burn_in_length > 0:
            batch_burn_in, batch = batch[:, :self.burn_in_length], batch[:, self.burn_in_length:]
            burn_in_state = self.burn_in(batch_burn_in)
            batch['qnet_state'][:, 0] = burn_in_state

        q_values, _ = self._q_values_seq(batch)
        curr_q_values, next_q_values = q_values[:, :-1], q_values[:, 1:].detach()

        actions = batch.get('action')[:, :-1]
        curr_states = batch['observation', 'state'][:, :-1]
        next_states = batch['observation', 'state'][:, 1:]
        curr_agent_mask = batch['observation', 'avail_agents'][:, :-1].float()
        next_agent_mask = batch['observation', 'avail_agents'][:, 1:].float()
        next_avail_actions = batch['observation', 'avail_actions'][:, 1:]

        online_q = q_at_actions(curr_q_values, actions) * curr_agent_mask
        target_action_dist = self.get_dist_from_q_values(
            next_q_values, self.target_epsilon, avail_actions=next_avail_actions
        )
        target_actions = target_action_dist.sample()
        target_q = q_at_actions(next_q_values, target_actions) * next_agent_mask

        q_tot = self.model.mix(online_q, curr_states)
        next_q_tot = self.model.mix(target_q, next_states)

        # Last step is only for terminal state
        batch = batch[:, :-1]
        rewards = batch.get('reward')
        terminated = batch.get('terminated')
        truncated = batch.get('truncated')
        valids = batch.get('valid')

        with torch.no_grad():
            if self.use_value_transform:
                next_q_tot = value_inv_transform(next_q_tot)
            target_q_tot = lambda_returns(
                rewards,
                next_q_tot,
                terminated,
                truncated,
                valids,
                gamma=self.gamma,
                lambda_=self.lambda_,
            ).detach()
            if self.use_value_transform:
                target_q_tot = value_transform(target_q_tot)

        td_error = q_tot - target_q_tot
        q_loss = masked_reduce(torch.square(td_error), valids)

        with torch.no_grad():
            if self.use_value_transform:
                q_tot = value_inv_transform(q_tot)
            mean_q = masked_reduce(q_tot, valids)
            td_error_abs = masked_reduce(torch.abs(td_error), valids)
            valid_ratio = valids.float().mean()
        return q_loss, {
            'loss': q_loss,
            'mean_q': mean_q,
            'td_error': td_error_abs,
            'valid_ratio': valid_ratio,
        }
