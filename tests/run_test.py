import torch
from tqdm import trange

from benchmarks.BrickRL.brl.model.pqn_model import DQNModel
from benchmarks.BrickRL.brl.runner.on_policy_runner import OnPolicyRunner
from benchmarks.BrickRL.envs.smacv2_gym import SmacV2Env
from brl.agent.dqn_agent import DQNAgent
from brl.learner.utils.hl_gauss import HLGaussLoss

import tqdm


def get_smac_env():
    return SmacV2Env()


def learn_from_batch(self):
    observations = self._replay_buffer['observation'].to(self.agent.device)
    actions = self._replay_buffer['action'][:-1].to(self.agent.device)
    rewards = self._replay_buffer['reward'][:-1].to(self.agent.device)
    terminated = self._replay_buffer['terminated'][:-1].to(self.agent.device)
    truncated = self._replay_buffer['truncated'][:-1].to(self.agent.device)
    dones = terminated | truncated

    q_val, q_logits = self.agent.model(observations['obs'])
    with torch.no_grad():
        q_logits = q_logits[:-1]
        shape_q_logits = list(q_logits.shape)
        shape_q_logits[-2] = 1
        q_logits_selected = q_logits.gather(
            -2,
            actions.unsqueeze(-1).unsqueeze(-1).expand(*shape_q_logits),
        )

        next_qs = (
                q_val[1:].detach()
                - 1e3 * (1 - observations['avail_actions'][1:])
        )
        next_qs_max = torch.max(next_qs, dim=-1).values

        target_q = lambda_returns(
            rewards.unsqueeze(-1),
            next_qs_max,
            dones.unsqueeze(-1),
            lambda_=0.4,
        ).detach()
    return q_logits_selected, target_q


if __name__ == '__main__':
    # 0. Get State/Action Shape
    dummy_env = get_smac_env()
    action_dim = dummy_env.action_space.nvec[-1]
    obs_dim = dummy_env.observation_space['obs'].shape[-1]
    # 1. Define Model
    pqn_model = DQNModel(
        input_dim=obs_dim,
        hidden_dim=128,
        action_dim=action_dim,
        block_num=2,
        num_bins=2,
    )
    pqn_agent = DQNAgent(pqn_model, 'cuda')
    optimizer = torch.optim.Adam(pqn_model.parameters(), lr=3e-4)
    # 2. Define Runner
    pqn_runner = OnPolicyRunner(
        pqn_agent,
        get_smac_env,
        16,
        80,
        'cpu',
    )
    # 3. Run
    hl_gauss_module = HLGaussLoss(
        min_value=-100,
        max_value=100,
        num_bins=21,
        sigma=0.75
    )
    sample_max = 1e7
    sample_num = 16 * 80
    iter_num = int(1e7 / sample_num)
    for idx in trange(iter_num):
        pqn_runner.single_rollout()
        # q_logits_selected, target_q = pqn_runner.learn_from_batch()
        # loss = hl_gauss_module(q_logits_selected, target_q)
        pass
