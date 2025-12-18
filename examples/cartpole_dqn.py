import logging
from pathlib import Path

import gymnasium as gym
import torch

from brl.agent.dqn_agent import DQNAgent, DQNModel
from brl.learner.objective.dqn_loss import DQNLoss
from brl.runner import EpisodicRunner

logging.basicConfig(level=logging.INFO)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def env_creator():
    return gym.make('CartPole-v0')


class DummyLossModule:
    def __call__(self, batch):
        return {'loss': torch.tensor(0.0, requires_grad=True)}

if __name__ == '__main__':
    cur_dir = str(Path(__file__).parent)

    # Agent
    dqn_agent = DQNAgent(
        model=DQNModel(4, 2, 64),
        device=device,
    )
    runner = EpisodicRunner(
        env_creator,
        dqn_agent,
        DQNLoss(dqn_agent, gamma=0.99, lambda_=0.4),
        max_episode_steps=200,
        num_envs=16,
        num_actors=1,
        infer_batch_size=16,
        train_batch_size=128,
        buffer_size=256,
        log_dir=cur_dir,
    )
    runner.run()
