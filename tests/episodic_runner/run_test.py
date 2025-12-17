import logging

import gymnasium as gym
import torch
from torch import multiprocessing as mp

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
    mp.set_start_method('spawn', force=False)

    # Agent
    dqn_agent = DQNAgent(
        model=DQNModel(4, 2, 64),
        device=device,
    )
    runner = EpisodicRunner(
        env_creator,
        dqn_agent,
        DQNLoss(dqn_agent, gamma=0.9, lambda_=0.4),
        device=device,
        max_episode_steps=200,
        num_envs=16,
        num_actors=1,
        infer_batch_size=4,
        train_batch_size=16,
        buffer_size=32,
    )
    runner.run()
