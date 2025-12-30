import logging
from pathlib import Path

import gymnasium as gym
import torch

from brl.agent import PPOAgent
from brl.agent.model import PPOModel
from brl.runner import BrlRunner

logging.basicConfig(level=logging.INFO)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def env_creator():
    return gym.make('CartPole-v0')


if __name__ == '__main__':
    cur_dir = str(Path(__file__).parent / 'runs')

    # Agent
    ppo_agent = PPOAgent(
        model=PPOModel(4, 2, 128),
        device=device,
    )
    runner = BrlRunner(
        env_creator,
        ppo_agent,
        max_episode_steps=200,
        num_envs=16,
        infer_batch_size=16,
        train_batch_size=128,
        buffer_size=256,
        log_dir=cur_dir,
        experiment_name='cartpole-ppo-mlp-value',
    )
    runner.run()
