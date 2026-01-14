import logging
from pathlib import Path

import gymnasium as gym
import torch

from brl.algorithm import PPOAgent, PPOModel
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
        num_rollout_envs=16,
        sequence_length=40,
        learning_batch_size=128,
        replay_period=128,
        replay_epochs=4,
        learning_rate=5e-4,
        log_dir=cur_dir,
        experiment_name='cartpole-ppo',
        max_step_to_stop=100_000,
        max_return_to_stop=200.0,
    )
    runner.run()
