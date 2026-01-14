import logging
from pathlib import Path

import gymnasium as gym
import torch

from brl.algorithm import R2D2Agent
from brl.runner import BrlRunner

logging.basicConfig(level=logging.INFO)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def env_creator():
    return gym.make('CartPole-v0')


if __name__ == '__main__':
    cur_dir = str(Path(__file__).parent / 'runs')
    worker_num = 16
    burn_in_length = 20

    # Agent
    dqn_agent = R2D2Agent(
        4,
        2,
        device=device,
        worker_num=worker_num,
        burn_in_length=burn_in_length,
    )
    runner = BrlRunner(
        env_creator,
        dqn_agent,
        num_rollout_envs=worker_num,
        sequence_length=40 + burn_in_length,
        sequence_overlap=burn_in_length,
        learning_batch_size=128,
        replay_period=32,
        replay_epochs=1,
        min_replay_size=128,
        max_replay_size=1024,
        learning_rate=5e-4,
        log_dir=cur_dir,
        experiment_name='cartpole-r2d2',
        max_step_to_stop=100_000,
        max_return_to_stop=200.0,
    )
    runner.run()
