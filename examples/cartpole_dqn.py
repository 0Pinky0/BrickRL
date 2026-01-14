import logging
from pathlib import Path

import gymnasium as gym
import torch

from brl.algorithm import DQNAgent, DQNModel
from brl.runner import BrlRunner

logging.basicConfig(level=logging.INFO)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def env_creator():
    return gym.make('CartPole-v0')


if __name__ == '__main__':
    cur_dir = str(Path(__file__).parent / 'runs')
    worker_num = 16

    # Agent
    dqn_agent = DQNAgent(
        model=DQNModel(4, 2, 128),
        device=device,
        worker_num=worker_num,
    )
    runner = BrlRunner(
        env_creator,
        dqn_agent,
        num_rollout_envs=worker_num,
        sequence_length=40,
        learning_batch_size=128,
        replay_period=32,
        replay_epochs=1,
        min_replay_size=128,
        max_replay_size=1024,
        learning_rate=5e-4,
        log_dir=cur_dir,
        experiment_name='cartpole-dqn',
        max_step_to_stop=100_000,
        max_return_to_stop=200.0,
        checkpoint_save_interval=10_000,
        stop_window=3, # Require 2 consecutive checks
    )
    runner.run()
