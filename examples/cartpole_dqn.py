import logging
from pathlib import Path

import gymnasium as gym
import torch

from brl.agent.dqn_agent import DQNAgent, DQNModel
from brl.runner import BrlRunner

logging.basicConfig(level=logging.INFO)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def env_creator():
    return gym.make('CartPole-v0')


if __name__ == '__main__':
    cur_dir = str(Path(__file__).parent / 'runs')

    # Agent
    dqn_agent = DQNAgent(
        model=DQNModel(4, 2, 128),
        device=device,
        worker_num=16,
    )
    runner = BrlRunner(
        env_creator,
        dqn_agent,
        num_envs=16,
        sequence_length=40,
        train_batch_size=128,
        infer_batch_size=16,
        learning_rate=5e-4,
        log_dir=cur_dir,
        experiment_name='cartpole-dqn',
    )
    runner.run()
