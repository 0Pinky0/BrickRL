import logging
from pathlib import Path

import torch

from brl.agent.dqn_agent import DQNAgent, DQNModel
from brl.runner import BrlRunner
from examples.envs import SmacV2EnvSafe

logging.basicConfig(level=logging.INFO)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def env_creator():
    return SmacV2EnvSafe()


if __name__ == '__main__':
    cur_dir = str(Path(__file__).parent / 'runs')

    # Agent
    dqn_agent = DQNAgent(
        model=DQNModel(4, 2, 128),
        device=device,
    )
    runner = BrlRunner(
        env_creator,
        dqn_agent,
        max_episode_steps=200,
        num_envs=16,
        num_actors=1,
        infer_batch_size=16,
        train_batch_size=128,
        buffer_size=256,
        log_dir=cur_dir,
        experiment_name='smac_dqn',
    )
    runner.run()
