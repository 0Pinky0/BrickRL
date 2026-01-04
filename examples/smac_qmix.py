import logging
from pathlib import Path

import torch

from brl.agent.dqn_agent import DQNAgent
from brl.runner.brl_runner import BrlRunner
from examples.envs.smacv2_gym_safe import SMACv2

logging.basicConfig(level=logging.INFO)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def env_creator():
    return SMACv2()


if __name__ == '__main__':
    cur_dir = str(Path(__file__).parent / 'runs')

    # Agent
    dqn_agent = DQNAgent(
        device=device,
    )
    runner = BrlRunner(
        env_creator,
        dqn_agent,
        sequence_length=200,
        num_envs=16,
        infer_batch_size=16,
        train_batch_size=128,
        buffer_size=256,
        log_dir=cur_dir,
        experiment_name='smac_dqn',
    )
    runner.run()
