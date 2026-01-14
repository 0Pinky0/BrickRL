import logging
from pathlib import Path

import torch

from brl.algorithm import MAPPOAgent
from brl.runner import BrlRunner
from examples.envs.smacv1 import SMACv1

logging.basicConfig(level=logging.INFO)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
map_name = '8m'


def env_creator():
    return SMACv1(map_name=map_name)


if __name__ == '__main__':
    cur_dir = str(Path(__file__).parent / 'runs')

    dummy_env = env_creator()
    env_info = dummy_env._env.get_env_info()
    n_actions = env_info['n_actions']
    obs_size = env_info['obs_shape']
    state_size = env_info['state_shape']
    dummy_env.close()
    del dummy_env
    # Agent
    ppo_agent = MAPPOAgent(
        input_dim=obs_size,
        state_dim=state_size,
        action_dim=n_actions,
    )
    # runner = BrlRunner(
    #     env_creator,
    #     ppo_agent,
    #     num_rollout_envs=1,
    #     num_evaluate_envs=0,
    #     sequence_length=4,
    #     learning_batch_size=2,
    #     infer_batch_size=1,
    #     rollout_buffer_scale=2.5,
    #     learning_rate=5e-4,
    #     log_dir=cur_dir,
    #     experiment_name=f'{map_name}-mappo',
    # )
    runner = BrlRunner(
        env_creator,
        ppo_agent,
        num_rollout_envs=6,
        num_evaluate_envs=0,
        sequence_length=40,
        learning_batch_size=32,
        infer_batch_size=3,
        num_actors=2,
        rollout_buffer_scale=2,
        learning_rate=5e-4,
        log_dir=cur_dir,
        experiment_name=f'{map_name}-mappo',
    )
    runner.run()
