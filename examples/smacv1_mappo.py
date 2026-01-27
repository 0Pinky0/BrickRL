import argparse
import logging
from functools import partial
from pathlib import Path

from absl import logging as absl_logging

from brl.algorithm import MAPPOAgent
from brl.runner import BrlRunner
from examples.utils import cleanup_sc2_processes, parse_dims
from smac_hard.wrappers import SMACv1

absl_logging.set_verbosity(absl_logging.ERROR)
absl_logging.set_stderrthreshold('error')
logging.basicConfig(level=logging.INFO)


def env_creator(map_name: str):
    # return SMACHardPvP(
    #     map_name=map_name,
    #     self_play=not is_eval,
    # )
    return SMACv1(map_name=map_name, obs_dict=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--map-name',
        default='3s5z_vs_3s6z',
        # default='5m_vs_6m',
        help='SMAC map name.',
    )
    args = parser.parse_args()
    map_name = args.map_name
    create_env = partial(env_creator, map_name)

    cleanup_sc2_processes()
    cur_dir = str(Path(__file__).parent / 'runs')

    dummy_env = create_env()
    env_info = dummy_env._env.get_env_info()
    model_dims = parse_dims(env_info)
    dummy_env.close()
    del dummy_env

    # Agent
    burn_in_length = 8
    # burn_in_length = 2

    ppo_agent = MAPPOAgent(
        dim_args=model_dims,
        burn_in_length=burn_in_length,
        target_tau=0.95,
    )
    # runner = BrlRunner(
    #     create_env,
    #     ppo_agent,
    #     num_rollout_envs=1,
    #     num_evaluate_envs=0,
    #     sequence_length=4 + burn_in_length,
    #     sequence_overlap=burn_in_length,
    #     learning_batch_size=2,
    #     infer_batch_size=1,
    #     rollout_buffer_scale=2.5,
    #     learning_rate=5e-4,
    #     log_dir=cur_dir,
    #     experiment_name=f'{map_name}-mappo',
    # )
    runner = BrlRunner(
        create_env,
        ppo_agent,
        num_rollout_envs=64,
        num_evaluate_envs=16,
        rollout_slots_per_worker=2,
        sequence_length=16,
        sequence_overlap=burn_in_length,
        learning_batch_size=256,
        replay_period=16,
        # replay_epochs=1,
        num_actors=4,
        infer_batch_size=32,
        rollout_buffer_scale=3,
        learning_rate=5e-4,
        log_dir=cur_dir,
        experiment_name=f'{map_name}-mappo-acme-norm',
        max_step_to_stop=10_050_000,
        checkpoint_save_interval=-1,
        sync_weights_interval=5.0,
        adaptive_inference=True,
    )
    runner.run()
    cleanup_sc2_processes()
