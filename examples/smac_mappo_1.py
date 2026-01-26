import argparse
import logging
from functools import partial
from pathlib import Path

from absl import logging as absl_logging
from smac_hard.wrappers import SMACHardPvP

from brl.algorithm import MAPPOAgent
from brl.runner import BrlRunner
from examples.utils.smac_utils import cleanup_sc2_processes

absl_logging.set_verbosity(absl_logging.ERROR)
absl_logging.set_stderrthreshold('error')
logging.basicConfig(level=logging.INFO)
logging.getLogger('absl').setLevel(logging.ERROR)


DEFAULT_MAP_NAME = '5m_vs_6m'
# 27m_vs_30m, 3s5z_vs_3s6z, MMM2, 6h_vs_8z, corridor


def env_creator(map_name: str, worker_id: int = 0, is_eval: bool = False):
    return SMACHardPvP(
        map_name=map_name,
        self_play=not is_eval,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--map-name',
        default=DEFAULT_MAP_NAME,
        help='SMAC map name.',
    )
    args = parser.parse_args()
    map_name = args.map_name
    create_env = partial(env_creator, map_name)

    # 训练前清理
    cleanup_sc2_processes()

    cur_dir = str(Path(__file__).parent / 'runs')

    dummy_env = create_env()
    env_info = dummy_env._env.get_env_info()
    n_actions = env_info['n_actions']
    n_agents = env_info['n_agents']
    obs_size = env_info['obs_shape']
    state_size = env_info['state_shape']
    dummy_env.close()
    del dummy_env

    # Agent
    burn_in_length = 20

    ppo_agent = MAPPOAgent(
        input_dim=obs_size,
        state_dim=state_size,
        action_dim=n_actions,
        n_agents=n_agents,
        burn_in_length=burn_in_length,
    )
    runner = BrlRunner(
        create_env,
        ppo_agent,
        num_rollout_envs=64,
        num_evaluate_envs=8,
        rollout_slots_per_worker=2,
        sequence_length=40,
        sequence_overlap=burn_in_length,
        learning_batch_size=128,
        replay_period=128,
        replay_epochs=15,
        num_actors=8,
        infer_batch_size=16,
        rollout_buffer_scale=3,
        learning_rate=5e-4,
        log_dir=cur_dir,
        experiment_name=f'{map_name}-mappo-256-64-res',
        max_step_to_stop=10_050_000,
        checkpoint_save_interval=-1,
        # sync_weights_interval=2.0,
        adaptive_inference=True,
    )
    runner.run()
    # 训练后清理
    cleanup_sc2_processes()

