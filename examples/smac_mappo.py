import logging
import time
from pathlib import Path

from absl import logging as absl_logging

from brl.algorithm import MAPPOAgent
from brl.runner import BrlRunner
from examples.envs.cleanup_sc2 import cleanup_sc2_processes
from examples.envs.smacv1 import SMACv1, get_opponent_pool

absl_logging.set_verbosity(absl_logging.ERROR)
absl_logging.set_stderrthreshold('error')
logging.basicConfig(level=logging.INFO)
logging.getLogger('absl').setLevel(logging.ERROR)


def env_creator(worker_id: int = 0, is_eval: bool = False):
    if not is_eval:
        return SMACv1(map_name=map_name, use_script_opponent=False)

    opponents = get_opponent_pool(map_name)
    opponent = opponents[worker_id % len(opponents)]
    return SMACv1(
        map_name=map_name,
        use_script_opponent=opponent["use_script_opponent"],
        opponent_script_idx=opponent["opponent_script_idx"],
        opponent_name=opponent["name"],
    )


def main(map_name: str):
    cleanup_sc2_processes()
    cur_dir = str(Path(__file__).parent / 'runs')

    dummy_env = env_creator()
    env_info = dummy_env._env.get_env_info()
    n_actions = env_info['n_actions']
    n_agents = env_info['n_agents']
    obs_size = env_info['obs_shape']
    state_size = env_info['state_shape']
    dummy_env.close()
    del dummy_env

    # Agent
    burn_in_length = 20
    # burn_in_length = 2

    ppo_agent = MAPPOAgent(
        input_dim=obs_size,
        state_dim=state_size,
        action_dim=n_actions,
        n_agents=n_agents,
        burn_in_length=burn_in_length,
    )
    # runner = BrlRunner(
    #     env_creator,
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
        env_creator,
        ppo_agent,
        num_rollout_envs=64,
        num_evaluate_envs=16,
        rollout_slots_per_worker=2,
        sequence_length=40,
        sequence_overlap=burn_in_length,
        learning_batch_size=256,
        replay_period=64,
        # replay_epochs=1,
        num_actors=4,
        infer_batch_size=32,
        rollout_buffer_scale=3,
        learning_rate=5e-4,
        log_dir=cur_dir,
        experiment_name=f'{map_name}-mappo-acme-norm',
        max_step_to_stop=10_050_000,
        checkpoint_save_interval=-1,
        # sync_weights_interval=2.0,
        adaptive_inference=True,
    )
    runner.run()
    cleanup_sc2_processes()


map_name = '8m'
# map_name = '5m_vs_6m'
map_name = '27m_vs_30m'
# map_name = '3s5z_vs_3s6z'
# map_name = 'MMM2'
# map_name = '6h_vs_8z'
# map_name = 'corridor'

if __name__ == '__main__':
    main(map_name)