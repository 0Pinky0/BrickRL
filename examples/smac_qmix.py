import logging
from pathlib import Path

from absl import logging as absl_logging

from brl.algorithm import QMixAgent
from brl.runner import BrlRunner
from examples.envs.cleanup_sc2 import cleanup_sc2_processes
from examples.envs.smacv1 import SMACv1

absl_logging.set_verbosity(absl_logging.ERROR)
absl_logging.set_stderrthreshold('error')
logging.basicConfig(level=logging.INFO)
logging.getLogger('absl').setLevel(logging.ERROR)
map_name = '8m'


def env_creator(worker_id: int = 0, is_eval: bool = False):
    _ = worker_id, is_eval
    return SMACv1(map_name=map_name)


if __name__ == '__main__':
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
    burn_in_length = 2
    num_rollout_envs = 2
    qmix_agent = QMixAgent(
        input_dim=obs_size,
        state_dim=state_size,
        action_dim=n_actions,
        n_agents=n_agents,
        burn_in_length=burn_in_length,
        worker_num=num_rollout_envs,
    )
    # runner = BrlRunner(
    #     env_creator,
    #     ppo_agent,
    #     num_envs=1,
    #     sequence_length=40,
    #     train_batch_size=32,
    #     infer_batch_size=1,
    #     rollout_buffer_size=2,
    #     learning_rate=5e-4,
    #     log_dir=cur_dir,
    #     experiment_name=f'{map_name}-mappo',
    # )
    runner = BrlRunner(
        env_creator,
        qmix_agent,
        num_rollout_envs=num_rollout_envs,
        num_evaluate_envs=0,
        sequence_length=4,
        sequence_overlap=burn_in_length,
        learning_batch_size=4,
        replay_period=4,
        replay_epochs=1,
        min_replay_size=4,
        max_replay_size=64,
        infer_batch_size=2,
        rollout_buffer_scale=4,
        learning_rate=5e-4,
        log_dir=cur_dir,
        experiment_name=f'{map_name}-qmix-smoke',
        max_step_to_stop=200,
    )
    runner.run()
    cleanup_sc2_processes()
