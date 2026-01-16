import logging
import time
import gymnasium as gym
import torch
from torch import multiprocessing as mp

from brl.algorithm.single_agent.dqn_agent import DQNAgent, DQNModel
from brl.runner.components import RolloutBuffer, SharedModelWeights
from brl.runner.workers import RolloutWorkerPool, InferenceWorkerPool, LearnerWorker

logging.basicConfig(level=logging.INFO)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def env_creator():
    return gym.make('CartPole-v0')


if __name__ == '__main__':
    mp.set_start_method('spawn', force=False)

    # Agent
    dqn_agent = DQNAgent(
        model=DQNModel(4, 2, 64),
        device=device,
    )
    # Replay
    weight_server = SharedModelWeights(dqn_agent.model)
    replay_buffer = RolloutBuffer(
        env_creator,
        32,
        200,
        device=device,
    )
    # Rollout Worker
    rollout_worker_pool = RolloutWorkerPool(
        num_rollout_workers=16,
        num_evaluate_workers=0,
        env_creator=env_creator,
        rollout_buffer=replay_buffer,
    )
    inference_worker_pool = InferenceWorkerPool(
        1,
        dqn_agent,
        weight_server,
        replay_buffer,
        4,
        16
    )
    learner = LearnerWorker(
        dqn_agent,
        weight_server,
        replay_buffer,
        16,
        mp.Event()
    )
    # print('Starting rollout workers...')
    rollout_worker_pool.start()
    inference_worker_pool.start()
    learner.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping...")
        rollout_worker_pool.shutdown()
        inference_worker_pool.shutdown()
        learner.shutdown_event.set()
        learner.join(2.0)
        learner.terminate()
        learner.join(2.0)
        time.sleep(2.0)
