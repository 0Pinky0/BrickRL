import logging
import time
import gymnasium as gym
import torch
from torch import multiprocessing as mp

from brl.agents.dqn_agent import DQNAgent, DQNModel
from brl.runner.components import EpisodicReplayBuffer, SharedModelWeights
from brl.runner.workers import RolloutWorkerPool, InferenceWorkerPool, LearnerWorker

logging.basicConfig(level=logging.INFO)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def env_creator():
    return gym.make('CartPole-v0')


if __name__ == '__main__':
    mp.set_start_method('spawn', force=False)
    # try:
    #     mp.set_start_method('spawn', force=False)
    # except RuntimeError:
    #     pass

    # Agent
    dqn_agent = DQNAgent(
        model=DQNModel(4, 2, 64),
        device=device,
    )
    # Replay
    weight_server = SharedModelWeights(dqn_agent.model)
    replay_buffer = EpisodicReplayBuffer(
        env_creator,
        32,
        200,
        device=device,
    )
    # Rollout Worker
    rollout_worker_pool = RolloutWorkerPool(
        16,
        env_creator,
        replay_buffer,
    )
    inference_worker_pool = InferenceWorkerPool(
        1,
        dqn_agent,
        weight_server,
        replay_buffer,
        4,
        16,
    )
    learner = LearnerWorker(
        dqn_agent,
        weight_server,
        replay_buffer,
        16,
        mp.Event()
    )
    rollout_worker_pool.start()
    inference_worker_pool.start()
    learner.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping...")
        rollout_worker_pool.shutdown()
