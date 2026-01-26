import threading
import time

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn as nn

from brl.agent import BRLAgent
from brl.runner.components import RolloutBuffer, SharedModelWeights
from brl.runner.workers import InferenceWorker


class DummyAgent(BRLAgent):
    def __init__(self, obs_dim: int = 4, action_dim: int = 2):
        super().__init__(nn.Linear(obs_dim, action_dim))
        with torch.no_grad():
            for param in self.model.parameters():
                param.zero_()

    def forward_inference(self, batch):
        obs = batch["observation"]
        if isinstance(obs, np.ndarray):
            obs = torch.from_numpy(obs)
        logits = self.model(obs.to(self.device, dtype=torch.float32))
        action = logits.argmax(dim=-1)
        return {"action": action.cpu()}

    def forward_train(self, batch):
        return torch.tensor(0.0), {}


def _run_worker(worker: InferenceWorker):
    worker._on_start()
    while not worker.shutdown_event.is_set():
        worker._on_work()


def test_replay_buffer_safe_with_many_inference_workers(sample_recipe):
    base_agent = DummyAgent()
    shared_weights = SharedModelWeights(base_agent.model)
    rollout_buffer = RolloutBuffer(
        data_spec=sample_recipe,
        capacity=16,
        sequence_length=2,
    )
    shutdown_event = mp.Event()
    workers = []
    threads = []
    for _ in range(4):
        agent = DummyAgent()
        worker = InferenceWorker(
            agent=agent,
            shared_weights=shared_weights,
            rollout_buffer=rollout_buffer,
            inference_batch_size=8,
            shutdown_event=shutdown_event,
        )
        workers.append(worker)
        thread = threading.Thread(target=_run_worker, args=(worker,), daemon=True)
        threads.append(thread)

    for thread in threads:
        thread.start()
    try:
        traj_indices = []
        for _ in range(8):
            traj_idx = rollout_buffer.request_trajectory()
            rollout_buffer.write_transition(traj_idx, worker_id=0, observation=np.zeros((4,), dtype=np.float32))
            traj_indices.append(traj_idx)
            rollout_buffer.submit_action_request(traj_idx)

        deadline = time.time() + 10.0
        for traj_idx in traj_indices:
            while not rollout_buffer.is_action_ready(traj_idx):
                assert time.time() < deadline
                time.sleep(0.01)
            action = rollout_buffer.consume_action(traj_idx)
            assert action == 0
    finally:
        shutdown_event.set()
        for thread in threads:
            thread.join(timeout=2.0)
