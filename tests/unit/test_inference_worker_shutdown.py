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

    def forward_inference(self, batch):
        obs = batch['observation']
        if isinstance(obs, np.ndarray):
            obs = torch.from_numpy(obs)
        logits = self.model(obs.to(self.device, dtype=torch.float32))
        action = logits.argmax(dim=-1)
        return {'action': action.cpu()}

    def forward_train(self, batch):
        return torch.tensor(0.0), {}


def test_inference_worker_collect_requests_exits_on_shutdown(sample_recipe):
    agent = DummyAgent()
    shared_weights = SharedModelWeights(agent.model)
    rollout_buffer = RolloutBuffer(
        data_spec=sample_recipe,
        capacity=2,
        sequence_length=3,
    )
    shutdown_event = mp.Event()
    worker = InferenceWorker(
        agent=agent,
        shared_weights=shared_weights,
        rollout_buffer=rollout_buffer,
        inference_batch_size=2,
        shutdown_event=shutdown_event,
    )

    shutdown_event.set()
    requests, stats = worker._collect_requests()
    assert requests == []
    assert stats is None
