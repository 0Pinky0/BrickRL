import tempfile
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from brl.agent import BRLAgent
from brl.runner import BrlRunner


class DummyEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.observation_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(4,),
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Discrete(2)
        self._step = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step = 0
        obs = np.zeros((4,), dtype=np.float32)
        info = {}
        return obs, info

    def step(self, action):
        self._step += 1
        obs = np.zeros((4,), dtype=np.float32)
        reward = 1.0
        terminated = self._step >= 2
        truncated = False
        info = {}
        return obs, reward, terminated, truncated, info


class DummyAgent(BRLAgent):
    def __init__(self, obs_dim: int = 4, action_dim: int = 2):
        super().__init__(nn.Linear(obs_dim, action_dim))

    def forward_inference(self, batch):
        obs = batch["observation"]
        if isinstance(obs, np.ndarray):
            obs = torch.from_numpy(obs)
        logits = self.model(obs.to(self.device, dtype=torch.float32))
        action = logits.argmax(dim=-1)
        return {"action": action.cpu()}

    def forward_train(self, batch):
        return torch.tensor(0.0), {}


def _make_env(**_kwargs):
    return DummyEnv()


def test_runner_start_and_shutdown():
    with tempfile.TemporaryDirectory() as log_dir:
        runner = BrlRunner(
            env_creator=_make_env,
            agent=DummyAgent(),
            sequence_length=2,
            learning_rate=1e-3,
            learning_batch_size=2,
            num_rollout_envs=1,
            num_evaluate_envs=0,
            infer_batch_size=1,
            rollout_buffer_scale=2,
            min_replay_size=2,
            max_replay_size=2,
            replay_period=2,
            replay_epochs=1,
            max_step_to_stop=2,
            stop_window=1,
            log_dir=log_dir,
            experiment_name="test-runner",
            init_timeout=5.0,
        )

        runner.start()
        try:
            for _ in range(30):
                step = runner._query_metric("env_step")
                if step is not None and int(step) >= 1:
                    break
                time.sleep(0.1)
        finally:
            runner.shutdown()

        assert not runner._started
