import time

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class DummySMACEnv(gym.Env):
    """
    Dummy environment simulating SMAC-like latency.
    """

    def __init__(self, latency_ms: float = 3.5, latency_std: float = 1.0):
        super().__init__()
        self.latency_ms = latency_ms
        self.latency_std = latency_std

        self.n_agents = 10
        self.obs_dim = 170
        self.n_actions = 14

        self.observation_space = spaces.Dict({
            "obs": spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(self.n_agents, self.obs_dim),
                dtype=np.float32,
            ),
            "avail_actions": spaces.Box(
                low=0, high=1,
                shape=(self.n_agents, self.n_actions),
                dtype=np.int64,
            ),
        })
        self.action_space = spaces.MultiDiscrete([self.n_actions] * self.n_agents)

        self._step_count = 0
        self._max_steps = 200

    def _get_obs(self):
        return {
            "obs": np.random.randn(self.n_agents, self.obs_dim).astype(np.float32),
            "avail_actions": np.ones((self.n_agents, self.n_actions), dtype=np.int64),
        }

    def reset(self, seed=None, **kwargs):
        if seed is not None:
            np.random.seed(seed)
        self._step_count = 0
        return self._get_obs(), {}

    def step(self, action):
        # Simulate SMAC latency
        latency = max(0.5, np.random.normal(self.latency_ms, self.latency_std))
        time.sleep(latency / 1000.0)

        self._step_count += 1
        reward = np.random.random()
        terminated = self._step_count >= self._max_steps
        truncated = False

        return self._get_obs(), reward, terminated, truncated, {}
