from collections import deque

import gymnasium as gym
import numpy as np
from smacv2.env import StarCraft2Env


class SMACv1(gym.Env):
    metadata = {'render.modes': ['human']}

    def __init__(self, map_name: str = '8m'):
        self._env = StarCraft2Env(
            map_name=map_name,
        )
        env_info = self._env.get_env_info()
        n_actions = env_info['n_actions']
        n_agents = env_info['n_agents']
        obs_size = env_info['obs_shape']
        state_size = env_info['state_shape']

        self.n_agents = n_agents
        self.action_space = gym.spaces.MultiDiscrete(
            nvec=[n_actions] * n_agents,
        )
        self.observation_space = gym.spaces.Dict({
            'obs': gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=[n_agents, obs_size],
                dtype=np.float32,
            ),
            'state': gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=[state_size],
                dtype=np.float32,
            ),
            'avail_agents': gym.spaces.Box(
                low=0,
                high=1,
                shape=[n_agents],
                dtype=np.bool_,
            ),
            'avail_actions': gym.spaces.Box(
                low=0,
                high=1,
                shape=[n_agents, n_actions],
                dtype=np.bool_,
            ),
        })

        self.win = deque(maxlen=100)
        self.win.extend([False] * 100)

    def _get_avail_actions(self):
        avail_actions = np.array(
            [
                self._env.get_avail_agent_actions(agent_id)
                for agent_id in range(self.n_agents)
            ],
            dtype=np.bool_,
        )
        return avail_actions

    def _get_observation(self):
        obs = self._env.get_obs()
        state = self._env.get_state()
        # cap = self._env.get_capabilities()
        avail_actions = self._get_avail_actions()
        avail_agents = [
            agent.health > 0
            for agent in self._env.agents.values()
        ]
        # self._env.get
        observation = {
            'obs': np.array(obs, dtype=np.float32),
            'state': state,
            'avail_agents': np.array(avail_agents, dtype=np.bool_),
            'avail_actions': avail_actions,
        }
        return observation

    def reset(self, seed=None, **kwargs):
        self._env.reset()
        observation = self._get_observation()
        return observation, {}

    def step(self, action):
        # If environment break out of connection error, treat as truncated
        connection_error = False

        reward, done, info = self._env.step(action)
        observation = self._get_observation()

        truncated = self._env._episode_steps >= self._env.episode_limit
        if len(info) == 0:
            connection_error = True
            truncated = True
        terminated = done and not truncated
        if terminated or truncated:
            if not connection_error:
                battle_won = info['battle_won']
                self.win.append(battle_won)
                info['extras'] = {
                    'win_rate': sum(self.win) / len(self.win),
                    'battle_won': battle_won,
                }

        return observation, reward, terminated, truncated, info

    def render(self):
        self._env.render()

    def close(self):
        self._env.close()
