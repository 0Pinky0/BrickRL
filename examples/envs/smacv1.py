from collections import deque
import os
import sys

import gymnasium as gym
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SMAC_HARD_PATH = os.path.join(REPO_ROOT, "3rd", "smac-hard-v3")
if SMAC_HARD_PATH not in sys.path:
    sys.path.insert(0, SMAC_HARD_PATH)
os.environ.setdefault("SC2PATH", os.path.expanduser("~/StarCraftII"))
os.environ.setdefault("ABSL_LOG_THRESHOLD", "2")

from smac_hard_v3.env.starcraft2.starcraft2 import StarCraft2Env
from smac_hard_v3.env.scripts import SCRIPT_DICT


def _script_label(script_cls):
    module = getattr(script_cls, "__module__", "")
    parts = module.split(".")
    if len(parts) >= 2:
        return "/".join(parts[-2:])
    return script_cls.__name__


def get_opponent_pool(map_name: str):
    opponents = [
        {
            "name": "Computer",
            "use_script_opponent": False,
            "opponent_script_idx": None,
        }
    ]
    if map_name in SCRIPT_DICT:
        for idx, script_cls in enumerate(SCRIPT_DICT[map_name]):
            opponents.append(
                {
                    "name": _script_label(script_cls),
                    "use_script_opponent": True,
                    "opponent_script_idx": idx,
                }
            )
    return opponents


class SMACv1(gym.Env):
    metadata = {'render.modes': ['human']}

    def __init__(
        self,
        map_name: str = '8m',
        use_script_opponent: bool = False,
        opponent_script_idx: int | None = None,
        opponent_name: str | None = None,
    ):
        self._env = StarCraft2Env(
            map_name=map_name,
            use_script_opponent=use_script_opponent,
        )
        self._use_script_opponent = use_script_opponent
        self._opponent_script_idx = opponent_script_idx
        if opponent_name is None:
            if use_script_opponent and map_name in SCRIPT_DICT and opponent_script_idx is not None:
                opponent_name = _script_label(SCRIPT_DICT[map_name][opponent_script_idx])
            elif use_script_opponent:
                opponent_name = "Script"
            else:
                opponent_name = "Computer"
        self._opponent_name = opponent_name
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
        if self._use_script_opponent:
            self._env.reset(test_idx=self._opponent_script_idx)
        else:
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
                opponent_prefix = self._opponent_name.replace("/", "_")
                info['extras'] = {
                    f'win_rate_{opponent_prefix}': sum(self.win) / len(self.win),
                    f'battle_won_{opponent_prefix}': battle_won,
                }

        return observation, reward, terminated, truncated, info

    def render(self):
        self._env.render()

    def close(self):
        self._env.close()
