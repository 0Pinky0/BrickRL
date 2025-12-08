import gymnasium as gym
import numpy as np

from smacv2.env.starcraft2.wrapper import StarCraftCapabilityEnvWrapper


class SmacV2Env(gym.Env):
    metadata = {'render.modes': ['human']}

    def __init__(self):
        distribution_config = {
            'n_units': 10,
            'n_enemies': 11,
            'team_gen': {
                'dist_type': 'weighted_teams',
                'unit_types': ['marine', 'marauder', 'medivac'],
                'weights': [0.45, 0.45, 0.1],
                'observe': True,
                'exception_unit_types': ['medivac'],
            },
            'start_positions': {
                'dist_type': 'surrounded_and_reflect',
                'p': 0.5,
                'map_x': 32,
                'map_y': 32,
            }
        }
        self._env = StarCraftCapabilityEnvWrapper(
            capability_config=distribution_config,
            map_name='10gen_terran',
            debug=False,
            conic_fov=False,
            use_unit_ranges=True,
            min_attack_range=2,
            obs_own_pos=True,
            fully_observable=False,
            heuristic_ai=True,
        )
        env_info = self._env.get_env_info()
        n_actions = env_info['n_actions']
        n_agents = env_info['n_agents']
        cap_size = env_info['cap_shape']
        obs_size = env_info['obs_shape']
        state_size = env_info['state_shape']

        self.n_agents = n_agents
        self.action_space = gym.spaces.MultiDiscrete(
            nvec=[n_actions] * n_agents,
        )
        self.observation_space = gym.spaces.Dict({
            # 'state': gym.spaces.Box(
            #     low=-np.inf,
            #     high=np.inf,
            #     shape=state_size,
            #     dtype=np.float32,
            # ),
            # 'cap': gym.spaces.Box(
            #     low=-np.inf,
            #     high=np.inf,
            #     shape=[n_agents, cap_size],
            #     dtype=np.float32,
            # ),
            'obs': gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=[n_agents, obs_size],
                dtype=np.float32,
            ),
            'avail_actions': gym.spaces.Box(
                low=0,
                high=1,
                shape=[n_agents, n_actions],
                dtype=np.int64,
            ),
        })

    def _get_avail_actions(self):
        avail_actions = np.array(
            [
                self._env.get_avail_agent_actions(agent_id)
                for agent_id in range(self.n_agents)
            ],
            dtype=np.int64,
        )
        return avail_actions

    def _get_observation(self):
        obs = self._env.get_obs()
        # state = self._env.get_state()
        # cap = self._env.get_capabilities()
        avail_actions = self._get_avail_actions()
        observation = {
            'obs': np.array(obs, dtype=np.float32),
            'avail_actions': avail_actions,
        }
        return observation

    def reset(self, seed=None, **kwargs):
        self._env.reset()
        observation = self._get_observation()
        return observation, {}

    def step(self, action):
        reward, terminated, info = self._env.step(action)
        observation = self._get_observation()
        truncated = self._env._episode_steps >= self._env.episode_limit
        return observation, reward, terminated, truncated, info

    def render(self):
        self._env.render()

    def close(self):
        self._env.close()
