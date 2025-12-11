"""
SMACv2 环境的安全包装器

解决多进程启动时的端口冲突和资源竞争问题。
"""

import os
import time
import threading
import gymnasium as gym
import numpy as np
from typing import Optional, Dict, Any

# 全局锁，用于序列化 SC2 进程启动
_SC2_LAUNCH_LOCK = threading.Lock()

# 进程级别的端口偏移计数器
_ROLLOUT_WORKER_COUNTER = 0
_PORT_OFFSET_LOCK = threading.Lock()


def get_unique_port_offset() -> int:
    """获取唯一的端口偏移量"""
    global _ROLLOUT_WORKER_COUNTER
    with _PORT_OFFSET_LOCK:
        offset = _PORT_OFFSET_COUNTER
        _PORT_OFFSET_COUNTER += 1
    return offset


class SmacV2EnvSafe(gym.Env):
    """
    SMACv2 环境的安全包装器

    解决的问题：
    1. 端口竞争：为每个环境实例分配唯一的端口范围
    2. 启动竞争：使用锁序列化 SC2 进程启动
    3. 资源泄露：确保进程正确关闭

    使用方法：
        >>> env = SmacV2EnvSafe(env_id=0)  # 手动指定 ID
        >>> # 或者
        >>> env = SmacV2EnvSafe()  # 自动分配 ID
    """
    metadata = {'render.modes': ['human']}

    # 端口基址（避免与其他服务冲突）
    BASE_PORT = 20000
    PORT_RANGE = 100  # 每个环境预留的端口范围

    def __init__(
            self,
            env_id: Optional[int] = None,
            map_name: str = '10gen_terran',
            n_units: int = 10,
            n_enemies: int = 11,
            stagger_launch: bool = True,
            stagger_delay: float = 0.5,
            **kwargs,
    ):
        """
        Args:
            env_id: 环境 ID，用于端口分配。如果为 None，自动分配
            map_name: 地图名称
            n_units: 友方单位数
            n_enemies: 敌方单位数
            stagger_launch: 是否错开启动时间
            stagger_delay: 错开启动的延迟（秒）
        """
        super().__init__()

        # 分配环境 ID
        if env_id is None:
            env_id = get_unique_port_offset()
        self.env_id = env_id

        # 计算专属端口（负数 ID 用于 dummy 环境）
        if env_id < 0:
            self._base_port = self.BASE_PORT + 1000 + abs(env_id) * self.PORT_RANGE
        else:
            self._base_port = self.BASE_PORT + env_id * self.PORT_RANGE

        # 配置
        self.map_name = map_name
        self.n_units = n_units
        self.n_enemies = n_enemies
        self.stagger_launch = stagger_launch
        self.stagger_delay = stagger_delay

        # 延迟初始化
        self._env = None
        self._initialized = False

        # 预设空间（在实际环境初始化前使用估计值）
        # 这些会在 _lazy_init 中被更新
        self.n_agents = n_units
        self._n_actions = 17  # 估计值
        self._obs_size = 170  # 估计值

        self._setup_spaces()

    def _setup_spaces(self):
        """设置观测和动作空间"""
        self.action_space = gym.spaces.MultiDiscrete(
            nvec=[self._n_actions] * self.n_agents,
        )
        self.observation_space = gym.spaces.Dict({
            'obs': gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=[self.n_agents, self._obs_size],
                dtype=np.float32,
            ),
            'avail_actions': gym.spaces.Box(
                low=0,
                high=1,
                shape=[self.n_agents, self._n_actions],
                dtype=np.int64,
            ),
        })

    def _lazy_init(self):
        """延迟初始化 SC2 环境"""
        if self._initialized:
            return

        from smacv2.env.starcraft2.wrapper import StarCraftCapabilityEnvWrapper

        # 错开启动时间，避免同时启动多个 SC2 进程
        if self.stagger_launch:
            delay = self.env_id * self.stagger_delay
            if delay > 0:
                time.sleep(delay)

        distribution_config = {
            'n_units': self.n_units,
            'n_enemies': self.n_enemies,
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

        # 使用锁序列化 SC2 启动过程
        with _SC2_LAUNCH_LOCK:
            # 设置环境变量指定端口范围（如果 pysc2 支持）
            os.environ['SC2_PORT'] = str(self._base_port)

            try:
                self._env = StarCraftCapabilityEnvWrapper(
                    capability_config=distribution_config,
                    map_name=self.map_name,
                    debug=False,
                    conic_fov=False,
                    use_unit_ranges=True,
                    min_attack_range=2,
                    obs_own_pos=True,
                    fully_observable=False,
                    heuristic_ai=True,
                )
            except Exception as e:
                print(f"[Env {self.env_id}] Failed to launch SC2: {e}")
                raise

        # 更新空间信息
        env_info = self._env.get_env_info()
        self._n_actions = env_info['n_actions']
        self.n_agents = env_info['n_agents']
        self._obs_size = env_info['obs_shape']
        self._setup_spaces()

        self._initialized = True
        print(f"[Env {self.env_id}] SC2 launched successfully on port {self._base_port}")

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
        avail_actions = self._get_avail_actions()
        observation = {
            'obs': np.array(obs, dtype=np.float32),
            'avail_actions': avail_actions,
        }
        return observation

    def reset(self, seed=None, **kwargs):
        self._lazy_init()
        self._env.reset()
        observation = self._get_observation()
        return observation, {}

    def step(self, action):
        if not self._initialized:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        reward, terminated, info = self._env.step(action)
        observation = self._get_observation()
        truncated = self._env._episode_steps >= self._env.episode_limit
        return observation, reward, terminated, truncated, info

    def render(self):
        if self._env is not None:
            self._env.render()

    def close(self):
        if self._env is not None:
            try:
                self._env.close()
            except Exception as e:
                print(f"[Env {self.env_id}] Error closing SC2: {e}")
            self._env = None
            self._initialized = False


def make_smac_env_safe(env_id: Optional[int] = None) -> SmacV2EnvSafe:
    """
    创建安全的 SMACv2 环境工厂函数

    用于多进程环境池：
        >>> from functools import partial
        >>> env_fns = [partial(make_smac_env_safe, env_id=i) for i in range(8)]
        >>> envs = AsyncVectorEnv(env_fns)
    """
    return SmacV2EnvSafe(env_id=env_id)


class SmacEnvFactory:
    """
    SMACv2 环境工厂类

    提供线程安全的环境创建，自动管理端口分配。

    使用方法：
        >>> factory = SmacEnvFactory(max_envs=8)
        >>> env_fns = [factory.make_env_fn(i) for i in range(8)]
        >>> envs = AsyncVectorEnv(env_fns)
    """

    def __init__(
            self,
            max_envs: int = 8,
            base_port: int = 20000,
            port_range: int = 100,
            stagger_delay: float = 1.0,
            **env_kwargs,
    ):
        self.max_envs = max_envs
        self.base_port = base_port
        self.port_range = port_range
        self.stagger_delay = stagger_delay
        self.env_kwargs = env_kwargs

        self._allocated_ids = set()
        self._lock = threading.Lock()

    def allocate_env_id(self) -> int:
        """分配一个唯一的环境 ID"""
        with self._lock:
            for i in range(self.max_envs):
                if i not in self._allocated_ids:
                    self._allocated_ids.add(i)
                    return i
            raise RuntimeError(f"All {self.max_envs} environment slots are allocated")

    def release_env_id(self, env_id: int):
        """释放环境 ID"""
        with self._lock:
            self._allocated_ids.discard(env_id)

    def make_env_fn(self, env_id: int):
        """
        创建环境工厂函数（可 pickle）

        注意：返回的函数会在子进程中调用
        """

        def _create_env():
            return SmacV2EnvSafe(
                env_id=env_id,
                stagger_delay=self.stagger_delay * env_id,
                **self.env_kwargs,
            )

        return _create_env


# 便捷的模块级工厂实例
_default_factory = None


def get_smac_env_factory(max_envs: int = 8, **kwargs) -> SmacEnvFactory:
    """获取或创建默认的环境工厂"""
    global _default_factory
    if _default_factory is None or _default_factory.max_envs < max_envs:
        _default_factory = SmacEnvFactory(max_envs=max_envs, **kwargs)
    return _default_factory

