import logging
from typing import Any

from absl import logging as absl_logging
import subprocess
import time


def parse_dims(env_info: dict[str, Any]) -> dict[str, int]:
    obs_size = env_info['obs_shape']
    state_size = env_info['state_shape']

    num_ally = obs_size['ally_mask'][-1]
    num_enemy = obs_size['enemy_mask'][-1]
    obs_dim_own = obs_size['own'][-1] + obs_size['move'][-1]
    obs_dim_ally = obs_size['ally'][-1]
    obs_dim_enemy = obs_size['enemy'][-1]
    state_dim_own = state_size['own'][-1] + state_size['last_action'][-1]
    state_dim_ally = state_size['allies'][-1] + state_size['last_action'][-1]
    state_dim_enemy = state_size['enemies'][-1]
    num_agents = num_ally + 1
    num_actions = env_info['n_actions']

    return {
        'num_agents': num_agents,
        'num_actions': num_actions,
        'num_ally': num_ally,
        'num_enemy': num_enemy,
        'obs_dim_own': obs_dim_own,
        'obs_dim_ally': obs_dim_ally,
        'obs_dim_enemy': obs_dim_enemy,
        'state_dim_own': state_dim_own,
        'state_dim_ally': state_dim_ally,
        'state_dim_enemy': state_dim_enemy,
    }


def setup_sc2_env():
    absl_logging.set_verbosity(absl_logging.ERROR)
    absl_logging.set_stderrthreshold('error')
    logging.basicConfig(level=logging.INFO)
    # logging.getLogger('absl').setLevel(logging.ERROR)


def cleanup_sc2_processes(max_retries=3, wait_time=2):
    """
    清理残留的 StarCraft II 进程
    """
    # 检查剩余进程
    result = subprocess.run(
        'ps aux | grep SC2_x64 | grep -v grep | wc -l',
        shell=True,
        capture_output=True,
        text=True,
    )
    remaining = int(result.stdout.strip() or '0')
    if remaining == 0:
        return True

    print('=' * 50)
    for attempt in range(max_retries):
        print(f'正在清理残留的 {remaining} 个 SC2 进程...')
        # 使用 pkill 清理（不捕获输出，直接丢弃）
        subprocess.run(
            ['pkill', '-9', '-f', 'SC2_x64'],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

        # 使用 killall 清理（备选）
        subprocess.run(
            ['killall', '-9', 'SC2_x64'],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

        time.sleep(wait_time)

        # 检查剩余进程
        result = subprocess.run(
            'ps aux | grep SC2_x64 | grep -v grep | wc -l',
            shell=True,
            capture_output=True,
            text=True,
        )
        remaining = int(result.stdout.strip() or '0')

        if remaining == 0:
            print(f'✓ SC2 进程({remaining})清理完成！')
            print('=' * 50)
            return True
        else:
            print(f'  尝试 {attempt + 1}/{max_retries}: 仍有 {remaining} 个进程')

    print(f'✗ 警告: 清理后仍有 {remaining} 个 SC2 进程')
    print('=' * 50)
    return False
