import subprocess
import time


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
