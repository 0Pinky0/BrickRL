import time


class Timer:
    """
    用于计时代码块的上下文管理器。

    使用示例:
        with Timer() as t:
            # 需要计时的代码
            time.sleep(1)

        print(f"耗时: {t.elapsed:.4f} 秒")
    """

    def __init__(self):
        self.elapsed = 0.0
        self._start = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.elapsed = time.perf_counter() - self._start
