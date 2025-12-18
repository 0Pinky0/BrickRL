import time
from collections import deque
import statistics as stats

from enum import Enum


class _Aggregator(Enum):
    mean = 0
    sum = 1


class Metric:
    def __init__(
            self,
            window_size: float,
            window_type: str = 'time',
            aggregator: str = 'mean'):
        """
        window_size: 时间窗口秒数或计数窗口大小
        window_type: "time" 或 "count"
        agg: "mean" | "sum" | "max" | "min" | "last"
        """
        self.window_size = window_size
        self.window_type = window_type
        self.agg = aggregator
        self.values = deque()  # 存 (timestamp, value)

    def add(self, value: float):
        now = time.time()
        self.values.append((now, value))
        self._trim(now)

    def _trim(self, now: float):
        if self.window_type == 'time':
            threshold = now - self.window_size
            while self.values and self.values[0][0] < threshold:
                self.values.popleft()
        else:  # count window
            while len(self.values) > self.window_size:
                self.values.popleft()

    def aggregate(self):
        if not self.values:
            return None
        vals = [v for _, v in self.values]
        if self.agg == 'mean':
            return stats.fmean(vals)
        if self.agg == 'sum':
            return sum(vals)
        if self.agg == 'last':
            return vals[-1]
        return stats.fmean(vals)  # fallback
