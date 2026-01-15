import queue
import time
from collections import deque
from typing import Optional

import numpy as np
import torch.multiprocessing as mp
from torch.utils.tensorboard import SummaryWriter

from ..components import SharedMetrics
from .worker_base import Worker


class RecordWorker(Worker):
    def __init__(
            self,
            report_queue: mp.Queue,
            shutdown_event: mp.Event,
            log_dir: str,
            shared_metrics: Optional[SharedMetrics] = None,
            log_interval_seconds: float = 2.5,
            smooth_window: int = 100,
    ):
        super().__init__('RecordWorker', shutdown_event, report_queue, shared_metrics)
        self.log_dir = log_dir
        self.log_interval = log_interval_seconds
        self.smooth_window = smooth_window

        # Local aggregation buffer
        self.metrics_buffer = {}
        self.global_step_tracker = {}  # Tracks latest step for components

        # SPS statistics
        self.log_step = 0
        self.last_step = 0
        self.writer: Optional[SummaryWriter] = None
        self.last_log_time = time.time()

    def _on_start(self):
        self.allocate_resource(niceness=20)
        self.writer = SummaryWriter(log_dir=self.log_dir)
        self.last_log_time = time.time()

    def _on_work(self):
        if time.time() - self.last_log_time > self.log_interval:
            self._flush_metrics()
        
        # Process reports
        try:
            while True:
                payload = self.report_queue.get_nowait()
                self._process_message(payload)
        except queue.Empty:
            pass
        except Exception as e:
            self.logger.error(f'[{self._worker_name}] Error processing message: {e}')

    def _process_report(self, data):
        key, value, agg_method, step_type = data

        if self.shared_metrics:
            self.shared_metrics.update(key, value)

        if agg_method == 'none':
            cur_step = self.global_step_tracker.get(step_type, 0)
            self.writer.add_scalar(key, value, cur_step)
            
            # Also store the latest value for querying
            if key not in self.metrics_buffer:
                self.metrics_buffer[key] = {
                    'values': deque(maxlen=1),  # Only keep latest
                    'agg': 'none',
                    'step_type': step_type,
                }
            self.metrics_buffer[key]['values'].append(value)
            return

        # Store in buffer
        if key and value is not None:
            if key not in self.metrics_buffer:
                window_size = self.smooth_window
                if '_' in agg_method:
                    agg_method, window_size = agg_method.split('_')[:2]
                    window_size = int(window_size)
                self.metrics_buffer[key] = {
                    'values': deque(maxlen=window_size),
                    'agg': agg_method,
                    'step_type': step_type,
                }
            self.metrics_buffer[key]['values'].append(value)

    def _process_step(self, data):
        step_count, step_type = data
        cur_step = self.global_step_tracker.get(step_type, 0)
        new_step = cur_step + step_count
        self.global_step_tracker[step_type] = new_step
        
        if self.shared_metrics:
            self.shared_metrics.update(step_type, new_step)

    def _process_message(self, payload: dict):
        method = payload['method']
        data = payload['data']
        match method:
            case 'report':
                self._process_report(data)
            case 'step':
                self._process_step(data)

    def _flush_metrics(self):
        if self.writer is None:
            return

        now = time.time()
        dt = now - self.last_log_time

        # 1. Calculate SPS
        train_step = self.global_step_tracker.get('train_step', 0)
        env_step = self.global_step_tracker.get('env_step', 0)
        sps = (env_step - self.last_step) / dt if dt > 0 else 0
        self.writer.add_scalar('System/FPS', sps, self.log_step)

        self.logger.info(f'FPS: {sps:.2f}, Trained Step: {train_step}, Env step: {env_step}')
        self.last_step = env_step  # Reset count

        # 2. Write aggregated metrics
        for key, step in self.global_step_tracker.items():
            self.writer.add_scalar(f'Global/{key}', step, self.log_step)
        for key, entry in self.metrics_buffer.items():
            values = entry['values']
            agg_method = entry['agg']
            step_type = entry['step_type']
            current_step = self.global_step_tracker.get(step_type, 0)

            if not values:
                continue

            val_list = list(values)
            match agg_method:
                case 'mean':
                    scalar_val = np.mean(val_list)
                case 'sum':
                    scalar_val = np.sum(val_list)
                case _:
                    scalar_val = np.mean(val_list)

            self.writer.add_scalar(key, scalar_val, current_step)

        self.last_log_time = now
        self.log_step += 1

    def _on_shutdown(self):
        if self.writer:
            self.writer.close()
