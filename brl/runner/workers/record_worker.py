import queue
import time
from collections import deque
from typing import Optional

import numpy as np
import torch.multiprocessing as mp
from torch.utils.tensorboard import SummaryWriter

from .worker_base import Worker


class RecordWorker(Worker):
    def __init__(
            self,
            report_queue: mp.Queue,
            shutdown_event: mp.Event,
            log_dir: str,
            query_queue: Optional[mp.Queue] = None,
            log_interval_seconds: float = 2.5,
            smooth_window: int = 100,
    ):
        super().__init__('RecordWorker', shutdown_event, report_queue)
        self.log_dir = log_dir
        self.log_interval = log_interval_seconds
        self.smooth_window = smooth_window
        self.query_queue = query_queue

        # Local aggregation buffer
        self.metrics_buffer = {}
        self.global_step_tracker = {}  # Tracks latest step for components

        # SPS statistics
        self.log_step = 0
        self.last_step = 0
        self.writer: Optional[SummaryWriter] = None
        self.last_log_time = time.time()

    def _on_start(self):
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

        # Process queries
        if self.query_queue is not None:
            try:
                while True:
                    query_payload = self.query_queue.get_nowait()
                    self._process_query(query_payload)
            except queue.Empty:
                pass
            except Exception as e:
                self.logger.error(f'[{self._worker_name}] Error processing query: {e}')

    def _process_query(self, payload):
        key, response_queue = payload
        value = None
        
        # Check step tracker first
        if key in self.global_step_tracker:
            value = self.global_step_tracker[key]
        # Then check metrics buffer
        elif key in self.metrics_buffer:
            entry = self.metrics_buffer[key]
            if entry['agg'] == 'none':
                # Return latest value for non-aggregated metrics
                if entry['values']:
                    value = entry['values'][-1]
            elif entry['values']:
                # Return smoothed value for aggregated metrics
                value = np.mean(entry['values'])
        
        try:
            response_queue.put(value)
        except Exception:
            pass

    def _process_report(self, data):
        key, value, agg_method, step_type = data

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
        self.global_step_tracker[step_type] = cur_step + step_count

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
