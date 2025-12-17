import time
import queue
import logging
from collections import deque, defaultdict
import numpy as np
import torch.multiprocessing as mp
from torch.utils.tensorboard import SummaryWriter
from typing import Optional

from .worker_base import Worker

class StatsWorker(Worker):
    def __init__(
            self,
            report_queue: mp.Queue,
            shutdown_event: mp.Event,
            log_dir: str,
            log_interval_seconds: int = 5,
            smooth_window: int = 100,
            logger: Optional[logging.Logger] = None,
    ):
        super().__init__('StatsWorker', shutdown_event, logger=logger)
        self.report_queue = report_queue
        self.log_dir = log_dir
        self.log_interval = log_interval_seconds
        self.smooth_window = smooth_window
        
        # Local aggregation buffer
        # key -> {'values': deque(...), 'agg': str}
        self.metrics_buffer = {} 
        self.global_step_tracker = {}  # Tracks latest step for components
        
        # SPS statistics
        self.last_log_time = time.time()
        self.samples_collected = 0
        self.total_samples_collected = 0
        self.tb_writer: Optional[SummaryWriter] = None

    def _on_start(self):
        self.tb_writer = SummaryWriter(log_dir=self.log_dir)
        # Initialize buffer here if needed, or handle dynamically

    def _on_work(self):
        # 1. Drain queue as much as possible (Batch processing)
        start_drain = time.time()
        while True:
            try:
                # Process for at most 0.1s or until queue is empty
                if time.time() - start_drain > 0.1:
                    break
                
                payload = self.report_queue.get_nowait()
                self._process_message(payload)
            except queue.Empty:
                break
            except Exception as e:
                self._logger.error(f"Error processing message: {e}")
                break
                
        # 2. Flush to backend periodically
        if time.time() - self.last_log_time > self.log_interval:
            self._flush_metrics()

    def _process_message(self, payload):
        data = payload['data']
        source = payload['source']
        
        key = data.get('key')
        value = data.get('value')
        step = data.get('step', None)
        agg_method = data.get('agg', 'mean')
        
        # Record Global Step (usually from Learner)
        if step is not None and 'Learner' in source:
            self.global_step_tracker['train_step'] = step
            
        # Special handling: Sample count (for SPS)
        if key == 'env_steps':
            self.samples_collected += value
            self.total_samples_collected += value
            # Note: We don't return here anymore, because we might want to log total_steps
            # But let's keep env_steps as a special internal counter for SPS
            # If user wants to log CollectedSteps, they should report it separately or we derive it
            return
            
        # Store in buffer
        if key and value is not None:
            if key not in self.metrics_buffer:
                self.metrics_buffer[key] = {
                    'values': deque(maxlen=self.smooth_window),
                    'agg': agg_method
                }
            
            # If aggregation method changed, update it (last wins)
            if self.metrics_buffer[key]['agg'] != agg_method:
                self.metrics_buffer[key]['agg'] = agg_method
                
            self.metrics_buffer[key]['values'].append(value)

    def _flush_metrics(self):
        if self.tb_writer is None:
            return

        now = time.time()
        dt = now - self.last_log_time
        current_step = self.global_step_tracker.get('train_step', 0)
        
        # 1. Calculate SPS
        sps = self.samples_collected / dt if dt > 0 else 0
        self.tb_writer.add_scalar('System/SPS', sps, current_step)
        self.tb_writer.add_scalar('System/CollectedSteps', self.total_samples_collected, current_step)
        
        self._logger.info(f"SPS: {sps:.2f}, Global Step: {current_step}, Total Samples: {self.total_samples_collected}")
        self.samples_collected = 0  # Reset count
        
        # 2. Write aggregated metrics
        for key, entry in self.metrics_buffer.items():
            values = entry['values']
            agg = entry['agg']
            
            if not values:
                continue
            
            val_list = list(values)
            if agg == 'mean':
                scalar_val = np.mean(val_list)
            elif agg == 'sum':
                scalar_val = np.sum(val_list)
            elif agg == 'max':
                scalar_val = np.max(val_list)
            elif agg == 'min':
                scalar_val = np.min(val_list)
            elif agg == 'last':
                scalar_val = val_list[-1]
            else:
                scalar_val = np.mean(val_list) # fallback
                
            self.tb_writer.add_scalar(f'Metrics/{key}', scalar_val, current_step)
            
            # For sum/min/max, we might want to clear the buffer after logging?
            # For now, let's keep the window logic consistent.
            # But strictly speaking, if I report 'loss' every step and want mean(loss) over 10s, window is fine.
            # If I report 'episode_reward', mean over window is also fine.
            # If I report 'batch_size' and agg='sum', window sum doesn't make sense unless it's "sum in this interval".
            
            # If we want "sum since last log", we should clear the buffer.
            # But our buffer is a deque with maxlen.
            # Let's assume 'sum' means 'sum of recent window'.
            pass
            
        self.last_log_time = now
        
    def _on_shutdown(self):
        if self.tb_writer:
            self.tb_writer.close()

