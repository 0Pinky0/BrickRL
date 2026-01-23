import queue
import threading
from typing import Optional, Type

import psutil
import torch
import torch.multiprocessing as mp

from ..utils import logger as brl_logger
from ..components import SharedMetrics


class Worker:
    """
    Workers that handle specific tasks on subprocess.
    """

    class WorkerIdCounter:
        _id_book: dict[str, int] = dict()
        _lock = threading.Lock()

        @classmethod
        def get_next_id(cls, worker_name: str) -> int:
            with cls._lock:
                next_id = cls._id_book.get(worker_name, 0)
                cls._id_book[worker_name] = next_id + 1
                return next_id

    def __init__(
            self,
            worker_name: str,
            shutdown_event: Type[mp.Event],
            report_queue: Optional[mp.Queue] = None,
            shared_metrics: Optional[SharedMetrics] = None,
    ):
        self.worker_id = self.WorkerIdCounter.get_next_id(worker_name)
        self.shutdown_event = shutdown_event
        self.report_queue = report_queue
        self.shared_metrics = shared_metrics

        self.logger = brl_logger
        self._worker_name = f'{worker_name}-{self.worker_id}'
        self._process: Optional[mp.Process] = None
        # Ready barrier: set in subprocess after _on_start() completes.
        # NOTE: This Event is created in the parent process and shared with the subprocess.
        self._ready_event = mp.Event()
        self._dropped_steps = 0
        self._dropped_reports = 0

    def query_metric(self, key: str, timeout: float = 1.0) -> Optional[float | int]:
        """
        Query a metric from SharedMetrics.
        
        Args:
            key: Metric key to query (e.g. 'train_step', 'Rollout/episode_return')
            timeout: Ignored, kept for compatibility
            
        Returns:
            Metric value or None if shared_metrics is not available
        """
        if self.shared_metrics is None:
            return None

        return self.shared_metrics.get(key)

    def allocate_resource(self, niceness: int, bind_cpu: bool = False, reverse: bool = False):
        torch.set_num_threads(1)
        torch.multiprocessing.set_sharing_strategy('file_system')
        if bind_cpu:
            try:
                p = psutil.Process()
                # 关键修改：获取当前进程允许使用的 CPU 列表，而不是机器总核数
                if hasattr(p, 'cpu_affinity'):
                    available_cpus = p.cpu_affinity()

                    if available_cpus:
                        # 1. 计算在可用列表中的索引
                        cpu_index = self.worker_id
                        if reverse:
                            cpu_index = -cpu_index
                        cpu_index = cpu_index % len(available_cpus)
                        # 2. 从列表中取出真实的 CPU ID（可能是 0, 1，也可能是 32, 33 等）
                        cpu_to_bind = available_cpus[cpu_index]

                        p.cpu_affinity([cpu_to_bind])
                        # self.logger.info(
                        #     f'[{self._worker_name}] Bound to CPU Core: {cpu_to_bind} (Available: {available_cpus})')
                    else:
                        self.logger.warning(
                            f'[{self._worker_name}] Could not determine available CPUs (affinity list empty).')
                else:
                    self.logger.warning(f'[{self._worker_name}] System does not support cpu_affinity.')

            except Exception as e:
                self.logger.warning(f'[{self._worker_name}] Failed to set CPU affinity: {e}')
        try:
            psutil.Process().nice(niceness)
        except psutil.AccessDenied:
            self.logger.warning(f'[{self._worker_name}] Low niceness requires sudo!')

    def advance_step(
            self,
            step_count: int,
            step_type: str = 'env_step',
    ):
        data = (
            step_count,
            step_type,
        )
        payload = {
            'method': 'step',
            'data': data,
        }
        self._put_report(payload, kind='step')

    def report(
            self,
            tag: str,
            key: str,
            value: float | int,
            step_type: str = 'env_step',
            agg_method: str = 'none',
    ):
        """
        Send statistical data to StatsWorker.

        Args:
            tag: Metric tag.
            key: Metric name (e.g., 'loss', 'episodic_return').
            value: Metric value.
            agg_method: Aggregation method ('none', 'sum', 'mean'). Default is 'none'.
            step_type: ('none', 'train_step', 'collected_step', 'episode_num')
        """
        if self.report_queue is None:
            return

        if '/' in key:
            tag, key = key.split('/')[:2]
        data = (
            f'{tag}/{key}',
            value,
            agg_method,
            step_type,
        )
        payload = {
            'method': 'report',
            'data': data,
        }
        self._put_report(payload, kind='report')

    def _put_report(self, payload: dict, kind: str):
        if self.report_queue is None:
            return
        try:
            # Use put_nowait to avoid blocking the worker process
            self.report_queue.put_nowait(payload)
        except queue.Full:
            try:
                # Short retry to smooth temporary spikes.
                self.report_queue.put(payload, timeout=0.05)
                return
            except queue.Full:
                self._log_dropped(kind=kind)  # Drop log if queue is full

    def _log_dropped(self, kind: str):
        if kind == 'step':
            self._dropped_steps += 1
            count = self._dropped_steps
            metric_key = 'System/dropped_steps'
        else:
            self._dropped_reports += 1
            count = self._dropped_reports
            metric_key = 'System/dropped_reports'
        if self.shared_metrics is not None:
            try:
                self.shared_metrics.update(metric_key, count)
            except Exception:
                pass
        if count == 1 or count % 1000 == 0:
            self.logger.warning(
                f'[{self._worker_name}] Dropped {count} "{kind}" messages (queue full)'
            )

    def start(self):
        """Start worker process."""
        self._process = mp.Process(
            target=self._run,
            name=self._worker_name,
        )
        self._process.start()

    def join(self, timeout: Optional[float] = None):
        """Wait for worker process to finish."""
        if self._process is not None:
            self._process.join(timeout)

    def terminate(self):
        """Terminate worker process."""
        if self._process is not None and self._process.is_alive():
            self._process.terminate()

    def wait_ready(self, timeout: Optional[float] = None) -> bool:
        """Wait until the worker finished initialization in its subprocess."""
        return self._ready_event.wait(timeout)

    def _on_start(self):
        """Handle events before work loop start. (initialize model, create envs, etc.)"""
        pass

    def _on_shutdown(self):
        """Handle events on work loop shutdown. (close envs, report status, etc.)"""
        pass

    def _on_work(self):
        """Main worker loop logics."""
        pass

    def _run(self):
        """Main worker loop (runs in subprocess)."""
        # Let the main process handle Ctrl+C. This prevents noisy KeyboardInterrupt
        # tracebacks from blocking calls (Queue.get/Event.wait) inside subprocesses.
        try:
            import signal
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        except Exception:
            pass

        try:
            self._on_start()
            self._ready_event.set()
            self.logger.info(f'[{self._worker_name}] Started')
        except BaseException as e:
            self.logger.info(f'[{self._worker_name}] Failed to start: {type(e).__name__}: {e}')
            return

        try:
            while not self.shutdown_event.is_set():
                try:
                    self._on_work()
                except (FileNotFoundError, ConnectionRefusedError, BrokenPipeError):
                    # Resource manager might be closed by parent process during shutdown
                    if self.shutdown_event.is_set():
                        break
                    raise  # Re-raise if not shutting down

        except BaseException as e:
            # Don't dump a full traceback for clean shutdown paths; just log.
            self.logger.info(f'[{self._worker_name}] Stopped due to: {type(e).__name__}: {e}')
            import traceback
            traceback.print_exc()

        finally:
            self.logger.info(f'[{self._worker_name}] Shutting down')
            self._on_shutdown()


class WorkerPool:
    """
    Pool of workers for distributed inference.
    """
    worker_cls: Type[Worker]

    def __init__(
            self,
            num_workers: int,
            shared_metrics: Optional[SharedMetrics] = None,
            **worker_kwargs,
    ):
        self.num_workers = num_workers
        self.shared_metrics = shared_metrics

        self._shutdown_event = mp.Event()
        self._workers = []

        self.init_workers(**worker_kwargs)

    def init_workers(self, **worker_kwargs):
        # Create workers
        for i in range(self.num_workers):
            worker = self.worker_cls(
                shutdown_event=self._shutdown_event,
                shared_metrics=self.shared_metrics,
                **worker_kwargs,
            )
            self._workers.append(worker)

    def start(self):
        """Start all inference workers."""
        for worker in self._workers:
            worker.start()

    def shutdown(self, timeout: float = 5.0):
        """Shutdown all inference workers."""
        self._shutdown_event.set()

        for worker in self._workers:
            worker.join(timeout=timeout / self.num_workers)

        # Force terminate any remaining
        for worker in self._workers:
            worker.terminate()

    def wait_ready(self, timeout: Optional[float] = None) -> bool:
        """Wait until all workers finished initialization."""
        if not self._workers:
            return True
        per_worker = None
        if timeout is not None:
            per_worker = timeout / max(1, len(self._workers))
        return all(w.wait_ready(timeout=per_worker) for w in self._workers)
