import logging
import threading
import time
from typing import Optional, Type, Dict, Any
import queue

import torch.multiprocessing as mp

from ...utils import logger as brl_logger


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
            logger: Optional[logging.Logger] = None,
    ):
        self.worker_id = self.WorkerIdCounter.get_next_id(worker_name)
        self.shutdown_event = shutdown_event
        self.report_queue = report_queue

        self._logger = logger or brl_logger
        self._worker_name = f'{worker_name}-{self.worker_id}'
        self._process: Optional[mp.Process] = None
        # Ready barrier: set in subprocess after _on_start() completes.
        # NOTE: This Event is created in the parent process and shared with the subprocess.
        self._ready_event = mp.Event()

    def report(
            self,
            key: str,
            value: float | int,
            step: Optional[int] = None,
            agg: str = "mean",
            **kwargs
    ):
        """
        Send statistical data to StatsWorker.

        Args:
            key: Metric name (e.g., 'loss', 'episodic_return').
            value: Metric value.
            step: (Optional) Global step associated with this metric.
            agg: Aggregation method ('mean', 'sum', 'max', 'last'). Default is 'mean'.
            **kwargs: Extra fields (e.g., 'type').
        """
        if self.report_queue is None:
            return

        data = {
            'key': key,
            'value': value,
            'step': step,
            'agg': agg,
        }
        data.update(kwargs)

        payload = {
            'source': self._worker_name,
            'timestamp': time.time(),
            'data': data
        }

        try:
            # Use put_nowait to avoid blocking the worker process
            self.report_queue.put_nowait(payload)
        except queue.Full:
            pass  # Drop log if queue is full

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
            self._logger.info(f"[{self._worker_name}] Started")
        except BaseException as e:
            self._logger.info(f"[{self._worker_name}] Failed to start: {type(e).__name__}: {e}")
            return

        try:
            while not self.shutdown_event.is_set():
                self._on_work()

        except BaseException as e:
            # Don't dump a full traceback for clean shutdown paths; just log.
            self._logger.info(f"[{self._worker_name}] Stopped due to: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()

        finally:
            self._logger.info(f"[{self._worker_name}] Shutting down")
            self._on_shutdown()


class WorkerPool:
    """
    Pool of workers for distributed inference.
    """
    worker_cls: Type[Worker]

    def __init__(
            self,
            num_workers: int,
            **worker_kwargs,
    ):
        self.num_workers = num_workers

        self._shutdown_event = mp.Event()

        # Create workers
        self._workers = []
        for i in range(self.num_workers):
            worker = self.worker_cls(
                shutdown_event=self._shutdown_event,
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
        return all(w.wait_ready(timeout=timeout) for w in self._workers)
