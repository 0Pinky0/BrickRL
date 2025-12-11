import logging
from typing import Optional, Type

import torch.multiprocessing as mp
from ...utils import logger as brl_logger


class Worker:
    """
    Workers that handle specific tasks on subprocess.
    """

    def __init__(
            self,
            worker_name: str,
            shutdown_event: Type[mp.Event],
            logger: Optional[logging.Logger] = None,
    ):
        self.shutdown_event = shutdown_event

        self._logger = logger or brl_logger
        self._worker_name = worker_name
        self._process: Optional[mp.Process] = None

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
        self._on_start()
        self._logger.info(f"[{self._worker_name}] Started")

        try:
            while not self.shutdown_event.is_set():
                self._on_work()

        except Exception as e:
            self._logger.info(f"[{self._worker_name}] Error: {e}")
            import traceback
            traceback.print_exc()

        finally:
            self._on_shutdown()
            self._logger.info(f"[{self._worker_name}] Shutting down")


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
