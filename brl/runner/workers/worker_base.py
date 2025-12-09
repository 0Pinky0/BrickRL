from typing import Optional, Type

import torch.multiprocessing as mp


class WorkerBase:
    """
    Workers that handle specific tasks on subprocess.
    """

    def __init__(
            self,
            worker_name: str,
            shutdown_event: Type[mp.Event],
    ):
        self.shutdown_event = shutdown_event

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

    def _worker_step(self):
        """Main worker loop logics."""
        pass

    def _on_shutdown(self):
        """Handle events on work loop shutdown. (close envs, report status, etc.)"""
        pass

    def _run(self):
        """Main worker loop (runs in subprocess)."""
        self._on_start()
        print(f"[{self._worker_name}] Started")

        try:
            while not self.shutdown_event.is_set():
                # Collect batch of requests
                self._worker_step()

        except Exception as e:
            print(f"[{self._worker_name}] Error: {e}")
            import traceback
            traceback.print_exc()

        finally:
            self._on_shutdown()
            print(f"[{self._worker_name}] Shutting down")
