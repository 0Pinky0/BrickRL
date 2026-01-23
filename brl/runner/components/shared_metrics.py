import ctypes
import multiprocessing as mp

class SharedMetrics:
    """
    Shared memory storage for high-frequency metrics access.
    
    Allows RecordWorker to broadcast metrics (env_step, train_step, etc.)
    so other workers can read them without blocking IPC queries.
    """
    
    def __init__(self):
        # Define shared values
        self._env_step = mp.Value(ctypes.c_long, 0)
        self._train_step = mp.Value(ctypes.c_long, 0)
        self._rollout_return = mp.Value(ctypes.c_double, 0.0)
        self._eval_return = mp.Value(ctypes.c_double, 0.0)
        
        # Mapping for easy access
        self._metrics = {
            'env_step': self._env_step,
            'train_step': self._train_step,
            'Rollout/episode_return': self._rollout_return,
            'Eval/episode_return': self._eval_return,
        }

        # Manager for dynamic metrics (Slow path, but extensible)
        self._manager = mp.Manager()
        self._dynamic_metrics = self._manager.dict()

    def close(self):
        """Release manager resources (best-effort)."""
        if self._manager is None:
            return
        try:
            self._manager.shutdown()
        except Exception:
            pass

    def __getstate__(self):
        state = self.__dict__.copy()
        # Manager is not picklable; keep proxy dict for workers.
        state["_manager"] = None
        return state

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def update(self, key: str, value: float | int):
        """Update a metric value (Called by RecordWorker)."""
        if key in self._metrics:
            self._metrics[key].value = value
        else:
            self._dynamic_metrics[key] = value

    def get(self, key: str) -> float | int:
        """Get a metric value (Called by Readers)."""
        if key in self._metrics:
            return self._metrics[key].value
        return self._dynamic_metrics.get(key, 0)
