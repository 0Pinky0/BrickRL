import queue as thread_queue

import torch.multiprocessing as mp

from brl.runner.components import SharedMetrics
from brl.runner.workers.worker_base import Worker


class DummyWorker(Worker):
    def _on_work(self):
        return


def test_dropped_reports_update_shared_metrics():
    report_queue = thread_queue.Queue(maxsize=1)
    shared_metrics = SharedMetrics()
    shutdown_event = mp.Event()
    worker = DummyWorker(
        worker_name="DummyWorker",
        shutdown_event=shutdown_event,
        report_queue=report_queue,
        shared_metrics=shared_metrics,
    )

    report_queue.put({"method": "noop", "data": None})

    worker.report(tag="Test", key="metric", value=1)
    worker.advance_step(step_count=1)

    assert shared_metrics.get("System/dropped_reports") == 1
    assert shared_metrics.get("System/dropped_steps") == 1
