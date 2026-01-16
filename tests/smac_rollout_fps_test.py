import argparse
import math
import queue
import threading
import time
from collections import defaultdict

import torch
import torch.multiprocessing as mp
from tensordict import TensorDict

from brl.runner.components import RolloutBuffer
from brl.runner.components.shared_metrics import SharedMetrics
from brl.runner.workers import RolloutWorkerPool
from brl.runner.workers.worker_base import Worker, WorkerPool
from examples.envs.smacv1 import SMACv1


def build_env_creator(map_name: str):
    def _creator():
        return SMACv1(map_name=map_name)

    return _creator


def build_sample_recipe(env_creator):
    env = env_creator()
    try:
        observation, _ = env.reset()
        action = env.action_space.sample()
    finally:
        env.close()
        del env
    return {
        "observation": observation,
        "action": action,
        "reward": torch.zeros((), dtype=torch.float32),
        "terminated": torch.zeros((), dtype=torch.bool),
        "truncated": torch.zeros((), dtype=torch.bool),
        "valid": torch.zeros((), dtype=torch.bool),
        "worker_id": torch.zeros((), dtype=torch.int64),
    }


def sample_random_legal_actions(avail_actions: torch.Tensor) -> torch.Tensor:
    mask = avail_actions.to(torch.bool)
    if mask.numel() == 0:
        return torch.zeros(avail_actions.shape[:-1], dtype=torch.long)
    rand = torch.rand_like(avail_actions, dtype=torch.float32)
    rand = rand.masked_fill(~mask, -1.0)
    actions = rand.argmax(dim=-1)
    return actions.to(torch.long)


class RandomLegalInferenceWorker(Worker):
    def __init__(
        self,
        replay_buffer: RolloutBuffer,
        inference_batch_size: int,
        shutdown_event: mp.Event,
        report_queue: mp.Queue | None = None,
        shared_metrics: SharedMetrics | None = None,
        max_wait_time: float = 0.01,
        min_batch_ratio: float = 0.5,
    ):
        super().__init__("RandomInferenceWorker", shutdown_event, report_queue, shared_metrics)
        self._replay_buffer = replay_buffer
        self._inference_batch_size = inference_batch_size
        self._max_wait_time = max_wait_time
        self._min_batch_size = max(1, int(inference_batch_size * min_batch_ratio))

    def _on_start(self):
        return

    def _collect_requests(self) -> list[int]:
        processed_traj = [self._replay_buffer.fetch_action_request()]
        start_time = time.time()
        while len(processed_traj) < self._inference_batch_size:
            elapsed = time.time() - start_time
            if elapsed >= self._max_wait_time and len(processed_traj) >= self._min_batch_size:
                break
            remaining_time = max(0.001, self._max_wait_time - elapsed)
            try:
                request_traj = self._replay_buffer.fetch_action_request(
                    block=True,
                    timeout=remaining_time,
                )
                processed_traj.append(request_traj)
            except queue.Empty:
                if len(processed_traj) >= self._min_batch_size:
                    break
        return processed_traj

    def _on_work(self):
        processed_traj = self._collect_requests()
        traj_indices = torch.tensor(processed_traj, dtype=torch.long)
        batch = self._replay_buffer.get_batch(traj_indices)
        avail_actions = batch["observation", "avail_actions"]
        actions = sample_random_legal_actions(avail_actions)
        agent_outputs = TensorDict({"action": actions}, batch.batch_size)
        self._replay_buffer.write_actions(traj_indices, agent_outputs)
        for traj_idx in traj_indices.tolist():
            self._replay_buffer._action_ready_events[traj_idx].set()


class RandomLegalInferenceWorkerPool(WorkerPool):
    worker_cls = RandomLegalInferenceWorker

    def __init__(
        self,
        num_workers: int,
        replay_buffer: RolloutBuffer,
        inference_batch_size: int,
        report_queue: mp.Queue | None = None,
        shared_metrics: SharedMetrics | None = None,
        max_wait_time: float = 0.01,
        min_batch_ratio: float = 0.5,
    ):
        self._shutdown_event = mp.Event()
        super().__init__(
            num_workers,
            replay_buffer=replay_buffer,
            inference_batch_size=inference_batch_size,
            report_queue=report_queue,
            shared_metrics=shared_metrics,
            max_wait_time=max_wait_time,
            min_batch_ratio=min_batch_ratio,
        )


class StepAggregator(threading.Thread):
    def __init__(self, report_queue: mp.Queue, shared_metrics: SharedMetrics, stop_event: threading.Event):
        super().__init__(daemon=True)
        self._report_queue = report_queue
        self._shared_metrics = shared_metrics
        self._stop_event = stop_event
        self._global_steps = defaultdict(int)

    def run(self):
        while not self._stop_event.is_set():
            try:
                payload = self._report_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if payload.get("method") == "step":
                step_count, step_type = payload["data"]
                self._global_steps[step_type] += step_count
                self._shared_metrics.update(step_type, self._global_steps[step_type])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark SMAC RolloutBuffer + RolloutWorkerPool FPS with random legal actions."
    )
    parser.add_argument("--map-name", type=str, default="8m", help="SMAC map name.")
    parser.add_argument("--num-rollout-envs", type=int, default=1, help="Number of rollout envs.")
    parser.add_argument(
        "--rollout-slots-per-worker",
        type=int,
        default=1,
        help="Number of env slots per rollout worker.",
    )
    parser.add_argument("--num-actors", type=int, default=1, help="Number of inference workers.")
    parser.add_argument("--sequence-length", type=int, default=32, help="Rollout sequence length.")
    parser.add_argument("--sequence-overlap", type=int, default=0, help="Sequence overlap.")
    parser.add_argument("--rollout-buffer-scale", type=float, default=2.5, help="Buffer scale vs env count.")
    parser.add_argument("--infer-batch-size", type=int, default=None, help="Inference batch size.")
    parser.add_argument("--warmup-seconds", type=float, default=5.0, help="Warmup seconds.")
    parser.add_argument("--measure-seconds", type=float, default=10.0, help="Measure window seconds.")
    parser.add_argument("--min-fps", type=float, default=50.0, help="Minimum total FPS to pass.")
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        mp.set_start_method("spawn", force=False)
    except RuntimeError:
        pass

    env_creator = build_env_creator(args.map_name)
    sample_recipe = build_sample_recipe(env_creator)
    total_rollout_envs = args.num_rollout_envs * args.rollout_slots_per_worker
    capacity = math.ceil(args.rollout_buffer_scale * total_rollout_envs)
    rollout_buffer = RolloutBuffer(
        sample_recipe,
        capacity,
        args.sequence_length,
        args.sequence_overlap,
    )
    shared_metrics = SharedMetrics()
    report_queue = mp.Queue(maxsize=10000)

    stop_event = threading.Event()
    aggregator = StepAggregator(report_queue, shared_metrics, stop_event)
    aggregator.start()

    rollout_pool = RolloutWorkerPool(
        num_rollout_workers=args.num_rollout_envs,
        num_evaluate_workers=0,
        env_creator=env_creator,
        rollout_buffer=rollout_buffer,
        report_queue=report_queue,
        shared_metrics=shared_metrics,
        slot_count=args.rollout_slots_per_worker,
    )
    infer_batch_size = args.infer_batch_size or total_rollout_envs
    inference_pool = RandomLegalInferenceWorkerPool(
        args.num_actors,
        rollout_buffer,
        infer_batch_size,
        report_queue=report_queue,
        shared_metrics=shared_metrics,
    )

    try:
        rollout_pool.start()
        inference_pool.start()
        ready_timeout = 60.0
        if not rollout_pool.wait_ready(timeout=ready_timeout):
            raise RuntimeError("Rollout workers failed to initialize in time")
        if not inference_pool.wait_ready(timeout=ready_timeout):
            raise RuntimeError("Inference workers failed to initialize in time")

        time.sleep(args.warmup_seconds)
        start_step = shared_metrics.get("env_step")
        start_time = time.perf_counter()
        time.sleep(args.measure_seconds)
        end_time = time.perf_counter()
        end_step = shared_metrics.get("env_step")

        elapsed = max(1e-6, end_time - start_time)
        total_fps = (end_step - start_step) / elapsed
        per_env_fps = total_fps / max(1, total_rollout_envs)

        print(
            f"[SMAC RolloutBuffer] envs={total_rollout_envs} "
            f"actors={args.num_actors} total_fps={total_fps:.1f} "
            f"per_env_fps={per_env_fps:.1f}"
        )

        if total_fps < args.min_fps:
            raise AssertionError(
                f"FPS too low: {total_fps:.1f} < min_fps {args.min_fps:.1f}"
            )
    finally:
        inference_pool.shutdown()
        rollout_pool.shutdown()
        stop_event.set()
        aggregator.join(timeout=2.0)


if __name__ == "__main__":
    main()
