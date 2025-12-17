import argparse
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
from gymnasium.vector import AsyncVectorEnv

from benchmarks.BrickRL.envs.smacv2_gym_safe import SmacV2EnvSafe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure average step latency for SmacV2EnvSafe."
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=1,
        help="Number of environments to launch sequentially for the benchmark.",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=128,
        help="Number of timed environment steps per environment.",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=16,
        help="Warm-up steps per environment (not included in metrics).",
    )
    parser.add_argument(
        "--env-id-offset",
        type=int,
        default=0,
        help="Offset added to automatically assigned env ids.",
    )
    parser.add_argument(
        "--map-name",
        type=str,
        default="10gen_terran",
        help="SMACv2 map name.",
    )
    parser.add_argument(
        "--n-units",
        type=int,
        default=10,
        help="Number of ally units.",
    )
    parser.add_argument(
        "--n-enemies",
        type=int,
        default=11,
        help="Number of enemy units.",
    )
    parser.add_argument(
        "--stagger-delay",
        type=float,
        default=0.5,
        help="Per-env stagger delay to avoid simultaneous SC2 launches.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Environment reset seed.",
    )
    parser.add_argument(
        "--json-output",
        type=str,
        default=None,
        help="Optional path to dump benchmark metrics as JSON.",
    )
    parser.add_argument(
        "--vectorized",
        action="store_true",
        help="Use AsyncVectorEnv with num-envs environments stepped in parallel.",
    )
    return parser.parse_args()


def summarize_timings(timings_ms: List[float]) -> Dict[str, float]:
    arr = np.asarray(timings_ms, dtype=np.float64)
    percentiles = np.percentile(arr, [50, 90, 95, 99])
    return {
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "p50_ms": float(percentiles[0]),
        "p90_ms": float(percentiles[1]),
        "p95_ms": float(percentiles[2]),
        "p99_ms": float(percentiles[3]),
    }


def benchmark_env(
    env_id: int,
    num_steps: int,
    warmup_steps: int,
    seed: int,
    env_kwargs: dict,
) -> Dict[str, Any]:
    env = SmacV2EnvSafe(env_id=env_id, **env_kwargs)
    try:
        env.reset(seed=seed)
        # Warm up to exclude initialization jitter.
        for _ in range(warmup_steps):
            action = env.action_space.sample()
            _, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                env.reset(seed=seed)
        timings_ms: List[float] = []
        for _ in range(num_steps):
            action = env.action_space.sample()
            start = time.perf_counter()
            _, _, terminated, truncated, _ = env.step(action)
            elapsed = (time.perf_counter() - start) * 1e3
            timings_ms.append(elapsed)
            if terminated or truncated:
                env.reset(seed=seed)
        summary = summarize_timings(timings_ms)
        summary["env_id"] = env_id
        summary["num_steps"] = num_steps
        summary["warmup_steps"] = warmup_steps
        summary["seed"] = seed
        return summary
    finally:
        env.close()


def _make_env_fns(
    num_envs: int,
    env_id_offset: int,
    env_kwargs: Dict[str, Any],
) -> Tuple[List[int], List]:
    env_ids = []
    env_fns = []
    for idx in range(num_envs):
        env_id = env_id_offset + idx
        env_ids.append(env_id)

        def _init(env_id=env_id):
            return SmacV2EnvSafe(env_id=env_id, **env_kwargs)

        env_fns.append(_init)
    return env_ids, env_fns


def benchmark_vector_env(
    num_envs: int,
    num_steps: int,
    warmup_steps: int,
    seed: int,
    env_id_offset: int,
    env_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    env_ids, env_fns = _make_env_fns(num_envs, env_id_offset, env_kwargs)
    vec_env = AsyncVectorEnv(env_fns)

    def _maybe_reset_done(terminateds, truncateds):
        done_mask = np.logical_or(terminateds, truncateds)
        if np.any(done_mask):
            done_indices = np.where(done_mask)[0]
            vec_env.reset_done(done_indices)

    try:
        initial_seeds = [seed + env_id for env_id in env_ids]
        vec_env.reset(seed=initial_seeds)

        for _ in range(warmup_steps):
            action = vec_env.action_space.sample()
            _, _, terminateds, truncateds, _ = vec_env.step(action)
            _maybe_reset_done(terminateds, truncateds)

        vector_timings_ms: List[float] = []
        for _ in range(num_steps):
            action = vec_env.action_space.sample()
            start = time.perf_counter()
            _, _, terminateds, truncateds, _ = vec_env.step(action)
            elapsed = (time.perf_counter() - start) * 1e3
            vector_timings_ms.append(elapsed)
            _maybe_reset_done(terminateds, truncateds)

        vector_stats = summarize_timings(vector_timings_ms)
        per_env_stats = summarize_timings(
            [elapsed / num_envs for elapsed in vector_timings_ms]
        )
        return {
            "env_ids": env_ids,
            "vector_step_ms": vector_stats,
            "per_env_step_ms": per_env_stats,
            "num_envs": num_envs,
            "num_steps": num_steps,
            "warmup_steps": warmup_steps,
        }
    finally:
        vec_env.close()


def main():
    args = parse_args()
    env_kwargs = dict(
        map_name=args.map_name,
        n_units=args.n_units,
        n_enemies=args.n_enemies,
        stagger_delay=args.stagger_delay,
    )
    report_payload: Dict[str, Any]

    if args.vectorized:
        vec_stats = benchmark_vector_env(
            num_envs=args.num_envs,
            num_steps=args.num_steps,
            warmup_steps=args.warmup_steps,
            seed=args.seed,
            env_id_offset=args.env_id_offset,
            env_kwargs=env_kwargs,
        )
        vector_mean = vec_stats["vector_step_ms"]["mean_ms"]
        per_env_mean = vec_stats["per_env_step_ms"]["mean_ms"]
        per_env_fps = 1000.0 / per_env_mean if per_env_mean else float("inf")
        print(
            "[Vector] batch of {n} envs -> mean step: {mean:.3f} ms | std: {std:.3f} ms | "
            "p50/p95: {p50:.3f}/{p95:.3f} ms".format(
                n=args.num_envs,
                mean=vec_stats["vector_step_ms"]["mean_ms"],
                std=vec_stats["vector_step_ms"]["std_ms"],
                p50=vec_stats["vector_step_ms"]["p50_ms"],
                p95=vec_stats["vector_step_ms"]["p95_ms"],
            )
        )
        print(
            "[Per-env] implied latency: {mean:.3f} ms | std: {std:.3f} ms | "
            "p50/p95: {p50:.3f}/{p95:.3f} ms | ~{fps:.1f} FPS".format(
                mean=per_env_mean,
                std=vec_stats["per_env_step_ms"]["std_ms"],
                p50=vec_stats["per_env_step_ms"]["p50_ms"],
                p95=vec_stats["per_env_step_ms"]["p95_ms"],
                fps=per_env_fps,
            )
        )
        report_payload = {"mode": "vectorized", **vec_stats}
    else:
        per_env_stats = []
        for idx in range(args.num_envs):
            env_id = args.env_id_offset + idx
            stats = benchmark_env(
                env_id=env_id,
                num_steps=args.num_steps,
                warmup_steps=args.warmup_steps,
                seed=args.seed + env_id,
                env_kwargs=env_kwargs,
            )
            per_env_stats.append(stats)
            fps = 1000.0 / stats["mean_ms"] if stats["mean_ms"] else float("inf")
            print(
                "[Env {env_id}] mean: {mean:.3f} ms | std: {std:.3f} ms | "
                "p50/p95: {p50:.3f}/{p95:.3f} ms | ~{fps:.1f} FPS".format(
                    env_id=env_id,
                    mean=stats["mean_ms"],
                    std=stats["std_ms"],
                    p50=stats["p50_ms"],
                    p95=stats["p95_ms"],
                    fps=fps,
                )
            )

        means = [s["mean_ms"] for s in per_env_stats]
        overall_mean = float(np.mean(means)) if means else 0.0
        overall_std = float(np.std(means)) if len(means) > 1 else 0.0
        overall_fps = 1000.0 / overall_mean if overall_mean else float("inf")
        overall_summary = {
            "mean_ms": overall_mean,
            "std_ms": overall_std,
            "fps": overall_fps,
            "num_envs": args.num_envs,
        }
        print(
            f"[Overall] mean latency: {overall_mean:.3f} ms | std: {overall_std:.3f} ms | ~{overall_fps:.1f} FPS"
        )
        report_payload = {
            "mode": "sequential",
            "envs": per_env_stats,
            "overall": overall_summary,
        }

    if args.json_output:
        output_path = Path(args.json_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "args": vars(args),
            "results": report_payload,
        }
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[Report] Metrics written to {output_path}")


if __name__ == "__main__":
    main()

