"""
SMAC-specific test for the AsyncSampler.

This test measures the actual throughput improvement when using
the async sampler with SMACv2 environments.
"""
import argparse
import time
import json
from pathlib import Path
from typing import Dict, Any

import numpy as np

# Add parent to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from brl.runner import (
    AsyncSampler,
    SamplerConfig,
)
from envs.smacv2_gym_safe import SmacV2EnvSafe


def make_smac_env_factory(env_id_offset: int = 0, stagger_delay: float = 0.5):
    """Create a factory that generates unique SMAC env creators."""
    counter = [env_id_offset]  # Mutable counter
    
    def env_creator():
        env_id = counter[0]
        counter[0] += 1
        return SmacV2EnvSafe(
            env_id=env_id,
            map_name="10gen_terran",
            n_units=10,
            n_enemies=11,
            stagger_delay=stagger_delay,
        )
    
    return env_creator


def benchmark_async_sampler_smac(
    num_workers: int,
    num_envs_per_worker: int,
    rollout_len: int,
    num_batches: int,
    stagger_delay: float = 0.5,
) -> Dict[str, Any]:
    """Benchmark the async sampler with SMAC environments."""
    
    # Create env factory
    env_creator = make_smac_env_factory(
        env_id_offset=0,
        stagger_delay=stagger_delay,
    )
    
    config = SamplerConfig(
        env_creator=env_creator,
        num_workers=num_workers,
        num_envs_per_worker=num_envs_per_worker,
        rollout_len=rollout_len,
        worker_start_delay=stagger_delay + 0.5,  # Allow SC2 to start
    )
    
    batch_times = []
    batch_throughputs = []
    total_steps = 0
    
    print(f"Starting {num_workers} workers with {num_envs_per_worker} envs each...")
    print("This may take a moment as StarCraft II instances start up...")
    
    try:
        with AsyncSampler(config) as sampler:
            print(f"All {sampler.total_envs} environments ready!")
            print(f"Collecting {num_batches} batches...")
            
            for i, (batch, stats) in enumerate(sampler.collect_batches(num_batches=num_batches)):
                batch_times.append(stats["collection_time_s"])
                total_steps += stats["total_steps"]
                
                # Calculate instantaneous throughput
                throughput = stats["total_steps"] / stats["collection_time_s"]
                batch_throughputs.append(throughput)
                
                print(f"  Batch {i+1}/{num_batches}: "
                      f"{stats['total_steps']} steps in {stats['collection_time_s']:.2f}s "
                      f"({throughput:.1f} sps)")
                
            summary = sampler.get_summary_stats()
            
    except Exception as e:
        print(f"Error during benchmark: {e}")
        raise
    
    batch_times = np.array(batch_times)
    batch_throughputs = np.array(batch_throughputs)
    
    return {
        "mean_batch_time_s": float(np.mean(batch_times)),
        "std_batch_time_s": float(np.std(batch_times)),
        "mean_throughput_sps": float(np.mean(batch_throughputs)),
        "peak_throughput_sps": float(np.max(batch_throughputs)),
        "overall_throughput_sps": summary["samples_per_second"],
        "total_samples": total_steps,
        "total_time_s": summary["elapsed_time_s"],
        "num_workers": num_workers,
        "num_envs_per_worker": num_envs_per_worker,
        "total_envs": num_workers * num_envs_per_worker,
        "rollout_len": rollout_len,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark AsyncSampler with SMAC")
    parser.add_argument("--num-workers", type=int, default=2,
                        help="Number of worker processes")
    parser.add_argument("--num-envs-per-worker", type=int, default=2,
                        help="SMAC environments per worker")
    parser.add_argument("--rollout-len", type=int, default=32,
                        help="Steps per rollout")
    parser.add_argument("--num-batches", type=int, default=3,
                        help="Number of batches to collect")
    parser.add_argument("--stagger-delay", type=float, default=1.0,
                        help="Delay between SC2 instance launches")
    parser.add_argument("--json-output", type=str, default=None,
                        help="Path to save results as JSON")
    return parser.parse_args()


def main():
    args = parse_args()
    
    total_envs = args.num_workers * args.num_envs_per_worker
    
    print("=" * 70)
    print("AsyncSampler SMAC Benchmark")
    print("=" * 70)
    print(f"Workers: {args.num_workers}")
    print(f"Envs per worker: {args.num_envs_per_worker}")
    print(f"Total SMAC envs: {total_envs}")
    print(f"Rollout length: {args.rollout_len}")
    print(f"Num batches: {args.num_batches}")
    print(f"Samples per batch: {total_envs * args.rollout_len}")
    print("=" * 70)
    
    # Run benchmark
    print("\n[AsyncSampler] Starting SMAC benchmark...")
    start_time = time.time()
    
    results = benchmark_async_sampler_smac(
        num_workers=args.num_workers,
        num_envs_per_worker=args.num_envs_per_worker,
        rollout_len=args.rollout_len,
        num_batches=args.num_batches,
        stagger_delay=args.stagger_delay,
    )
    
    total_time = time.time() - start_time
    
    print("\n" + "=" * 70)
    print("Results")
    print("=" * 70)
    print(f"Total environments: {results['total_envs']}")
    print(f"Total samples collected: {results['total_samples']}")
    print(f"Total time: {results['total_time_s']:.2f}s")
    print(f"Overall throughput: {results['overall_throughput_sps']:.1f} samples/sec")
    print(f"Peak throughput: {results['peak_throughput_sps']:.1f} samples/sec")
    print(f"Mean batch time: {results['mean_batch_time_s']*1000:.1f} ms")
    
    # Calculate theoretical max
    # With ~3.8ms step latency, theoretical max per env is ~263 sps
    theoretical_single_env_sps = 1000 / 3.8
    theoretical_max = theoretical_single_env_sps * total_envs
    efficiency = results['overall_throughput_sps'] / theoretical_max * 100
    
    print(f"\nTheoretical max (at 3.8ms/step): {theoretical_max:.1f} samples/sec")
    print(f"Parallel efficiency: {efficiency:.1f}%")
    
    # Compare with baseline
    baseline_single_env_sps = 1000 / 3.8  # ~263 sps for single env
    speedup = results['overall_throughput_sps'] / baseline_single_env_sps
    print(f"Speedup vs single env: {speedup:.1f}x")
    
    # Save results
    if args.json_output:
        output_path = Path(args.json_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        output = {
            "args": vars(args),
            "results": results,
            "analysis": {
                "theoretical_max_sps": theoretical_max,
                "parallel_efficiency": efficiency,
                "speedup_vs_single": speedup,
            }
        }
        
        with open(output_path, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nResults saved to {output_path}")
    
    print("=" * 70)


if __name__ == "__main__":
    main()

