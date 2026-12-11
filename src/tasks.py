"""Deterministic CPU-bound computational task workloads for scheduling experiments."""

from __future__ import annotations

import hashlib
import time
from typing import Any

import numpy as np


def _run_matrix_mul(complexity: int, seed: int, capacity_factor: float) -> str:
    """Perform repeated deterministic floating-point matrix multiplications."""
    rng = np.random.default_rng(seed)
    dim = 160
    a = rng.random((dim, dim), dtype=np.float64)
    b = rng.random((dim, dim), dtype=np.float64)
    # Scale iteration count inversely with worker capacity_factor to model heterogeneous speed.
    iters = max(4, int(round((complexity * 24) / max(capacity_factor, 0.2))))
    acc = 0.0
    for _ in range(iters):
        c = a @ b
        acc += float(c[0, 0])
        a = (c * 0.001) + 0.5
    return hashlib.sha256(f"{acc:.8f}".encode()).hexdigest()[:16]


def _run_prime_sieve(complexity: int, seed: int, capacity_factor: float) -> str:
    """Perform repeated segmented/NumPy prime sieving up to a deterministic bound."""
    limit = 110_000 + (seed % 500)
    iters = max(4, int(round((complexity * 28) / max(capacity_factor, 0.2))))
    total_primes = 0
    for _ in range(iters):
        is_prime = np.ones(limit + 1, dtype=bool)
        is_prime[:2] = False
        bound = int(limit ** 0.5)
        for p in range(2, bound + 1):
            if is_prime[p]:
                is_prime[p * p :: p] = False
        total_primes += int(np.count_nonzero(is_prime))
    return hashlib.sha256(str(total_primes).encode()).hexdigest()[:16]


def _run_monte_carlo_pi(complexity: int, seed: int, capacity_factor: float) -> str:
    """Estimate pi via deterministic vectorized Monte Carlo sampling."""
    rng = np.random.default_rng(seed)
    samples_per_iter = 110_000
    iters = max(4, int(round((complexity * 22) / max(capacity_factor, 0.2))))
    hits = 0
    total = 0
    for _ in range(iters):
        xy = rng.random((samples_per_iter, 2), dtype=np.float64)
        hits += int(np.count_nonzero((xy[:, 0] ** 2 + xy[:, 1] ** 2) <= 1.0))
        total += samples_per_iter
    pi_est = 4.0 * hits / max(total, 1)
    return hashlib.sha256(f"{pi_est:.8f}".encode()).hexdigest()[:16]


TASK_RUNNERS = {
    "matrix_mul": _run_matrix_mul,
    "prime_sieve": _run_prime_sieve,
    "monte_carlo_pi": _run_monte_carlo_pi,
}


def execute_task(task_spec: dict[str, Any], capacity_factor: float = 1.0) -> dict[str, Any]:
    """Execute a task payload and return execution duration and verification checksum."""
    task_id = str(task_spec["task_id"])
    task_type = str(task_spec.get("task_type", "matrix_mul"))
    complexity = int(task_spec.get("complexity", 3))
    seed = int(task_spec.get("seed", 42))

    runner = TASK_RUNNERS.get(task_type, _run_matrix_mul)
    t_start = time.perf_counter()
    try:
        checksum = runner(complexity=complexity, seed=seed, capacity_factor=capacity_factor)
        exec_time = time.perf_counter() - t_start
        return {
            "task_id": task_id,
            "status": "COMPLETED",
            "result_checksum": checksum,
            "exec_time_s": round(exec_time, 6),
        }
    except Exception as exc:
        exec_time = time.perf_counter() - t_start
        return {
            "task_id": task_id,
            "status": f"FAILED:{type(exc).__name__}",
            "result_checksum": "",
            "exec_time_s": round(exec_time, 6),
        }
