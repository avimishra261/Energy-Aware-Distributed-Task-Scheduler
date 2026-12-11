"""Pluggable scheduling algorithms for comparative distributed task scheduling."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Optional

from src.ai_scheduler import DecisionTreeMetaScheduler, extract_runtime_features
from src.energy import estimate_power_watts


class BaseScheduler(ABC):
    """Abstract base class for all scheduling policies."""

    name: str = "BASE"

    @abstractmethod
    def select(
        self,
        pending_tasks: list[dict[str, Any]],
        workers: dict[str, dict[str, Any]],
    ) -> Optional[tuple[int, str, dict[str, Any]]]:
        """
        Choose a (task_index_in_pending, worker_id, decision_metadata) tuple,
        or return None if dispatch should wait for worker capacity.
        """


def _alive_workers(workers: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [workers[k] for k in sorted(workers.keys()) if workers[k].get("alive", True)]


def _free_workers(workers: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        w
        for w in _alive_workers(workers)
        if int(w.get("active_tasks", 0)) < int(w.get("max_concurrency", 1))
    ]


class RoundRobinScheduler(BaseScheduler):
    """Classical cyclic Round Robin scheduler (pushes cyclically without load checks)."""

    name = "RR"

    def __init__(self, max_queue_depth: int = 8) -> None:
        self._cursor = 0
        self.max_queue_depth = max_queue_depth

    def select(
        self,
        pending_tasks: list[dict[str, Any]],
        workers: dict[str, dict[str, Any]],
    ) -> Optional[tuple[int, str, dict[str, Any]]]:
        if not pending_tasks:
            return None
        alive = _alive_workers(workers)
        if not alive:
            return None

        n = len(alive)
        for offset in range(n):
            idx = (self._cursor + offset) % n
            w = alive[idx]
            limit = int(w.get("max_concurrency", 1)) + self.max_queue_depth
            if int(w.get("active_tasks", 0)) < limit:
                self._cursor = (idx + 1) % n
                return 0, w["worker_id"], {"policy": "RR", "inference_us": 0.0}
        return None


class FCFSScheduler(BaseScheduler):
    """First-Come First-Served scheduler dispatching to the first available free slot."""

    name = "FCFS"

    def select(
        self,
        pending_tasks: list[dict[str, Any]],
        workers: dict[str, dict[str, Any]],
    ) -> Optional[tuple[int, str, dict[str, Any]]]:
        if not pending_tasks:
            return None
        free = _free_workers(workers)
        if not free:
            return None
        # Prefer worker with lowest current active load, breaking ties deterministically
        chosen = min(free, key=lambda w: (int(w.get("active_tasks", 0)), w["worker_id"]))
        return 0, chosen["worker_id"], {"policy": "FCFS", "inference_us": 0.0}


class SJFScheduler(BaseScheduler):
    """Shortest Job First scheduler prioritizing smallest task complexity on free slots."""

    name = "SJF"

    def select(
        self,
        pending_tasks: list[dict[str, Any]],
        workers: dict[str, dict[str, Any]],
    ) -> Optional[tuple[int, str, dict[str, Any]]]:
        if not pending_tasks:
            return None
        free = _free_workers(workers)
        if not free:
            return None
        best_task_idx = min(
            range(len(pending_tasks)),
            key=lambda i: (
                int(pending_tasks[i].get("complexity", 3)),
                int(pending_tasks[i].get("submit_seq", i)),
            ),
        )
        chosen = min(
            free,
            key=lambda w: (
                int(w.get("active_tasks", 0)) / max(float(w.get("capacity_factor", 1.0)), 0.1),
                w["worker_id"],
            ),
        )
        return best_task_idx, chosen["worker_id"], {"policy": "SJF", "inference_us": 0.0}


class LeastActiveTasksScheduler(BaseScheduler):
    """Assigns FIFO tasks to the worker with fewest active/queued tasks."""

    name = "LAT"

    def __init__(self, max_queue_depth: int = 2) -> None:
        self.max_queue_depth = max_queue_depth

    def select(
        self,
        pending_tasks: list[dict[str, Any]],
        workers: dict[str, dict[str, Any]],
    ) -> Optional[tuple[int, str, dict[str, Any]]]:
        if not pending_tasks:
            return None
        alive = _alive_workers(workers)
        eligible = [
            w
            for w in alive
            if int(w.get("active_tasks", 0))
            < int(w.get("max_concurrency", 1)) + self.max_queue_depth
        ]
        if not eligible:
            return None
        chosen = min(
            eligible,
            key=lambda w: (
                int(w.get("active_tasks", 0)),
                int(w.get("active_tasks", 0)) / max(int(w.get("max_concurrency", 1)), 1),
                w["worker_id"],
            ),
        )
        return 0, chosen["worker_id"], {"policy": "LAT", "inference_us": 0.0}


class EnergyAwareWeightedScheduler(BaseScheduler):
    """
    Resource- and Energy-Aware Weighted Scheduler (EAWS).
    Combines live + projected CPU utilization, capacity-normalized concurrency,
    and marginal power draw estimated via the Fan et al. non-linear power model.
    """

    name = "EAWS"

    def __init__(
        self,
        w_cpu: float = 0.35,
        w_load: float = 0.30,
        w_power: float = 0.35,
        max_queue_depth: int = 1,
    ) -> None:
        self.w_cpu = w_cpu
        self.w_load = w_load
        self.w_power = w_power
        self.max_queue_depth = max_queue_depth

    def select(
        self,
        pending_tasks: list[dict[str, Any]],
        workers: dict[str, dict[str, Any]],
    ) -> Optional[tuple[int, str, dict[str, Any]]]:
        if not pending_tasks:
            return None
        alive = _alive_workers(workers)
        free = _free_workers(workers)
        # Prefer free slots; fall back to shallow queue only if no slots free
        candidates = free if free else [
            w
            for w in alive
            if int(w.get("active_tasks", 0))
            < int(w.get("max_concurrency", 1)) + self.max_queue_depth
        ]
        if not candidates:
            return None

        # Choose task: mild shortest-first tiebreak when queue builds up to avoid head-of-line stalls
        task_idx = 0
        if len(pending_tasks) > len(alive):
            task_idx = min(
                range(min(len(pending_tasks), 8)),
                key=lambda i: (
                    int(pending_tasks[i].get("complexity", 3)),
                    int(pending_tasks[i].get("submit_seq", i)),
                ),
            )

        task_weight = float(pending_tasks[task_idx].get("complexity", 3))
        max_dp = max(
            max(float(w.get("p_max", 7.0)) - float(w.get("p_idle", 2.1)), 0.1)
            for w in candidates
        )

        best_worker: Optional[dict[str, Any]] = None
        best_cost = float("inf")

        for w in candidates:
            max_conc = max(1, int(w.get("max_concurrency", 1)))
            cap = max(0.1, float(w.get("capacity_factor", 1.0)))
            active = int(w.get("active_tasks", 0))
            live_cpu = float(w.get("cpu_percent", 0.0))
            projected_cpu = min(100.0, (active / max_conc) * 85.0)
            eff_cpu = max(live_cpu, projected_cpu)

            # Estimated marginal CPU increase for assigning this task
            delta_u = min(100.0 - eff_cpu, (100.0 / max_conc) * min(1.0, task_weight / 5.0))
            p_cur = estimate_power_watts(eff_cpu, float(w.get("p_idle", 2.1)), float(w.get("p_max", 7.0)))
            p_new = estimate_power_watts(
                eff_cpu + delta_u, float(w.get("p_idle", 2.1)), float(w.get("p_max", 7.0))
            )
            marginal_power_norm = max(0.0, p_new - p_cur) / max_dp

            cpu_norm = eff_cpu / 100.0
            load_norm = (active + 1.0) / (max_conc * cap)

            cost = (
                self.w_cpu * cpu_norm
                + self.w_load * load_norm
                + self.w_power * marginal_power_norm
            )
            if cost < best_cost - 1e-12 or (
                abs(cost - best_cost) <= 1e-12
                and (best_worker is None or w["worker_id"] < best_worker["worker_id"])
            ):
                best_cost = cost
                best_worker = w

        if best_worker is None:
            return None
        return task_idx, best_worker["worker_id"], {
            "policy": "EAWS",
            "cost": round(best_cost, 4),
            "inference_us": 0.0,
        }


class AIHybridScheduler(BaseScheduler):
    """
    AI-Assisted Adaptive Runtime Meta-Scheduler.
    Uses a trained CART Decision Tree on live queue + cluster telemetry features
    to dynamically select among RR, SJF, LAT, and EAWS at runtime.
    """

    name = "AI-Hybrid"

    def __init__(self, model: DecisionTreeMetaScheduler) -> None:
        self.model = model
        self._delegates: dict[str, BaseScheduler] = {
            "RR": RoundRobinScheduler(),
            "SJF": SJFScheduler(),
            "LAT": LeastActiveTasksScheduler(),
            "EAWS": EnergyAwareWeightedScheduler(),
        }
        self._last_policy = "EAWS"
        self._last_eval_ts = 0.0
        self._last_inf_us = 0.0

    def select(
        self,
        pending_tasks: list[dict[str, Any]],
        workers: dict[str, dict[str, Any]],
    ) -> Optional[tuple[int, str, dict[str, Any]]]:
        if not pending_tasks:
            return None

        now = time.perf_counter()
        # Re-evaluate runtime policy every 25ms or whenever queue/cluster changes significantly
        if (now - self._last_eval_ts) >= 0.025 or self._last_eval_ts == 0.0:
            feats = extract_runtime_features(pending_tasks, workers)
            chosen_policy, inf_us = self.model.predict_one(feats)
            if chosen_policy not in self._delegates:
                chosen_policy = "EAWS"
            self._last_policy = chosen_policy
            self._last_inf_us = inf_us
            self._last_eval_ts = now

        delegate = self._delegates[self._last_policy]
        res = delegate.select(pending_tasks, workers)
        if res is None and self._last_policy != "EAWS":
            res = self._delegates["EAWS"].select(pending_tasks, workers)
        if res is None:
            return None
        task_idx, worker_id, meta = res
        meta = dict(meta)
        meta["policy"] = f"AI->{self._last_policy}"
        meta["chosen_subpolicy"] = self._last_policy
        meta["inference_us"] = round(self._last_inf_us, 3)
        return task_idx, worker_id, meta


def create_scheduler(
    algorithm: str,
    ai_model: Optional[DecisionTreeMetaScheduler] = None,
) -> BaseScheduler:
    key = algorithm.upper()
    if key == "RR":
        return RoundRobinScheduler()
    if key == "FCFS":
        return FCFSScheduler()
    if key == "SJF":
        return SJFScheduler()
    if key == "LAT":
        return LeastActiveTasksScheduler()
    if key == "EAWS":
        return EnergyAwareWeightedScheduler()
    if key in ("AI-HYBRID", "AI_HYBRID", "AI"):
        if ai_model is None:
            raise ValueError("AI-Hybrid scheduler requires a trained DecisionTreeMetaScheduler")
        return AIHybridScheduler(ai_model)
    raise ValueError(f"Unsupported scheduler algorithm: {algorithm}")
