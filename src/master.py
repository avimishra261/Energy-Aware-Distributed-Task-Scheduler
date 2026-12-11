"""Central Master Node TCP coordinator, dispatcher, and experiment metrics collector."""

from __future__ import annotations

import datetime
import multiprocessing
import socket
import threading
import time
from typing import Any, Optional

from src.ai_scheduler import DecisionTreeMetaScheduler
from src.energy import integrate_worker_energy_joules
from src.protocol import recv_msg, send_msg
from src.schedulers import create_scheduler
from src.worker import run_worker_process


def compute_jains_fairness(values: list[float]) -> float:
    """Compute Jain's fairness index in (0, 1]. Returns 1.0 if all values are 0."""
    if not values:
        return 1.0
    s = sum(values)
    sq = sum(v * v for v in values)
    if sq <= 1e-12:
        return 1.0
    return (s * s) / (len(values) * sq)


class MasterCoordinator:
    """Manages worker TCP connections, task scheduling, telemetry, and shutdown."""

    def __init__(
        self,
        algorithm: str,
        worker_configs: list[dict[str, Any]],
        energy_mode: str = "ESTIMATED_FAN_POWER_MODEL",
        ai_model: Optional[DecisionTreeMetaScheduler] = None,
        host: str = "127.0.0.1",
    ) -> None:
        self.algorithm = algorithm
        self.worker_configs = worker_configs
        self.energy_mode = energy_mode
        self.scheduler = create_scheduler(algorithm, ai_model=ai_model)
        self.host = host

        self._lock = threading.Lock()
        self._all_registered = threading.Event()
        self._all_completed = threading.Event()
        self._stop_event = threading.Event()

        self._workers: dict[str, dict[str, Any]] = {}
        self._worker_socks: dict[str, socket.socket] = {}
        self._worker_send_locks: dict[str, threading.Lock] = {}

        self._pending_tasks: list[dict[str, Any]] = []
        self._in_flight: dict[str, dict[str, Any]] = {}
        self._completed_tasks: list[dict[str, Any]] = []
        self._decisions: list[dict[str, Any]] = []
        self._telemetry: list[dict[str, Any]] = []
        self._worker_work_done: dict[str, float] = {
            w["worker_id"]: 0.0 for w in worker_configs
        }
        self._expected_total_tasks = 0

    def _send_to_worker(self, worker_id: str, payload: dict[str, Any]) -> bool:
        sock = self._worker_socks.get(worker_id)
        lock = self._worker_send_locks.get(worker_id)
        if sock is None or lock is None:
            return False
        with lock:
            try:
                send_msg(sock, payload)
                return True
            except OSError:
                return False

    def _handle_worker_conn(self, conn: socket.socket) -> None:
        worker_id: Optional[str] = None
        try:
            while not self._stop_event.is_set():
                try:
                    msg = recv_msg(conn, timeout=0.5)
                except TimeoutError:
                    continue
                except OSError:
                    break
                if msg is None:
                    break

                mtype = msg.get("type")
                if mtype == "REGISTER":
                    worker_id = str(msg["worker_id"])
                    with self._lock:
                        self._worker_socks[worker_id] = conn
                        self._worker_send_locks[worker_id] = threading.Lock()
                        self._workers[worker_id] = {
                            "worker_id": worker_id,
                            "capacity_factor": float(msg["capacity_factor"]),
                            "max_concurrency": int(msg["max_concurrency"]),
                            "p_idle": float(msg["p_idle"]),
                            "p_max": float(msg["p_max"]),
                            "bg_load": float(msg.get("bg_load", 0.0)),
                            "cpu_percent": float(msg.get("bg_load", 0.0)) * 100.0,
                            "mem_percent": 0.0,
                            "active_tasks": 0,
                            "alive": True,
                        }
                        if len(self._workers) >= len(self.worker_configs):
                            self._all_registered.set()

                elif mtype == "HEARTBEAT" and worker_id is not None:
                    with self._lock:
                        if worker_id in self._workers:
                            w = self._workers[worker_id]
                            w["cpu_percent"] = float(msg["cpu_percent"])
                            w["mem_percent"] = float(msg["mem_percent"])
                            # Keep master-tracked active count authoritative if higher
                            w["active_tasks"] = max(
                                int(w["active_tasks"]), int(msg["active_tasks"])
                            )
                            self._telemetry.append(
                                {
                                    "worker_id": worker_id,
                                    "timestamp": float(msg["timestamp"]),
                                    "cpu_percent": float(msg["cpu_percent"]),
                                    "mem_percent": float(msg["mem_percent"]),
                                    "active_tasks": int(msg["active_tasks"]),
                                }
                            )

                elif mtype == "TASK_RESULT" and worker_id is not None:
                    now_perf = time.perf_counter()
                    tid = str(msg["task_id"])
                    with self._lock:
                        if worker_id in self._workers:
                            self._workers[worker_id]["active_tasks"] = max(
                                0, int(self._workers[worker_id]["active_tasks"]) - 1
                            )
                        meta = self._in_flight.pop(tid, None)
                        if meta is not None:
                            self._worker_work_done[worker_id] = (
                                self._worker_work_done.get(worker_id, 0.0)
                                + float(meta["complexity"])
                            )
                            self._completed_tasks.append(
                                {
                                    "task_id": tid,
                                    "task_type": meta["task_type"],
                                    "complexity": int(meta["complexity"]),
                                    "worker_id": worker_id,
                                    "submit_ts": round(meta["submit_perf"], 6),
                                    "assign_ts": round(meta["assign_perf"], 6),
                                    "complete_ts": round(now_perf, 6),
                                    "exec_time_s": float(msg["exec_time_s"]),
                                    "waiting_time_s": round(
                                        max(0.0, meta["assign_perf"] - meta["submit_perf"]), 6
                                    ),
                                    "completion_time_s": round(
                                        max(0.0, now_perf - meta["submit_perf"]), 6
                                    ),
                                    "status": str(msg["status"]),
                                    "result_checksum": str(msg["result_checksum"]),
                                }
                            )
                            if len(self._completed_tasks) >= self._expected_total_tasks:
                                self._all_completed.set()
        finally:
            if worker_id is not None:
                with self._lock:
                    if worker_id in self._workers:
                        self._workers[worker_id]["alive"] = False
            try:
                conn.close()
            except OSError:
                pass

    def _accept_loop(self, srv: socket.socket) -> None:
        while not self._stop_event.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            t = threading.Thread(target=self._handle_worker_conn, args=(conn,), daemon=True)
            t.start()

    def _dispatch_loop(self) -> None:
        while not self._stop_event.is_set() and not self._all_completed.is_set():
            dispatched = False
            with self._lock:
                if self._pending_tasks:
                    t0_ns = time.perf_counter_ns()
                    choice = self.scheduler.select(self._pending_tasks, self._workers)
                    dt_us = (time.perf_counter_ns() - t0_ns) / 1000.0
                    if choice is not None:
                        t_idx, wid, dmeta = choice
                        task = self._pending_tasks.pop(t_idx)
                        assign_perf = time.perf_counter()
                        self._workers[wid]["active_tasks"] += 1
                        cpu_at_dec = float(self._workers[wid].get("cpu_percent", 0.0))
                        task["assign_perf"] = assign_perf
                        self._in_flight[task["task_id"]] = task
                        self._decisions.append(
                            {
                                "task_id": task["task_id"],
                                "worker_id": wid,
                                "selected_policy": str(dmeta.get("policy", self.algorithm)),
                                "decision_overhead_us": round(dt_us, 3),
                                "worker_cpu_at_decision": round(cpu_at_dec, 2),
                                "timestamp": time.time(),
                            }
                        )
                        ok = self._send_to_worker(
                            wid,
                            {
                                "type": "TASK_ASSIGN",
                                "task": {
                                    "task_id": task["task_id"],
                                    "task_type": task["task_type"],
                                    "complexity": task["complexity"],
                                    "seed": task["seed"],
                                },
                            },
                        )
                        if ok:
                            dispatched = True
                        else:
                            # Put task back if worker dropped unexpectedly
                            self._in_flight.pop(task["task_id"], None)
                            self._workers[wid]["active_tasks"] = max(
                                0, self._workers[wid]["active_tasks"] - 1
                            )
                            self._pending_tasks.insert(0, task)
            if not dispatched:
                time.sleep(0.004)

    def run_workload(
        self,
        workload_id: str,
        workload_name: str,
        tasks: list[dict[str, Any]],
        release_waves: Optional[list[tuple[float, list[dict[str, Any]]]]] = None,
    ) -> dict[str, Any]:
        """
        Spawn worker processes, run the workload over real TCP sockets, and
        collect complete timing, fairness, scheduling overhead, and energy metrics.
        """
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, 0))
        srv.listen(16)
        srv.settimeout(0.3)
        port = int(srv.getsockname()[1])

        accept_thread = threading.Thread(target=self._accept_loop, args=(srv,), daemon=True)
        accept_thread.start()

        ctx = multiprocessing.get_context("spawn")
        procs: list[multiprocessing.Process] = []
        for cfg in self.worker_configs:
            p = ctx.Process(target=run_worker_process, args=(cfg, self.host, port), daemon=True)
            p.start()
            procs.append(p)

        try:
            if not self._all_registered.wait(timeout=15.0):
                raise RuntimeError("Timed out waiting for all workers to register")
            # Brief settle so initial heartbeats arrive for background-loaded workers
            time.sleep(0.28)

            all_tasks = tasks if release_waves is None else [t for _, wave in release_waves for t in wave]
            self._expected_total_tasks = len(all_tasks)

            dispatch_thread = threading.Thread(target=self._dispatch_loop, daemon=True)
            run_start_wall = time.time()
            run_start_perf = time.perf_counter()

            if release_waves is None:
                with self._lock:
                    for seq, t in enumerate(tasks):
                        item = dict(t)
                        item["submit_seq"] = seq
                        item["submit_perf"] = run_start_perf
                        self._pending_tasks.append(item)
                dispatch_thread.start()
            else:
                dispatch_thread.start()
                seq = 0
                for delay_s, wave in release_waves:
                    target_t = run_start_perf + delay_s
                    while time.perf_counter() < target_t:
                        time.sleep(0.01)
                    now_p = time.perf_counter()
                    with self._lock:
                        for t in wave:
                            item = dict(t)
                            item["submit_seq"] = seq
                            item["submit_perf"] = now_p
                            self._pending_tasks.append(item)
                            seq += 1

            if not self._all_completed.wait(timeout=90.0):
                raise RuntimeError(
                    f"Run {workload_id}/{self.algorithm} timed out "
                    f"({len(self._completed_tasks)}/{self._expected_total_tasks} completed)"
                )

            run_end_perf = time.perf_counter()
            run_end_wall = time.time()
            makespan_s = max(run_end_perf - run_start_perf, 1e-6)

            # Shut down workers cleanly
            with self._lock:
                for wid in list(self._worker_socks.keys()):
                    self._send_to_worker(wid, {"type": "SHUTDOWN"})
            self._stop_event.set()
            dispatch_thread.join(timeout=2.0)

        finally:
            self._stop_event.set()
            try:
                srv.close()
            except OSError:
                pass
            for p in procs:
                p.join(timeout=3.0)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=1.0)

        # Normalize task timestamps relative to run start
        norm_tasks = []
        for t in self._completed_tasks:
            nt = dict(t)
            nt["submit_ts"] = round(t["submit_ts"] - run_start_perf, 6)
            nt["assign_ts"] = round(t["assign_ts"] - run_start_perf, 6)
            nt["complete_ts"] = round(t["complete_ts"] - run_start_perf, 6)
            norm_tasks.append(nt)

        worker_profiles = {
            w["worker_id"]: {"p_idle": float(w["p_idle"]), "p_max": float(w["p_max"])}
            for w in self.worker_configs
        }
        energy_res = integrate_worker_energy_joules(
            samples=self._telemetry,
            worker_profiles=worker_profiles,
            run_start_ts=run_start_wall,
            run_end_ts=run_end_wall,
        )

        n_done = len(norm_tasks)
        avg_comp = sum(t["completion_time_s"] for t in norm_tasks) / max(n_done, 1)
        avg_wait = sum(t["waiting_time_s"] for t in norm_tasks) / max(n_done, 1)
        throughput = n_done / makespan_s
        fairness = compute_jains_fairness(
            [self._worker_work_done[w["worker_id"]] for w in self.worker_configs]
        )
        avg_overhead = (
            sum(d["decision_overhead_us"] for d in self._decisions)
            / max(len(self._decisions), 1)
        )

        summary = {
            "workload_id": workload_id,
            "workload_name": workload_name,
            "algorithm": self.algorithm,
            "num_workers": len(self.worker_configs),
            "num_tasks": n_done,
            "makespan_s": round(makespan_s, 4),
            "avg_completion_s": round(avg_comp, 4),
            "avg_waiting_s": round(avg_wait, 4),
            "throughput_tps": round(throughput, 4),
            "jains_fairness": round(fairness, 4),
            "avg_sched_overhead_us": round(avg_overhead, 3),
            "total_energy_j": energy_res["total_energy_joules"],
            "avg_power_w": energy_res["avg_cluster_power_watts"],
            "energy_mode": self.energy_mode,
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        }

        return {
            "summary": summary,
            "worker_configs": self.worker_configs,
            "task_logs": norm_tasks,
            "decisions": self._decisions,
            "telemetry": self._telemetry,
            "energy": energy_res,
            "worker_work_done": self._worker_work_done,
        }
