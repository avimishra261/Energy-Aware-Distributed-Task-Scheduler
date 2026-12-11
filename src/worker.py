"""Worker node process connecting to Master over TCP sockets and executing tasks."""

from __future__ import annotations

import os
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import psutil

from src.protocol import recv_msg, send_msg
from src.tasks import execute_task


class WorkerNode:
    """Independent distributed worker node with heartbeat telemetry and task pool."""

    def __init__(
        self,
        worker_id: str,
        host: str,
        port: int,
        capacity_factor: float = 1.0,
        max_concurrency: int = 2,
        p_idle: float = 2.1,
        p_max: float = 7.0,
        bg_load: float = 0.0,
        heartbeat_interval: float = 0.12,
    ) -> None:
        self.worker_id = worker_id
        self.host = host
        self.port = port
        self.capacity_factor = capacity_factor
        self.max_concurrency = max_concurrency
        self.p_idle = p_idle
        self.p_max = p_max
        self.bg_load = max(0.0, min(0.85, bg_load))
        self.heartbeat_interval = heartbeat_interval

        self._stop_event = threading.Event()
        self._send_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._active_tasks = 0
        self._sock: socket.socket | None = None
        self._proc = psutil.Process(os.getpid())

    def _safe_send(self, payload: dict[str, Any]) -> None:
        if self._sock is None:
            return
        with self._send_lock:
            try:
                send_msg(self._sock, payload)
            except OSError:
                self._stop_event.set()

    def _background_contention_loop(self) -> None:
        """Simulate realistic non-scheduler background CPU workload on contended nodes."""
        if self.bg_load <= 0.0:
            return
        period = 0.03
        busy_time = period * self.bg_load
        idle_time = period - busy_time
        x = 1.0001
        while not self._stop_event.is_set():
            t_end = time.perf_counter() + busy_time
            while time.perf_counter() < t_end:
                x = (x * 1.000013) % 97.3 + 1.0
            if idle_time > 0:
                time.sleep(idle_time)

    def _heartbeat_loop(self) -> None:
        # Prime psutil per-process cpu_percent measurement
        self._proc.cpu_percent(interval=None)
        while not self._stop_event.wait(self.heartbeat_interval):
            raw_cpu = self._proc.cpu_percent(interval=None)
            # Normalize multi-thread process CPU% into [0, 100] utilization scale
            norm_cpu = min(100.0, max(0.0, raw_cpu / max(1, self.max_concurrency)))
            mem_pct = psutil.virtual_memory().percent
            with self._state_lock:
                active = self._active_tasks
            self._safe_send(
                {
                    "type": "HEARTBEAT",
                    "worker_id": self.worker_id,
                    "cpu_percent": round(norm_cpu, 2),
                    "mem_percent": round(mem_pct, 2),
                    "active_tasks": active,
                    "timestamp": time.time(),
                }
            )

    def _run_and_report(self, task_spec: dict[str, Any]) -> None:
        try:
            res = execute_task(task_spec, capacity_factor=self.capacity_factor)
            self._safe_send(
                {
                    "type": "TASK_RESULT",
                    "worker_id": self.worker_id,
                    "task_id": res["task_id"],
                    "status": res["status"],
                    "result_checksum": res["result_checksum"],
                    "exec_time_s": res["exec_time_s"],
                    "timestamp": time.time(),
                }
            )
        finally:
            with self._state_lock:
                self._active_tasks = max(0, self._active_tasks - 1)

    def run(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.connect((self.host, self.port))
        self._sock = sock

        self._safe_send(
            {
                "type": "REGISTER",
                "worker_id": self.worker_id,
                "capacity_factor": self.capacity_factor,
                "max_concurrency": self.max_concurrency,
                "p_idle": self.p_idle,
                "p_max": self.p_max,
                "bg_load": self.bg_load,
                "timestamp": time.time(),
            }
        )

        hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        hb_thread.start()

        bg_thread = threading.Thread(target=self._background_contention_loop, daemon=True)
        bg_thread.start()

        pool = ThreadPoolExecutor(max_workers=self.max_concurrency)
        try:
            while not self._stop_event.is_set():
                try:
                    msg = recv_msg(sock, timeout=0.5)
                except TimeoutError:
                    continue
                except OSError:
                    break
                if msg is None:
                    break
                mtype = msg.get("type")
                if mtype == "TASK_ASSIGN":
                    with self._state_lock:
                        self._active_tasks += 1
                    pool.submit(self._run_and_report, msg["task"])
                elif mtype == "SHUTDOWN":
                    self._stop_event.set()
                    break
        finally:
            self._stop_event.set()
            pool.shutdown(wait=True)
            try:
                sock.close()
            except OSError:
                pass


def run_worker_process(cfg: dict[str, Any], host: str, port: int) -> None:
    """Entrypoint for multiprocessing.Process worker spawning."""
    node = WorkerNode(
        worker_id=cfg["worker_id"],
        host=host,
        port=port,
        capacity_factor=float(cfg.get("capacity_factor", 1.0)),
        max_concurrency=int(cfg.get("max_concurrency", 2)),
        p_idle=float(cfg.get("p_idle", 2.1)),
        p_max=float(cfg.get("p_max", 7.0)),
        bg_load=float(cfg.get("bg_load", 0.0)),
    )
    node.run()
