"""SQLite relational storage and CSV/PGFPlots export utilities."""

from __future__ import annotations

import csv
import os
import sqlite3
from typing import Any


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS experiment_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    workload_id TEXT NOT NULL,
    workload_name TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    num_workers INTEGER NOT NULL,
    num_tasks INTEGER NOT NULL,
    makespan_s REAL NOT NULL,
    avg_completion_s REAL NOT NULL,
    avg_waiting_s REAL NOT NULL,
    throughput_tps REAL NOT NULL,
    jains_fairness REAL NOT NULL,
    avg_sched_overhead_us REAL NOT NULL,
    total_energy_j REAL NOT NULL,
    avg_power_w REAL NOT NULL,
    energy_mode TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS worker_nodes (
    worker_id TEXT PRIMARY KEY,
    capacity_factor REAL NOT NULL,
    max_concurrency INTEGER NOT NULL,
    p_idle_w REAL NOT NULL,
    p_max_w REAL NOT NULL,
    bg_load REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    task_id TEXT NOT NULL,
    task_type TEXT NOT NULL,
    complexity INTEGER NOT NULL,
    submit_ts REAL NOT NULL,
    assign_ts REAL NOT NULL,
    complete_ts REAL NOT NULL,
    exec_time_s REAL NOT NULL,
    waiting_time_s REAL NOT NULL,
    completion_time_s REAL NOT NULL,
    status TEXT NOT NULL,
    result_checksum TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES experiment_runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS scheduling_decisions (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    task_id TEXT NOT NULL,
    worker_id TEXT NOT NULL,
    selected_policy TEXT NOT NULL,
    decision_overhead_us REAL NOT NULL,
    worker_cpu_at_decision REAL NOT NULL,
    timestamp REAL NOT NULL,
    FOREIGN KEY (run_id) REFERENCES experiment_runs(run_id) ON DELETE CASCADE,
    FOREIGN KEY (worker_id) REFERENCES worker_nodes(worker_id)
);

CREATE TABLE IF NOT EXISTS resource_metrics (
    metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    worker_id TEXT NOT NULL,
    timestamp REAL NOT NULL,
    cpu_percent REAL NOT NULL,
    mem_percent REAL NOT NULL,
    active_tasks INTEGER NOT NULL,
    FOREIGN KEY (run_id) REFERENCES experiment_runs(run_id) ON DELETE CASCADE,
    FOREIGN KEY (worker_id) REFERENCES worker_nodes(worker_id)
);

CREATE TABLE IF NOT EXISTS energy_estimates (
    estimate_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    worker_id TEXT NOT NULL,
    energy_joules REAL NOT NULL,
    avg_power_watts REAL NOT NULL,
    avg_cpu_percent REAL NOT NULL,
    peak_cpu_percent REAL NOT NULL,
    sample_count INTEGER NOT NULL,
    FOREIGN KEY (run_id) REFERENCES experiment_runs(run_id) ON DELETE CASCADE,
    FOREIGN KEY (worker_id) REFERENCES worker_nodes(worker_id)
);
"""


def init_db(db_path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn


def upsert_worker_node(conn: sqlite3.Connection, worker_cfg: dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT INTO worker_nodes (worker_id, capacity_factor, max_concurrency, p_idle_w, p_max_w, bg_load)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(worker_id) DO UPDATE SET
            capacity_factor=excluded.capacity_factor,
            max_concurrency=excluded.max_concurrency,
            p_idle_w=excluded.p_idle_w,
            p_max_w=excluded.p_max_w,
            bg_load=excluded.bg_load
        """,
        (
            worker_cfg["worker_id"],
            float(worker_cfg["capacity_factor"]),
            int(worker_cfg["max_concurrency"]),
            float(worker_cfg["p_idle"]),
            float(worker_cfg["p_max"]),
            float(worker_cfg.get("bg_load", 0.0)),
        ),
    )


def save_run_result(conn: sqlite3.Connection, result: dict[str, Any]) -> int:
    for wcfg in result["worker_configs"]:
        upsert_worker_node(conn, wcfg)

    s = result["summary"]
    cur = conn.execute(
        """
        INSERT INTO experiment_runs (
            workload_id, workload_name, algorithm, num_workers, num_tasks,
            makespan_s, avg_completion_s, avg_waiting_s, throughput_tps,
            jains_fairness, avg_sched_overhead_us, total_energy_j,
            avg_power_w, energy_mode, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            s["workload_id"],
            s["workload_name"],
            s["algorithm"],
            int(s["num_workers"]),
            int(s["num_tasks"]),
            float(s["makespan_s"]),
            float(s["avg_completion_s"]),
            float(s["avg_waiting_s"]),
            float(s["throughput_tps"]),
            float(s["jains_fairness"]),
            float(s["avg_sched_overhead_us"]),
            float(s["total_energy_j"]),
            float(s["avg_power_w"]),
            s["energy_mode"],
            s["created_at"],
        ),
    )
    run_id = int(cur.lastrowid)

    conn.executemany(
        """
        INSERT INTO tasks (
            run_id, task_id, task_type, complexity, submit_ts, assign_ts,
            complete_ts, exec_time_s, waiting_time_s, completion_time_s,
            status, result_checksum
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                run_id,
                t["task_id"],
                t["task_type"],
                int(t["complexity"]),
                float(t["submit_ts"]),
                float(t["assign_ts"]),
                float(t["complete_ts"]),
                float(t["exec_time_s"]),
                float(t["waiting_time_s"]),
                float(t["completion_time_s"]),
                t["status"],
                t["result_checksum"],
            )
            for t in result["task_logs"]
        ],
    )

    conn.executemany(
        """
        INSERT INTO scheduling_decisions (
            run_id, task_id, worker_id, selected_policy, decision_overhead_us,
            worker_cpu_at_decision, timestamp
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                run_id,
                d["task_id"],
                d["worker_id"],
                d["selected_policy"],
                float(d["decision_overhead_us"]),
                float(d["worker_cpu_at_decision"]),
                float(d["timestamp"]),
            )
            for d in result["decisions"]
        ],
    )

    conn.executemany(
        """
        INSERT INTO resource_metrics (
            run_id, worker_id, timestamp, cpu_percent, mem_percent, active_tasks
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                run_id,
                m["worker_id"],
                float(m["timestamp"]),
                float(m["cpu_percent"]),
                float(m["mem_percent"]),
                int(m["active_tasks"]),
            )
            for m in result["telemetry"]
        ],
    )

    conn.executemany(
        """
        INSERT INTO energy_estimates (
            run_id, worker_id, energy_joules, avg_power_watts,
            avg_cpu_percent, peak_cpu_percent, sample_count
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                run_id,
                wid,
                float(ed["energy_joules"]),
                float(ed["avg_power_watts"]),
                float(ed["avg_cpu_percent"]),
                float(ed["peak_cpu_percent"]),
                int(ed["sample_count"]),
            )
            for wid, ed in result["energy"]["per_worker"].items()
        ],
    )

    conn.commit()
    return run_id


def export_csv(path: str, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
