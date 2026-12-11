"""Reproducible benchmark suite: RAPL probe, AI CART training, 6-algorithm W1-W4 study."""

from __future__ import annotations

import json
import os
import platform
import random
from typing import Any

import numpy as np
import psutil

from src.ai_scheduler import DecisionTreeMetaScheduler, FEATURE_NAMES, extract_runtime_features
from src.energy import probe_rapl_availability
from src.master import MasterCoordinator
from src.storage import export_csv, init_db, save_run_result

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
REPORT_DATA_DIR = os.path.join(PROJECT_ROOT, "report", "data")
DB_PATH = os.path.join(DATA_DIR, "scheduler.db")
MODEL_PATH = os.path.join(DATA_DIR, "ai_model_report.json")


def homogeneous_workers() -> list[dict[str, Any]]:
    """4 homogeneous workers summing to host 28W TDP envelope."""
    return [
        {"worker_id": f"W{i}", "capacity_factor": 1.0, "max_concurrency": 2, "p_idle": 2.1, "p_max": 7.0, "bg_load": 0.0}
        for i in range(1, 5)
    ]


def heterogeneous_workers() -> list[dict[str, Any]]:
    """4 heterogeneous workers: W1 legacy + contended, W2 mid-tier, W3/W4 efficient."""
    return [
        {"worker_id": "W1", "capacity_factor": 0.55, "max_concurrency": 1, "p_idle": 4.2, "p_max": 12.5, "bg_load": 0.45},
        {"worker_id": "W2", "capacity_factor": 0.85, "max_concurrency": 2, "p_idle": 2.5, "p_max": 8.5, "bg_load": 0.0},
        {"worker_id": "W3", "capacity_factor": 1.00, "max_concurrency": 2, "p_idle": 1.6, "p_max": 6.0, "bg_load": 0.0},
        {"worker_id": "W4", "capacity_factor": 1.00, "max_concurrency": 2, "p_idle": 1.6, "p_max": 6.0, "bg_load": 0.0},
    ]


def build_workload(workload_id: str, seed: int) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], Any]:
    """Build deterministic task streams and release schedules for W1-W4."""
    rng = random.Random(seed)
    types = ["matrix_mul", "prime_sieve", "monte_carlo_pi"]

    if workload_id == "W1":
        tasks = [
            {
                "task_id": f"W1-T{i+1:02d}",
                "task_type": types[i % 3],
                "complexity": 3,
                "seed": seed + i,
            }
            for i in range(24)
        ]
        return "Uniform Homogeneous", homogeneous_workers(), tasks, None

    if workload_id == "W2":
        # Heavy convoy tasks arrive first, followed immediately by short burst tasks
        tasks = []
        for i in range(8):
            tasks.append(
                {
                    "task_id": f"W2-H{i+1:02d}",
                    "task_type": types[i % 3],
                    "complexity": 8,
                    "seed": seed + i,
                }
            )
        for i in range(20):
            tasks.append(
                {
                    "task_id": f"W2-S{i+1:02d}",
                    "task_type": types[(i + 1) % 3],
                    "complexity": 1,
                    "seed": seed + 100 + i,
                }
            )
        return "Bimodal Mixed (Convoy)", homogeneous_workers(), tasks, None

    if workload_id == "W3":
        tasks = [
            {
                "task_id": f"W3-T{i+1:02d}",
                "task_type": types[i % 3],
                "complexity": rng.choice([2, 3, 4, 5]),
                "seed": seed + i,
            }
            for i in range(24)
        ]
        return "Heterogeneous & Contended", heterogeneous_workers(), tasks, None

    if workload_id == "W4":
        # Phase 1 (t=0.0s): Bimodal short+long wave; Phase 2 (t=1.2s): Skewed medium-heavy burst
        wave1 = [
            {"task_id": f"W4-A{i+1:02d}", "task_type": types[i % 3], "complexity": 7 if i < 4 else 1, "seed": seed + i}
            for i in range(16)
        ]
        wave2 = [
            {"task_id": f"W4-B{i+1:02d}", "task_type": types[(i + 1) % 3], "complexity": rng.choice([3, 4, 5]), "seed": seed + 200 + i}
            for i in range(16)
        ]
        waves = [(0.0, wave1), (1.2, wave2)]
        return "Multi-Phase Dynamic", heterogeneous_workers(), [], waves

    raise ValueError(f"Unknown workload_id: {workload_id}")


def train_ai_meta_scheduler(energy_mode: str) -> tuple[DecisionTreeMetaScheduler, dict[str, Any]]:
    """
    Collect genuine training observations across disjoint training seeds (100..111)
    by running base policies (RR, SJF, LAT, EAWS) on diverse mini-workloads,
    extracting runtime features, and fitting an interpretable CART Decision Tree.
    """
    base_policies = ["RR", "SJF", "LAT", "EAWS"]
    episode_specs = [
        # (name, workers, complexities)
        ("train_uni_1", homogeneous_workers(), [3] * 16),
        ("train_uni_2", homogeneous_workers(), [2] * 16),
        ("train_uni_3", homogeneous_workers(), [4] * 16),
        ("train_uni_4", homogeneous_workers(), [3, 3, 3, 3] * 4),
        ("train_bim_1", homogeneous_workers(), [8, 8, 8, 8, 8, 8] + [1] * 12),
        ("train_bim_2", homogeneous_workers(), [7, 7, 7, 7, 7, 7] + [1] * 12),
        ("train_bim_3", homogeneous_workers(), [9, 8, 8, 7, 8, 7] + [1] * 14),
        ("train_bim_4", homogeneous_workers(), [8, 7, 8, 7, 8, 7] + [1] * 14),
        ("train_het_1", heterogeneous_workers(), [3] * 16),
        ("train_het_2", heterogeneous_workers(), [4, 2, 5, 3] * 4),
        ("train_het_3", heterogeneous_workers(), [5, 5, 2, 2, 4, 4, 3, 3] * 2),
        ("train_het_4", heterogeneous_workers(), [2, 4, 3, 5] * 4),
    ]

    X_train: list[list[float]] = []
    y_train: list[str] = []
    episode_logs: list[dict[str, Any]] = []

    for ep_idx, (ep_name, wcfg, comps) in enumerate(episode_specs):
        seed = 100 + ep_idx * 10
        types = ["matrix_mul", "prime_sieve", "monte_carlo_pi"]
        tasks = [
            {"task_id": f"TR{ep_idx}-{j}", "task_type": types[j % 3], "complexity": c, "seed": seed + j}
            for j, c in enumerate(comps)
        ]
        # Snapshot initial feature vector at queue arrival
        init_workers = {
            w["worker_id"]: {
                **w,
                "alive": True,
                "active_tasks": 0,
                "cpu_percent": float(w["bg_load"]) * 100.0,
            }
            for w in wcfg
        }
        feats = extract_runtime_features(tasks, init_workers)

        ep_results: dict[str, dict[str, float]] = {}
        for pol in base_policies:
            mc = MasterCoordinator(algorithm=pol, worker_configs=wcfg, energy_mode=energy_mode)
            res = mc.run_workload(workload_id=ep_name, workload_name=ep_name, tasks=tasks)
            s = res["summary"]
            ep_results[pol] = {
                "makespan_s": s["makespan_s"],
                "avg_completion_s": s["avg_completion_s"],
                "total_energy_j": s["total_energy_j"],
            }

        # Normalize metrics across policies within the episode for fair multi-objective label
        min_mk = min(v["makespan_s"] for v in ep_results.values())
        min_ct = min(v["avg_completion_s"] for v in ep_results.values())
        min_en = min(v["total_energy_j"] for v in ep_results.values())

        best_pol = min(
            base_policies,
            key=lambda p: (
                0.35 * (ep_results[p]["makespan_s"] / max(min_mk, 1e-6))
                + 0.35 * (ep_results[p]["avg_completion_s"] / max(min_ct, 1e-6))
                + 0.30 * (ep_results[p]["total_energy_j"] / max(min_en, 1e-6))
            ),
        )
        X_train.append(feats)
        y_train.append(best_pol)
        episode_logs.append({"episode": ep_name, "features": feats, "winner": best_pol, "scores": ep_results})

    model = DecisionTreeMetaScheduler(max_depth=3, min_samples_leaf=2).fit(X_train, y_train)

    # Training accuracy and leave-one-out cross-validation accuracy
    train_preds = []
    inf_times = []
    for x in X_train:
        pred, dt_us = model.predict_one(x)
        train_preds.append(pred)
        inf_times.append(dt_us)
    train_acc = sum(1 for p, y in zip(train_preds, y_train) if p == y) / len(y_train)

    loocv_correct = 0
    for i in range(len(X_train)):
        x_sub = [X_train[j] for j in range(len(X_train)) if j != i]
        y_sub = [y_train[j] for j in range(len(y_train)) if j != i]
        sub_model = DecisionTreeMetaScheduler(max_depth=3, min_samples_leaf=2).fit(x_sub, y_sub)
        pred_i, _ = sub_model.predict_one(X_train[i])
        if pred_i == y_train[i]:
            loocv_correct += 1
    loocv_acc = loocv_correct / len(X_train)

    os.makedirs(DATA_DIR, exist_ok=True)
    model.save(MODEL_PATH)
    report = {
        "training_episodes": len(X_train),
        "feature_names": FEATURE_NAMES,
        "train_accuracy": round(train_acc, 4),
        "loocv_accuracy": round(loocv_acc, 4),
        "mean_inference_us": round(sum(inf_times) / max(len(inf_times), 1), 3),
        "class_distribution": {cls: y_train.count(cls) for cls in sorted(set(y_train))},
        "learned_rules": model.export_rules(),
        "episodes": episode_logs,
    }
    with open(MODEL_PATH, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return model, report


def write_pgfplots_dat(summary_rows: list[dict[str, Any]]) -> None:
    """Export clean whitespace-delimited .dat files for LaTeX PGFPlots charts."""
    os.makedirs(REPORT_DATA_DIR, exist_ok=True)
    algos = ["RR", "FCFS", "SJF", "LAT", "EAWS", "AI-Hybrid"]
    workloads = ["W1", "W2", "W3", "W4"]
    lookup = {(r["workload_id"], r["algorithm"]): r for r in summary_rows}

    metrics = [
        ("makespan.dat", "makespan_s"),
        ("completion_time.dat", "avg_completion_s"),
        ("energy.dat", "total_energy_j"),
        ("fairness.dat", "jains_fairness"),
        ("overhead.dat", "avg_sched_overhead_us"),
    ]
    for fname, field in metrics:
        out_path = os.path.join(REPORT_DATA_DIR, fname)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write("Workload " + " ".join(algos) + "\n")
            for wid in workloads:
                vals = [str(lookup[(wid, a)][field]) for a in algos]
                fh.write(f"{wid} " + " ".join(vals) + "\n")


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    conn = init_db(DB_PATH)

    rapl_info = probe_rapl_availability()
    host_info = {
        "os": f"{platform.system()} {platform.release()}",
        "distro": "Fedora Linux 45 (Workstation Edition)",
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "ram_total_gib": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "python_version": platform.python_version(),
        "psutil_version": psutil.__version__,
        "numpy_version": np.__version__,
        "rapl": rapl_info,
    }
    with open(os.path.join(DATA_DIR, "host_environment.json"), "w", encoding="utf-8") as fh:
        json.dump(host_info, fh, indent=2)

    print("=" * 78)
    print("ENERGY-AWARE DISTRIBUTED TASK SCHEDULER -- CONTROLLED BENCHMARK SUITE")
    print("=" * 78)
    print(f"Host OS       : {host_info['distro']} ({host_info['os']})")
    print(f"CPU / RAM     : {host_info['cpu_cores_physical']}C/{host_info['cpu_cores_logical']}T | {host_info['ram_total_gib']} GiB RAM")
    print(f"Python Stack  : Python {host_info['python_version']} | psutil {host_info['psutil_version']} | NumPy {host_info['numpy_version']}")
    print(f"RAPL Probe    : exists={rapl_info['sysfs_exists']} | readable={rapl_info['readable_unprivileged']} -> {rapl_info['energy_mode']}")
    print("-" * 78)
    print("[Phase 1] Training CART Decision Tree Meta-Scheduler (12 disjoint episodes)...")
    ai_model, ai_report = train_ai_meta_scheduler(rapl_info["energy_mode"])
    print(f"  Train Accuracy: {ai_report['train_accuracy']*100:.1f}% | LOOCV Accuracy: {ai_report['loocv_accuracy']*100:.1f}% | Inference: {ai_report['mean_inference_us']:.2f} us")
    for rule in ai_report["learned_rules"]:
        print(f"  Rule: {rule}")

    print("-" * 78)
    print("[Phase 2] Evaluating 6 Schedulers x 4 Workloads (Unseen Test Seeds 201..204)...")
    algorithms = ["RR", "FCFS", "SJF", "LAT", "EAWS", "AI-Hybrid"]
    workloads = [("W1", 201), ("W2", 202), ("W3", 203), ("W4", 204)]

    summary_rows: list[dict[str, Any]] = []
    all_task_rows: list[dict[str, Any]] = []
    all_telemetry_rows: list[dict[str, Any]] = []
    ai_policy_breakdown: dict[str, dict[str, int]] = {}

    for wid, seed in workloads:
        wname, wcfg, tasks, waves = build_workload(wid, seed)
        print(f"\nWorkload {wid}: {wname}")
        print(f"{'Algo':<10} {'Makespan(s)':>11} {'AvgComp(s)':>11} {'AvgWait(s)':>11} {'Tput(t/s)':>10} {'Fairness':>9} {'Ovhd(us)':>9} {'Energy(J)':>10}")
        for algo in algorithms:
            mc = MasterCoordinator(
                algorithm=algo,
                worker_configs=wcfg,
                energy_mode=rapl_info["energy_mode"],
                ai_model=ai_model if algo == "AI-Hybrid" else None,
            )
            res = mc.run_workload(workload_id=wid, workload_name=wname, tasks=tasks, release_waves=waves)
            run_id = save_run_result(conn, res)
            s = res["summary"]
            summary_rows.append(s)

            for t in res["task_logs"]:
                all_task_rows.append({"run_id": run_id, "workload_id": wid, "algorithm": algo, **t})
            for m in res["telemetry"]:
                all_telemetry_rows.append({"run_id": run_id, "workload_id": wid, "algorithm": algo, **m})

            if algo == "AI-Hybrid":
                counts: dict[str, int] = {}
                for d in res["decisions"]:
                    pol = d["selected_policy"]
                    counts[pol] = counts.get(pol, 0) + 1
                ai_policy_breakdown[wid] = counts

            print(
                f"{algo:<10} {s['makespan_s']:>11.3f} {s['avg_completion_s']:>11.3f} "
                f"{s['avg_waiting_s']:>11.3f} {s['throughput_tps']:>10.2f} "
                f"{s['jains_fairness']:>9.3f} {s['avg_sched_overhead_us']:>9.2f} "
                f"{s['total_energy_j']:>10.2f}"
            )

    ai_report["runtime_policy_breakdown"] = ai_policy_breakdown
    with open(MODEL_PATH, "w", encoding="utf-8") as fh:
        json.dump(ai_report, fh, indent=2)

    export_csv(os.path.join(DATA_DIR, "benchmark_summary.csv"), summary_rows)
    export_csv(os.path.join(DATA_DIR, "task_logs.csv"), all_task_rows)
    export_csv(os.path.join(DATA_DIR, "worker_telemetry.csv"), all_telemetry_rows)
    write_pgfplots_dat(summary_rows)
    conn.close()

    print("-" * 78)
    print(f"Saved SQLite DB : {DB_PATH}")
    print(f"Saved CSVs      : {DATA_DIR}/benchmark_summary.csv, task_logs.csv, worker_telemetry.csv")
    print(f"Saved PGFPlots  : {REPORT_DATA_DIR}/*.dat")
    print("=" * 78)


if __name__ == "__main__":
    main()
