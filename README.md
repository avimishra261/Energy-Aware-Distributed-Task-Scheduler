# Energy-Aware Distributed Task Scheduler

A Master–Worker distributed task scheduling testbed, multi-algorithm comparative study, and interactive web dashboard developed as a B.Tech CSE Major Project (IIST Indore / RGPV Bhopal).

## Quick Start (For Teammates)

### 1. Clone the Repository
```bash
git clone https://github.com/avimishra261/Energy-Aware-Distributed-Task-Scheduler.git
cd Energy-Aware-Distributed-Task-Scheduler
```

### 2. Requirements
- Linux (tested on Fedora 45) / Python 3.10+
- Python packages: `psutil`, `numpy` (all other modules use Python standard library: `socket`, `multiprocessing`, `threading`, `sqlite3`, `http.server`).

### 3. Run the Live Web Dashboard (Fastest Demo)
```bash
python3 -m src.dashboard --port 8080
```
Open `http://127.0.0.1:8080` in your browser:
- **Cluster Overview & Job Runner:** View worker telemetry (`W1`–`W4`), submit live batches, and inspect Master scheduling decisions.
- **Comparative Study & AI Analytics:** View grouped charts comparing all 6 algorithms across workloads `W1`–`W4`, learned CART Decision Tree rules, and runtime policy switches.

### 4. Re-Run the Full Controlled Benchmark Suite
```bash
python3 -m src.benchmark
```
This probes Linux Intel RAPL permissions, trains the CART meta-scheduler on 12 disjoint episodes (seeds `100`–`111`), evaluates all 6 algorithms across 4 unseen test workloads (`W1`–`W4`, seeds `201`–`204`), and updates `data/scheduler.db`, `data/*.csv`, and `report/data/*.dat`.

## Repository Structure
- `src/` — Core distributed engine (`protocol.py`, `tasks.py`, `energy.py`, `ai_scheduler.py`, `schedulers.py`, `storage.py`, `worker.py`, `master.py`, `benchmark.py`, `dashboard.py`)
- `data/` — Genuine measured benchmark outputs (`scheduler.db`, `benchmark_summary.csv`, `task_logs.csv`, `worker_telemetry.csv`, `ai_model_report.json`)
- `diagrams/` — High-DPI StarUML / Draw.io style Architecture, Use Case, Activity, Deployment, and Sequence diagrams (`.png` + `.svg`)
- `report/` — Complete LaTeX B.Tech Major Project Report (`Energy_Aware_Distributed_Task_Scheduler_Report.pdf`)
- `Project_Guide_and_Viva_QA.pdf` — Easy-language project explanation, report walkthrough, and 30 Viva Questions & Answers for teammates
- `ides.md` — Master project brief and engineering design instructions

## Six Scheduling Algorithms Compared
1. **RR** (Round Robin)
2. **FCFS** (First-Come First-Served)
3. **SJF** (Shortest Job First)
4. **LAT** (Least Active Tasks)
5. **EAWS** (Energy-Aware Weighted Scheduler)
6. **AI-Hybrid** (Pure-NumPy CART Decision Tree Runtime Meta-Scheduler)
