"""Energy probing (Intel RAPL) and empirical power-estimation module."""

from __future__ import annotations

import os
from typing import Any


RAPL_PATH = "/sys/class/powercap/intel-rapl:0/energy_uj"


def probe_rapl_availability() -> dict[str, Any]:
    """Inspect Linux powercap/RAPL availability and unprivileged read permissions."""
    exists = os.path.exists(RAPL_PATH)
    readable = False
    sample_uj = None
    error_reason = ""
    if not exists:
        error_reason = "powercap sysfs node not present"
    else:
        try:
            with open(RAPL_PATH, "r", encoding="utf-8") as fh:
                sample_uj = int(fh.read().strip())
            readable = True
        except PermissionError as exc:
            error_reason = (
                f"PermissionError ({exc.strerror}): restricted to root on Linux >= 5.10 "
                "(CVE-2020-8694 mitigation)"
            )
        except OSError as exc:
            error_reason = f"{type(exc).__name__}: {exc}"

    return {
        "rapl_path": RAPL_PATH,
        "sysfs_exists": exists,
        "readable_unprivileged": readable,
        "sample_uj": sample_uj,
        "reason": error_reason,
        "energy_mode": "RAPL_DIRECT" if readable else "ESTIMATED_FAN_POWER_MODEL",
    }


def estimate_power_watts(
    utilization_pct: float,
    p_idle: float,
    p_max: float,
    exponent_r: float = 1.4,
) -> float:
    """
    Estimate instantaneous power draw (Watts) using the Fan, Weber & Barroso (ISCA 2007)
    empirical non-linear CPU power model:
        P(u) = P_idle + (P_max - P_idle) * (2u - u^r),   u in [0, 1].
    """
    u = max(0.0, min(1.0, utilization_pct / 100.0))
    scale = (2.0 * u) - (u ** exponent_r)
    scale = max(0.0, min(1.0, scale))
    return p_idle + (p_max - p_idle) * scale


def integrate_worker_energy_joules(
    samples: list[dict[str, Any]],
    worker_profiles: dict[str, dict[str, float]],
    run_start_ts: float,
    run_end_ts: float,
) -> dict[str, Any]:
    """
    Numerically integrate instantaneous power P_w(u(t)) over [run_start_ts, run_end_ts]
    using trapezoidal/piecewise integration of real psutil CPU utilization samples.
    Returns per-worker energy (J), average power (W), and cluster total energy (J).
    """
    by_worker: dict[str, list[tuple[float, float]]] = {wid: [] for wid in worker_profiles}
    for s in samples:
        wid = s["worker_id"]
        if wid in by_worker:
            by_worker[wid].append((float(s["timestamp"]), float(s["cpu_percent"])))

    per_worker: dict[str, dict[str, float]] = {}
    total_energy_j = 0.0
    duration = max(run_end_ts - run_start_ts, 1e-6)

    for wid, prof in worker_profiles.items():
        p_idle = float(prof["p_idle"])
        p_max = float(prof["p_max"])
        pts = sorted(by_worker.get(wid, []), key=lambda x: x[0])

        if not pts:
            avg_power = p_idle
            energy_j = avg_power * duration
            avg_cpu = 0.0
            peak_cpu = 0.0
        else:
            energy_j = 0.0
            # Pad start and end boundaries with nearest utilization sample
            padded = [(run_start_ts, pts[0][1])] + pts + [(run_end_ts, pts[-1][1])]
            for idx in range(len(padded) - 1):
                t0, u0 = padded[idx]
                t1, u1 = padded[idx + 1]
                dt = max(0.0, t1 - t0)
                if dt <= 0.0:
                    continue
                p0 = estimate_power_watts(u0, p_idle, p_max)
                p1 = estimate_power_watts(u1, p_idle, p_max)
                energy_j += 0.5 * (p0 + p1) * dt
            avg_power = energy_j / duration
            avg_cpu = sum(u for _, u in pts) / len(pts)
            peak_cpu = max(u for _, u in pts)

        total_energy_j += energy_j
        per_worker[wid] = {
            "energy_joules": round(energy_j, 4),
            "avg_power_watts": round(avg_power, 4),
            "avg_cpu_percent": round(avg_cpu, 2),
            "peak_cpu_percent": round(peak_cpu, 2),
            "sample_count": len(pts),
        }

    return {
        "total_energy_joules": round(total_energy_j, 4),
        "avg_cluster_power_watts": round(total_energy_j / duration, 4),
        "duration_s": round(duration, 4),
        "per_worker": per_worker,
    }
