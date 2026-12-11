"""Interactive Web Dashboard & Distributed Job Runner powered by SQLite + MasterCoordinator."""

from __future__ import annotations

import argparse
import html
import json
import os
import sqlite3
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from src.ai_scheduler import DecisionTreeMetaScheduler
from src.energy import probe_rapl_availability
from src.master import MasterCoordinator
from src.storage import init_db, save_run_result

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DB_PATH = os.path.join(DATA_DIR, "scheduler.db")
MODEL_PATH = os.path.join(DATA_DIR, "ai_model_report.json")
ENV_PATH = os.path.join(DATA_DIR, "host_environment.json")


def _load_json(path: str, default: Any) -> Any:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return default


def _query_db() -> dict[str, Any]:
    if not os.path.exists(DB_PATH):
        return {"runs": [], "workers": [], "energy": [], "decisions": []}
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    runs = [dict(r) for r in conn.execute("SELECT * FROM experiment_runs ORDER BY run_id ASC").fetchall()]
    workers = [dict(r) for r in conn.execute("SELECT * FROM worker_nodes ORDER BY worker_id ASC").fetchall()]
    energy = [dict(r) for r in conn.execute("SELECT * FROM energy_estimates").fetchall()]
    decisions = [dict(r) for r in conn.execute("SELECT * FROM scheduling_decisions ORDER BY decision_id DESC LIMIT 18").fetchall()]
    conn.close()
    return {"runs": runs, "workers": workers, "energy": energy, "decisions": decisions}


def _svg_grouped_bar(runs: list[dict[str, Any]], metric_key: str, title: str, unit: str) -> str:
    workloads = ["W1", "W2", "W3", "W4"]
    algos = ["RR", "FCFS", "SJF", "LAT", "EAWS", "AI-Hybrid"]
    colors = {
        "RR": "#64748b",
        "FCFS": "#94a3b8",
        "SJF": "#0284c7",
        "LAT": "#0d9488",
        "EAWS": "#16a34a",
        "AI-Hybrid": "#7c3aed",
    }
    lookup = {(r["workload_id"], r["algorithm"]): float(r[metric_key]) for r in runs}
    vals = [lookup.get((w, a), 0.0) for w in workloads for a in algos]
    max_v = max(vals) if vals and max(vals) > 0 else 1.0

    width, height = 620, 250
    pad_l, pad_r, pad_t, pad_b = 48, 16, 34, 42
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    group_w = plot_w / len(workloads)
    bar_w = (group_w * 0.78) / len(algos)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;">',
        f'<text x="{width/2:.1f}" y="20" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">{html.escape(title)} ({html.escape(unit)})</text>',
    ]
    for g in range(5):
        y = pad_t + plot_h * (1 - g / 4)
        v = max_v * g / 4
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width-pad_r}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l-6}" y="{y+4:.1f}" text-anchor="end" font-size="10" fill="#475569">{v:.1f}</text>')

    for wi, wid in enumerate(workloads):
        gx = pad_l + wi * group_w + group_w * 0.11
        for ai, algo in enumerate(algos):
            val = lookup.get((wid, algo), 0.0)
            bh = (val / max_v) * plot_h
            bx = gx + ai * bar_w
            by = pad_t + plot_h - bh
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w-2:.1f}" height="{bh:.1f}" rx="2" fill="{colors[algo]}"/>'
            )
        parts.append(
            f'<text x="{pad_l + (wi + 0.5) * group_w:.1f}" y="{height-16}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">{wid}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def render_html(tab: str, live_msg: str = "") -> str:
    db = _query_db()
    ai_rep = _load_json(MODEL_PATH, {})
    env = _load_json(ENV_PATH, {})
    runs = db["runs"]
    workers = db["workers"]
    decisions = db["decisions"]

    # Latest energy telemetry per worker from most recent run
    latest_run_id = runs[-1]["run_id"] if runs else 0
    latest_energy = {
        e["worker_id"]: e for e in db["energy"] if e["run_id"] == latest_run_id
    }

    worker_cards = []
    for w in workers:
        wid = w["worker_id"]
        le = latest_energy.get(wid, {})
        avg_cpu = float(le.get("avg_cpu_percent", w["bg_load"] * 100.0))
        avg_pwr = float(le.get("avg_power_watts", w["p_idle_w"]))
        ej = float(le.get("energy_joules", 0.0))
        badge_cls = "badge-warn" if w["bg_load"] > 0 else "badge-ok"
        badge_txt = "CONTENDED / LEGACY" if w["bg_load"] > 0 else "EFFICIENT / READY"
        worker_cards.append(
            f"""
            <div class="card worker-card">
              <div class="row-between"><strong>Node {html.escape(wid)}</strong><span class="badge {badge_cls}">{badge_txt}</span></div>
              <div class="meta">Capacity: {w['capacity_factor']:.2f}x | Slots: {w['max_concurrency']} | Power Envelope: {w['p_idle_w']:.1f}W–{w['p_max_w']:.1f}W</div>
              <div class="bar-label"><span>Measured Avg CPU</span><span>{avg_cpu:.1f}%</span></div>
              <div class="bar-bg"><div class="bar-fill" style="width:{min(100.0, avg_cpu):.1f}%;"></div></div>
              <div class="stats-row"><span>Avg Power: <b>{avg_pwr:.2f} W</b></span><span>Run Energy: <b>{ej:.2f} J</b></span></div>
            </div>
            """
        )

    decision_rows = []
    for d in decisions[:10]:
        decision_rows.append(
            f"<tr><td>{d['decision_id']}</td><td>{html.escape(d['task_id'])}</td><td>{html.escape(d['worker_id'])}</td>"
            f"<td><span class='pill'>{html.escape(d['selected_policy'])}</span></td>"
            f"<td>{d['worker_cpu_at_decision']:.1f}%</td><td>{d['decision_overhead_us']:.2f} us</td></tr>"
        )

    run_rows = []
    for r in runs:
        run_rows.append(
            f"<tr><td>{html.escape(r['workload_id'])}</td><td>{html.escape(r['algorithm'])}</td>"
            f"<td>{r['makespan_s']:.3f}</td><td>{r['avg_completion_s']:.3f}</td>"
            f"<td>{r['avg_waiting_s']:.3f}</td><td>{r['throughput_tps']:.2f}</td>"
            f"<td>{r['jains_fairness']:.3f}</td><td>{r['avg_sched_overhead_us']:.2f}</td>"
            f"<td>{r['total_energy_j']:.2f}</td></tr>"
        )

    overview_active = "active" if tab == "overview" else ""
    analytics_active = "active" if tab == "analytics" else ""
    rapl_mode = env.get("rapl", {}).get("energy_mode", "ESTIMATED_FAN_POWER_MODEL")
    banner = f'<div class="alert">{html.escape(live_msg)}</div>' if live_msg else ""

    if tab == "analytics":
        svg_mk = _svg_grouped_bar(runs, "makespan_s", "Total Makespan Comparison (W1-W4)", "seconds")
        svg_ct = _svg_grouped_bar(runs, "avg_completion_s", "Average Task Completion Time (W1-W4)", "seconds")
        svg_en = _svg_grouped_bar(runs, "total_energy_j", "Estimated Cluster Energy Consumption (W1-W4)", "Joules")
        svg_fr = _svg_grouped_bar(runs, "jains_fairness", "Worker Load Fairness Index (W1-W4)", "Jain's Index")
        rules_html = "".join(f"<li><code>{html.escape(r)}</code></li>" for r in ai_rep.get("learned_rules", []))
        bd = ai_rep.get("runtime_policy_breakdown", {})
        bd_html = "".join(
            f"<tr><td>{html.escape(w)}</td><td><code>{html.escape(json.dumps(c))}</code></td></tr>"
            for w, c in sorted(bd.items())
        )
        body_html = f"""
        <div class="card" style="margin-bottom:12px; padding:10px 16px; display:flex; gap:18px; align-items:center; flex-wrap:wrap; font-size:12px; font-weight:600;">
          <span>Algorithm Legend:</span>
          <span><span style="display:inline-block;width:11px;height:11px;background:#64748b;border-radius:2px;margin-right:5px;"></span>RR</span>
          <span><span style="display:inline-block;width:11px;height:11px;background:#94a3b8;border-radius:2px;margin-right:5px;"></span>FCFS</span>
          <span><span style="display:inline-block;width:11px;height:11px;background:#0284c7;border-radius:2px;margin-right:5px;"></span>SJF</span>
          <span><span style="display:inline-block;width:11px;height:11px;background:#0d9488;border-radius:2px;margin-right:5px;"></span>LAT</span>
          <span><span style="display:inline-block;width:11px;height:11px;background:#16a34a;border-radius:2px;margin-right:5px;"></span>EAWS</span>
          <span><span style="display:inline-block;width:11px;height:11px;background:#7c3aed;border-radius:2px;margin-right:5px;"></span>AI-Hybrid</span>
        </div>
        <div class="grid-2">
          <div class="card">{svg_mk}</div>
          <div class="card">{svg_ct}</div>
          <div class="card">{svg_en}</div>
          <div class="card">{svg_fr}</div>
        </div>
        <div class="grid-2" style="margin-top:12px;">
          <div class="card">
            <h3>AI-Hybrid CART Decision Tree Rules (LOOCV: {ai_rep.get('loocv_accuracy', 0)*100:.1f}%, Inference: {ai_rep.get('mean_inference_us', 0):.2f} us)</h3>
            <ul class="rules">{rules_html}</ul>
          </div>
          <div class="card">
            <h3>Runtime Policy Switching Breakdown (AI-Hybrid)</h3>
            <table><thead><tr><th>Workload</th><th>Selected Sub-Policy Counts</th></tr></thead><tbody>{bd_html}</tbody></table>
          </div>
        </div>
        """
    else:
        body_html = f"""
        <div class="grid-4">
          <div class="card kpi"><div class="kpi-label">Active Cluster Nodes</div><div class="kpi-val">{len(workers)}</div><div class="kpi-sub">Master-Worker TCP/JSON</div></div>
          <div class="card kpi"><div class="kpi-label">Recorded Benchmark Runs</div><div class="kpi-val">{len(runs)}</div><div class="kpi-sub">6 Algorithms x 4 Workloads</div></div>
          <div class="card kpi"><div class="kpi-label">AI Meta-Scheduler</div><div class="kpi-val">{ai_rep.get('mean_inference_us', 0):.2f} us</div><div class="kpi-sub">CART Depth-3 (LOOCV {ai_rep.get('loocv_accuracy', 0)*100:.1f}%)</div></div>
          <div class="card kpi"><div class="kpi-label">Energy Telemetry Mode</div><div class="kpi-val" style="font-size:15px;">Fan Power Model</div><div class="kpi-sub">RAPL Unprivileged Blocked</div></div>
        </div>

        <h3 class="sec-title">Worker Cluster Telemetry & Power Envelopes</h3>
        <div class="grid-4">{"".join(worker_cards)}</div>

        <div class="grid-2" style="margin-top:14px;">
          <div class="card">
            <h3>Submit Live Distributed Batch Job</h3>
            <form method="POST" action="/submit" class="form-grid">
              <label>Scheduling Policy
                <select name="algorithm">
                  <option value="AI-Hybrid">AI-Hybrid (CART Meta-Scheduler)</option>
                  <option value="EAWS">EAWS (Energy-Aware Weighted)</option>
                  <option value="SJF">SJF (Shortest Job First)</option>
                  <option value="LAT">LAT (Least Active Tasks)</option>
                  <option value="FCFS">FCFS (First-Come First-Served)</option>
                  <option value="RR">RR (Round Robin)</option>
                </select>
              </label>
              <label>Workload Profile
                <select name="workload_id">
                  <option value="W1">W1 - Uniform Homogeneous</option>
                  <option value="W2">W2 - Bimodal Mixed (Convoy)</option>
                  <option value="W3">W3 - Heterogeneous & Contended</option>
                </select>
              </label>
              <button type="submit" class="btn">Execute Batch on Worker Cluster</button>
            </form>
            <p class="hint">Dispatches genuine CPU tasks over localhost TCP sockets with live <code>psutil</code> monitoring and logs into <code>data/scheduler.db</code>.</p>
          </div>
          <div class="card">
            <h3>Recent Master Scheduling Decisions</h3>
            <table>
              <thead><tr><th>ID</th><th>Task</th><th>Worker</th><th>Policy</th><th>Worker CPU</th><th>Overhead</th></tr></thead>
              <tbody>{"".join(decision_rows)}</tbody>
            </table>
          </div>
        </div>
        """

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Energy-Aware Distributed Task Scheduler</title>
<style>
  * {{ box-sizing: border-box; font-family: 'Liberation Sans', system-ui, -apple-system, sans-serif; }}
  body {{ margin: 0; background: #f8fafc; color: #0f172a; }}
  header {{ background: #0f172a; color: #ffffff; padding: 14px 28px; display: flex; justify-content: space-between; align-items: center; }}
  header h1 {{ margin: 0; font-size: 18px; letter-spacing: 0.2px; }}
  header .sub {{ font-size: 12px; color: #94a3b8; margin-top: 2px; }}
  nav a {{ color: #cbd5e1; text-decoration: none; margin-left: 14px; padding: 7px 14px; border-radius: 6px; font-size: 13px; font-weight: 600; }}
  nav a.active {{ background: #2563eb; color: #ffffff; }}
  main {{ max-width: 1360px; margin: 18px auto; padding: 0 22px 24px; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px; box-shadow: 0 1px 2px rgba(15,23,42,0.04); }}
  .card h3 {{ margin: 0 0 10px; font-size: 14px; color: #0f172a; }}
  .sec-title {{ margin: 16px 0 10px; font-size: 14px; color: #334155; text-transform: uppercase; letter-spacing: 0.6px; }}
  .kpi-label {{ font-size: 12px; color: #64748b; font-weight: 600; }}
  .kpi-val {{ font-size: 24px; font-weight: 700; color: #1e293b; margin: 4px 0; }}
  .kpi-sub {{ font-size: 11px; color: #64748b; }}
  .row-between {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }}
  .meta {{ font-size: 11px; color: #64748b; margin-bottom: 10px; }}
  .badge {{ font-size: 10px; font-weight: 700; padding: 2px 7px; border-radius: 999px; }}
  .badge-ok {{ background: #dcfce7; color: #166534; }}
  .badge-warn {{ background: #fef3c7; color: #92400e; }}
  .bar-label {{ display: flex; justify-content: space-between; font-size: 11px; color: #475569; margin-bottom: 4px; }}
  .bar-bg {{ height: 8px; background: #e2e8f0; border-radius: 4px; overflow: hidden; margin-bottom: 10px; }}
  .bar-fill {{ height: 100%; background: linear-gradient(90deg, #2563eb, #0ea5e9); }}
  .stats-row {{ display: flex; justify-content: space-between; font-size: 12px; color: #334155; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid #e2e8f0; }}
  th {{ background: #f1f5f9; color: #334155; font-weight: 700; }}
  .pill {{ background: #ede9fe; color: #5b21b6; padding: 2px 7px; border-radius: 5px; font-weight: 600; font-size: 11px; }}
  .form-grid {{ display: grid; gap: 10px; }}
  label {{ display: grid; gap: 4px; font-size: 12px; font-weight: 600; color: #334155; }}
  select {{ padding: 8px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 13px; background: #fff; }}
  .btn {{ background: #2563eb; color: #fff; border: none; padding: 10px 14px; border-radius: 6px; font-weight: 700; font-size: 13px; cursor: pointer; }}
  .hint {{ font-size: 11px; color: #64748b; margin-top: 8px; }}
  .rules {{ margin: 0; padding-left: 18px; font-size: 12px; line-height: 1.65; }}
  .alert {{ background: #dcfce7; border: 1px solid #86efac; color: #14532d; padding: 10px 14px; border-radius: 8px; margin-bottom: 14px; font-size: 13px; font-weight: 600; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Energy-Aware Distributed Task Scheduler</h1>
    <div class="sub">Host: {html.escape(env.get('distro', 'Fedora Linux'))} | Python {html.escape(env.get('python_version', '3.15'))} | Telemetry Mode: {html.escape(rapl_mode)}</div>
  </div>
  <nav>
    <a href="/?tab=overview" class="{overview_active}">Cluster Overview & Job Runner</a>
    <a href="/?tab=analytics" class="{analytics_active}">Comparative Study & AI Analytics</a>
  </nav>
</header>
<main>
  {banner}
  {body_html}
</main>
</body>
</html>"""


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, payload: Any, code: int = 200) -> None:
        raw = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, body: str, code: int = 200) -> None:
        raw = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        if parsed.path == "/api/status":
            self._send_json({"status": "ok", "environment": _load_json(ENV_PATH, {}), "rapl": probe_rapl_availability()})
        elif parsed.path == "/api/experiments":
            self._send_json(_query_db()["runs"])
        elif parsed.path == "/api/telemetry":
            self._send_json(_query_db()["energy"])
        elif parsed.path == "/api/ai_model":
            self._send_json(_load_json(MODEL_PATH, {}))
        else:
            tab = qs.get("tab", ["overview"])[0]
            msg = qs.get("msg", [""])[0]
            self._send_html(render_html(tab=tab, live_msg=msg))

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8")
        params = urllib.parse.parse_qs(body)
        algo = params.get("algorithm", ["AI-Hybrid"])[0]
        wid = params.get("workload_id", ["W3"])[0]

        from src.benchmark import build_workload

        wname, wcfg, tasks, waves = build_workload(wid, seed=999)
        ai_model = DecisionTreeMetaScheduler.load(MODEL_PATH) if algo == "AI-Hybrid" and os.path.exists(MODEL_PATH) else None
        mc = MasterCoordinator(algorithm=algo, worker_configs=wcfg, ai_model=ai_model)
        res = mc.run_workload(workload_id=wid, workload_name=f"{wname} (Live)", tasks=tasks, release_waves=waves)
        conn = init_db(DB_PATH)
        save_run_result(conn, res)
        conn.close()
        s = res["summary"]
        msg = f"Completed live {wid} batch using {algo}: makespan={s['makespan_s']:.3f}s, avg_comp={s['avg_completion_s']:.3f}s, energy={s['total_energy_j']:.2f}J"

        if self.path == "/api/submit":
            self._send_json({"message": msg, "summary": s})
        else:
            self.send_response(303)
            self.send_header("Location", f"/?tab=overview&msg={urllib.parse.quote(msg)}")
            self.end_headers()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Energy-Aware Scheduler Dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"Dashboard listening on http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
