"""Run every configuration under every network profile from the edge laptop.

    python scripts/run_matrix.py --shaper app      # any OS: app-level rate + delay (default on Windows)
    python scripts/run_matrix.py --shaper qos      # Windows: OS QoS rate limit + app-level delay (admin)
    python scripts/run_matrix.py --shaper netem    # Linux: tc htb + netem (sudo)
    python scripts/run_matrix.py --dry-run         # print commands only

Repeatability (final report): run the whole matrix several times in one session, with the
profile order and the config order shuffled per repeat (seeded, so it is reproducible), an
unshaped baseline cell, and a pause between cells:

    python scripts/run_matrix.py --repeats 3 --shuffle --baseline --settle-s 10 --out results/final/raw.csv

Each repeat gets its own `rep` value in raw.csv; analyze.py reports the spread across repeats.

Delay convention everywhere: profile delay_ms is ONE-WAY and is paid in both directions,
so the emulated RTT = 2 x delay_ms on top of the physical link.
"""
from __future__ import annotations

import argparse
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def sh(cmd: list[str], dry: bool) -> None:
    print("+", " ".join(cmd), flush=True)
    if not dry:
        subprocess.run(cmd, check=True, cwd=ROOT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--frames", default="data/frames.npy")
    ap.add_argument("--out", default="results/raw.csv")
    ap.add_argument("--shaper", choices=["app", "qos", "netem", "none"],
                    default="app" if platform.system() == "Windows" else "netem")
    ap.add_argument("--profiles", nargs="*", help="only these profile names")
    ap.add_argument("--only", nargs="*", help="only these config names (passed to the client)")
    ap.add_argument("--repeats", type=int, default=1, help="run the matrix this many times")
    ap.add_argument("--shuffle", action="store_true", help="shuffle profile and config order in each repeat (seed = repeat index)")
    ap.add_argument("--baseline", action="store_true", help="add an unshaped 'none' profile (physical link only) to each repeat")
    ap.add_argument("--settle-s", type=float, default=0, help="pause between cells (thermal / clock settling)")
    ap.add_argument("--requests", type=int, default=0, help="measured requests per cell (default: config)")
    ap.add_argument("--run-id", default="", help="label written to every row (default: start time)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("client_args", nargs=argparse.REMAINDER, help="extra args after -- go to the client")
    a = ap.parse_args()
    exp = yaml.safe_load((ROOT / a.config).read_text())
    iface = exp["edge"].get("iface", "")
    extra = [x for x in a.client_args if x != "--"]
    run_id = a.run_id or time.strftime("%Y%m%d_%H%M%S")
    ps = ["powershell", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "scripts/win_qos.ps1")]
    netem = ["sudo", str(ROOT / "scripts/netem.sh")]
    profiles = [p for p in exp["profiles"] if not a.profiles or p["name"] in a.profiles]
    if a.baseline:
        profiles = [{"name": "none", "rate_mbit": 0, "delay_ms": 0}] + profiles
    try:
        for rep in range(a.repeats):
            order = list(profiles)
            if a.shuffle:
                random.Random(rep).shuffle(order)
            print(f"=== run {run_id} repeat {rep + 1}/{a.repeats}: {[p['name'] for p in order]}", flush=True)
            for p in order:
                rate, delay = p["rate_mbit"], p["delay_ms"]
                shaping: list[str] = []
                if p["name"] == "none":
                    if a.shaper == "qos":
                        sh(ps + ["-Clear"], a.dry_run)
                    elif a.shaper == "netem":
                        sh(netem + ["clear", iface], a.dry_run)
                elif a.shaper == "app":
                    shaping = ["--rate-mbit", str(rate), "--delay-ms", str(delay)]
                elif a.shaper == "qos":
                    sh(ps + ["-RateMbit", str(rate)], a.dry_run)
                    shaping = ["--delay-ms", str(delay)]
                elif a.shaper == "netem":  # whole RTT on edge egress
                    sh(netem + ["apply", iface, str(rate), str(2 * delay),
                                str(p.get("loss_pct", 0)), str(p.get("jitter_ms", 0))], a.dry_run)
                cmd = [sys.executable, "-m", "splitbench.client", "--config", a.config, "--profile", p["name"],
                       "--frames", a.frames, "--out", a.out, "--run-id", run_id, "--rep", str(rep), *shaping]
                if a.requests:
                    cmd += ["--requests", str(a.requests)]
                if a.only:
                    cmd += ["--only", *a.only]
                if a.shuffle:
                    cmd += ["--shuffle-seed", str(rep)]
                sh(cmd + extra, a.dry_run)
                if a.settle_s and not a.dry_run:
                    time.sleep(a.settle_s)
    finally:
        if a.shaper == "qos":
            sh(ps + ["-Clear"], a.dry_run)
        elif a.shaper == "netem":
            sh(netem + ["clear", iface], a.dry_run)


if __name__ == "__main__":
    main()
