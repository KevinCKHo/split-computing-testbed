"""Investigate the variation in full-local inference time on the edge laptop (no server needed).

The checkpoint saw full local at 46 ms in the first profile and 37 ms in the other three. This
script separates the likely causes:
  * warm-up / CPU clock ramp: per-request time against request index from a cold start;
  * drift over a session (thermal, background tasks): several blocks with pauses between them;
  * thread count: the same block at different torch thread counts;
  * power: AC state, power plan and CPU clock logged with every request.

    python scripts\\local_variance.py                       # 5 blocks x 300 requests, threads 4
    python scripts\\local_variance.py --threads 1 2 4 8 --blocks 3 --pause-s 30

Writes results/local_variance/<timestamp>/{requests.csv, summary.csv, env.json}.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from splitbench import envinfo  # noqa: E402
from splitbench.model import load_backbone  # noqa: E402
from splitbench.preprocess import load_frames, normalize  # noqa: E402
from splitbench.timing import now_ns  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="resnet50")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--frames", default="data/frames.npy")
    ap.add_argument("--threads", type=int, nargs="*", default=[4])
    ap.add_argument("--blocks", type=int, default=5, help="blocks per thread count")
    ap.add_argument("--requests", type=int, default=300, help="requests per block (no warm-up is dropped here)")
    ap.add_argument("--pause-s", type=float, default=20, help="idle pause between blocks")
    ap.add_argument("--outdir", default="results/local_variance")
    a = ap.parse_args()

    out = ROOT / a.outdir / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    env = envinfo.collect("cpu", role="edge-local-variance")
    (out / "env.json").write_text(json.dumps(env, indent=2, default=str))
    if env.get("ac_online") is False:
        print("WARNING: on battery. Plug in AC power for the measurements used in the report.")
    frames = load_frames(str(ROOT / a.frames), 200)
    model = load_backbone(a.model, not a.no_pretrained)
    rows = []
    with torch.inference_mode():
        for th in a.threads:
            torch.set_num_threads(th)
            for b in range(a.blocks):
                if rows:
                    time.sleep(a.pause_s)
                print(f"threads={th} block {b + 1}/{a.blocks} ...", flush=True)
                for i in range(a.requests):
                    pw = envinfo.power_snapshot()
                    x = normalize(frames[i % len(frames)])
                    t0 = now_ns()
                    model(x)
                    rows.append({"threads": th, "block": b, "req": i, "t_unix": time.time(),
                                 "edge_compute_ms": (now_ns() - t0) / 1e6, **pw})
    df = pd.DataFrame(rows)
    df.to_csv(out / "requests.csv", index=False)

    def stats(g: pd.DataFrame) -> pd.Series:
        v = g.edge_compute_ms
        steady = v[g.req >= 20]
        return pd.Series({"first20_p50": v[g.req < 20].median(), "steady_p50": steady.median(),
                          "steady_p95": steady.quantile(0.95), "steady_p99": steady.quantile(0.99),
                          "steady_cv": steady.std() / steady.mean(),
                          "cpu_mhz_p50": g.cpu_mhz.median() if g.cpu_mhz.notna().any() else np.nan,
                          "ac_online": g.ac_online.iloc[0]})
    s = df.groupby(["threads", "block"]).apply(stats).reset_index()
    s.round(3).to_csv(out / "summary.csv", index=False)
    print(s.round(2).to_string(index=False))
    for th, g in s.groupby("threads"):
        spread = g.steady_p50.max() / g.steady_p50.min() - 1
        print(f"threads={th}: steady median ranges {g.steady_p50.min():.1f}-{g.steady_p50.max():.1f} ms "
              f"across blocks ({spread:.0%}); first-20 vs steady in block 1: "
              f"{g.first20_p50.iloc[0]:.1f} vs {g.steady_p50.iloc[0]:.1f} ms")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
