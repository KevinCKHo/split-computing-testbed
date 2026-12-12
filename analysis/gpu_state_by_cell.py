"""Match the server's nvidia-smi session log to each measured cell by time (report §3.3 d).

    python analysis/gpu_state_by_cell.py results/final/server_gpu_keepwarm20_20261211_211358.csv \
        results/final/raw.csv --out results/final/gpu_state_by_cell.csv

nvidia-smi timestamps are local time on the server (America/Los_Angeles); raw.csv ts_unix is the edge's
Unix time. Cells last seconds to minutes, so a small offset between the two clocks does not matter.
"""
import argparse

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("gpu_log"); ap.add_argument("raw", nargs="+")
ap.add_argument("--tz", default="America/Los_Angeles"); ap.add_argument("--out")
a = ap.parse_args()
g = pd.read_csv(a.gpu_log, skipinitialspace=True)
g.columns = [c.strip() for c in g.columns]
t = pd.to_datetime(g.timestamp, format="%Y/%m/%d %H:%M:%S.%f").dt.tz_localize(a.tz)
g["t"] = (t - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
print("whole session:", (g.pstate.value_counts(normalize=True) * 100).round(2).to_dict())
rows = []
for f in a.raw:
    d = pd.read_csv(f)
    d = d[d.warmup == 0]
    for (prof, cfg, rep), x in d.groupby(["profile", "config", "rep"]):
        w = g[(g.t >= x.ts_unix.min()) & (g.t <= x.ts_unix.max())]
        rows.append(dict(source=f, profile=prof, config=cfg, rep=rep, samples=len(w),
                         pct_P0=(w.pstate == "P0").mean() * 100, pct_P8=(w.pstate == "P8").mean() * 100,
                         sm_mhz_p50=w["clocks.sm"].median(), mem_mhz_p50=w["clocks.mem"].median(),
                         gpu_util_p50=w["utilization.gpu"].median()))
r = pd.DataFrame(rows)
agg = r.groupby(["source", "profile", "config"]).agg(
    samples=("samples", "sum"), pct_P0=("pct_P0", "mean"), pct_P8=("pct_P8", "mean"),
    sm_mhz_p50=("sm_mhz_p50", "median"), mem_mhz_p50=("mem_mhz_p50", "median"),
    gpu_util_p50=("gpu_util_p50", "median")).round(1).reset_index()
print(agg.to_string(index=False))
if a.out:
    agg.to_csv(a.out, index=False)
