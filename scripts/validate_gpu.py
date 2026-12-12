"""Validate the server's GPU inference baseline (run on the RTX 4060 laptop, server NOT running).

Answers the checkpoint question "is ~36 ms for full ResNet-50 really GPU execution?":
  1. Environment: torch build (CUDA or CPU-only), driver, GPU name, power plan, AC power.
     Exits with an error if CUDA is not usable, so a CPU-only PyTorch cannot pass silently.
  2. Placement: every parameter of every server part is on the GPU.
  3. Timing of each server part (full model and the part after each split point), three ways:
       cuda_event_ms  CUDA events around the forward pass (what the server logs)
       sync_host_ms   perf_counter around forward + torch.cuda.synchronize()
       server_path_ms numpy -> GPU copy + forward + top-5 back to the CPU (what a request costs)
     after `--warmup` untimed iterations, for `--iters` timed iterations.
  4. Idle-gap test: the same full-model timing with a pause between requests (0 / 100 / 400 ms
     by default). In the matrix the GPU sits idle 50-2,800 ms between requests; if the driver
     drops to a low clock state in those gaps, latency rises with the gap. This is the main
     suspect for the checkpoint's 36 ms.
  5. CPU reference: the full model on the server's CPU, so the GPU speedup is explicit.
  6. nvidia-smi sampled every 100 ms during all of the above (P-state, SM/memory clock,
     utilization, power, throttle reasons), summarised per phase.

    python scripts\\validate_gpu.py                         # defaults: 50 warm-up, 300 timed
    python scripts\\validate_gpu.py --cudnn-benchmark       # also try cuDNN autotuning
    python scripts\\validate_gpu.py --gaps 0 50 100 400 1000

Writes results/gpu_validation/<timestamp>/: env.json, timings.csv (one row per iteration),
nvidia_smi.csv, summary.csv (one row per phase, with GPU state), and prints a verdict.
"""
from __future__ import annotations

import argparse
import csv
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
from splitbench.model import SPLIT_POINTS, load_backbone, split_model  # noqa: E402
from splitbench.preprocess import normalize  # noqa: E402
from splitbench.timing import now_ns  # noqa: E402

SLOW_FULL_MODEL_MS = 15.0  # well above what a working RTX 4060 laptop GPU needs for batch-1 ResNet-50


def server_inputs(model, x_cpu: torch.Tensor) -> dict[str, np.ndarray]:
    """What the server receives for each configuration: raw uint8 frame or fp32 activation."""
    out = {"full_offload": None}
    with torch.inference_mode():
        for sp in SPLIT_POINTS:
            out[f"after_{sp}"] = split_model(model, sp)[0](x_cpu).numpy()
    return out


def time_part(net, arr, frame_u8, device, iters, warmup, gap_ms, phase, rows, sync_each=True):
    """Time one server part. arr=None means full offload (raw frame, normalized on the GPU)."""
    def make_input():
        if arr is None:
            return normalize(frame_u8, device)
        return torch.from_numpy(arr.copy()).to(device).float()

    with torch.inference_mode():
        for _ in range(warmup):
            net(make_input())
        torch.cuda.synchronize()
        for i in range(iters):
            if gap_ms:
                time.sleep(gap_ms / 1e3)
            # (a) server path: copy in + forward + top-5 out (includes the sync done by .cpu())
            t0 = now_ns()
            x = make_input()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            t1 = now_ns()
            y = net(x)
            end.record()
            torch.cuda.synchronize()
            t2 = now_ns()
            y.topk(5, dim=1).indices.cpu()
            t3 = now_ns()
            rows.append({"phase": phase, "iter": i, "gap_ms": gap_ms, "t_unix": time.time(),
                         "cuda_event_ms": start.elapsed_time(end),
                         "sync_host_ms": (t2 - t1) / 1e6,
                         "server_path_ms": (t3 - t0) / 1e6})


def time_cpu(model, frame_u8, iters, warmup, rows):
    with torch.inference_mode():
        for _ in range(warmup):
            model(normalize(frame_u8))
        for i in range(iters):
            t0 = now_ns()
            model(normalize(frame_u8))
            ms = (now_ns() - t0) / 1e6
            rows.append({"phase": "cpu_full_model", "iter": i, "gap_ms": 0, "t_unix": time.time(),
                         "cuda_event_ms": np.nan, "sync_host_ms": ms, "server_path_ms": ms})


def summarize(rows: list[dict], smi_csv: Path) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    smi = None
    if smi_csv.exists() and smi_csv.stat().st_size > 0:
        try:
            smi = pd.read_csv(smi_csv, skipinitialspace=True)
            # nvidia-smi prints local wall-clock time; convert to Unix time like the timing rows
            ts = pd.to_datetime(smi["timestamp"], format="%Y/%m/%d %H:%M:%S.%f")
            smi["t_unix"] = [time.mktime(t.timetuple()) + t.microsecond / 1e6 for t in ts]
            for c in ["utilization.gpu", "clocks.sm", "clocks.mem", "power.draw", "temperature.gpu"]:
                if c in smi:
                    smi[c] = pd.to_numeric(smi[c], errors="coerce")
        except Exception as e:  # nvidia-smi formats vary between drivers; timings are still valid
            print(f"warning: could not parse {smi_csv}: {e}")
            smi = None
    out = []
    for phase, g in df.groupby("phase", sort=False):
        r = {"phase": phase, "gap_ms": g.gap_ms.iloc[0], "n": len(g)}
        for c in ["cuda_event_ms", "sync_host_ms", "server_path_ms"]:
            r[f"{c}_p50"] = g[c].median()
            r[f"{c}_p99"] = g[c].quantile(0.99)
        r["server_path_cv"] = g.server_path_ms.std() / g.server_path_ms.mean()
        if smi is not None:
            w = smi[(smi.t_unix >= g.t_unix.min() - 0.2) & (smi.t_unix <= g.t_unix.max() + 0.2)]
            if len(w):
                def col(c, how):  # fields a driver rejects are missing from the log
                    if c not in w or w[c].dropna().empty:
                        return None
                    return w[c].mode().iloc[0] if how == "mode" else getattr(w[c], how)()
                r.update({"smi_samples": len(w), "pstate_mode": col("pstate", "mode"),
                          "gpu_util_p50": col("utilization.gpu", "median"),
                          "gpu_util_max": col("utilization.gpu", "max"),
                          "sm_clock_p50": col("clocks.sm", "median"), "mem_clock_p50": col("clocks.mem", "median"),
                          "power_w_p50": col("power.draw", "median"), "temp_c_max": col("temperature.gpu", "max"),
                          "throttle_reasons": col("clocks_throttle_reasons.active", "mode")})
        out.append(r)
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="resnet50")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--gaps", type=float, nargs="*", default=[0, 100, 400],
                    help="idle pause (ms) before each full-model request")
    ap.add_argument("--cpu-iters", type=int, default=30)
    ap.add_argument("--cudnn-benchmark", action="store_true")
    ap.add_argument("--outdir", default="results/gpu_validation")
    a = ap.parse_args()

    out = ROOT / a.outdir / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    env = envinfo.collect("cuda", role="server-validate")
    (out / "env.json").write_text(json.dumps(env, indent=2, default=str))
    print(json.dumps({k: env[k] for k in ["torch", "torch_cuda_build", "cuda_available", "gpu_name",
                                          "driver", "power_plan", "ac_online"] if k in env}, indent=2))

    # 1. fail loudly if this is not a CUDA run
    if torch.version.cuda is None:
        sys.exit("FAIL: this PyTorch is a CPU-only build (torch.version.cuda is None). Reinstall with the CUDA "
                 "index URL from pytorch.org, e.g. pip install torch torchvision --index-url "
                 "https://download.pytorch.org/whl/cu124")
    if not torch.cuda.is_available():
        sys.exit("FAIL: torch.cuda.is_available() is False (driver missing, or the GPU is disabled).")
    if env.get("ac_online") is False:
        print("WARNING: running on battery. Plug in AC power; laptop GPUs drop clocks on battery.")

    torch.backends.cudnn.benchmark = a.cudnn_benchmark
    device = "cuda"
    model_cpu = load_backbone(a.model, not a.no_pretrained)
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, size=(3, 224, 224), dtype=np.uint8)
    inputs = server_inputs(model_cpu, normalize(frame))
    model = load_backbone(a.model, not a.no_pretrained).to(device)

    # 2. placement check
    parts = {"full_offload": split_model(model, None)[1]}
    parts.update({f"after_{sp}": split_model(model, sp)[1] for sp in SPLIT_POINTS})
    for name, net in parts.items():
        devs = {p.device.type for p in net.parameters()} | {b.device.type for b in net.buffers()}
        if devs - {"cuda"}:
            sys.exit(f"FAIL: part {name} has tensors on {devs}")
    print(f"placement OK: all parameters of {len(parts)} server parts are on {torch.cuda.get_device_name(0)}")

    rows: list[dict] = []
    with envinfo.NvidiaSmiLogger(out / "nvidia_smi.csv", interval_ms=100):
        time.sleep(1.0)  # idle sample before the load
        # 3. every server part, back to back (steady state)
        for name, net in parts.items():
            print(f"timing {name} ...", flush=True)
            time_part(net, inputs[name], frame, device, a.iters, a.warmup, 0, name, rows)
        # 4. idle-gap test on the full model
        for gap in a.gaps:
            if gap == 0:
                continue
            print(f"timing full_offload with {gap:g} ms idle gaps ...", flush=True)
            time_part(parts["full_offload"], None, frame, device, max(60, a.iters // 3), a.warmup // 2, gap,
                      f"full_offload_gap{gap:g}ms", rows)
        time.sleep(0.5)
    # 5. CPU reference (outside the nvidia-smi window)
    print("timing the full model on the CPU (reference) ...", flush=True)
    time_cpu(model_cpu, frame, a.cpu_iters, 5, rows)

    with (out / "timings.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    s = summarize(rows, out / "nvidia_smi.csv")
    s.round(3).to_csv(out / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(s.round(2).to_string(index=False))

    # 6. verdict
    full = s.set_index("phase").loc["full_offload"]
    cpu = s.set_index("phase").loc["cpu_full_model"]
    print(f"\nfull ResNet-50 on GPU: {full.cuda_event_ms_p50:.2f} ms (CUDA events), "
          f"{full.server_path_ms_p50:.2f} ms incl. copies; on CPU: {cpu.sync_host_ms_p50:.1f} ms "
          f"-> GPU speedup {cpu.sync_host_ms_p50 / full.server_path_ms_p50:.1f}x")
    if full.cuda_event_ms_p50 > SLOW_FULL_MODEL_MS:
        print(f"VERDICT: SLOW. The GPU runs the model but at > {SLOW_FULL_MODEL_MS:g} ms. Check pstate_mode/sm_clock_p50 "
              "above: P8 or low clocks = power saving. Plug in AC, Windows power mode 'Best performance', NVIDIA "
              "Control Panel > Manage 3D settings > python.exe: 'Prefer maximum performance' and High-performance "
              "NVIDIA processor, then rerun.")
    else:
        print("VERDICT: OK. GPU execution confirmed at steady state.")
    gaps = s[s.phase.str.startswith("full_offload_gap")]
    if len(gaps) and gaps.server_path_ms_p50.max() > 1.5 * full.server_path_ms_p50:
        print("NOTE: latency rises with idle gaps -> the GPU drops clocks between requests. Start the server with "
              "--keep-warm-ms (see README) or report the gap-dependent server time explicitly.")
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
