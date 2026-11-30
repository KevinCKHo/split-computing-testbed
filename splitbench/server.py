"""Inference server (RTX 4060 laptop). Runs on Windows or Linux: standard-library sockets only.

Receives either a raw uint8 frame (full offload) or an intermediate activation
(split), runs the remaining layers on the GPU, and returns top-5 class ids plus
its own timings and the device it ran on.

    python -m splitbench.server --host 0.0.0.0 --port 50051 --gpu-log results\\server_gpu.csv

GPU validation (checkpoint feedback, item 1):
  * refuses to start on the CPU unless --device cpu is given explicitly (the old default
    fell back to the CPU silently when PyTorch had no CUDA);
  * prints and logs torch/CUDA/driver/GPU/power state at start (--env-log);
  * warms up each server part on its first request (--warmup) before timing it;
  * times the GPU part two ways, CUDA events and host clock around forward + synchronize;
  * optionally samples nvidia-smi for the whole session (--gpu-log);
  * optional --keep-warm-ms runs a tiny GPU kernel while idle so the GPU does not drop to a
    low clock state between requests (report which setting a run used).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import socket
import sys
import threading
import time

import numpy as np
import torch

from . import envinfo, protocol
from .model import load_backbone, split_model
from .preprocess import normalize
from .timing import now_ns


class Server:
    def __init__(self, model_name: str, pretrained: bool, device: str, warmup: int = 20):
        self.device = device
        self.cuda = device.startswith("cuda")
        self.model = load_backbone(model_name, pretrained).to(device)
        self.warmup = warmup
        self._parts: dict[str | None, torch.nn.Module] = {}
        self.lock = threading.Lock()  # one request at a time; keep-warm never overlaps a request
        self.device_label = torch.cuda.get_device_name(0) if self.cuda else "cpu"
        bad = {p.device.type for p in self.model.parameters()} - {torch.device(device).type}
        if bad:
            raise RuntimeError(f"model parameters on {bad}, expected {device}")

    def part(self, split: str | None, x: torch.Tensor) -> torch.nn.Module:
        if split not in self._parts:
            net = split_model(self.model, split)[1].to(self.device)
            for _ in range(self.warmup):  # untimed warm-up on the real input shape
                net(x)
            if self.cuda:
                torch.cuda.synchronize()
            self._parts[split] = net
            print(f"part after {split or 'input'}: warmed up with {self.warmup} iterations", flush=True)
        return self._parts[split]

    @torch.inference_mode()
    def handle(self, header: dict, arr: np.ndarray) -> tuple[np.ndarray, dict]:
        with self.lock:
            t_recv = now_ns()
            split = header.get("split")  # None = full offload
            if split is None:
                x = normalize(arr, self.device)
            else:
                x = torch.from_numpy(arr.copy()).to(self.device).float()
            net = self.part(split, x)
            if self.cuda:
                torch.cuda.synchronize()  # input copy finished: time the model alone
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                t0 = now_ns(); start.record()
                logits = net(x)
                end.record(); torch.cuda.synchronize(); t1 = now_ns()
                gpu_ms, sync_ms = start.elapsed_time(end), (t1 - t0) / 1e6
            else:
                t0 = now_ns(); logits = net(x); t1 = now_ns()
                gpu_ms = sync_ms = (t1 - t0) / 1e6
            top5 = logits.topk(5, dim=1).indices.cpu().numpy().astype(np.int32)
            return top5, {"server_compute_ms": gpu_ms, "server_sync_ms": sync_ms,
                          "server_total_ms": (now_ns() - t_recv) / 1e6, "server_device": self.device_label}


def keep_warm(srv: Server, period_ms: float, stop: threading.Event) -> None:
    """Small matmul every period_ms while no request holds the lock."""
    a = torch.randn(1024, 1024, device=srv.device)
    while not stop.wait(period_ms / 1e3):
        if srv.lock.acquire(blocking=False):
            try:
                with torch.inference_mode():
                    (a @ a).sum().item()
            finally:
                srv.lock.release()


def serve(host: str, port: int, srv: Server, keep_warm_ms: float = 0) -> None:
    stop = threading.Event()
    if keep_warm_ms and srv.cuda:
        threading.Thread(target=keep_warm, args=(srv, keep_warm_ms, stop), daemon=True).start()
    with socket.create_server((host, port)) as ls:
        # Short accept timeout so Ctrl+C works on Windows, where a blocking accept() ignores it.
        ls.settimeout(1.0)
        print(f"listening on {host}:{port} device={srv.device} ({srv.device_label}) "
              f"keep_warm_ms={keep_warm_ms or 'off'}", flush=True)
        try:
            while True:
                try:
                    conn, addr = ls.accept()
                except socket.timeout:
                    continue
                conn.settimeout(None)
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                print(f"client {addr}", flush=True)
                with conn:
                    try:
                        while True:
                            header, arr = protocol.recv_frame(conn)
                            top5, stats = srv.handle(header, arr)
                            protocol.send_frame(conn, header["req"], top5, meta=stats)
                    except (ConnectionError, OSError):
                        print("client disconnected", flush=True)
        finally:
            stop.set()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=50051)
    ap.add_argument("--model", default="resnet50")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--device", default="cuda", help="cuda (default; exits if unavailable) or cpu")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for torch (0 = default)")
    ap.add_argument("--warmup", type=int, default=20, help="untimed iterations per server part before the first reply")
    ap.add_argument("--cudnn-benchmark", action="store_true", help="let cuDNN autotune conv algorithms")
    ap.add_argument("--keep-warm-ms", type=float, default=0, help="run a tiny GPU kernel every N ms while idle (0 = off)")
    ap.add_argument("--gpu-log", help="CSV path: sample nvidia-smi every 200 ms while serving")
    ap.add_argument("--env-log", default="results/server_env.jsonl", help="append the start-up state record here")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.device.startswith("cuda"):
        if torch.version.cuda is None:
            sys.exit("ERROR: this PyTorch is a CPU-only build. Install the CUDA build (see README) "
                     "or pass --device cpu explicitly.")
        if not torch.cuda.is_available():
            sys.exit("ERROR: CUDA not available (driver or GPU disabled). Pass --device cpu to run on the CPU anyway.")
    torch.backends.cudnn.benchmark = a.cudnn_benchmark

    srv = Server(a.model, not a.no_pretrained, a.device, a.warmup)
    env = envinfo.collect(a.device, role="server")
    env.update(keep_warm_ms=a.keep_warm_ms, warmup=a.warmup, port=a.port)
    envinfo.append_jsonl(a.env_log, env)
    print(json.dumps({k: env.get(k) for k in ["torch", "torch_cuda_build", "gpu_name", "driver", "power_plan",
                                              "ac_online", "cudnn_benchmark"]}), flush=True)
    if env.get("ac_online") is False:
        print("WARNING: server on battery power; plug in AC before measuring", flush=True)
    logger = envinfo.NvidiaSmiLogger(a.gpu_log) if a.gpu_log else contextlib.nullcontext()
    with logger:
        serve(a.host, a.port, srv, a.keep_warm_ms)


if __name__ == "__main__":
    main()
