"""Hardware, power and software state, logged with every run so runs can be compared.

Everything here is best effort: a missing tool (nvidia-smi, powercfg, psutil) gives None,
never an exception, so it is safe to call on both laptops and in CI.
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import socket
import subprocess
import time
from pathlib import Path

import torch

try:  # optional: CPU frequency and load
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


def _run(cmd: list[str], timeout: float = 5.0) -> str | None:
    if not shutil.which(cmd[0]):
        return None
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def ac_power() -> dict:
    """{'ac_online': bool|None, 'battery_pct': int|None}. Windows: GetSystemPowerStatus."""
    if platform.system() == "Windows":
        class _SPS(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                        ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                        ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
        s = _SPS()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
            return {"ac_online": {0: False, 1: True}.get(s.ACLineStatus),
                    "battery_pct": None if s.BatteryLifePercent == 255 else int(s.BatteryLifePercent),
                    "battery_saver": bool(s.SystemStatusFlag)}
        return {"ac_online": None, "battery_pct": None}
    for p in Path("/sys/class/power_supply").glob("*"):
        t = (p / "type").read_text().strip() if (p / "type").exists() else ""
        if t == "Mains" and (p / "online").exists():
            return {"ac_online": (p / "online").read_text().strip() == "1", "battery_pct": None}
    return {"ac_online": None, "battery_pct": None}


def power_plan() -> str | None:
    """Active Windows power scheme (e.g. 'High performance'), or the Linux CPU governor."""
    if platform.system() == "Windows":
        out = _run(["powercfg", "/getactivescheme"])
        return out.split("(", 1)[-1].rstrip(")") if out and "(" in out else out
    gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    return gov.read_text().strip() if gov.exists() else None


def cpu_state() -> dict:
    if psutil is None:
        return {"cpu_mhz": None, "cpu_pct": None}
    f = psutil.cpu_freq()
    return {"cpu_mhz": round(f.current) if f else None, "cpu_pct": psutil.cpu_percent(interval=None)}


def power_snapshot() -> dict:
    """Cheap enough to call once per request."""
    return {**ac_power(), **cpu_state()}


NVSMI_FIELDS = ["timestamp", "name", "pstate", "utilization.gpu", "utilization.memory", "clocks.sm",
                "clocks.mem", "clocks.max.sm", "clocks.max.mem", "power.draw", "power.limit",
                "temperature.gpu", "memory.used", "pcie.link.gen.current", "pcie.link.width.current",
                "clocks_throttle_reasons.active"]


_FIELDS_OK: list[str] | None = None


def nvsmi_fields() -> list[str]:
    """NVSMI_FIELDS minus any this driver rejects (one bad field makes nvidia-smi print nothing)."""
    global _FIELDS_OK
    if _FIELDS_OK is None:
        ok = []
        for f in NVSMI_FIELDS:
            out = _run(["nvidia-smi", f"--query-gpu={f}", "--format=csv,noheader"])
            if out and "not a valid field" not in out.lower() and "unknown" not in out.lower():
                ok.append(f)
        _FIELDS_OK = ok or NVSMI_FIELDS[:1]
    return _FIELDS_OK


def nvidia_smi_snapshot() -> dict | None:
    if not shutil.which("nvidia-smi"):
        return None
    fields = nvsmi_fields()
    out = _run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"])
    if not out:
        return None
    vals = [v.strip() for v in out.splitlines()[0].split(",")]
    return dict(zip(fields, vals))


def torch_info(device: str | None = None) -> dict:
    info = {"torch": torch.__version__, "torch_cuda_build": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
            "cuda_available": torch.cuda.is_available(), "torch_threads": torch.get_num_threads(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark, "device": device}
    if torch.cuda.is_available():
        i = torch.cuda.current_device()
        p = torch.cuda.get_device_properties(i)
        info.update(gpu_name=p.name, gpu_capability=f"{p.major}.{p.minor}",
                    gpu_mem_gb=round(p.total_memory / 2**30, 1), gpu_sm_count=p.multi_processor_count)
    return info


def collect(device: str | None = None, role: str = "") -> dict:
    """Full state record for a run (one JSON object)."""
    return {"role": role, "time_unix": time.time(), "time_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
            "host": socket.gethostname(), "os": platform.platform(), "python": platform.python_version(),
            "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
            "power_plan": power_plan(), **power_snapshot(), **torch_info(device),
            "nvidia_smi": nvidia_smi_snapshot(),
            "driver": _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])}


def append_jsonl(path: str | Path, rec: dict) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(rec, default=str) + "\n")


class NvidiaSmiLogger:
    """Samples nvidia-smi every `interval_ms` into a CSV while the context is open.

        with NvidiaSmiLogger("results/gpu_log.csv"):
            ...run inference...
    Does nothing (and warns once) when nvidia-smi is not on PATH.
    """

    def __init__(self, path: str | Path, interval_ms: int = 200):
        self.path, self.interval_ms, self.proc = Path(path), interval_ms, None

    def __enter__(self):
        if not shutil.which("nvidia-smi"):
            print("warning: nvidia-smi not found; GPU utilization is not logged")
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fields = nvsmi_fields()
        self._fh = self.path.open("w")
        self._fh.write(",".join(fields) + "\n"); self._fh.flush()
        self.proc = subprocess.Popen(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits",
             f"-lms={self.interval_ms}"], stdout=self._fh, stderr=subprocess.DEVNULL)
        return self

    def __exit__(self, *exc):
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            self._fh.close()
        return False
