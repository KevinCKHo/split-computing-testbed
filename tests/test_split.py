"""Sanity checks that run without the network or a GPU: python -m pytest -q"""
import socket
import threading

import numpy as np
import pytest
import torch

from splitbench import protocol
from splitbench.model import SPLIT_POINTS, load_backbone, split_model


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return load_backbone("resnet50", pretrained=False)


@pytest.mark.parametrize("split", SPLIT_POINTS)
def test_edge_plus_server_equals_full(model, split):
    x = torch.randn(1, 3, 224, 224)
    edge, server = split_model(model, split)
    with torch.inference_mode():
        assert torch.allclose(server(edge(x)), model(x), atol=1e-4)


def test_activation_shapes(model):
    x = torch.randn(1, 3, 224, 224)
    expect = {"layer1": (256, 56, 56), "layer2": (512, 28, 28), "layer3": (1024, 14, 14), "layer4": (2048, 7, 7)}
    with torch.inference_mode():
        for sp, shape in expect.items():
            assert tuple(split_model(model, sp)[0](x).shape[1:]) == shape


def test_protocol_roundtrip():
    a, b = socket.socketpair()
    arr = np.random.rand(256, 56, 56).astype(np.float32)
    t = threading.Thread(target=protocol.send_frame, args=(a, 7, arr), kwargs={"meta": {"split": "layer1"}})
    t.start()
    header, got = protocol.recv_frame(b)
    t.join()
    assert header["req"] == 7 and header["split"] == "layer1"
    np.testing.assert_array_equal(got, arr)


def test_envinfo_runs_without_gpu_tools():
    from splitbench import envinfo
    rec = envinfo.collect("cpu", role="test")
    assert rec["torch"] and "ac_online" in rec and "cuda_available" in rec
    assert set(envinfo.power_snapshot()) >= {"ac_online", "cpu_mhz"}


def test_analyze_reads_old_and_new_raw(tmp_path):
    import importlib.util
    import pandas as pd
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("analyze", Path(__file__).parents[1] / "analysis/analyze.py")
    an = importlib.util.module_from_spec(spec); spec.loader.exec_module(an)
    old = pd.DataFrame({"config": ["full_local"] * 3, "profile": ["bw10_d20"] * 3, "req": [0, 1, 2],
                        "warmup": [1, 0, 0], "payload_bytes": 0, "edge_compute_ms": [50, 40, 42],
                        "serialize_ms": 0.0, "network_ms": 0.0, "server_total_ms": 0.0, "e2e_ms": [50, 40, 42]})
    new = old.assign(rep=1, run_id="r2", e2e_ms=[50, 38, 39])
    old.to_csv(tmp_path / "old.csv", index=False); new.to_csv(tmp_path / "new.csv", index=False)
    raw = an.load_raw([str(tmp_path / "old.csv"), str(tmp_path / "new.csv")])
    rp = an.repeatability(raw)
    assert rp.n_repeats.iloc[0] == 2 and rp.rep_median_min.iloc[0] == 38.5
