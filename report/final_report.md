---
title: "Network-Aware Split Computing for Edge AI: When Does Offloading Beat On-Device Inference?"
subtitle: "EE289 Final Report · Fall 2026 · Chih-Kuan Ho (individual project) · Code: github.com/KevinCKHo/split-computing-testbed"
---

## Abstract

**Question.** For which uplink bandwidths and round-trip times (RTTs) does splitting a CNN between an edge device and a GPU server, or offloading the raw frame, give lower end-to-end latency than running the model on the edge? **Approach.** We built a two-laptop testbed (Intel CPU laptop as edge, RTX 4060 laptop as server) that runs ResNet-50 locally, fully offloaded, or split after one of four stages. We measured end-to-end latency under emulated 10 and 100 Mbit/s uplinks with 40 and 200 ms RTT and on the unshaped link, with 3 shuffled repeats, and fitted an additive latency model to draw boundaries between the measured cells. **Findings.** Lossless fp32 activations are 2.7–21× larger than the 150 KB raw frame, so no split won anywhere. Full local inference (39.5 ms) was fastest in all four emulated cells, by 40–320 ms; on the unshaped Wi-Fi link full offload won (19.6 ms). The deciding infrastructure factor was the server GPU's power state: 4.3 ms per inference when requests arrive back to back, but 33–34 ms in its idle P8 state, which it entered between sparse requests (confirmed by `nvidia-smi`). The model predicts that a GPU held at full clocks would make full offload win above about 45 Mbit/s at RTTs below 20 ms.

## 1. Introduction and motivation

Camera-based edge AI (inspection, robotics, assistive devices) needs predictable low latency, but edge devices have little compute. Two infrastructure options compete with on-device inference: sending the raw input to a GPU server (full offload), or *split computing*, which runs the first layers on the edge and sends the intermediate activation to the server [2, 3]. Which option is fastest depends on how the network (bandwidth, RTT), the payload size, and the compute on both sides interact. This project answers:

> For which combinations of uplink bandwidth (1–100 Mbit/s) and RTT (5–150 ms) does offloading an intermediate activation give lower end-to-end latency than full on-device inference or full raw-frame offloading, and which split point is most efficient?

We measure this on real hardware without assuming that some split must win; "full local stays fastest" is a valid outcome whose limits we quantify (§5). Relative to the checkpoint, the server's unexplained 36 ms was diagnosed and resolved (§4.1), and the instructor's feedback shaped the methodology (Appendix F).

## 2. Background and system context

**Split computing.** Neurosurgeon [2] showed that the best partition point of a DNN depends on per-layer compute and on the size of each layer's output, and chose it from per-layer profiles. Matsubara et al. [3] survey later work and note that in standard image classifiers the early activations are usually *larger* than the compressed input, so useful splits need a learned bottleneck or compression. The SC2 benchmark [4] evaluates such supervised compression. This project deliberately studies the uncompressed baseline that those methods improve on, on commodity laptops.

**Workload.** ResNet-50 [5] (8.2 GFLOP, 25.6 M parameters, 224 × 224 input) has a stem, four residual stages (layer1–layer4) and a classifier. We split after each stage (splits A–D). Each split's payload is the fp32 activation tensor (Table 2).

**Infrastructure.** The edge runs PyTorch on its CPU; the server runs the remaining layers on a laptop GPU whose performance state (P-state) follows load, from P0 (full clocks) to P8 (idle) [7]. Both laptops run Windows, which lacks `tc`/`netem` [1], so the link is shaped in the application (§3.3).

**Result labels.** We mark each number by its source: **[M]** measured on the testbed; **[C]** calculated from measured medians with the latency model of §3.4; **[W]** what-if: the same model with one measured input replaced; **[L]** from literature.

## 3. Methodology

### 3.1 Testbed and configurations

| | Edge | Server |
| --- | --- | --- |
| Hardware | Intel CPU laptop (CPUID family 6 model 189, 8 logical CPUs) | Acer Predator: RTX 4060 Laptop GPU (8 GB) + Intel CPU (20 logical CPUs) |
| Software | Windows build 26200; PyTorch 2.15.0 (CPU), 4 threads | Windows build 26300; PyTorch 2.6.0, CUDA 12.4, cuDNN 9.1, driver 621.24 |
| Power | AC throughout; Windows plan "Balanced" | AC; "Balanced"; PredatorSense "Performance"; NVIDIA "Prefer maximum performance" for `python.exe` |
| Link | Wi-Fi to shared router | Ethernet to the same router |

*Table 1. Testbed, as logged automatically per request and per cell (`*.meta.jsonl`, `env.json`).*

| Configuration | Edge runs | Sent to server | Bytes | vs. raw frame |
| --- | --- | --- | ---: | ---: |
| Full local | everything | nothing | 0 | – |
| Full offload | nothing | 3 × 224 × 224 uint8 frame | 150,528 | 1.0× |
| Split A | stem + layer1 | 256 × 56 × 56 fp32 | 3,211,264 | 21.3× |
| Split B | through layer2 | 512 × 28 × 28 fp32 | 1,605,632 | 10.7× |
| Split C | through layer3 | 1024 × 14 × 14 fp32 | 802,816 | 5.3× |
| Split D | through layer4 | 2048 × 7 × 7 fp32 | 401,408 | 2.7× |

*Table 2. Configurations and payloads (deterministic: tensor shape × bytes per element).*

### 3.2 Measurement procedure

Each cell is one configuration under one network profile: 20 warm-up requests (discarded), then 200 measured requests, one request in flight, batch size 1, a fixed set of 200 ImageNet validation images. The 4 emulated profiles (10 / 100 Mbit/s uplink × 20 / 100 ms one-way delay, applied in each direction, i.e. 40 / 200 ms emulated RTT) plus the unshaped link were each run **3 times** in one session (Dec 11, 2026, from 21:16 PT), with profile and configuration order shuffled with a fixed seed. Six tail cells were then rerun with N = 1,000. Time is measured on each host with `perf_counter_ns`. Network time = end-to-end − edge compute − serialization − server time, so the laptops' clocks need not be synchronized. The server times its GPU part with CUDA events and with the host clock around a synchronize [6], and an `nvidia-smi` log on the server samples P-state and clocks every 0.2 s. Medians are the primary statistic. A p99 is called reliable only if N ≥ 1,000 and its 95 % bootstrap interval lies within ±10 %.

### 3.3 Network emulation: scope

The client shapes the link itself: it waits the one-way delay, paces the payload with a token bucket at the profile rate, and waits the delay again after the reply. This reproduces a fixed propagation delay and a fixed bottleneck rate, deterministically, which is what the compute-versus-transfer trade-off needs. It does **not** reproduce router queuing, TCP congestion control, slow start, loss or retransmission, because the physical link is faster than the shaped rate and the delay is added above the socket. We therefore make no claims about packet-level effects, and tail latencies reflect host and Wi-Fi variation only. The physical link adds a measured per-request residual of **3.2 ms [M]** (median of network − RTT − shaped transfer over the 20 shaped offloading cells, range 2.2–4.0 ms; Appendix D).

### 3.4 GPU validation and latency model

`validate_gpu.py` checked the CUDA build and parameter placement, then timed every server part back to back and with 50–1,000 ms idle gaps under `nvidia-smi` logging (Appendix A). Between measured cells we use an additive model whose terms are all measured medians:

  T = edge compute + serialization + server time + RTT + physical overhead + payload × 8 / bandwidth (full local: edge compute only).


## 4. Results and analysis

### 4.1 Server GPU baseline: a power-state effect

| Server condition (full ResNet-50) | GPU time p50 | Server path p50 | P-state, SM / mem clock | GPU power |
| --- | ---: | ---: | --- | ---: |
| Back to back [M] | 4.35 ms | 4.62 ms | P0, 2535 / 8001 MHz | 42.6 W |
| 100 ms idle gaps [M] | 27.1 ms | 28.9 ms | P8, 338 / 405 MHz | 6.6 W |
| 1,000 ms idle gaps [M] | 33.3 ms | 36.4 ms | P8, 210 / 405 MHz | 3.2 W |
| Server CPU, same laptop [M] | – | 72.2 ms | – | – |

*Table 3. GPU validation run `20261211_210759`; a second run gave 4.31 / 4.58 ms back to back.*

The GPU is fast when busy: 4.3 ms, about 16× faster than the same laptop's CPU. After 100 ms or more of idle time, though, it drops to P8 with a 405 MHz memory clock and takes 27–33 ms. That matches the checkpoint's unexplained 33.6 ms (requests then were 90–2,800 ms apart) and its weight-bandwidth-bound stage costs (Appendix B), so the checkpoint anomaly was a power-state effect, not a CPU fallback. Before `python.exe` was set to the high-performance GPU, even back-to-back runs were unstable (4.96 ms, then 12.1 ms in P3).

During the matrix the server ran a keep-warm kernel (a 1024 × 1024 matrix multiply every 20 ms while idle). It was not enough: the server's `nvidia-smi` log shows **P8 at 210 / 405 MHz for 99.2 % of samples in the offloading cells [M]**. The only exceptions were the two cells with the closest-spaced requests: full offload at 100 Mbit/s / 40 ms RTT (P8/P5; 20.8 ms GPU time) and full offload unshaped (P0–P3; 8.0 ms). Everywhere else the full model took 34.0 ms. The emulated cells therefore measure a server in its sparse-request regime, which is what a single stream with one request in flight meets on this hardware.

### 4.2 End-to-end latency

| Configuration | 10 Mbit/s, 40 ms | 10 Mbit/s, 200 ms | 100 Mbit/s, 40 ms | 100 Mbit/s, 200 ms | Unshaped |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full local | **39.5** | **39.8** | **39.5** | **39.4** | 39.6 |
| Full offload | 200.4 | 360.0 | 79.1 | 252.3 | **19.6** |
| Split A | 2,661.4 | 2,821.9 | 349.2 | 509.0 | 186.5 |
| Split B | 1,377.9 | 1,537.8 | 220.4 | 381.1 | 125.8 |
| Split C | 735.4 | 896.5 | 156.5 | 318.0 | 84.3 |
| Split D | 410.5 | 570.9 | 120.5 | 282.0 | 65.3 |

*Table 4. Median end-to-end latency in ms [M], pooled over 3 repeats (N = 600 per cell); column headers give uplink rate and emulated RTT. Fastest per column in bold. Source: `results/final/summary.csv`.*

**Full local wins all four emulated cells [M].** The runner-up is always full offload, slower by 160.9, 320.2, 39.5 and 212.9 ms. The per-repeat medians never overlap: full local's ranged over 38.7–40.2 ms, and full offload's never fell below 77.2 ms. **On the unshaped link full offload wins [M]** (19.6 vs 39.6 ms, per-repeat ranges 18.2–20.6 vs 38.9–40.2 ms). There the link runs at about 190 Mbit/s with a few ms of overhead, and the server stays partly clocked up (8.8 ms server path).

**Payload, not compute, ranks the splits.** Among offloading options, latency rises with bytes sent in every cell: full offload < D < C < B < A. Transfer time dominates. At 10 Mbit/s split A spends 2.6 s on the network against 12 ms of edge compute. No split ever beats full offload: each sends more bytes *and* adds edge compute. Split D's edge part alone (40–43 ms) already costs more than full local.

**Model agreement.** The model predicts the measured winner in 4 of 4 cells [C]. Over all 24 emulated cells it is within 1 % of the measured median, except one: full offload at 100 Mbit/s / 40 ms, overestimated by 12.7 ms because the server ran at 23 ms there instead of the 36 ms median, the power-state effect again.

### 4.3 Where would offloading win? (model)

| Configuration | Min. bandwidth at 5 ms RTT | at 20 ms RTT | Max. server time to win (100 Mbit/s, 5 ms) |
| --- | ---: | ---: | ---: |
| Full offload, server as measured (36.4 ms) [C] | none | none | 19.1 ms |
| Full offload, server held at P0 (4.58 ms) [W] | 45.4 Mbit/s | 104 Mbit/s | 19.1 ms |
| Splits A / B, server at P0 [W] | 2,076 / 2,212 Mbit/s | none | negative |
| Splits C / D, any server [C, W] | none | none | negative |

*Table 5. Model-predicted break-even conditions against full local (39.5 ms). "None": no bandwidth suffices. "Negative": the split loses even with a zero-time server.*

![Figure 1. Fastest configuration over 1–100 Mbit/s × 5–150 ms RTT [W]: the model with the server held at P0 (4.58 ms). Shaded regions are model output. Measured winners at the four emulated cells (dots) are full local. With the server as measured, the whole map is full local (Appendix G).](../results/final/fig2c_crossover_server_4.58ms.png){width=58%}

With the server as measured, the model predicts full local everywhere, so no extra boundary cells were needed. With a GPU held at P0, a full-offload region appears at high bandwidth and low RTT (Figure 1). The unshaped measurement lies inside it and agrees, but the boundary itself was not measured: at the shaped request spacing the GPU leaves P0.

### 4.4 Repeatability and tail latency

Per-repeat medians varied by at most 6.5 % (coefficient of variation) across the 3 repeats [M], and by at most 1.8 % for full local. Every shaped split cell varied by less than 1 %. The largest spreads were in the unshaped cells (Wi-Fi throughput) and in full offload at 100 Mbit/s / 40 ms, where the per-repeat server time followed the GPU state (25.7, 25.5 and 19.3 ms). The checkpoint's 46 ms first-profile outlier for full local did not recur once the order was shuffled. A separate study (Appendix C) traced edge variation to CPU-thread contention at 4–8 threads rather than warm-up. In the N = 1,000 tail cells, 5 of 6 p99 values are reliable [M] (Appendix E). The ranking holds at the tail: at 100 Mbit/s / 40 ms, full local's p99 (73.9 ms) is below full offload's median (79.0 ms).

## 5. Discussion

**Bottlenecks**, in order of size: (1) *payload over bandwidth*: at 10 Mbit/s the raw frame alone needs 120 ms and split A 2.6 s, so nothing offloaded can beat 40 ms local inference; (2) *RTT*, which adds one for one to every offloading option; (3) *server power state*: the same GPU costs 4.3 or 34 ms depending on idle time, as much as the whole local inference.

**Infrastructure tradeoffs.**

- *Latency vs. energy at the server.* Keeping the GPU at P0 draws about 42.6 W, against 3.2–3.5 W idle in P8 [M]. The 30 ms saved per request costs roughly 39 W of continuous power when traffic is sparse. A lightweight keep-warm kernel did not buy the latency without the power (§4.1). Locking clocks or batching several streams onto one GPU are the infrastructure-level ways to get the 4.3 ms.
- *Payload vs. edge compute.* Splitting later shrinks the payload (21× down to 2.7× the frame) but moves more compute onto the slow edge. With lossless fp32 activations neither end of this trade wins. A useful split needs an activation much smaller than the input, i.e. a learned bottleneck or quantization [3, 4], traded against accuracy and model changes.
- *Edge vs. offload under uncertainty.* Full local was the most predictable option (repeat CV ≤ 1.8 %) and needs no network. Offloading is faster only when the link has high bandwidth *and* low RTT *and* the server is warm. Losing any one of the three costs 40–320 ms here.
- *Wireless vs. wired access.* The Wi-Fi edge added a 3.2 ms residual per request (about 4.9 ms unshaped) and limited throughput to about 190 Mbit/s, and its variation was the largest source of repeat spread.

**Design implications.** For a single stream on similar hardware, run locally unless the server is kept busy and the client is within about 20 ms RTT on a 50+ Mbit/s link; an offloading decision must use the server's cold time (8× the warm time here), not its benchmark time. With an unmodified CNN, payload compression is a precondition for split computing, not an optimization.

**When the result would change (model, [C]).** Full offload would beat full local at 100 Mbit/s and 5 ms RTT if the server path took under 19.1 ms (it takes 4.6 ms warm, 36.4 ms as measured), or, with the server as measured, if local inference took more than 56.8 ms, i.e. on an edge device about 1.4× slower than this laptop.

**Limitations.** App-level shaping only (no queuing, loss or congestion effects). One model, two laptops, batch size 1, one request in flight. The edge was on Wi-Fi. Both laptops used the "Balanced" power plan instead of "Best performance". The P0 server scenario is modelled, not measured, across the emulated profiles. Energy on the edge and multi-stream load were not measured.

## 6. Conclusion and next steps

**Answer to the question.** With lossless fp32 activations, **no split point is efficient anywhere** in 1–100 Mbit/s × 5–150 ms RTT on this hardware: every split sends 2.7–21× more bytes than the raw frame and adds edge compute. Between the baselines, **full local inference is fastest in every emulated cell [M]**, by 40 ms or more, because the server GPU idles in a low-power state between sparse requests. **Full offload wins only on a fast, low-RTT link with a warm server**: measured on the unshaped link (19.6 vs 39.6 ms) and, by the model, above about 45 Mbit/s at RTTs below 20 ms with a GPU held at full clocks [W].

**Next steps.** (1) Measure the P0 server across the emulated profiles with locked GPU clocks, to test Figure 1's boundary directly. (2) Add a compressed or bottlenecked split (8-bit quantization or an SC2-style encoder [4]) to find the payload size at which a split starts to win. (3) Repeat with `netem` [1] on Linux to include queuing and loss. (4) Measure energy per inference on the edge, where offloading may pay off even when it does not reduce latency.

## Code and Reproducibility

- **Repository:** <https://github.com/KevinCKHo/split-computing-testbed> (tag `final-report`). It contains the source (`splitbench/`), scripts (`scripts/`), configuration (`configs/experiment.yaml`), all raw data and derived tables and figures (`results/final/`, `results/gpu_validation/`, `results/local_variance/`), and a README covering setup of both laptops and the steps to reproduce every table and figure.
- **Reproduce** (PowerShell, venv active): server `scripts\final_server.ps1 -Step validate`, then `-Step serve -KeepWarmMs 20`; edge `scripts\final_edge.ps1 -Step local`, `-Step matrix`, `-Step tail`, `-Step analyze -ServerMs 4.58`. Then run `python analysis\gpu_state_by_cell.py <server_gpu log> results\final\raw.csv` for the per-cell P-state table.
- **Reading the outputs:** `summary.csv` holds medians, p95/p99 and the reliability flag per cell. `winners.csv` compares measured and model winners. `breakeven*.csv` and `fig2*` are model output; only the dots in `fig2*` are measurements.

## AI assistance

Anthropic's Claude (via Claude Code) was used to write the testbed and analysis code, to analyse the logs, and to draft and revise this report, including filling the tables from the logged data files. The author ran all measurements on the two laptops, checked the numbers against the data files, checked that the cited references exist, and reviewed all text and design choices, and is responsible for the content.

## References

1. Hemminger, S. (2005). Network emulation with NetEm. *Linux Conf Au (linux.conf.au) 2005*.
2. Kang, Y., Hauswald, J., Gao, C., Rovinski, A., Mudge, T., Mars, J., & Tang, L. (2017). Neurosurgeon: Collaborative intelligence between the cloud and mobile edge. *Proc. ASPLOS '17*, 615–629. https://doi.org/10.1145/3037697.3037698
3. Matsubara, Y., Levorato, M., & Restuccia, F. (2022). Split computing and early exiting for deep learning applications: Survey and research challenges. *ACM Computing Surveys*, 55(5), Article 90. https://doi.org/10.1145/3527155
4. Matsubara, Y., Yang, R., Levorato, M., & Mandt, S. (2023). SC2 benchmark: Supervised compression for split computing. *Transactions on Machine Learning Research*. https://arxiv.org/abs/2203.08875
5. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proc. IEEE CVPR*, 770–778.
6. PyTorch documentation: CUDA semantics (asynchronous execution, CUDA events). https://pytorch.org/docs/stable/notes/cuda.html
7. NVIDIA. nvidia-smi documentation (performance states, clock and throttle queries). https://docs.nvidia.com/deploy/nvidia-smi/

## Appendix A. GPU validation details

| Phase (run 210759, after NVIDIA settings) | CUDA events p50 (ms) | Sync. host p50 (ms) | Server path p50 (ms) | P-state | SM / mem (MHz) | GPU util. |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| Full model, back to back | 4.35 | 4.34 | 4.62 | P0 | 2535 / 8001 | 51 % |
| Full model, 50 ms gaps | 12.42 | 12.41 | 14.16 | P4 | 570 / 6001 | 13 % |
| Full model, 100 ms gaps | 27.09 | 27.11 | 28.85 | P8 | 338 / 405 | 17 % |
| Full model, 400 ms gaps | 33.21 | 33.22 | 36.02 | P8 | 210 / 405 | 0 % |
| Full model, 1,000 ms gaps | 33.27 | 33.30 | 36.36 | P8 | 210 / 405 | 0 % |
| Part after layer1 / 2 / 3 / 4 | 3.37 / 2.34 / 0.86 / 0.09 | 3.38 / 2.34 / 0.86 / 0.10 | 3.96 / 2.72 / 1.09 / 0.25 | P0 | 2535 / 8001 | |
| Full model on server CPU | – | 72.2 | 72.2 | – | – | – |

The cuDNN-autotune pass (`20261211_211100`) agrees: 4.31 / 4.58 ms in P0, 32.1 ms in P8 with 400 ms gaps. (Its `env.json` shows `cudnn_benchmark: false` because the record is written before the flag is set.) *Before the NVIDIA settings* (`20261211_205454`, `205810`): 4.96 ms back to back in P0, then 12.10 ms in the autotune pass with parts in P3 (about 1170 / 7001 MHz). Gaps gave 11.8 ms (50 ms, P4), 16.4 ms (100 ms, P5), 21.1 ms (400 ms, P8) and 35.5 ms (1,000 ms, P8). The server CPU reference varied between runs (246.5, 84.7, 72.2, 51.4 ms) and is an order of magnitude only. During the matrix, per-cell P-states from the server log are in `results/final/gpu_state_by_cell.csv`. P8 covered 98.5 % of the whole 3 h 18 min session. The matrix's server parts after layer1 and layer2 took 29.7 and 24.2 ms, against 3.4 and 2.3 ms in P0.

## Appendix B. Checkpoint diagnosis (checkpoint run, Nov 21)

| Stage | GFLOP | Weights (MB) | Server GPU (ms) | Edge CPU (ms) |
| --- | ---: | ---: | ---: | ---: |
| stem + layer1 | 1.6 | 0.9 | 3.7 | 13.5 |
| layer2 | 2.1 | 4.9 | 6.3 | 6.7 |
| layer3 | 2.9 | 28.4 | 9.3 | 11.9 |
| layer4 | 1.6 | 59.9 | 13.5 | 9.0 |
| avgpool + fc | 0.004 | 8.2 | 0.9 | – |
| **Full model** | 8.2 | 102 | **33.6** | **38.0** |

The logged server times were single-precision numbers, which only the CUDA-event path produces, so the GPU was used. GPU stage cost tracked weight bytes (about 4.4 GB/s, about 2 % of rated memory bandwidth), not FLOPs. That is the signature of a low memory clock, and Appendix A confirmed it (405 MHz in P8).

## Appendix C. Full-local variation (edge, `results/local_variance/20261211_205805`)

| Threads | First 20 p50, blocks 1/2/3 (ms) | Steady p50, blocks 1/2/3 (ms) | Steady CV, blocks 1/2/3 |
| --- | --- | --- | --- |
| 1 | 100.5 / 96.4 / 98.4 | 99.0 / 97.1 / 97.9 | 0.26 / 0.03 / 0.08 |
| 2 | 59.2 / 56.9 / 57.7 | 56.6 / 57.5 / 57.5 | 0.05 / 0.06 / 0.15 |
| 4 (used) | 41.8 / 105.6 / 42.6 | 42.2 / 49.2 / 43.7 | 0.20 / 0.46 / 0.14 |
| 8 | 81.8 / 72.5 / 75.8 | 85.7 / 66.5 / 69.6 | 0.23 / 0.20 / 0.24 |

Blocks of 300 requests with 20 s pauses, AC power. Cold starts were not slower than steady state (4 threads, block 1: 41.8 vs 42.2 ms), so warm-up does not explain the checkpoint's 46 ms. With 1–2 threads the blocks agree within 2 %. With 4 and 8 threads they spread by 16 % and 29 %, and 8 threads is slower than 4. That fits contention for cores with other processes. The run overlapped with setup of the server laptop, so background activity on the edge cannot be excluded. The logged CPU clock is a constant 2100 MHz (the nominal value `psutil` reports on this laptop), so clock ramps could not be observed. In the matrix, full local's per-repeat medians stayed at 38.7–40.2 ms in all 15 cell-repeats. Split D's edge part (43.2 ms) is slower than full local (39.5 ms) although it is a subset of the model. This remains unexplained.

## Appendix D. Physical-link overhead

Unshaped cells: median network time 10.6 ms (full offload, 150 KB), 22.3 ms (D), 36.4 ms (C), 76.9 ms (B) and 138.8 ms (A). A least-squares fit gives 4.9 ms + payload at 190 Mbit/s [M]. In the shaped cells the physical transfer overlaps with the paced send, so only a residual of 3.2 ms (median; 2.2–4.0 ms) adds to RTT plus shaped transfer, and the model uses that value. An earlier version of `analyze.py` took the median of the unshaped network times (36.4 ms) as the overhead. That mixes five payload sizes and equals split C's transfer time. The script was fixed, and all model outputs were regenerated from the unchanged raw data.

## Appendix E. Tail latency (N = 1,000 per cell, `results/final/tail/summary.csv`)

| Cell (100 Mbit/s) | Median (ms) | p99 (ms) | p99 95 % CI (ms) | Reliable |
| --- | ---: | ---: | --- | --- |
| Full local, 40 ms RTT | 39.5 | 73.9 | 70.1–76.7 | yes |
| Full offload, 40 ms RTT | 79.0 | 93.5 | 90.6–95.4 | yes |
| Split D, 40 ms RTT | 119.8 | 134.1 | 130.6–136.1 | yes |
| Full local, 200 ms RTT | 39.1 | 46.3 | 44.7–50.1 | no (CI > ±10 %) |
| Full offload, 200 ms RTT | 252.1 | 267.1 | 263.6–274.1 | yes |
| Split D, 200 ms RTT | 281.6 | 301.3 | 293.4–317.3 | yes |

Medians agree with the matrix within 0.8 ms. Full local's p99 differs between two cells with no network involvement (73.9 vs 46.3 ms), i.e. host-side variation. Under app-level shaping these tails say nothing about congestion or retransmission.

## Appendix F. Response to checkpoint feedback

| Feedback | Addressed in |
| --- | --- |
| Validate the GPU baseline; confirm CUDA execution and utilization | §4.1, App. A–B: CUDA build and placement checked, three timings agree, `nvidia-smi` shows P0 at 4.3 ms and P8 at 33 ms; matrix P-state from the server log |
| Clarify the scope of network emulation; avoid packet-level conclusions | §3.3, §5 limitations, App. E |
| Separate measured results from model boundaries; full local winning is valid | [M]/[C]/[W] labels throughout, §4.3, §5, §6 |
| Repeat under consistent conditions; investigate local variation; more samples for p99 | §3.2 (3 shuffled repeats, logged power state), §4.4, App. C, App. E (N = 1,000) |
| GitHub link, configurations, reproduction steps | Code and Reproducibility |

## Appendix G. Additional figures

![Figure G1. Median time per stage [M] (`results/final/fig3_stages.png`).](../results/final/fig3_stages.png){width=80%}

![Figure G2. Model map with the server as measured [C]: full local everywhere; dots are measured winners (`fig2_crossover.png`).](../results/final/fig2_crossover.png){width=70%}

![Figure G3. Median to p99 per configuration [M] (`fig4_tail.png`).](../results/final/fig4_tail.png){width=80%}
