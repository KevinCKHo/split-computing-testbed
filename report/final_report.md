---
title: "Network-Aware Split Computing for Edge AI: Evaluating Latency Crossover Boundaries Under Constrained Links"
subtitle: "EE289 Final Report · Fall 2026 · Chih-Kuan Ho (individual project)"
---

## Abstract

We measure when splitting a ResNet-50 between an Intel CPU laptop (edge) and an RTX 4060 laptop (server) gives lower end-to-end latency than running the whole model on the edge or sending the raw frame to the server, under emulated uplinks of 10 and 100 Mbit/s and 40 and 200 ms round-trip time. Lossless fp32 activations at every split point are 2.7–21× larger than the 150 KB raw frame, so in every measured cell the payload, not compute, decides the split ranking. GPU validation shows that the server runs full ResNet-50 in 4.3 ms (CUDA events; 4.6 ms including copies) when requests arrive back to back, but in 33 ms after idle gaps of 400 ms or more, because the GPU drops to its P8 power state; this explains the checkpoint's 33.6 ms. In the rerun matrix (3 shuffled repeats, one request in flight) the server stayed in that slow regime between sparse requests (34 ms), and full local inference (39.5 ms) was the fastest configuration in all 4 emulated cells, by 40–320 ms. On the unshaped physical link, full offload (19.6 ms) beat full local. We separate these measured winners from the boundaries predicted by an additive latency model, and state the conditions (server time, edge speed, bandwidth, RTT, payload size) under which the result would change.

## 1. Question and scope

**Question.** For which combinations of uplink bandwidth (1–100 Mbit/s) and round-trip time (5–150 ms) does offloading an intermediate activation give lower end-to-end latency than full on-device inference or full raw-frame offloading, and which split point is most efficient?

**Scope.** One pretrained CNN (torchvision ResNet-50, ImageNet weights, 224 × 224 input, no fine-tuning, no compression), a point-to-point edge–server link, batch size 1, one request in flight. Measured matrix: 10 / 100 Mbit/s uplink × 20 / 100 ms **one-way** delay, applied in each direction (emulated RTT 40 / 200 ms on top of the physical link). The crossover map extends over 1–100 Mbit/s × 5–150 ms RTT using the model in §4.3 and is labelled as model output.

**Finding framed in advance.** The main finding is about uncompressed activations: the study does not assume that a split must win, and a result in which full local inference stays fastest is reported as a valid outcome for this hardware, with the conditions under which it would change (§5).

## 2. Testbed and methodology

### 2.1 Hardware and software

| | Edge | Server |
| --- | --- | --- |
| Machine | Intel CPU laptop (CPUID family 6 model 189, 8 logical CPUs) | Acer Predator, RTX 4060 Laptop GPU (8 GB, 24 SMs) + Intel CPU (family 6 model 191, 20 logical CPUs) |
| OS | Windows, build 10.0.26200 | Windows, build 10.0.26300 |
| PyTorch | 2.15.0+cpu (CPU build), 4 threads | 2.6.0+cu124, CUDA 12.4, cuDNN 9.1.0, NVIDIA driver 621.24 |
| Power | AC throughout (logged per request); Windows power plan "Balanced" (logged per cell) | AC; Windows power plan "Balanced"; Acer PredatorSense "Performance" mode; NVIDIA Control Panel for `python.exe`: "High-performance NVIDIA processor" and "Prefer maximum performance" (set before validation runs 21:07 and 21:11 and the matrix) |
| Link | Wi-Fi to the shared router (172.16.21.103) | Ethernet to the same router (172.16.21.71) |

The checklist asked for the Windows power mode "Best performance"; both laptops stayed on "Balanced", as the logs record. ICMP was blocked between the laptops, so no ping RTT is reported; TCP on the experiment port worked, and the physical-link overhead is measured from the TCP requests themselves (§2.4).

All values come from `results/final/raw.csv.meta.jsonl` and `results/gpu_validation/*/env.json`, which the code writes automatically.

### 2.2 Configurations

| Configuration | Edge runs | Sent to server | Bytes | vs. raw frame |
| --- | --- | --- | ---: | ---: |
| Full local | everything | nothing | 0 | – |
| Full offload | nothing | 3 × 224 × 224 uint8 frame | 150,528 | 1.0× |
| Split A | stem + layer1 | 256 × 56 × 56 fp32 | 3,211,264 | 21.3× |
| Split B | through layer2 | 512 × 28 × 28 fp32 | 1,605,632 | 10.7× |
| Split C | through layer3 | 1024 × 14 × 14 fp32 | 802,816 | 5.3× |
| Split D | through layer4 | 2048 × 7 × 7 fp32 | 401,408 | 2.7× |

Payload sizes are deterministic (tensor shape × 4 bytes) and were measured identically in the checkpoint run.

### 2.3 Measurement procedure

- **Per cell:** 20 warm-up requests (discarded) followed by 200 measured requests; 1,000 measured requests for the cells used in tail-latency claims (§4.5). Frames are a fixed set of 200 ImageNet validation images, cycled.
- **Repeats:** the full matrix plus an unshaped baseline cell is run 3 times in one session (2026-12-11, 21:16 PT onward). In each repeat the order of profiles and of configurations is shuffled with a fixed seed, so no configuration is always run first, with 10 s of idle time between cells.
- **Timing:** host time with `perf_counter_ns` (QueryPerformanceCounter, 100 ns resolution on Windows). Server compute is timed two ways: CUDA events around the forward pass, and the host clock around forward + `torch.cuda.synchronize()`. The server warms up each model part on its real input shape before its first timed reply.
- **Network time** = end-to-end − edge compute − serialization − server total, so no clock synchronization between laptops is needed.
- **Statistics:** medians are the primary statistic. p99 is reported with a 95 % bootstrap interval and is only called a finding when N ≥ 1,000 and the interval is within ±10 % (`p99_reliable` column of `summary.csv`). Run-to-run variation is the spread of per-repeat medians (`repeatability.csv`).

### 2.4 Network emulation: scope and limitations

Both laptops run Windows, which has no equivalent of Linux `tc`/`netem`. The main matrix uses an **application-level shaper** in the client (`splitbench/shaper.py`): before sending, the client waits the one-way delay; it then writes the payload in chunks of about 1 ms of data, pacing them with a token bucket at the profile rate; after the reply arrives it waits the one-way delay again.

**What it reproduces.** A fixed propagation delay in each direction and a fixed bottleneck rate on the uplink, deterministically and identically on every run. This is what the compute-versus-transfer trade-off needs: the latency of one request over a link of given rate and RTT.

**What it does not reproduce.** The shaping happens above the socket, while the physical link is faster than the shaped rate. As a result:

- no queue builds at a router or in the NIC, so there is no queuing delay or bufferbloat;
- TCP's congestion window and slow start are never the limiting factor, and there are no losses, so no retransmissions or timeouts;
- the delay is added by the application, so the kernel's TCP RTT estimate sees only the physical RTT;
- jitter and loss are zero by construction; the only variation comes from the hosts and the physical link.

**Consequences for the claims.** The report makes no claim about TCP congestion behaviour, retransmissions, router queuing, or their effect on tail latency. The p99 values in §4.5 reflect host and physical-link variation under an idealized link, not network-induced tails. How real TCP over a long-RTT path would change the offloading results was not measured; the Windows QoS rate limit (`--shaper qos`) and the Ubuntu live-USB `netem` path exist in the code but were not used for the reported results.

**Physical link.** The physical link adds time that the shaper does not control. It is measured two ways:

- *Unshaped baseline cell* (profile `none`): median network time is 10.6 ms for full offload (150 KB) and grows with payload (22.3 ms for split D, 36.4 ms for split C, 76.9 ms for split B, 138.8 ms for split A). A least-squares fit over the five offloading configurations gives about 4.9 ms per request plus the payload at an effective 190 Mbit/s, the Wi-Fi link's real throughput.
- *Residual in the shaped cells*: network time − emulated RTT − shaped transfer time has a median of 3.2 ms (range 2.2–4.0 ms over the 20 shaped offloading cells). Under shaping, the physical transfer overlaps with the paced send, so only this fixed residual adds on top. This is the overhead used in the model (§4.3).

An earlier version of the analysis script took the median network time of the unshaped cells as the overhead (36.4 ms). That value is wrong for this purpose: it mixes five payload sizes and is simply the transfer time of the middle one (split C, 803 KB). `analysis/analyze.py` now uses the shaped residual, reports the unshaped fit separately, and all model outputs were regenerated from the same raw data. (Checkpoint run, for comparison: residual 2.6–4.6 ms, about 3.4 ms median, also on Wi-Fi.)

### 2.5 Reliability controls

Each request row records the AC power state and CPU clock of the edge; each cell writes a state record (power plan, torch threads, versions); the server writes its device, GPU name and both GPU timings into every reply and samples `nvidia-smi` every 200 ms for the whole session. A run whose logs show battery power or a different power plan is discarded and repeated; no run was discarded (every request row shows AC power, and every cell the same power plan). The server's `nvidia-smi` session log (`results/final/server_gpu_keepwarm20_20261211_211358.csv`, one sample every 0.21 s from 21:14 to 00:31 PT) records the GPU's P-state and clocks throughout the matrix and tail runs; `analysis/gpu_state_by_cell.py` matches it to each cell by time (`results/final/gpu_state_by_cell.csv`, used in §3.3).

## 3. Server baseline validation

### 3.1 What the checkpoint run showed

The checkpoint reported about 36 ms of server time for full ResNet-50 on the RTX 4060, slower than expected and close to the edge CPU's 37 ms. Re-reading the checkpoint's per-request logs gave two clues, both confirmed in §3.3:

1. **The model did run on the GPU.** The logged `server_compute_ms` values are single-precision numbers (e.g. 34.171905517578125), which only the CUDA-event path of the server produces; the CPU path logs host-clock values with at most four decimals. So the 36 ms was CUDA execution, not a silent CPU fallback.
2. **The GPU time tracks weight size, not arithmetic.** The cost of each stage (difference between consecutive server parts, median CUDA-event time):

| Stage | GFLOP | Weights (MB, fp32) | Server GPU (ms) | Edge CPU (ms) |
| --- | ---: | ---: | ---: | ---: |
| stem + layer1 | 1.6 | 0.9 | 3.7 | 13.5 |
| layer2 | 2.1 | 4.9 | 6.3 | 6.7 |
| layer3 | 2.9 | 28.4 | 9.3 | 11.9 |
| layer4 | 1.6 | 59.9 | 13.5 | 9.0 |
| avgpool + fc | 0.004 | 8.2 | 0.9 | – |
| **Full model** | 8.2 | 102 | **33.6** | **38.0** |

On the edge CPU the cost follows the arithmetic (layer3 is the most expensive stage). On the GPU, layer4 has the fewest FLOPs after layer1 but costs the most, in proportion to its weights: about 4.4 GB/s of effective weight bandwidth, roughly 2 % of the RTX 4060 laptop GPU's rated memory bandwidth. That pattern fits a GPU held in a low-power state with a reduced memory clock between and during the sparse batch-1 requests (one request every 90–2,800 ms in the matrix). §3.3 confirms this with `nvidia-smi`.

### 3.2 Validation procedure

`scripts/validate_gpu.py`, run on the server with the server process stopped:

1. records the torch build, CUDA version, driver, GPU, power plan and AC state, and stops with an error if PyTorch is a CPU-only build or CUDA is unavailable;
2. checks that every parameter and buffer of every server part is on the GPU;
3. times each server part (full model and the part after each split) for 300 iterations after 50 warm-up iterations, three ways: CUDA events, host clock around forward + synchronize, and the full server path including the input copy and the top-5 copy back;
4. repeats the full model with 50, 100, 400 and 1,000 ms idle gaps before each request, to test whether the GPU slows down between sparse requests;
5. times the full model on the server's CPU as a reference;
6. samples `nvidia-smi` every 100 ms throughout (P-state, SM and memory clocks, utilization, power, temperature, throttle reasons) and summarizes it per phase;
7. runs again with cuDNN autotuning enabled.

### 3.3 Results

| Phase | CUDA events p50 (ms) | Synchronized host p50 (ms) | Server path p50 (ms) | P-state | SM / memory clock (MHz) | GPU util. |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| Full model, back to back | 4.35 | 4.34 | 4.62 | P0 | 2535 / 8001 | 51 % |
| Full model, 50 ms idle gaps | 12.42 | 12.41 | 14.16 | P4 | 570 / 6001 | 13 % |
| Full model, 100 ms idle gaps | 27.09 | 27.11 | 28.85 | P8 | 338 / 405 | 17 % |
| Full model, 400 ms idle gaps | 33.21 | 33.22 | 36.02 | P8 | 210 / 405 | 0 % |
| Full model, 1,000 ms idle gaps | 33.27 | 33.30 | 36.36 | P8 | 210 / 405 | 0 % |
| Part after layer1 / 2 / 3 / 4 | 3.37 / 2.34 / 0.86 / 0.09 | 3.38 / 2.34 / 0.86 / 0.10 | 3.96 / 2.72 / 1.09 / 0.25 | P0 | 2535 / 8001 | |
| Full model on server CPU | – | 72.2 | 72.2 | – | – | – |

Run `results/gpu_validation/20261211_210759` (300 iterations back to back, 100 per gap setting), after the NVIDIA Control Panel settings in §2.1 were applied. The cuDNN-autotune pass of the same step (`20261211_211100`) agrees: 4.31 ms CUDA events and 4.58 ms server path back to back in P0 at 2535 MHz, 32.1 ms in P8 with 400 ms gaps. (`env.json` of the autotune passes shows `cudnn_benchmark: false` because it is recorded before the flag is set.)

**Before the settings were applied.** The first validation step (`20261211_205454`, with its autotune pass `20261211_205810`) ran with `python.exe` on the default graphics and power settings. Back to back it measured 4.96 ms (P0), but the autotune pass three minutes later measured 12.10 ms with the per-part phases in P3 (about 1170 MHz SM, 7001 MHz memory), and idle gaps gave 11.8 ms (50 ms, P4), 16.4 ms (100 ms, P5), 21.1 ms (400 ms, P8) and 35.5 ms (1,000 ms, P8). After setting `python.exe` to the high-performance NVIDIA processor with "Prefer maximum performance", the back-to-back result was stable (4.35 and 4.31 ms in two runs, both P0 at 2535 / 8001 MHz), but idle gaps of 100 ms or more still dropped the GPU to P8. The server CPU reference varied between runs (246.5, 84.7, 72.2 and 51.4 ms), so it is quoted only as an order of magnitude.

**Interpretation.** (a) GPU execution is confirmed: PyTorch is a CUDA 12.4 build, all parameters are on the GPU, and the three timings agree to within 0.3 ms. (b) In steady state the full model takes 4.3 ms of GPU time and 4.6 ms on the full server path, about 16× faster than the same laptop's CPU in the same run (72.2 ms). (c) Idle gaps raise the time sharply: with 400–1,000 ms between requests the GPU sits in P8 at 210 MHz SM / 405 MHz memory clock and the full model takes 33.2–33.3 ms, matching the checkpoint's 33.6 ms, which was measured with one request every 90–2,800 ms. The checkpoint anomaly was therefore a GPU power-state effect, not a CPU fallback, and §3.1's weight-bandwidth signature is what a 405 MHz memory clock produces. (d) The matrix server was started with `--keep-warm-ms 20` (a 1024 × 1024 matrix multiply every 20 ms while idle). This did not hold the GPU in P0. The server's `nvidia-smi` session log, matched to each cell by time, shows the GPU in P8 at 210 MHz SM / 405 MHz memory clock for 98.5 % of the 3 h 18 min session and for 99.2 % of the samples taken during the offloading cells of the matrix. The exceptions follow the request spacing: full offload at 100 Mbit/s / 40 ms RTT (requests about 80 ms apart) alternated between P8 and P5 (53 % / 47 % of samples), and full offload on the unshaped link (about 20 ms apart) was in P0, P4 or P3 (median 1035 MHz SM / 7001 MHz memory). The CUDA-event times agree: the full model took 34.0 ms in every shaped cell where requests were 200 ms or more apart, 20.8 ms at 100 Mbit/s / 40 ms RTT and 8.0 ms unshaped, following the validation curve above; the server parts after layer1 and layer2 took 29.7 and 24.2 ms instead of 3.4 and 2.3 ms. A 1024 × 1024 multiply every 20 ms is too little load to keep this GPU's clocks up. The matrix therefore measures the server in its sparse-request (low-power) regime, which is the regime a single camera stream with one request in flight actually meets on this laptop. The back-to-back 4.58 ms server path is used only in the labelled what-if analysis (§4.3, §5).

## 4. Results

### 4.1 Payload profile

Unchanged from the checkpoint (§2.2 table; Figure 1, `results/final/fig1_payload.png`). Every lossless split sends more bytes than the raw frame, from 2.7× (split D) to 21.3× (split A).

### 4.2 End-to-end latency (measured)

Median end-to-end latency in ms, pooled over 3 repeats (N = 200 per cell per repeat, 600 per cell), from `results/final/summary.csv`. Fastest per profile in bold. Server CUDA-validated; in the shaped cells it ran in the sparse-request regime of §3.3 (full model 34 ms). The checkpoint run (single run) is given below the table for comparison.

| Configuration | 10 Mbit/s, 40 ms RTT | 10 Mbit/s, 200 ms RTT | 100 Mbit/s, 40 ms RTT | 100 Mbit/s, 200 ms RTT | Unshaped (physical link) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full local | **39.5** | **39.8** | **39.5** | **39.4** | 39.6 |
| Full offload | 200.4 | 360.0 | 79.1 | 252.3 | **19.6** |
| Split A | 2,661.4 | 2,821.9 | 349.2 | 509.0 | 186.5 |
| Split B | 1,377.9 | 1,537.8 | 220.4 | 381.1 | 125.8 |
| Split C | 735.4 | 896.5 | 156.5 | 318.0 | 84.3 |
| Split D | 410.5 | 570.9 | 120.5 | 282.0 | 65.3 |

*Checkpoint run (single run, 33.6 ms GPU), same order, shaped cells only:* full local 46.1 / 37.4 / 37.2 / 37.0; full offload 199.8 / 360.5 / 91.4 / 252.5; split A 2,668 / 2,824 / 353 / 513; split B 1,378 / 1,537 / 221 / 383; split C 735 / 896 / 157 / 319; split D 409 / 570 / 119 / 280.

In every shaped cell the ranking of the offloading configurations follows payload size, not compute: split A, which sends the most bytes, is slowest, and full offload, which sends the fewest, is the fastest offloading option. Server time per configuration (median, server path) was 36.4 ms for full offload (23.0 ms at 100 Mbit/s / 40 ms RTT, 8.8 ms unshaped), 33.2 / 27.0 / 16.4 / 2.5 ms for splits A–D.

![Figure 2. Median time per stage (`results/final/fig3_stages.png`).](../results/final/fig3_stages.png)

### 4.3 Measured winners versus model-predicted boundaries

The two kinds of result are kept apart in the text, tables and figures.

**Measured.** Full local is the fastest configuration in all four shaped cells. The runner-up is full offload in every cell, with margins of 160.9 ms (10 Mbit/s, 40 ms RTT), 320.2 ms (10 Mbit/s, 200 ms), 39.5 ms (100 Mbit/s, 40 ms) and 212.9 ms (100 Mbit/s, 200 ms). The per-repeat medians do not overlap: full local's ranged from 38.7 to 40.2 ms across the 12 shaped cell-repeats, full offload's never fell below 77.2 ms. On the unshaped physical link the order reverses: full offload 19.6 ms against full local 39.6 ms (margin 20.0 ms; per-repeat medians 18.2–20.6 ms against 38.9–40.2 ms), with the server at 8.8 ms because requests arrived about 20 ms apart.

**Model-predicted.** To draw a boundary between measured cells, the latency of each configuration is modelled as

  T = edge compute + serialization + server time + RTT + physical-link overhead + payload bytes × 8 / bandwidth

(full local: edge compute only), with every term taken from measured medians. The physical overhead is the 3.2 ms shaped residual (§2.4) and server time is the median over the shaped cells. The model is checked against the measured cells (`winners.csv`): 4 of 4 winners predicted, with a median absolute error of 0.05 ms on the winner's latency (largest 0.3 ms). Over all 24 shaped cells the model is within 1 % of the measured median except full offload at 100 Mbit/s / 40 ms RTT, where it overestimates by 12.7 ms (16 %) because the server ran at 23 ms there instead of the 36 ms median (§3.3). (Checkpoint run: 4 of 4.) Figure 3 (`fig2_crossover.png`) shows model-predicted regions as shaded areas and measured winners as dots; only the dots are measurements. With the server as measured in the matrix, the model predicts full local everywhere in 1–100 Mbit/s × 5–150 ms. Figure 4 (`fig2c_crossover_server_4.58ms.png`) is a what-if: the same model with the back-to-back validated server path (4.58 ms for the full model, other parts scaled in proportion).

![Figure 3. Fastest configuration, model regions with measured winners as dots, server as measured in the matrix.](../results/final/fig2_crossover.png)

![Figure 4. WHAT-IF (model only): the same map with a 4.58 ms server, i.e. a GPU kept in P0.](../results/final/fig2c_crossover_server_4.58ms.png)

**Model-predicted break-even conditions** (`breakeven.csv`, and `breakeven_server_4.58ms.csv` for the what-if), i.e. where each offloading configuration would start to beat full local inference (39.5 ms). They are predictions, not measurements:

| Configuration | Min. bandwidth at 5 ms RTT | at 20 ms RTT | Max. server time to win at 100 Mbit/s, 5 ms RTT |
| --- | ---: | ---: | ---: |
| Full offload, server as in matrix (36.4 ms) | none | none | 19.1 ms |
| Full offload, what-if server 4.58 ms | 45.4 Mbit/s | 104.3 Mbit/s | 19.1 ms |
| Splits A–D, server as in matrix | none | none | none (A −240, B −119, C −66, D −44 ms) |
| Splits A / B, what-if server | 2,076 / 2,212 Mbit/s | none | (as above) |
| Splits C / D, what-if server | none | none | (as above) |

"None" means no bandwidth suffices; a negative maximum server time means the configuration loses even with a server that takes no time.

*From the checkpoint run, for reference (full local 37.3 ms, physical overhead 3.4 ms):* with the measured 35.8 ms server, no configuration can win anywhere in 1–100 Mbit/s × 5–150 ms. Full offload would need a server time of at most 16.6 ms at 100 Mbit/s and 5 ms RTT. Splits C and D cannot win at any bandwidth, because their edge part plus the physical overhead and a 5 ms RTT already exceeds full local; even with a 5 ms server, splits A and B would need more than 3 Gbit/s at 5 ms RTT.

**Points measured to check the boundary.** With the server as it behaved in the matrix, the model predicts no boundary inside 1–100 Mbit/s × 5–150 ms (`next_measurements.csv` is empty), so no extra cells were needed. The what-if model does predict one, for full offload above about 45 Mbit/s at RTTs below 20 ms; that region was not measured with the app-level shaper, because the server leaves P0 at the request spacing those cells would produce. The unshaped cell (about 190 Mbit/s, a few ms of physical overhead, server at 8.8 ms) lies on the full-offload side of that boundary and was measured there: full offload won, as the model predicts.

### 4.4 Repeatability and full-local variation

**Across repeats** (`repeatability.csv`): per-repeat medians varied by at most 6.5 % (coefficient of variation) across 3 repeats, and by at most 1.8 % for full local. The largest relative spreads were in the unshaped cells, full offload (18.2–20.6 ms, CV 6.5 %) and split B (118.9–130.4 ms, CV 4.6 %), where Wi-Fi throughput variation is not hidden by the shaper, and full offload at 100 Mbit/s / 40 ms RTT (77.2–82.9 ms, CV 4.0 %), whose per-repeat server times (25.7, 25.5 and 19.3 ms) show the GPU's partial clock-up at that request spacing. The largest absolute spread was split C at 10 Mbit/s / 200 ms RTT (895.4–905.2 ms, CV 0.6 %). All other cells varied by less than 3 %, and all shaped split cells by less than 1 %.

**Full local.** In the checkpoint, full local took 46.1 ms (s.d. 4.1 ms) in the first profile run and 37.0–37.4 ms (s.d. 1.9–2.3 ms) in the other three. Because the first profile was also the first thing the edge ran after start-up, a CPU clock ramp or start-up background activity was suspected, not a network effect (full local uses no network). A second sign of drift: split D's edge part, a strict subset of the full model, measured 41.1 ms against 38.0 ms for full local, and the configurations ran in a fixed order (full local first) in every profile. `scripts/local_variance.py` measured full local from a cold start in blocks of 300 requests with 20 s pauses, at 1, 2, 4 and 8 threads, logging AC state and CPU clock with every request:

| Threads | First 20 requests p50, block 1 / 2 / 3 (ms) | Steady p50, block 1 / 2 / 3 (ms) | Steady CV, block 1 / 2 / 3 | CPU clock p50 (MHz) |
| --- | --- | --- | --- | ---: |
| 1 | 100.5 / 96.4 / 98.4 | 99.0 / 97.1 / 97.9 | 0.26 / 0.03 / 0.08 | 2100 |
| 2 | 59.2 / 56.9 / 57.7 | 56.6 / 57.5 / 57.5 | 0.05 / 0.06 / 0.15 | 2100 |
| 4 (used) | 41.8 / 105.6 / 42.6 | 42.2 / 49.2 / 43.7 | 0.20 / 0.46 / 0.14 | 2100 |
| 8 | 81.8 / 72.5 / 75.8 | 85.7 / 66.5 / 69.6 | 0.23 / 0.20 / 0.24 | 2100 |

Run `results/local_variance/20261211_205805`, AC power throughout. The logged CPU clock is a constant 2100 MHz in every row: on this Windows laptop the clock reported by `psutil` is the nominal value, so it cannot show clock ramps, and the column is uninformative.

The results point away from model warm-up and towards contention for CPU cores. The first 20 requests after a cold start were not slower than steady state (4 threads, block 1: 41.8 against 42.2 ms), so a start-up ramp of the kind suspected in the checkpoint was not seen. The variation depends on the thread count: with 1 or 2 threads the steady medians of the three blocks agree within 2 %, with 4 threads they spread by 16 % (42.2–49.2 ms, one block with a slow start at 105.6 ms) and with 8 threads by 29 %, and 8 threads is slower than 4. That pattern fits threads competing with other processes for cores (4 threads on 8 logical CPUs, or all 8), more than a power or warm-up effect; the run took place while the other laptop was still being set up, so background activity on the edge cannot be excluded. In the final matrix the protocol controlled for it: shuffled order, 20 warm-up requests per cell, AC and power plan logged, and the laptop left untouched. Full local's per-repeat medians then stayed at 38.7–40.2 ms in all 15 cell-repeats (CV ≤ 1.8 %), so the checkpoint's 46.1 ms did not recur; split D's edge part (43.2 ms) remained slower than full local (39.5 ms) although it is a subset of the model, which the run order cannot explain now that the order is shuffled, and is left unexplained.

### 4.5 Tail latency

Tail claims use only the cells re-run with N = 1,000 (full local, full offload and split D at 100 Mbit/s, 40 and 200 ms RTT):

| Cell | Median (ms) | p99 (ms) | p99 95 % CI (ms) | Reliable? |
| --- | ---: | ---: | --- | --- |
| Full local, 100 Mbit/s, 40 ms RTT | 39.5 | 73.9 | 70.1–76.7 | yes |
| Full offload, 100 Mbit/s, 40 ms RTT | 79.0 | 93.5 | 90.6–95.4 | yes |
| Split D, 100 Mbit/s, 40 ms RTT | 119.8 | 134.1 | 130.6–136.1 | yes |
| Full local, 100 Mbit/s, 200 ms RTT | 39.1 | 46.3 | 44.7–50.1 | no (CI wider than ±10 %) |
| Full offload, 100 Mbit/s, 200 ms RTT | 252.1 | 267.1 | 263.6–274.1 | yes |
| Split D, 100 Mbit/s, 200 ms RTT | 281.6 | 301.3 | 293.4–317.3 | yes |

Source: `results/final/tail/summary.csv` (N = 1,000 per cell, one run after the matrix). The medians agree with the matrix to within 0.8 ms and the winners are the same. Full local has the widest relative tail: its p99 was 73.9 ms in one tail cell and 46.3 ms in the other, although no network is involved, which is the host-side variation of §4.4. Even so, full local's p99 at 40 ms RTT (73.9 ms) is below full offload's median (79.0 ms), so the ranking holds at the tail as well.

![Figure 5. Median to p99 per configuration (`results/final/fig4_tail.png`).](../results/final/fig4_tail.png)

The other cells (N = 200 per repeat) are reported with medians and p95 only. As stated in §2.4, these tails come from the hosts and the physical link under an idealized emulated link, and say nothing about congestion or retransmission tails.

## 5. Discussion: when would the result change?

**Full local remained fastest in every emulated cell.** That is a valid result for this setup: an edge CPU that runs ResNet-50 in about 39.5 ms, a laptop GPU server that takes 34–36 ms when requests are sparse, a link with about 3.2 ms of physical overhead, and lossless fp32 activations. It does not show that split computing cannot help in general; it bounds when it can. Using the model (§4.3), the result would change under these conditions:

1. **Faster server time.** Full offload beats full local when server time < full local − RTT − physical overhead − serialization − 150,528 × 8 / bandwidth. At 100 Mbit/s and 5 ms RTT that limit is 19.1 ms (checkpoint estimate 16.6 ms). The server took 36.4 ms in the matrix, but 4.58 ms when kept in P0 (§3.3): so the deciding factor is not the GPU's speed but its power state between sparse requests. With a GPU held in P0, the model predicts full offload wins above 45 Mbit/s at 5 ms RTT and 56 Mbit/s at 10 ms, and nowhere in the 1–100 Mbit/s range beyond about 20 ms RTT (Figure 4). The unshaped measurement, where requests were close enough to keep the GPU at 8.8 ms, is a measured case of this.
2. **A slower edge device.** With the server unchanged, full offload wins at 100 Mbit/s and 5 ms RTT once local inference takes more than 56.8 ms (checkpoint estimate 56 ms), i.e. on an edge device about 1.4× slower than this laptop (checkpoint estimate 1.5×), such as a low-power ARM board or phone.
3. **More bandwidth, lower RTT.** RTT adds to offloading latency one for one, so every millisecond of RTT must be recovered from server time or transfer time; at 10 Mbit/s the raw frame alone takes 120 ms to send, so no offloading configuration can win at 10 Mbit/s with this edge.
4. **Smaller activations.** A split can only beat full offload if its edge compute plus the extra bytes it sends costs less than the server time it saves. With fp32 activations every split sends more bytes than the raw frame and also adds edge compute, so this never holds; it would need compressed or bottlenecked features (e.g. Matsubara et al.'s supervised compression), which are outside this study's scope.
5. **Different objectives or load.** Energy on a battery-powered edge, concurrent streams, or server batching change the trade-off but were not measured.

**Where offloading did win.** The only measured cell where offloading won is the unshaped physical link: full offload at 19.6 ms against 39.6 ms locally (margin 20.0 ms), with a few ms of overhead, about 190 Mbit/s of throughput and the server at 8.8 ms. No split won anywhere: on the unshaped link the best split (D, 65.3 ms) was slower than both baselines, because its edge part alone (40.0 ms) costs as much as full local. The measured boundary therefore lies between the unshaped link and the 100 Mbit/s / 40 ms RTT cell, which is consistent with, but does not pin down, the what-if model's boundary (about 45–104 Mbit/s below 20 ms RTT).

## 6. Limitations

- Application-level shaping only (§2.4): no claims about congestion control, retransmission, router queuing, loss or jitter.
- Two specific laptops, one model, batch size 1, one request in flight; laptop GPUs and CPUs change clock with power state, which is why power and clocks are logged and runs are repeated.
- The edge laptop was on Wi-Fi and the server on Ethernet through the same router; Wi-Fi contention adds to the physical overhead (3.2 ms residual, 4.9 ms intercept unshaped) and its variation, and limits the unshaped link to about 190 Mbit/s.
- The server's GPU left P0 between sparse requests despite `--keep-warm-ms 20`, so the shaped cells measure a low-power server (§3.3); a stronger keep-warm load or a locked clock (`nvidia-smi -lgc`, needs administrator rights) was not tried.
- Both laptops ran the Windows "Balanced" power plan rather than "Best performance".
- p99 is a finding only for the N = 1,000 cells.

## 7. Reproducibility

- **Code:** [github.com/KevinCKHo/split-computing-testbed](https://github.com/KevinCKHo/split-computing-testbed), release tag `final-report` (the tagged commit holds this report and the results below; the reruns were committed as `9179598`).
- **Configuration:** `configs/experiment.yaml` (model, split points, profiles, N, warm-up, server address); app-level shaper `splitbench/shaper.py`; server options `--warmup 20 --keep-warm-ms 20`; edge 4 torch threads.
- **Raw data and outputs:** `results/final/raw.csv`, `raw_tail.csv`, per-cell state logs `*.meta.jsonl`, `server_gpu_keepwarm20_20261211_211358.csv` (server `nvidia-smi` log), `results/gpu_validation/<time>/`, `results/local_variance/<time>/`, and all tables and figures derived from them.
- **Steps** (PowerShell, repo folder, venv active; details in the README section "Reproducing the final-report results"):
    1. Server: `.\scripts\final_server.ps1 -Step validate` (GPU baseline, §3).
    2. Server: `.\scripts\final_server.ps1 -Step serve -KeepWarmMs 20`.
    3. Edge: `.\scripts\final_edge.ps1 -Step local` (§4.4).
    4. Edge: `.\scripts\final_edge.ps1 -Step matrix` (§4.2–4.4, 3 shuffled repeats + baseline).
    5. Edge: `.\scripts\final_edge.ps1 -Step tail` (§4.5, N = 1,000).
    6. `.\scripts\final_edge.ps1 -Step analyze -ServerMs 4.58` (all tables and figures; 4.58 ms is the validated back-to-back server path).
- Setup of both laptops (Python, CUDA PyTorch, static IPs, firewall, power settings) is in the README.

## 8. Response to checkpoint feedback

| Feedback | Where and how it is addressed |
| --- | --- |
| 1. Validate the GPU inference baseline; confirm CUDA execution and GPU utilization; repeat key baselines. | §3: the checkpoint logs show CUDA-event timing (so the model ran on the GPU) with a weight-bound cost profile; `validate_gpu.py` confirms the CUDA build, parameter placement and GPU timing three ways, tests idle-gap slowdown and logs `nvidia-smi` clocks and utilization. The validation (§3.3) gives 4.3 ms back to back in P0 and 33 ms after idle gaps in P8, which explains the checkpoint's 33.6 ms. The server now refuses a silent CPU fallback, warms up, and reports its device per request. All baselines were re-run after validation (§4.2), and the server's `nvidia-smi` log shows it stayed in P8 between sparse requests, which the report states. |
| 2. Clarify the scope of network emulation; document methodology and limitations; avoid conclusions about packet-level effects. | §2.4 describes exactly what the app-level shaper does and does not reproduce; §4.5 and §6 restrict claims accordingly; the physical link is measured in an unshaped baseline cell. |
| 3. Distinguish measured results from model-predicted boundaries; accept full local winning as valid; explain conditions under which it might change. | §4.3 separates measured winners from the model and labels the model's regions and break-even table as predictions; §5 frames the outcome and lists the conditions with model-predicted thresholds. |
| 4. Repeat key experiments under consistent hardware and power conditions; investigate local-inference variation; more samples for p99. | §2.3 and §2.5: 3 shuffled repeats in one session, AC/power plan/CPU clock/GPU state logged per request or cell; §4.4 local-variance study; §4.5 N = 1,000 for tail cells with a reliability rule. |
| Report: GitHub link, configurations, reproduction instructions. | §7 and the repository README. |

## AI assistance

AI assistance (Anthropic's Claude) was used to write the testbed and analysis code, to draft this report to analyse the checkpoint logs in §3.1 and to fill the result tables from the logged data files. All measurements were run by the author on the two laptops. All design choices, results and text were reviewed by the author, who is responsible for the content.

## References

1. Hemminger, S. (2005). Network emulation with NetEm. *Proceedings of the Linux Kongress*, 18–24.
2. Kang, Y., Hauswald, J., Gao, C., Rovinski, A., Mudge, T., Mars, J., & Tang, L. (2017). Neurosurgeon: Collaborative intelligence between the cloud and mobile edge. *ACM SIGPLAN Notices*, 52(4), 615–629. https://doi.org/10.1145/3037697.3037698
3. Matsubara, Y., Levorato, M., & Restuccia, F. (2022). Split computing and early exiting for deep learning applications: Survey and research challenges. *ACM Computing Surveys*, 55(5), 90:1–30. https://doi.org/10.1145/3527155
4. Matsubara, Y., Yang, R., Levorato, M., & Mandt, S. (2023). SC2 benchmark: Supervised compression for split computing. *Transactions on Machine Learning Research*. https://doi.org/10.48550/arXiv.2203.08875
5. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of IEEE CVPR*, 770–778.
6. PyTorch documentation: CUDA semantics (asynchronous execution, CUDA events). https://pytorch.org/docs/stable/notes/cuda.html
7. NVIDIA. nvidia-smi documentation (performance states, clock and throttle queries). https://docs.nvidia.com/deploy/nvidia-smi/
8. Microsoft. New-NetQosPolicy (NetQos) documentation. https://learn.microsoft.com/powershell/module/netqos/new-netqospolicy
