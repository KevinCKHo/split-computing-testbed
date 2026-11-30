---
title: "Network-Aware Split Computing for Edge AI: Evaluating Latency Crossover Boundaries Under Constrained Links"
subtitle: "EE289 Final Report · Fall 2026 · Chih-Kuan Ho (individual project)"
---

> **Draft status (remove before submission).** This draft revises the checkpoint report to answer the checkpoint feedback. Every number marked **⟦PENDING⟧** must come from the reruns in `report/RERUN_CHECKLIST.md`; nothing in those places may be filled in by estimate. Numbers labelled *checkpoint run* are real measurements from 2026-11-21 with the server not yet validated; they stay in the report only as the "before" column and for the diagnosis in §3.1.

## Abstract

We measure when splitting a ResNet-50 between an Intel CPU laptop (edge) and an RTX 4060 laptop (server) gives lower end-to-end latency than running the whole model on the edge or sending the raw frame to the server, under emulated uplinks of 10 and 100 Mbit/s and 40 and 200 ms round-trip time. Lossless fp32 activations at every split point are 2.7–21× larger than the 150 KB raw frame, so in every measured cell the payload, not compute, decides the split ranking. After validating the GPU baseline, the server runs full ResNet-50 in ⟦PENDING: ms⟧ (checkpoint run: 33.6 ms, diagnosed in §3 as ⟦PENDING: confirmed cause⟧). With the validated server, the fastest configuration was ⟦PENDING: full local in k of 4 cells⟧. We separate these measured winners from the boundaries predicted by an additive latency model, and state the conditions (server time, edge speed, bandwidth, RTT, payload size) under which the result would change.

## 1. Question and scope

**Question.** For which combinations of uplink bandwidth (1–100 Mbit/s) and round-trip time (5–150 ms) does offloading an intermediate activation give lower end-to-end latency than full on-device inference or full raw-frame offloading, and which split point is most efficient?

**Scope.** One pretrained CNN (torchvision ResNet-50, ImageNet weights, 224 × 224 input, no fine-tuning, no compression), a point-to-point edge–server link, batch size 1, one request in flight. Measured matrix: 10 / 100 Mbit/s uplink × 20 / 100 ms **one-way** delay, applied in each direction (emulated RTT 40 / 200 ms on top of the physical link). The crossover map extends over 1–100 Mbit/s × 5–150 ms RTT using the model in §4.3 and is labelled as model output.

**Finding framed in advance.** The main finding is about uncompressed activations: the study does not assume that a split must win, and a result in which full local inference stays fastest is reported as a valid outcome for this hardware, with the conditions under which it would change (§5).

## 2. Testbed and methodology

### 2.1 Hardware and software

| | Edge | Server |
| --- | --- | --- |
| Machine | Intel CPU laptop ⟦PENDING: CPU model from env.json⟧ | RTX 4060 laptop ⟦PENDING: CPU model⟧ |
| OS | Windows ⟦PENDING: build⟧ | Windows ⟦PENDING: build⟧ |
| PyTorch | ⟦PENDING⟧ (CPU build), 4 threads | ⟦PENDING⟧, CUDA ⟦PENDING⟧, cuDNN ⟦PENDING⟧, driver ⟦PENDING⟧ |
| Power | AC, power mode "Best performance" (logged per request) | AC, "Best performance", NVIDIA "Prefer maximum performance" (logged) |
| Link | ⟦PENDING: Ethernet cable or same Wi-Fi network, as used⟧ | wired |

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
- **Repeats:** the full matrix plus an unshaped baseline cell is run ⟦PENDING: 3⟧ times in one session. In each repeat the order of profiles and of configurations is shuffled with a fixed seed, so no configuration is always run first, with 10 s of idle time between cells.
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

**Consequences for the claims.** The report makes no claim about TCP congestion behaviour, retransmissions, router queuing, or their effect on tail latency. The p99 values in §4.5 reflect host and physical-link variation under an idealized link, not network-induced tails. How real TCP over a long-RTT path would change the offloading results was not measured; the Windows QoS rate limit (`--shaper qos`) and the Ubuntu live-USB `netem` path exist in the code but were not used for the reported results ⟦PENDING: change this sentence if a QoS or netem run is added⟧.

**Physical link.** The physical link adds a per-request overhead that the shaper does not control. It is measured directly in the unshaped baseline cell (profile `none`): ⟦PENDING: ms⟧ median network time for full offload. (The checkpoint run had no baseline cell; its residual network time was 2.6–4.6 ms, about 3.4 ms median, on Wi-Fi.)

### 2.5 Reliability controls

Each request row records the AC power state and CPU clock of the edge; each cell writes a state record (power plan, torch threads, versions); the server writes its device, GPU name and both GPU timings into every reply and samples `nvidia-smi` every 200 ms for the whole session. A run whose logs show battery power, a different power plan, or a GPU P-state other than ⟦PENDING: P0/P2⟧ during measurement is discarded and repeated.

## 3. Server baseline validation

### 3.1 What the checkpoint run showed

The checkpoint reported about 36 ms of server time for full ResNet-50 on the RTX 4060, slower than expected and close to the edge CPU's 37 ms. Re-reading the checkpoint's per-request logs gives two clues, both to be confirmed by §3.3:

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

On the edge CPU the cost follows the arithmetic (layer3 is the most expensive stage). On the GPU, layer4 has the fewest FLOPs after layer1 but costs the most, in proportion to its weights: about 4.4 GB/s of effective weight bandwidth, roughly 2 % of the RTX 4060 laptop GPU's rated memory bandwidth. That pattern fits a GPU held in a low-power state with a reduced memory clock between and during the sparse batch-1 requests (one request every 90–2,800 ms in the matrix). It is a hypothesis until `nvidia-smi` confirms the P-state and clocks.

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
| Full model, back to back | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ |
| Full model, 100 ms idle gaps | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ |
| Full model, 1,000 ms idle gaps | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ |
| Part after layer1 / 2 / 3 / 4 | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | | | |
| Full model on server CPU | – | ⟦PENDING⟧ | ⟦PENDING⟧ | – | – | – |

**Interpretation.** ⟦PENDING: one paragraph. State (a) GPU execution confirmed or not; (b) the steady-state full-model time and its GPU speedup over the server CPU; (c) whether idle gaps raise the time, i.e. whether the checkpoint's 33.6 ms was a power-state effect; (d) which server setting the matrix reruns used (default or `--keep-warm-ms`) and why.⟧

## 4. Results

### 4.1 Payload profile

Unchanged from the checkpoint (§2.2 table; Figure 1, `results/final/fig1_payload.png`). Every lossless split sends more bytes than the raw frame, from 2.7× (split D) to 21.3× (split A).

### 4.2 End-to-end latency (measured)

Median end-to-end latency in ms, GPU-validated server, pooled over repeats (N = 200 per cell per repeat). Fastest per profile in bold. The checkpoint column (unvalidated server, single run) is kept for comparison.

| Configuration | 10 Mbit/s, 40 ms RTT | 10 Mbit/s, 200 ms RTT | 100 Mbit/s, 40 ms RTT | 100 Mbit/s, 200 ms RTT | Unshaped (physical link) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full local | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ |
| Full offload | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ |
| Split A | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ |
| Split B | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ |
| Split C | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ |
| Split D | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ |

*Checkpoint run (unvalidated server, 33.6 ms GPU), same order:* full local 46.1 / 37.4 / 37.2 / 37.0; full offload 199.8 / 360.5 / 91.4 / 252.5; split A 2,668 / 2,824 / 353 / 513; split B 1,378 / 1,537 / 221 / 383; split C 735 / 896 / 157 / 319; split D 409 / 570 / 119 / 280.

Figure 2 (`results/final/fig3_stages.png`): median time per stage.

### 4.3 Measured winners versus model-predicted boundaries

The two kinds of result are kept apart in the text, tables and figures.

**Measured.** The winner in each of the four measured cells is the configuration with the lowest median in §4.2: ⟦PENDING: e.g. full local in all four cells, margin x–y ms; give the margin to the runner-up and whether the per-repeat medians overlap⟧.

**Model-predicted.** To draw a boundary between measured cells, the latency of each configuration is modelled as

  T = edge compute + serialization + server time + RTT + physical-link overhead + payload bytes × 8 / bandwidth

(full local: edge compute only), with every term taken from measured medians. The model is checked against the measured cells (`winners.csv`): ⟦PENDING: k of 4⟧ winners predicted, with a median absolute error of ⟦PENDING⟧ ms. (Checkpoint run: 4 of 4.) Figure 3 (`fig2_crossover.png`) shows model-predicted regions as shaded areas and measured winners as dots; only the dots are measurements.

**Model-predicted break-even conditions** (`breakeven.csv`), i.e. where each offloading configuration would start to beat full local inference. They are predictions, not measurements:

| Configuration | Min. bandwidth at 5 ms RTT | at 20 ms RTT | Max. server time to win at 100 Mbit/s, 5 ms RTT |
| --- | ---: | ---: | ---: |
| Full offload | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ |
| Split A–D | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ |

*From the checkpoint run, for reference (full local 37.3 ms, physical overhead 3.4 ms):* with the measured 35.8 ms server, no configuration can win anywhere in 1–100 Mbit/s × 5–150 ms. Full offload would need a server time of at most 16.6 ms at 100 Mbit/s and 5 ms RTT. Splits C and D cannot win at any bandwidth, because their edge part plus the physical overhead and a 5 ms RTT already exceeds full local; even with a 5 ms server, splits A and B would need more than 3 Gbit/s at 5 ms RTT.

**Points measured to check the boundary.** ⟦PENDING: if the validated model predicts a boundary inside 1–100 Mbit/s × 5–150 ms, list the extra cells measured from `next_measurements.csv` and whether the measured winner on each side matched the model; if it predicts none, say so and that no extra cells were needed.⟧

### 4.4 Repeatability and full-local variation

**Across repeats** (`repeatability.csv`): per-repeat medians varied by ⟦PENDING: max coefficient of variation⟧ across ⟦PENDING⟧ repeats; the largest spread was ⟦PENDING: config, profile, min–max⟧.

**Full local.** In the checkpoint, full local took 46.1 ms (s.d. 4.1 ms) in the first profile run and 37.0–37.4 ms (s.d. 1.9–2.3 ms) in the other three. Because the first profile was also the first thing the edge ran after start-up, a CPU clock ramp or start-up background activity was suspected, not a network effect (full local uses no network). A second sign of drift: split D's edge part, a strict subset of the full model, measured 41.1 ms against 38.0 ms for full local, and the configurations ran in a fixed order (full local first) in every profile. `scripts/local_variance.py` measured full local from a cold start in blocks of 300 requests with 20 s pauses, at 1, 2, 4 and 8 threads, logging AC state and CPU clock with every request:

| Threads | First 20 requests p50 (ms) | Steady p50, block 1 / 2 / 3 (ms) | Steady CV | CPU clock p50 (MHz) |
| --- | ---: | --- | ---: | ---: |
| 1 | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ |
| 2 | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ |
| 4 (used) | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ |
| 8 | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ |

⟦PENDING: one paragraph: what explains the 46 ms (warm-up, drift, power), and how the final protocol controls for it (shuffled order, warm-up, AC logging).⟧

### 4.5 Tail latency

Tail claims use only the cells re-run with N = 1,000 (full local, full offload and split D at 100 Mbit/s, 40 and 200 ms RTT):

| Cell | Median (ms) | p99 (ms) | p99 95 % CI (ms) | Reliable? |
| --- | ---: | ---: | --- | --- |
| ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ | ⟦PENDING⟧ |

The other cells (N = 200 per repeat) are reported with medians and p95 only. As stated in §2.4, these tails come from the hosts and the physical link under an idealized emulated link, and say nothing about congestion or retransmission tails.

## 5. Discussion: when would the result change?

⟦PENDING: keep the case that matches the validated results.⟧

**If full local remains fastest in every measured cell.** That is a valid result for this setup: an edge CPU that runs ResNet-50 in about 37 ms, a server reached over a link with ⟦PENDING⟧ ms of physical overhead, and lossless fp32 activations. It does not show that split computing cannot help in general; it bounds when it can. Using the model (§4.3), the result would change under these conditions:

1. **Faster server time.** Full offload beats full local when server time < full local − RTT − physical overhead − serialization − 150,528 × 8 / bandwidth. At 100 Mbit/s and 5 ms RTT that limit is ⟦PENDING⟧ ms (checkpoint estimate 16.6 ms); the validated server takes ⟦PENDING⟧ ms.
2. **A slower edge device.** With the server unchanged, full offload wins at 100 Mbit/s and 5 ms RTT once local inference takes more than ⟦PENDING⟧ ms (checkpoint estimate 56 ms), i.e. on an edge device about ⟦PENDING⟧× slower than this laptop (checkpoint estimate 1.5×), such as a low-power ARM board or phone.
3. **More bandwidth, lower RTT.** RTT adds to offloading latency one for one, so every millisecond of RTT must be recovered from server time or transfer time; at 10 Mbit/s the raw frame alone takes 120 ms to send, so no offloading configuration can win at 10 Mbit/s with this edge.
4. **Smaller activations.** A split can only beat full offload if its edge compute plus the extra bytes it sends costs less than the server time it saves. With fp32 activations every split sends more bytes than the raw frame and also adds edge compute, so this never holds; it would need compressed or bottlenecked features (e.g. Matsubara et al.'s supervised compression), which are outside this study's scope.
5. **Different objectives or load.** Energy on a battery-powered edge, concurrent streams, or server batching change the trade-off but were not measured.

**If offloading or a split wins in some cells.** ⟦PENDING: describe the measured region, the margin, whether the model predicted it, and where the measured boundary lies relative to the model's.⟧

## 6. Limitations

- Application-level shaping only (§2.4): no claims about congestion control, retransmission, router queuing, loss or jitter.
- Two specific laptops, one model, batch size 1, one request in flight; laptop GPUs and CPUs change clock with power state, which is why power and clocks are logged and runs are repeated.
- ⟦PENDING: Wi-Fi or cable; if Wi-Fi, its contention adds to the physical overhead and its variation.⟧
- p99 is a finding only for the N = 1,000 cells.

## 7. Reproducibility

- **Code:** [github.com/KevinCKHo/split-computing-testbed](https://github.com/KevinCKHo/split-computing-testbed), release tag ⟦PENDING: e.g. `final-report`⟧ (commit ⟦PENDING⟧).
- **Configuration:** `configs/experiment.yaml` (model, split points, profiles, N, warm-up, server address); app-level shaper `splitbench/shaper.py`; server options `--warmup 20 --keep-warm-ms ⟦PENDING⟧`; edge 4 torch threads.
- **Raw data and outputs:** `results/final/raw.csv`, `raw_tail.csv`, per-cell state logs `*.meta.jsonl`, `server_env.jsonl`, `server_gpu_*.csv`, `results/gpu_validation/<time>/`, `results/local_variance/<time>/`, and all tables and figures derived from them.
- **Steps** (PowerShell, repo folder, venv active; details in the README section "Reproducing the final-report results"):
    1. Server: `.\scripts\final_server.ps1 -Step validate` (GPU baseline, §3).
    2. Server: `.\scripts\final_server.ps1 -Step serve`.
    3. Edge: `.\scripts\final_edge.ps1 -Step local` (§4.4).
    4. Edge: `.\scripts\final_edge.ps1 -Step matrix` (§4.2–4.4, 3 shuffled repeats + baseline).
    5. Edge: `.\scripts\final_edge.ps1 -Step tail` (§4.5, N = 1,000).
    6. `.\scripts\final_edge.ps1 -Step analyze -ServerMs <validated GPU ms>` (all tables and figures).
- Setup of both laptops (Python, CUDA PyTorch, static IPs, firewall, power settings) is in the README.

## 8. Response to checkpoint feedback

| Feedback | Where and how it is addressed |
| --- | --- |
| 1. Validate the GPU inference baseline; confirm CUDA execution and GPU utilization; repeat key baselines. | §3: the checkpoint logs show CUDA-event timing (so the model ran on the GPU) with a weight-bound cost profile; `validate_gpu.py` confirms the CUDA build, parameter placement and GPU timing three ways, tests idle-gap slowdown and logs `nvidia-smi` clocks and utilization. The server now refuses a silent CPU fallback, warms up, and reports its device per request. All baselines were re-run after validation (§4.2). |
| 2. Clarify the scope of network emulation; document methodology and limitations; avoid conclusions about packet-level effects. | §2.4 describes exactly what the app-level shaper does and does not reproduce; §4.5 and §6 restrict claims accordingly; the physical link is measured in an unshaped baseline cell. |
| 3. Distinguish measured results from model-predicted boundaries; accept full local winning as valid; explain conditions under which it might change. | §4.3 separates measured winners from the model and labels the model's regions and break-even table as predictions; §5 frames the outcome and lists the conditions with model-predicted thresholds. |
| 4. Repeat key experiments under consistent hardware and power conditions; investigate local-inference variation; more samples for p99. | §2.3 and §2.5: 3 shuffled repeats in one session, AC/power plan/CPU clock/GPU state logged per request or cell; §4.4 local-variance study; §4.5 N = 1,000 for tail cells with a reliability rule. |
| Report: GitHub link, configurations, reproduction instructions. | §7 and the repository README. |

## AI assistance

AI assistance (Anthropic's Claude) was used to write the testbed and analysis code, to draft this report and to analyse the checkpoint logs in §3.1. All measurements were run by the author on the two laptops. All design choices, results and text were reviewed by the author, who is responsible for the content.

## References

1. Hemminger, S. (2005). Network emulation with NetEm. *Proceedings of the Linux Kongress*, 18–24.
2. Kang, Y., Hauswald, J., Gao, C., Rovinski, A., Mudge, T., Mars, J., & Tang, L. (2017). Neurosurgeon: Collaborative intelligence between the cloud and mobile edge. *ACM SIGPLAN Notices*, 52(4), 615–629. https://doi.org/10.1145/3037697.3037698
3. Matsubara, Y., Levorato, M., & Restuccia, F. (2022). Split computing and early exiting for deep learning applications: Survey and research challenges. *ACM Computing Surveys*, 55(5), 90:1–30. https://doi.org/10.1145/3527155
4. Matsubara, Y., Yang, R., Levorato, M., & Mandt, S. (2023). SC2 benchmark: Supervised compression for split computing. *Transactions on Machine Learning Research*. https://doi.org/10.48550/arXiv.2203.08875
5. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of IEEE CVPR*, 770–778.
6. PyTorch documentation: CUDA semantics (asynchronous execution, CUDA events). https://pytorch.org/docs/stable/notes/cuda.html
7. NVIDIA. nvidia-smi documentation (performance states, clock and throttle queries). https://docs.nvidia.com/deploy/nvidia-smi/
8. Microsoft. New-NetQosPolicy (NetQos) documentation. https://learn.microsoft.com/powershell/module/netqos/new-netqospolicy
