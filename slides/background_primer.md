---
title: "Background primer and Q&A prep"
subtitle: "EE289 final presentation · Network-Aware Split Computing for Edge AI"
---

**What this is.** The concepts behind each slide, explained so you can answer follow-up questions, plus likely Q&A questions with short answers. Numbers come from the checkpoint run of 21 Nov 2026 (`results/summary.csv`) and the final-report draft. Labels match the deck: **[V]** validated, **[P]** preliminary (checkpoint run, server not validated), **[M]** model prediction.

---

## 1. Split computing

**The idea.** A DNN is a chain of layers. Pick a layer *k*. The edge runs layers 1..*k*, sends the output tensor (the "activation" or "feature map") over the network, and the server runs layers *k*+1..end and returns the result. Two extreme cases bracket it:

- **Full local (on-device):** *k* = last layer. No network cost; limited by edge compute and energy.
- **Full offload (remote / cloud inference):** *k* = 0. The edge sends the input (the image); the server does everything.

**Why people expect it to help.** In many CNNs the spatial size shrinks with depth, so at some layer the activation can be smaller than the input. If it is also cheap for the edge to compute up to that layer, a split can send fewer bytes than the image while still using the server's fast GPU.

**Key papers (in your reference list).**

- *Neurosurgeon* (Kang et al., ASPLOS 2017): profiled per-layer latency and output size, then chose the best partition point for the current network and server load. It showed the best split depends on the network and server load. For many CNNs the best choice was one of the two extremes, and only some models had a winning middle layer.
- *Matsubara et al.* survey (ACM Computing Surveys 2022) and *SC2 benchmark* (TMLR 2023): modern split computing almost always adds a **bottleneck / compression** at the cut (learned encoder, quantization), because raw intermediate tensors are usually larger than a compressed input image. This study deliberately measures the **uncompressed** case as a baseline.

**Related terms you may hear.** *Collaborative intelligence*, *edge offloading*, *partitioned inference*, *early exiting* (the edge stops early when it is confident; not used here).

## 2. ResNet-50 and the split points

- **ResNet-50** (He et al., CVPR 2016): 50-layer CNN with residual (skip) connections. Structure: stem (7×7 conv, max-pool) → **layer1** (3 bottleneck blocks) → **layer2** (4) → **layer3** (6) → **layer4** (3) → global average pool → fully connected (1000 classes). Roughly 4.1 GMACs (≈ 8.2 GFLOP) and about 25.6 M parameters (≈ 102 MB in fp32) per 224×224 image.
- **Why cut only between stages?** Inside a residual block, the skip connection means two tensors are live at the same time, so a cut there would have to send both. Stage boundaries have a single output tensor, so they are the clean cut points.

| Split | Edge runs | Output shape | Values | fp32 bytes | vs. raw frame |
| --- | --- | --- | ---: | ---: | ---: |
| A | stem + layer1 | 256 × 56 × 56 | 802,816 | 3,211,264 | 21.3× |
| B | through layer2 | 512 × 28 × 28 | 401,408 | 1,605,632 | 10.7× |
| C | through layer3 | 1024 × 14 × 14 | 200,704 | 802,816 | 5.3× |
| D | through layer4 | 2048 × 7 × 7 | 100,352 | 401,408 | 2.7× |
| Raw frame | – | 3 × 224 × 224 uint8 | 150,528 | 150,528 | 1.0× |

**Why the activations are so big [V].** Each stage halves the width and height (4× fewer positions) but doubles the channels (2× more), so the value count only halves per stage. Layer1's 802,816 values are already 5.3× the image's 150,528 pixels × channels. Then fp32 uses 4 bytes per value against 1 byte for uint8. After layer4 it is still 100,352 values × 4 B = 402 KB. Only after average pooling (2048 values = 8 KB) would it beat the image. By then the edge has run almost all of the FLOPs, which is effectively full local.

**What would shrink it (out of scope, good Q&A material).** fp16 (2×), int8 quantization (4×), a learned bottleneck layer (10–100×), entropy coding, or simply JPEG-compressing the input for full offload (which makes offload *more* attractive and splits *less*).

## 3. End-to-end latency and the additive model

Every request's end-to-end time is decomposed as

> **T = edge compute + serialization + network + server time**

with

> **network = RTT + physical-link overhead + bytes × 8 / bandwidth** (+ the small reply).

**How each term is measured.** Edge compute and serialization are timed on the edge. The server reports its own time in the reply. Network time = end-to-end − the other three, so no clock synchronization between laptops is needed.

**Worked numbers [P] (100 Mbit/s, best case 5 ms RTT, physical overhead ≈ 3.4 ms):**

| Config | Edge | Server | RTT + link | Transfer | ≈ Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full local | 37 | – | – | – | **37** |
| Full offload | 0 | 36 | 5 + 3.5 | 150,528 × 8 / 100 M = 12.0 | **57** |
| Split D | 41 | 2.4 | 5 + 3.5 | 401,408 × 8 / 100 M = 32.1 | **80** |

At **10 Mbit/s** the raw frame alone takes **120 ms** to send, so nothing that offloads can beat a 37 ms local run.

**Model check [M].** With every term taken from measured medians, the model picks the measured winner in **4 of 4** cells (checkpoint run). It is used **only** to predict between and beyond the measured cells (the crossover map over 1–100 Mbit/s × 5–150 ms). Its output is always labelled as prediction.

**The two flip conditions [M].**

1. *Faster server:* offload wins when server < local − RTT − link − serialize − transfer = 37.3 − 5 − 3.4 − 0.2 − 12.0 ≈ **16.6 ms** ("about 17 ms").
2. *Slower edge:* with today's 35.8 ms server, offload ≈ 35.8 + 5 + 3.4 + 0.2 + 12.0 ≈ **56 ms**. So local loses once it takes more than ≈ 56 ms, i.e. an edge **≈ 1.5× slower** (56 / 37).

**Why splits C and D can never win here [M].** Their edge part alone (≈ 33 ms and ≈ 41 ms) plus the 3.4 ms link plus a 5 ms RTT already reaches or exceeds 37 ms before any transfer. Splits A and B have cheaper edge parts, but they would need more than 3 Gbit/s even with a 5 ms server.

## 4. One-way delay vs RTT (the instructor asked about this in the proposal)

- **One-way delay:** the time for a packet to go from A to B. **RTT (round-trip time):** A → B → A.
- In this testbed, a profile's delay (20 or 100 ms) is **one-way and applied in each direction**, so the emulated RTT is **40 or 200 ms**. The real Wi-Fi/LAN path adds about **3–4 ms** on top.
- The physical overhead was **derived** (network time − emulated RTT − transfer time), because Windows blocks ICMP ping by default. The rerun adds an unshaped baseline cell that measures it directly.
- The research question's 5–150 ms RTT range is covered by the model, not by measurement.

## 5. Network emulation: app-level shaping vs netem and real TCP

**What netem is.** Linux `tc qdisc ... netem` (Hemminger 2005) adds delay, jitter, loss, reordering and rate limits **inside the kernel's packet queue**. Packets really wait in a queue, so TCP sees real RTTs, a real bottleneck, and possibly drops. Windows has no built-in equivalent.

**What this project does instead (app-level shaper).** In the client:

1. wait the one-way delay;
2. write the payload in about 1 ms chunks, paced by a **token bucket** at the profile rate (tokens refill at R bits/s; a chunk can be sent only when enough tokens exist);
3. after the reply arrives, wait the one-way delay again.

| | Reproduced | Not reproduced |
| --- | --- | --- |
| Propagation delay | ✓ fixed, each direction | jitter |
| Bottleneck rate | ✓ uplink, deterministic | a real queue at a router/NIC → no queuing delay, no bufferbloat |
| TCP | – | congestion window and slow start never limit; no loss → no retransmissions or timeouts; kernel RTT estimate sees only the physical RTT |

**Why it is still valid for this question.** The compute-versus-transfer trade-off for a single request only needs delay and rate. **What you cannot claim:** anything about congestion control, packet loss, retransmission, queuing, or network-induced tail latency. The code also has a Windows QoS rate-limit back end and an Ubuntu live-USB netem path, but those were not used for the reported results.

**Likely effect of real TCP (honest answer: not measured).** Over a real long-RTT path, slow start would make large transfers (the MB-sized split payloads) take *extra* round trips, so splits would look **worse**, not better. That would not change the conclusion.

## 6. GPU timing, CUDA and low-power states

**Asynchronous CUDA.** PyTorch queues GPU kernels and returns at once. Timing `model(x)` with a CPU clock alone measures only the launch time unless you call `torch.cuda.synchronize()`. Two correct ways: **CUDA events** (`torch.cuda.Event(enable_timing=True)` recorded around the forward pass on the GPU's own timeline) or a host clock around forward + synchronize. The validation script uses both, plus the full server path (input copy + result copy back).

**Warm-up.** The first iterations include cuDNN algorithm selection, memory allocation and lazy initialization, so they are slow and get discarded.

**P-states.** NVIDIA GPUs switch performance states: **P0** (maximum clocks) down to **P8** or lower (idle, low memory and core clocks). Laptop GPUs downclock aggressively to save power. With batch-1 requests arriving 90–2,800 ms apart, the GPU may sit at a low clock and not ramp up fast enough for a ~30 ms burst of work. Settings that matter: Windows power plan, NVIDIA "Prefer maximum performance", AC vs battery, and Optimus/hybrid graphics.

**The evidence in this project [P].**

1. **The model ran on CUDA.** Logged server times are float32 values like 34.171905517578125, which only the CUDA-event path produces. So this is not a silent CPU fallback.
2. **The cost tracks weights, not FLOPs.** Layer4 has few FLOPs but 60 MB of weights, and it was the most expensive GPU stage (13.5 ms). Across stages the effective rate is about **4.4 GB/s of weight bandwidth, roughly 2 %** of the RTX 4060 laptop's rated memory bandwidth (~256 GB/s). That fits a **reduced memory clock**. On the CPU, by contrast, cost follows FLOPs (layer3 most expensive).
3. A fast RTX 4060 should run batch-1 ResNet-50 several times faster than 36 ms. The validated number is **pending**, so don't quote one.

**How it will be confirmed.** `scripts/validate_gpu.py` checks the CUDA build and parameter placement. It then times the model back to back and with 50–1,000 ms idle gaps, and logs `nvidia-smi` P-state, clocks, utilization, power and throttle reasons every 100 ms. If the idle-gap runs are slow and the back-to-back runs are fast, the low-power hypothesis is confirmed. The server can then run with `--keep-warm-ms` so the GPU stays awake.

**Why it matters for the conclusion.** If the validated server is under ~17 ms, the model predicts **full offload wins** at high bandwidth and low RTT, and the crossover map gets a boundary. The conclusion about **splits** does not change, because that comes from payload size.

## 7. Tail latency and p99

- **Median (p50):** half the requests are faster. It is robust and is the primary statistic here.
- **p95 / p99:** 95 % / 99 % of requests are faster. These matter for user-facing services, because a user sees the slow ones and a pipeline is as slow as its slowest stage.
- **Why N = 200 is weak for p99.** The 99th percentile of 200 samples is set by the **2 slowest requests**. One hiccup moves it a lot.
- **Bootstrap confidence interval.** Resample the 200 values with replacement many times, compute p99 each time, and take the 2.5th and 97.5th percentiles of those estimates. Example [P]: full offload at 100 Mbit/s, 40 ms RTT had p99 = 133.6 ms with a 95 % CI of 122–144 ms. Split C at 100 Mbit/s, 200 ms RTT had a CI of 334–511 ms, which is unstable.
- **Final-report rule.** p99 counts as a finding only with N ≥ 1,000 and a CI within ±10 %. The rerun uses N = 1,000 for the tail cells.
- **Caveat.** With the idealized shaper, tails come from the hosts and Wi-Fi, not from the network (see §5).

## 8. Measurement hygiene

- **Warm-up.** 20 requests are discarded per cell. Full local was 46 ms in the very first profile and 37 ms afterwards [P], probably CPU frequency ramp-up or start-up background work. Full local uses no network, so this is not a network effect.
- **Fixed order bias.** In the checkpoint, configurations always ran in the same order. The rerun shuffles them with a fixed seed, does 3 repeats, and logs AC power, CPU clock and GPU state per request or cell.
- **Edge threads.** PyTorch on the edge used 4 threads. The rerun also measures 1, 2 and 8 threads.
- **Clock-free network timing.** Network time is computed as a residual, so the two laptops' clocks never need to be synchronized.

---

## Likely Q&A (with short answers)

**Q1. Isn't "full local wins" just a negative result?**
It's a valid result for this hardware, and the study frames it with conditions. Offload would win with a server under ~17 ms or an edge ~1.5× slower, at 100 Mbit/s and 5 ms RTT [M]. That tells an engineer exactly what to check before offloading.

**Q2. Why not compress the activations? That's what real split computing does.**
It was out of scope by design: the study measures the uncompressed baseline. The payload result [V] shows why compression is required. Even the best split sends 2.7× the raw frame, so the bottleneck has to shrink the tensor more than 2.7× (fp16 or int8 alone won't do it at layer1) **and** still cost less edge time than it saves.

**Q3. Why is the RTX 4060 so slow? Did you run on the CPU by mistake?**
No. The logs show CUDA-event timing, so the GPU ran. But time scales with weight size at about 4.4 GB/s, about 2 % of rated memory bandwidth, which points to a low-power memory clock between sparse requests [P]. A validation script with nvidia-smi logging is ready, and that's why this result is labelled preliminary.

**Q4. If the server gets fast, does your conclusion change?**
For full offload, possibly: under ~17 ms the model predicts offload wins at high bandwidth and low RTT [M]. For splits, no. Their disadvantage comes from payload size [V] and edge compute, not server speed.

**Q5. How realistic is your network emulation?**
It reproduces a fixed delay and a bottleneck rate exactly, which is what the single-request compute-vs-transfer question needs. It has no queues, no loss and no congestion control, so I make no claims about packet-level or tail effects. Real TCP slow start would probably make the MB-sized split transfers slower still.

**Q6. Why Windows / why not netem?**
Both laptops run Windows, which has no netem. The code has a Windows QoS back end and an Ubuntu live-USB netem path, but the reported results use the app-level shaper for determinism.

**Q7. RTT vs one-way delay: which did you use?**
The profile delay is one-way, applied in each direction, so 20 ms means a 40 ms emulated RTT. The physical path adds ≈ 3–4 ms, derived from the data because ICMP was blocked.

**Q8. Why ResNet-50 and not a mobile model like MobileNet?**
ResNet-50 is the standard split-computing benchmark with clean stage boundaries. A lighter model would make full local *faster* and strengthen the result. It would also shrink the activations, though early feature maps are still wide in most CNNs, so uncompressed splits would likely still send more than the image. I haven't measured it.

**Q9. Why does split A have the most bytes but the least edge compute?**
Early layers have high spatial resolution: 56×56×256 values after layer1. Computation is cheap there for the edge (≈ 13–15 ms), but the tensor is huge. Deeper splits trade more edge compute for fewer bytes. That's the core design tradeoff.

**Q10. Is 200 samples enough?**
For medians, yes. Run-to-run variation is small compared with the gaps between configurations (37 ms vs ≥ 91 ms). For p99, no: it rests on 2 samples, so the tail cells get N = 1,000 in the rerun, and p99 counts only if the CI is within ±10 %.

**Q11. Why did full local take 46 ms in the first profile?**
It was the first thing the edge ran after start-up, so it's likely CPU frequency ramp-up or background start-up work. Full local doesn't use the network. The rerun shuffles order, repeats 3 times, and logs CPU clock and AC power [P].

**Q12. What about energy? Offloading saves battery.**
Not measured. Energy is listed as an objective that could change the tradeoff. A battery-powered edge might prefer offloading even at higher latency.

**Q13. What about multiple users / server batching?**
Out of scope: one request in flight, batch 1. Batching raises server throughput but adds queuing delay. Multiple users would add server contention and could shift the balance toward local.

**Q14. How accurate is your latency model?**
It picked the measured winner in all 4 measured cells [M, checked on P data]. It's additive, so it ignores overlap between compute and transfer and any TCP effects. That's why it's only used between measured cells and always labelled as prediction.

**Q15. What's the one thing an AI-infrastructure engineer should take away?**
A GPU on the other end isn't enough. Payload size and the server's real latency under the actual request pattern (including power state) decide where inference should run. Measure both before you offload.

**Q16. What did AI tools do in this project?**
Claude helped write the testbed and analysis code, draft the reports and slides, and analyse logs. I ran all measurements on my two laptops and reviewed every result and design choice. (This matches the AI-assistance statement in the report.)

---

## Number cheat sheet

| Fact | Value | Label |
| --- | --- | --- |
| Raw frame | 150,528 B (151 KB) uint8 | V |
| Split A / B / C / D payload | 3.21 MB / 1.61 MB / 803 KB / 402 KB | V |
| Payload vs raw frame | 21.3× / 10.7× / 5.3× / 2.7× | V |
| Full local median | 37.0–37.4 ms (46.1 ms first profile) | P |
| Server, full ResNet-50 | ≈ 36 ms total, 33.6 ms GPU (CUDA events) | P |
| Best offload | 91.4 ms (full offload, 100 Mbit/s, 40 ms RTT) | P |
| Worst | split A, 10 Mbit/s, 200 ms RTT: 2,824 ms | P |
| Network share, offloaded, 10 Mbit/s | 82–98 % | P |
| Serialization max | ≈ 2.3 ms (split A) | P |
| Physical link overhead | ≈ 3–4 ms (derived, 3.4 median) | P |
| Edge part of split D | ≈ 41 ms | P |
| Weight-bandwidth on GPU | ≈ 4.4 GB/s (~2 % of rated) | P |
| Offload flips if server < | ≈ 17 ms (16.6) at 100 Mbit/s, 5 ms RTT | M |
| Offload flips if edge > | ≈ 56 ms (≈ 1.5× slower) | M |
| Model accuracy | 4 / 4 winners | M |
| Raw frame transfer | 12 ms at 100 Mbit/s, 120 ms at 10 Mbit/s | V (arithmetic) |
| Matrix | 6 configs × 4 profiles × 200 = 4,800 requests | V |
