---
title: "Speech script: Network-Aware Split Computing for Edge AI"
subtitle: "EE289 final presentation · 7-minute talk + 2-minute Q&A · Chih-Kuan Ho"
---

**How to use this.** About 800 words for 10 slides. At a calm 130 words a minute that's about 6.5 minutes, which leaves room for pauses and slide changes inside 7 minutes. Each slide has a target time. **Bold** marks words to stress, and *[pause]* marks a beat. Every number comes from the checkpoint run of 21 Nov, and the script labels them the same way the slides do: validated, preliminary, or model prediction.

Running clock at the end of each slide: 0:15 · 1:00 · 1:30 · 2:15 · 3:05 · 3:40 · 4:20 · 5:10 · 5:55 · 6:30 (+ spare). Slide 3 has three clicks.

---

## Slide 1. Title (0:00 – 0:15, ~15 s)

Hi, I'm Chih-Kuan. My project measures **split computing**: running part of a neural network on an edge device and the rest on a GPU server. For a given link, should the device run the model itself, send the image, or send **something in between**?

## Slide 2. Why it matters (0:15 – 1:00, ~45 s)

Why does this matter for AI infrastructure? Edge AI has **tight latency budgets**: tens of milliseconds per frame. **Where you put the GPU is a cost decision**: in every device, or shared servers. And once you offload, **the network becomes part of inference latency**.

Split computing promises the best of both: deeper layers shrink the data, so a good cut sends **fewer bytes than the image** and still uses the server GPU. *[pause]* My question tests that: for which bandwidths and round-trip times does sending an activation beat running locally or sending the raw frame, and which split point is best?

## Slide 3. The twist, animated (1:00 – 1:30, ~30 s)

*[click]* Here's the twist, as a race over the same 100 megabit link. Full offload sends the image: **151 kilobytes**, there in about 12 milliseconds.

*[click]* Split computing says: run the first layers, the data shrinks, send that. But the layer1 activation is **3.2 megabytes**, 21 times the image, so it crawls.

*[click]* **Cutting the network made the payload bigger, not smaller.** In my first run, the edge was fastest running everything itself. The rest of the talk is how I measured that, and when it would change.

## Slide 4. System (1:30 – 2:15, ~45 s)

The testbed is **two Windows laptops**: a CPU-only Intel edge on Wi-Fi, and an **RTX 4060** server on a wired link.

The workload is **ResNet-50** at 224 by 224, batch size one. Six ways to run it: **full local**; **full offload** of the raw 8-bit frame; and **four split points**, one after each ResNet stage, sending the activation as 32-bit floats, uncompressed. A unit test checks the two halves reproduce the full model exactly.

## Slide 5. Method (2:15 – 3:05, ~55 s)

The method has three parts.

**Measure.** Six configurations under four profiles: 10 or 100 megabits, 40 or 200 millisecond round trip. 200 requests per cell after warm-up, medians, every stage timed. Network time is the remainder, so no clock sync is needed.

**Emulate.** Windows has no netem, so I shape the link **in the application**: fixed delay each way plus a token-bucket rate cap. That covers compute versus transfer, but there are **no router queues, no congestion control, no loss**, so I make **no packet-level claims**.

**Model.** An additive model built from measured stage times predicts **between** measured cells.

Every result from here carries a label: **validated**, **preliminary**, or **model prediction**.

## Slide 6. Finding 1: payload, validated (3:05 – 3:40, ~40 s)

Finding one makes the twist exact, and it's **validated**: tensor shape times four bytes, no timing involved. The raw frame is **151 kilobytes**. Activations are 32-bit floats: **3.2 megabytes** after layer 1, still **402 kilobytes** after layer 4.

Every split sends **2.7 to 21 times more** than the image, and spends edge compute too. *[pause]* Without compression, **no split can beat sending the raw frame**, which is why the literature compresses at the cut.

## Slide 7. Finding 2: measured latency, preliminary (3:40 – 4:20, ~45 s)

Finding two is **preliminary**: one run, and the server baseline is still being validated.

Medians of 200 requests. **Full local, in green, was fastest in all four profiles**, 37 to 46 milliseconds. The best offload was **91 milliseconds**: raw frame, 100 megabits, 40 millisecond round trip. Splits rank D, C, B, A, **exactly by payload size**, and at 10 megabits, **82 to 98 percent** of offloaded latency is network.

## Slide 8. When would it flip? Model prediction (4:20 – 5:10, ~55 s)

Full local winning is a **valid result**; the useful part is **when it would change**. These are **model predictions**, and the model picked the right winner in all four measured cells.

Best case in my range: 100 megabits, 5 millisecond round trip. Full local: **37**. Offload spends **36** on the server before the network counts, about 57 total. Split D needs **41** of edge compute alone, about 80.

So it flips if **the server gets under about 17 milliseconds**, or **the edge is about one and a half times slower**, like a phone or ARM board. Splits need **compressed activations**, outside this study.

## Slide 9. Tradeoffs and limitations (5:10 – 5:55, ~50 s)

The biggest limitation is the **server baseline**: 36 milliseconds on an RTX 4060 is far too slow. The logs show it **did** run on CUDA, but stage time tracks **weight size**, about 4.4 gigabytes per second, which points to a **low-power GPU state** between sparse requests. The validation rerun is pending, hence "preliminary".

The shaper is **idealized**, so no claims about congestion. There's Wi-Fi and warm-up **noise**, and p99 from 200 samples is only indicative; the rerun uses 1,000.

The **design tradeoff**: a deeper cut sends fewer bytes but costs edge compute, and with 32-bit floats it never gets below the image. **The lever is payload size, not cut position.**

## Slide 10. Conclusion (5:55 – 6:30, ~35 s)

To conclude. **Validated:** no uncompressed split beats sending the raw frame. **Preliminary:** full local was fastest in every measured cell; validated reruns go in the final report. **Model prediction:** offload pays only with a server under about 17 milliseconds or a 1.5 times slower edge.

The takeaway: **a GPU on the other end isn't enough.** Payload size and the server's real latency under the actual request pattern decide where inference runs. *[pause]* Thank you, happy to take questions.

---

### If you're running long

- Slide 4: drop the unit-test sentence (saves 5 s).
- Slide 9: drop the noise sentence (saves 8 s).

### If you're running short

- Slide 8: add "RTT counts one for one, so every millisecond of round trip has to come back from server time or transfer time."
