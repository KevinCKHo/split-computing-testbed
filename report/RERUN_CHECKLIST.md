# Reruns needed for the final report

Every ⟦PENDING⟧ in `report/final_report.md` comes from one of the steps below. Do them in order:
the professor asked for the server baseline to be validated **before** anything else. Total time
is roughly 3.5–4 hours of machine time, most of it unattended (the 10 Mbit/s split cells are slow: split A alone takes about 10 minutes per repeat).

## 0. Before you start (both laptops, about 10 min)

- [ ] `git pull` on both laptops (this branch or `main` after merge), then activate the venv.
- [ ] Edge: `pip install psutil` (new dependency, for CPU clock logging). Server: same.
- [ ] Both plugged into AC power. Settings > System > Power > Power mode = **Best performance**.
- [ ] Server: NVIDIA Control Panel > Manage 3D settings > Program settings > add `python.exe`
      (the one in `.venv\Scripts`) > Power management mode = **Prefer maximum performance**,
      Preferred graphics processor = **High-performance NVIDIA processor**.
- [ ] Close browsers, OneDrive, game launchers; pause Windows Update.
- [ ] Decide the link (direct Ethernet cable preferred; otherwise the same Wi-Fi as the checkpoint)
      and use the same one for every step. Write it down: ____________

## 1. GPU baseline validation (server, about 10 min) — highest priority

```powershell
.\scripts\final_server.ps1 -Step validate
```

- [ ] It must not stop with `FAIL: ... CPU-only build` or `CUDA not available`. If it does, reinstall
      PyTorch with the CUDA index URL from the README and rerun.
- [ ] Note the printed lines: `full ResNet-50 on GPU: __ ms (CUDA events), __ ms incl. copies; on CPU: __ ms`
      and the `VERDICT`.
- [ ] Look at the `pstate_mode`, `sm_clock_p50`, `mem_clock_p50` columns for the back-to-back and
      gap phases. P8 or a few hundred MHz = power saving.
- [ ] **If the verdict is SLOW:** fix the power settings above and rerun step 1. If it only gets slow
      with idle gaps, that confirms the low-clock hypothesis in report §3.1; use
      `-KeepWarmMs 20` in step 2 and say so in the report.
- [ ] Keep the folder `results\gpu_validation\<time>\` (both runs).

Fills: report §3.3 table and interpretation, §2.1 server row, abstract.

## 2. Start the server (server, leave running)

```powershell
.\scripts\final_server.ps1 -Step serve                  # or: -Step serve -KeepWarmMs 20
```

- [ ] Start-up line shows `device=cuda (NVIDIA GeForce RTX 4060 Laptop GPU)` and `ac_online: true`.
- [ ] From the edge: `ping <server IP>` works (allow ICMP, see README). Check `server.host` in
      `configs\experiment.yaml` matches the server IP.

## 3. Full-local variation study (edge, about 15 min, server not needed)

```powershell
.\scripts\final_edge.ps1 -Step local
```

- [ ] Keep `results\local_variance\<time>\` (`summary.csv` is the report §4.4 table).
- [ ] Note the last printed lines (steady median range per thread count, first-20 vs steady).

## 4. Matrix with 3 shuffled repeats + unshaped baseline (edge, about 3 hours)

```powershell
.\scripts\final_edge.ps1 -Step matrix
```

- [ ] Finishes without errors; `results\final\raw.csv` has 3 repeats × 5 profiles × 6 configs × 220 rows.
- [ ] Spot check `raw.csv`: `server_device` = the RTX 4060, `ac_online` = True throughout.
- [ ] Do not use the laptops while it runs. Short on time? `.\scripts\final_edge.ps1 -Step matrix -Repeats 2` takes about 2 hours; say so in the report.

Fills: report §4.2, §4.3, §4.4 (repeatability), §2.4 physical-link overhead.

## 5. Tail cells with N = 1000 (edge, about 15–20 min)

```powershell
.\scripts\final_edge.ps1 -Step tail
```

- [ ] `results\final\raw_tail.csv` written.

Fills: report §4.5.

## 6. Analysis (either laptop, 1 min)

```powershell
.\scripts\final_edge.ps1 -Step analyze -ServerMs <server path ms from step 1>
```

- [ ] `results\final\` now has `summary.csv`, `winners.csv`, `repeatability.csv`, `breakeven.csv`,
      `breakeven_server_<x>ms.csv`, `baseline.csv`, `fig1`–`fig4`, and `tail\summary.csv`.

## 7. Send back

Commit and push `results/` (or zip it and upload it to the project), so the report placeholders can
be filled from the files:

```powershell
git add -f results\final results\gpu_validation results\local_variance
git commit -m "Final-report reruns"
git push
```

Then tag the commit used for the report: `git tag final-report; git push --tags` (report §7).

## What not to do

- Do not reuse the checkpoint `results\raw.csv`; the new client refuses to append to it on purpose.
- Do not fill any ⟦PENDING⟧ by estimate. If a step cannot be run, the report should say so.
- Do not change the matrix (profiles, N, splits) before step 1 passes.
