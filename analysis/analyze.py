"""Deliverables 1-3 from a run: stats table, payload profile, stage breakdown, crossover map.

    python analysis/analyze.py --raw results/raw.csv --outdir results/ [--label "two-laptop testbed"]

Inputs : one or more raw CSVs from splitbench.client (glob allowed), profile names like bw10_d20
         = 10 Mbit/s uplink, 20 ms ONE-WAY delay applied in each direction -> 40 ms emulated RTT
         (the physical link's own RTT comes on top; measure it with the unshaped baseline).
Outputs: summary.csv            n, payload, median of each stage, p95/p99 end-to-end
         winners.csv            fastest configuration per measured profile (by median)
         next_measurements.csv  bandwidth/RTT points on the modelled crossover boundary: measure these next
         fig1_payload.png       Deliverable 1: bytes on the wire per configuration
         fig2_crossover.png     Deliverable 2: fastest strategy over 1-100 Mbit/s x 5-150 ms RTT,
                                modelled from measured medians, with measured winners overlaid
         fig3_stages.png        Deliverable 3: where the time goes (median stage breakdown)
         fig4_tail.png          Deliverable 3: median vs p99 end-to-end per configuration
         repeatability.csv      per-repeat medians and their spread (runs with --repeats)
         breakeven.csv          MODEL-PREDICTED break-even bandwidth / server time per configuration
         baseline.csv           unshaped physical-link cells (profile "none"), if measured
Model used for the map (check it against the measured cells in winners.csv):
    T(config) = edge + serialize + server + RTT + phys + bytes * 8 / bandwidth   (full local: edge only)
    phys = physical-link overhead per request: median residual (network - emulated RTT - shaped transfer)
           of the shaped cells. (The unshaped "none" cells include the payload's transfer over the physical
           link, so they are fitted separately: intercept + bytes / throughput, printed and in baseline.csv.)
Everything in fig2, next_measurements.csv and breakeven.csv is model output; only the dots in fig2,
summary.csv, winners.csv (measured_* columns) and repeatability.csv are measurements.
"""
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Fixed categorical order (colour follows the entity, never its rank).
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
CONFIG_ORDER = ["full_local", "full_offload", "split_A_early", "split_B_mid", "split_C_late", "split_D_layer4"]
STAGES = [("edge_compute_ms", "Edge compute"), ("serialize_ms", "Serialize"),
          ("network_ms", "Network (RTT + transfer)"), ("server_total_ms", "Server")]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"


def color_of(cfg: str) -> str:
    return PALETTE[CONFIG_ORDER.index(cfg)] if cfg in CONFIG_ORDER else PALETTE[-1]


def style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def parse_profile(name: str) -> tuple[float, float]:
    """'bw10_d20' -> (10 Mbit/s, 40 ms emulated RTT). d = ONE-WAY delay, paid each way."""
    m = re.match(r"bw([\d.]+)_d([\d.]+)", name)
    return (float(m.group(1)), 2 * float(m.group(2))) if m else (np.nan, np.nan)


def p99_ci(x: pd.Series, reps: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 % bootstrap interval for the p99. With N = 200 the p99 rests on the top 2 samples,
    so treat it as indicative unless the interval is narrow."""
    v = x.to_numpy()
    rng = np.random.default_rng(seed)
    q = np.quantile(rng.choice(v, size=(reps, len(v)), replace=True), 0.99, axis=1)
    return float(np.quantile(q, 0.025)), float(np.quantile(q, 0.975))


def load_raw(files: list[str]) -> pd.DataFrame:
    """Read raw CSVs from any client version; older files get rep 0 and run_id from the file name."""
    parts = []
    for f in files:
        d = pd.read_csv(f)
        if "rep" not in d:
            d["rep"] = 0
        if "run_id" not in d:
            d["run_id"] = Path(f).stem
        d["run_id"] = d.run_id.fillna(Path(f).stem).astype(str)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df.warmup == 0]
    agg = df.groupby(["config", "profile"]).agg(
        n=("e2e_ms", "size"), payload_bytes=("payload_bytes", "median"),
        **{f"{s}_p50": (s, "median") for s, _ in STAGES},
        e2e_ms_p50=("e2e_ms", "median"),
        e2e_ms_p95=("e2e_ms", lambda s: s.quantile(0.95)),
        e2e_ms_p99=("e2e_ms", lambda s: s.quantile(0.99))).reset_index()
    ci = df.groupby(["config", "profile"]).e2e_ms.apply(p99_ci)
    agg["e2e_ms_p99_ci_lo"] = [ci.loc[(c, p)][0] for c, p in zip(agg.config, agg.profile)]
    agg["e2e_ms_p99_ci_hi"] = [ci.loc[(c, p)][1] for c, p in zip(agg.config, agg.profile)]
    agg[["rate_mbit", "rtt_ms"]] = agg.profile.apply(lambda p: pd.Series(parse_profile(p)))
    agg["one_way_delay_ms"] = agg.rtt_ms / 2
    # a p99 is only quoted as a finding when it rests on >= 10 tail samples and its CI is tight
    agg["p99_reliable"] = (agg.n >= 1000) & ((agg.e2e_ms_p99_ci_hi - agg.e2e_ms_p99_ci_lo) <= 0.10 * agg.e2e_ms_p99)
    agg["order"] = agg.config.map(lambda c: CONFIG_ORDER.index(c) if c in CONFIG_ORDER else 99)
    return agg.sort_values(["rate_mbit", "rtt_ms", "order"]).drop(columns="order")


PHYS_MS = 0.0  # physical-link overhead per request, set in main() from the data


def physical_overhead(s: pd.DataFrame) -> tuple[float, str]:
    """Fixed per-request overhead of the physical link, as the model needs it: the median residual
    (network - emulated RTT - shaped transfer) of the shaped cells.

    The unshaped "none" cells are NOT used for this term: their network time also contains the
    payload's own transfer over the physical link, so their median across configurations mostly
    measures the middle payload size (split C, 803 KB), not a per-request overhead. They are
    summarized separately by baseline_link()."""
    sh = s[(s.payload_bytes > 0) & s.rate_mbit.notna()]
    if len(sh):
        resid = sh.network_ms_p50 - sh.rtt_ms - sh.payload_bytes * 8 / (sh.rate_mbit * 1e6) * 1e3
        return float(resid.median()), "median residual of shaped cells (network - RTT - shaped transfer)"
    base = s[(s.profile == "none") & (s.payload_bytes > 0)]
    if len(base) >= 2:
        return baseline_link(s)[0], "intercept of unshaped cells (network time vs payload bytes)"
    return 0.0, "none available"


def baseline_link(s: pd.DataFrame) -> tuple[float, float]:
    """Unshaped cells: least-squares fit network_ms = intercept + bytes / throughput.
    Returns (intercept ms, effective throughput Mbit/s); NaNs if fewer than two cells."""
    base = s[(s.profile == "none") & (s.payload_bytes > 0)]
    if len(base) < 2:
        return float("nan"), float("nan")
    slope, icpt = np.polyfit(base.payload_bytes, base.network_ms_p50, 1)  # ms per byte
    return float(icpt), float(8 / (slope * 1e3))


def model_latency(per: pd.Series, bw: np.ndarray, rtt: np.ndarray) -> np.ndarray:
    if per.payload_bytes == 0:
        return np.full(np.broadcast(bw, rtt).shape, per.edge)
    return per.edge + per.ser + per.srv + rtt + PHYS_MS + per.payload_bytes * 8 / (bw * 1e6) * 1e3


def component_table(s: pd.DataFrame, speedup: float = 1.0) -> pd.DataFrame:
    shaped = s[s.rate_mbit.notna()]
    per = shaped.groupby("config").agg(edge=("edge_compute_ms_p50", "median"), ser=("serialize_ms_p50", "median"),
                                       srv=("server_total_ms_p50", "median"), payload_bytes=("payload_bytes", "median"))
    per["srv"] = per.srv / speedup
    return per


def breakeven(s: pd.DataFrame, rtts=(5, 10, 20, 40), bws=(10, 50, 100, 1000), speedup: float = 1.0) -> pd.DataFrame:
    """MODEL-PREDICTED conditions under which each offloading configuration would beat full local:
    the minimum bandwidth at each RTT, and the maximum server time at each bandwidth (RTT 5 ms)."""
    per = component_table(s, speedup)
    if "full_local" not in per.index:
        return pd.DataFrame()
    local = per.loc["full_local", "edge"]
    rows = []
    for c, r in per.iterrows():
        if r.payload_bytes == 0:
            continue
        fixed = r.edge + r.ser + r.srv + PHYS_MS
        row = {"config": c, "source": "model", "edge_ms": round(r.edge, 2), "server_ms": round(r.srv, 2),
               "payload_bytes": int(r.payload_bytes), "full_local_ms": round(local, 2), "phys_ms": round(PHYS_MS, 2)}
        for rtt in rtts:
            slack = local - fixed - rtt
            row[f"min_bw_mbit_at_rtt{rtt}"] = round(r.payload_bytes * 8 / (slack * 1e3), 1) if slack > 0 else np.inf
        for bw in bws:
            row[f"max_server_ms_at_{bw}mbit_rtt5"] = round(local - (r.edge + r.ser + PHYS_MS + 5 + r.payload_bytes * 8 / (bw * 1e3)), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def repeatability(df: pd.DataFrame) -> pd.DataFrame:
    """Median end-to-end per (run, repeat) cell, then the spread of those medians across repeats."""
    d = df[df.warmup == 0]
    per = d.groupby(["config", "profile", "run_id", "rep"]).e2e_ms.median().rename("e2e_ms_p50").reset_index()
    agg = per.groupby(["config", "profile"]).e2e_ms_p50.agg(
        n_repeats="size", rep_median_min="min", rep_median_max="max", rep_median_mean="mean",
        rep_median_std="std").reset_index()
    agg["rep_cv"] = agg.rep_median_std / agg.rep_median_mean
    return agg


def fig_payload(s: pd.DataFrame, out: Path, label: str) -> None:
    p = s[s.payload_bytes > 0].groupby("config").payload_bytes.median()
    p = p.reindex([c for c in CONFIG_ORDER if c in p.index])
    raw = p.get("full_offload", np.nan)
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    y = np.arange(len(p))[::-1]
    ax.barh(y, p.values / 1e3, height=0.6, color=[PALETTE[1] if c == "full_offload" else PALETTE[0] for c in p.index])
    for yi, (c, b) in zip(y, p.items()):
        ax.text(b / 1e3 + p.max() / 1e3 * 0.015, yi, f"{b/1e3:,.0f} KB  ({b/raw:.1f}x raw)" if c != "full_offload" else f"{b/1e3:,.0f} KB  raw uint8 frame",
                va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [c.replace("_", " ") for c in p.index])
    ax.set_xlim(0, p.max() / 1e3 * 1.4)
    ax.set_xlabel("Bytes sent per request (KB)", color=INK)
    style(ax)
    ax.set_title(f"Every lossless split sends more than the raw frame\n{label}", loc="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(out / "fig1_payload.png", dpi=200); plt.close(fig)


def fig_crossover(s: pd.DataFrame, out: Path, label: str, speedup: float = 1.0,
                  fname: str = "fig2_crossover.png") -> pd.DataFrame:
    per = component_table(s, speedup)
    s = s[s.rate_mbit.notna()]
    names = [c for c in CONFIG_ORDER if c in per.index] + [c for c in per.index if c not in CONFIG_ORDER]
    bws, rtts = np.logspace(0, 2, 200), np.linspace(5, 150, 200)
    B, R = np.meshgrid(bws, rtts)
    T = np.stack([model_latency(per.loc[n], B, R) for n in names])
    win = np.argmin(T, axis=0)
    present = sorted(set(win.ravel()))
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap([color_of(n) for n in names])
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.pcolormesh(bws, rtts, win, cmap=cmap, vmin=-0.5, vmax=len(names) - 0.5, shading="auto", alpha=0.35, linewidth=0)
    ax.contour(bws, rtts, win, levels=np.arange(len(names)) + 0.5, colors=INK, linewidths=0.8)
    # measured cells (only meaningful when the model uses the measured server time)
    meas = s.loc[s.groupby("profile").e2e_ms_p50.idxmin()] if speedup == 1 else s.iloc[0:0]
    for _, r in meas.iterrows():
        ax.scatter(r.rate_mbit, r.rtt_ms, s=90, color=color_of(r.config), edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(f"measured: {r.config.replace('_', ' ')}\n{r.e2e_ms_p50:.0f} ms", (r.rate_mbit, r.rtt_ms),
                    textcoords="offset points", xytext=(8, 6), fontsize=8, color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color_of(names[i]), alpha=0.6) for i in present]
    ax.legend(handles, [names[i].replace("_", " ") for i in present], title="Fastest (model-predicted)",
              loc="upper right", fontsize=8, title_fontsize=8, frameon=False)
    ax.set_xscale("log"); ax.set_xlabel("Uplink bandwidth (Mbit/s, log scale)", color=INK)
    ax.set_ylabel("Emulated round-trip time (ms) = 2 x one-way delay", color=INK); style(ax); ax.grid(False)
    ax.set_title(f"Fastest strategy by bandwidth and RTT: regions = additive model, dots = measured\n{label}",
                 loc="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(out / fname, dpi=200); plt.close(fig)
    # where to measure next: grid points on the modelled boundary between winners
    if speedup == 1:
        edge_mask = np.zeros_like(win, dtype=bool)
        edge_mask[:, 1:] |= win[:, 1:] != win[:, :-1]
        edge_mask[1:, :] |= win[1:, :] != win[:-1, :]
        ii, jj = np.nonzero(edge_mask)
        pts = pd.DataFrame({"rate_mbit": bws[jj].round(1), "rtt_ms": rtts[ii].round(0),
                            "winner_left_or_below": [names[win[i, max(j - 1, 0)]] for i, j in zip(ii, jj)],
                            "winner_here": [names[win[i, j]] for i, j in zip(ii, jj)]})
        if len(pts):
            pts = pts.iloc[np.linspace(0, len(pts) - 1, min(12, len(pts))).astype(int)]
        pts["one_way_delay_ms"] = pts.rtt_ms / 2
        pts.to_csv(out / "next_measurements.csv", index=False)
    # model check on measured cells
    chk = []
    for prof, g in s.groupby("profile"):
        bw, rtt = parse_profile(prof)
        pred = {n: float(model_latency(per.loc[n], np.array(bw), np.array(rtt))) for n in names}
        best = g.loc[g.e2e_ms_p50.idxmin()]
        chk.append({"profile": prof, "measured_winner": best.config, "measured_ms": round(best.e2e_ms_p50, 1),
                    "model_winner": min(pred, key=pred.get), "model_ms": round(min(pred.values()), 1)})
    return pd.DataFrame(chk)


def fig_stages(s: pd.DataFrame, out: Path, label: str) -> None:
    s = s[s.rate_mbit.notna()]
    profs = s.drop_duplicates("profile").sort_values(["rate_mbit", "rtt_ms"]).profile.tolist()
    fig, axes = plt.subplots(len(profs), 1, figsize=(7.5, 1.9 * len(profs) + 0.8), sharex=False)
    axes = np.atleast_1d(axes)
    for ax, prof in zip(axes, profs):
        g = s[s.profile == prof].set_index("config")
        g = g.reindex([c for c in CONFIG_ORDER if c in g.index])
        y = np.arange(len(g))[::-1]
        left = np.zeros(len(g))
        for i, (col, name) in enumerate(STAGES):
            v = g[f"{col}_p50"].clip(lower=0).values
            ax.barh(y, v, left=left, height=0.62, color=PALETTE[i], label=name, edgecolor="white", linewidth=1)
            left += v
        for yi, tot in zip(y, g.e2e_ms_p50.values):
            ax.text(tot + g.e2e_ms_p50.max() * 0.015, yi, f"{tot:,.0f} ms", va="center", fontsize=8, color=INK)
        ax.set_yticks(y, [c.replace("_", " ") for c in g.index], fontsize=8)
        bw, rtt = parse_profile(prof)
        ax.set_title(f"{bw:g} Mbit/s, {rtt / 2:g} ms one-way delay each way = {rtt:g} ms emulated RTT", loc="left", fontsize=9, color=INK)
        ax.set_xlim(0, g.e2e_ms_p50.max() * 1.15); style(ax)
    axes[-1].set_xlabel("Median latency per request (ms; each panel has its own scale)", color=INK)
    axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1.12), ncol=4, fontsize=8, frameon=False)
    fig.suptitle(f"Where the time goes\n{label}", x=0.02, ha="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(out / "fig3_stages.png", dpi=200); plt.close(fig)


def fig_tail(s: pd.DataFrame, out: Path, label: str) -> None:
    s = s[s.rate_mbit.notna()]
    profs = s.drop_duplicates("profile").sort_values(["rate_mbit", "rtt_ms"]).profile.tolist()
    cfgs = [c for c in CONFIG_ORDER if c in s.config.unique()]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    w = 0.8 / len(cfgs)
    for i, c in enumerate(cfgs):
        g = s[s.config == c].set_index("profile").reindex(profs)
        x = np.arange(len(profs)) + (i - (len(cfgs) - 1) / 2) * w
        ax.vlines(x, g.e2e_ms_p50, g.e2e_ms_p99, color=color_of(c), linewidth=2)
        ax.scatter(x, g.e2e_ms_p50, color=color_of(c), s=22, zorder=3, label=c.replace("_", " "))
        ax.scatter(x, g.e2e_ms_p99, color=color_of(c), s=22, marker="_", zorder=3)
    ax.set_xticks(range(len(profs)), [f"{parse_profile(p)[0]:g} Mbit/s\n{parse_profile(p)[1]:g} ms RTT" for p in profs], fontsize=8)
    ax.set_yscale("log"); ax.set_ylabel("End-to-end latency (ms, log)\ndot = median, tick = p99", color=INK)
    style(ax); ax.grid(axis="y", color=GRID); ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.22))
    ax.set_title(f"Median to p99 spread per configuration\n{label}", loc="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(out / "fig4_tail.png", dpi=200); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="+", default=["results/raw.csv"])
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--label", default="two-laptop testbed")
    ap.add_argument("--server-ms", type=float, default=0,
                    help="what-if: draw the map as if full-model server time were this many ms (other parts scaled "
                         "in proportion), e.g. the GPU-validated value from validate_gpu.py; writes fig2c_*.png")
    ap.add_argument("--server-speedup", type=float, default=0,
                    help="what-if: also draw the map with server time divided by this factor "
                         "(e.g. a GPU estimate when the run used a CPU server); writes fig2b_*.png")
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    files = [f for pat in a.raw for f in sorted(glob.glob(pat))]
    global PHYS_MS
    raw = load_raw(files)
    s = summarize(raw)
    s.round(3).to_csv(out / "summary.csv", index=False)
    PHYS_MS, phys_src = physical_overhead(s)
    print(f"physical-link overhead used in the model: {PHYS_MS:.2f} ms ({phys_src})")
    if (s.profile == "none").any():
        s[s.profile == "none"].round(3).to_csv(out / "baseline.csv", index=False)
        icpt, thr = baseline_link(s)
        print(f"unshaped physical link: network = {icpt:.2f} ms + bytes at {thr:.0f} Mbit/s (fit over the none cells)")
    rp = repeatability(raw)
    rp.round(3).to_csv(out / "repeatability.csv", index=False)
    breakeven(s).to_csv(out / "breakeven.csv", index=False)
    fig_payload(s, out, a.label)
    chk = fig_crossover(s, out, a.label)
    chk.to_csv(out / "winners.csv", index=False)
    if a.server_speedup:
        fig_crossover(s, out, f"WHAT-IF: server time / {a.server_speedup:g} (assumed GPU speedup, not measured)\n{a.label}",
                      a.server_speedup, f"fig2b_crossover_server_x{a.server_speedup:g}.png")
    if a.server_ms:
        full = component_table(s).loc["full_offload", "srv"]
        fig_crossover(s, out, f"WHAT-IF: full-model server time {a.server_ms:g} ms (measured run: {full:.1f} ms)\n{a.label}",
                      full / a.server_ms, f"fig2c_crossover_server_{a.server_ms:g}ms.png")
        breakeven(s, speedup=full / a.server_ms).to_csv(out / f"breakeven_server_{a.server_ms:g}ms.csv", index=False)
    fig_stages(s, out, a.label)
    fig_tail(s, out, a.label)
    cols = ["config", "profile", "n", "payload_bytes", "edge_compute_ms_p50", "network_ms_p50", "e2e_ms_p50", "e2e_ms_p99"]
    print(s[cols].round(1).to_string(index=False)); print(); print(chk.to_string(index=False))
    if rp.n_repeats.max() > 1:
        print("\nrepeatability (spread of per-repeat medians):"); print(rp.round(2).to_string(index=False))
    print("\nMODEL-PREDICTED break-even (not measured):"); print(breakeven(s).to_string(index=False))


if __name__ == "__main__":
    main()
