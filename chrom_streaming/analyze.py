"""Turn per-base bits into the paper's tables, figures and summary.

Outputs (in --results):
  summary.md               every number below, ready to paste into the paper
  table_bits.csv           held-out bits/base, reset vs stream
  table_reset_gap.csv      reset - stream bits by bases of context since the reset
  table_annotation.csv     bits/base by annotation class with 95% CIs
  table_phylop.csv         bits/base by phyloP decile with 95% CIs
  table_wallclock.csv      time to stream this chromosome, the hg38 test split and the genome, one core
  fig_main.(png|pdf)       the 4-panel paper figure: (a) track, (b) by annotation, (c) by phyloP, (d) reset gap
  fig_track / fig_annotation / fig_reset_gap   the same panels as separate files
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import Inputs, intervals_to_mask, md_table, read_bed, window_position

CLASSES = ["Background", "SINE", "LINE", "Simple/low-complexity", "Other repeat", "CpG island"]
COLORS = ["#7f7f7f", "#E69F00", "#0072B2", "#CC79A7", "#009E73", "#D55E00"]
TEST_SPLIT_LEN = 253_886_464  # hg38 test split of the paper (Table 8, Section J), bases streamed
GENOME_LEN = 3.1e9            # hg38, approximate, N included

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})


def rep_class(c):
    if c == "SINE":
        return 1
    if c == "LINE":
        return 2
    if c in ("Simple_repeat", "Low_complexity", "Satellite"):
        return 3
    return 4


def ratio_ci(sums, counts, rng, B=2000, chunk=50):
    """Base-weighted mean with a block bootstrap over elements (chunked: real chromosomes have ~1e5 blocks)."""
    if len(sums) == 0:
        return np.nan, np.nan, np.nan
    point = sums.sum() / counts.sum()
    est = []
    for i in range(0, B, chunk):
        idx = rng.integers(0, len(sums), (min(chunk, B - i), len(sums)))
        est.append(sums[idx].sum(1) / counts[idx].sum(1))
    return point, *np.percentile(np.concatenate(est), [2.5, 97.5])


def runs(labels):
    """Start/end/label of maximal runs of equal labels."""
    change = np.flatnonzero(np.diff(labels)) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(labels)]
    return starts, ends, labels[starts]


def fmt_time(s):
    if s < 10:
        return f"{s:.1f} s"
    if s < 120:
        return f"{s:.0f} s"
    if s < 7200:
        return f"{s / 60:.1f} min"
    if s < 172800:
        return f"{s / 3600:.1f} h"
    return f"{s / 86400:.1f} days"


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}/{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def annotation_labels(a, chrom, n):
    lab = np.zeros(n, np.int8)
    rm = read_bed(a.rmsk, chrom, ["chrom", "start", "end", "name", "cls"])
    for k in (2, 1, 4, 3):  # later classes win where repeats overlap
        sub = rm[rm["cls"].map(rep_class) == k]
        lab[intervals_to_mask(sub["start"].values, sub["end"].values, n)] = k
    cpg = read_bed(a.cpg, chrom, ["chrom", "start", "end"])
    lab[intervals_to_mask(cpg["start"].values, cpg["end"].values, n)] = 5  # CpG islands painted last
    return lab


def pick_track(d, lab, phy, tw):
    """A test window that shows as many annotation classes and conserved bases as possible."""
    best, best_s = -np.inf, None
    for s0, e0 in zip(*d.test_iv):
        for w0 in range(s0, max(s0 + 1, e0 - tw), tw // 4):
            if (d.codes[w0:w0 + tw] == 4).mean() > 0.1:
                continue
            with np.errstate(invalid="ignore"):
                score = len(np.unique(lab[w0:w0 + tw])) + np.nan_to_num(np.nanmean(phy[w0:w0 + tw] > 2))
            if score > best:
                best, best_s = score, w0
    return best_s


# ---------------------------------------------------------------- panels
def panel_track(axs, d, bs, lab, phy, w0, tw, title):
    x = np.arange(w0, w0 + tw) / 1e3
    seg = bs[w0:w0 + tw]
    sm = pd.Series(seg).rolling(50, center=True, min_periods=10).mean()
    axs[0].plot(x, seg, color="0.85", lw=0.3, rasterized=True)
    axs[0].plot(x, sm, color="k", lw=0.8)
    axs[0].axhline(2, color="0.5", ls=":", lw=0.6)
    axs[0].set_ylabel("surprisal\n(bits/base)")
    axs[0].set_ylim(0, max(4, np.nanpercentile(seg, 99.5)))
    axs[0].set_title(title, fontsize=8, loc="left")
    s, e, l = runs(lab[w0:w0 + tw])
    for s0, e0, k in zip(s, e, l):
        if k > 0:
            axs[1].axvspan(x[s0], x[e0 - 1], color=COLORS[k], lw=0)
    axs[1].set_yticks([])
    axs[1].set_ylabel("annot.", rotation=0, ha="right", va="center")
    axs[2].fill_between(x, 0, pd.Series(phy[w0:w0 + tw]).rolling(25, center=True, min_periods=5).mean(),
                        color="#56B4E9", lw=0)
    axs[2].set_ylabel("phyloP")
    axs[2].set_xlabel(f"{d.chrom} position (kb)")
    present = [k for k in range(1, 6) if (lab[w0:w0 + tw] == k).any()]
    return [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in present], [CLASSES[k] for k in present]


def panel_annotation(ax, ta, overall, tag=""):
    yy = np.arange(len(ta))
    ax.errorbar(ta["bits"], yy, xerr=[ta["bits"] - ta["ci_lo"], ta["ci_hi"] - ta["bits"]], fmt="none", ecolor="k",
                elinewidth=0.8, capsize=2)
    ax.scatter(ta["bits"], yy, c=[COLORS[CLASSES.index(c)] for c in ta["cls"]], zorder=3, s=22)
    ax.set_yticks(yy, ta["cls"])
    ax.invert_yaxis()
    ax.axvline(overall, color="0.5", ls=":", lw=0.8)
    ax.set_xlabel("held-out bits/base (95% CI)")
    ax.set_title(f"{tag}by annotation", loc="left", fontsize=8)


def panel_phylop(ax, tp, rho_all, rho_nr, tag=""):
    ax.errorbar(tp["decile"], tp["bits"], yerr=[tp["bits"] - tp["ci_lo"], tp["ci_hi"] - tp["bits"]], fmt="o-",
                color="k", ms=3, lw=0.8, capsize=2)
    ax.set_xlabel("phyloP decile (100 bp bins)")
    ax.set_ylabel("bits/base (95% CI)")
    ax.set_title(f"{tag}by conservation (ρ = {rho_all:.2f}; {rho_nr:.2f} without repeats)", loc="left", fontsize=8)


def panel_gap(ax, gap, W, tag=""):
    pp = np.arange(1, W)
    ax.plot(pp, gap[1:], color="k", lw=0.8)
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("context since reset (bases)")
    ax.set_ylabel("bits lost by resetting\n(reset − stream)")
    ax.set_title(f"{tag}cost of dropping the state", loc="left", fontsize=8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--chrom", required=True)
    ap.add_argument("--folds", help="omit for a held-out species (all bases are test)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--rmsk", required=True)
    ap.add_argument("--cpg", required=True)
    ap.add_argument("--phylop", required=True, help="per-base .npy")
    ap.add_argument("--results", default="results")
    ap.add_argument("--baselines", default=os.path.join(os.path.dirname(__file__), "paper_cpu_us_per_base.csv"))
    ap.add_argument("--track-width", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out, rng = a.results, np.random.default_rng(a.seed)

    d = Inputs(a.fasta, a.chrom, a.folds, a.limit)
    n, codes = d.n, d.codes
    bs = np.load(f"{out}/bits_stream.npy")
    br = np.load(f"{out}/bits_reset.npy")
    phy = np.load(a.phylop).astype(np.float32)[:n]
    meta = json.load(open(f"{out}/meta.json"))
    timing = json.load(open(f"{out}/timing.json")) if os.path.exists(f"{out}/timing.json") else None
    assert len(bs) == len(br) == len(phy) == n, "array lengths must match the chromosome"
    ok = d.test & (codes < 4) & np.isfinite(bs) & np.isfinite(br)
    W = meta["window"]

    # 1. Held-out bits: reset (paper protocol) vs carried state.
    tb = pd.DataFrame({"protocol": [f"reset every {W} bases (paper)", "state carried (stream)"],
                       "test_bits_per_base": [br[ok].mean(), bs[ok].mean()],
                       "test_bases": [int(ok.sum())] * 2})
    tb.to_csv(f"{out}/table_bits.csv", index=False)

    # 2. Where the reset costs bits: by bases of context since the reset (0 = the reset token, scored before it).
    p = window_position(d.test_iv, n, W)[ok]
    diff = (br - bs)[ok].astype(np.float64)
    cnt = np.bincount(p, minlength=W)[:W]
    gap = np.bincount(p, weights=diff, minlength=W)[:W] / np.maximum(cnt, 1)
    pd.DataFrame({"context": np.arange(W), "gap_bits": gap, "bases": cnt}).to_csv(
        f"{out}/table_reset_gap.csv", index=False)
    # Horizon: upper edge of the last log-spaced context bin whose mean reset cost exceeds 0.001 bits/base.
    edges = np.unique(np.round(np.logspace(0, np.log10(W), 40)).astype(int))
    hb = [(e1, (gap[e0:e1] * cnt[e0:e1]).sum() / max(cnt[e0:e1].sum(), 1)) for e0, e1 in zip(edges[:-1], edges[1:])]
    horizon = max([e1 for e1, g in hb if g > 0.001], default=1)

    # 3. Bits by annotation class, in ≤1 kb blocks of one class inside the test set.
    lab = annotation_labels(a, d.chrom, n)
    s, e, l = runs(np.where(ok, lab, -1))
    cs = np.r_[0.0, np.cumsum(np.where(ok, bs, 0.0).astype(np.float64))]  # float64: 1e8 terms
    rows = []
    for k in range(6):
        sel = l == k
        if not sel.any():
            continue
        s_k, e_k = s[sel], e[sel]
        nblk = (e_k - s_k + 999) // 1000
        b0 = np.repeat(s_k, nblk) + 1000 * (np.arange(nblk.sum()) - np.repeat(np.cumsum(nblk) - nblk, nblk))
        b1 = np.minimum(b0 + 1000, np.repeat(e_k, nblk))
        sums, cnts = cs[b1] - cs[b0], (b1 - b0).astype(float)
        pt, lo, hi = ratio_ci(sums, cnts, rng)
        rows.append(dict(cls=CLASSES[k], bits=pt, ci_lo=lo, ci_hi=hi, bases=int(cnts.sum()), blocks=len(sums)))
    ta = pd.DataFrame(rows)
    ta.to_csv(f"{out}/table_annotation.csv", index=False)

    # 4. Conservation: 100 bp bins inside the test set.
    okp = ok & np.isfinite(phy)
    bin_id = np.arange(n) // 100
    nb = bin_id[-1] + 1
    c = np.bincount(bin_id[okp], minlength=nb)
    mb = np.bincount(bin_id[okp], weights=bs[okp], minlength=nb)
    mp = np.bincount(bin_id[okp], weights=phy[okp], minlength=nb)
    rep = np.bincount(bin_id[okp], weights=(lab[okp].astype(int) % 5 > 0).astype(float), minlength=nb)
    keep = c >= 80
    bins = pd.DataFrame({"bits": mb[keep] / c[keep], "phylop": mp[keep] / c[keep], "rep_frac": rep[keep] / c[keep]})
    rho_all = bins[["bits", "phylop"]].corr(method="spearman").iloc[0, 1]
    nr = bins[bins["rep_frac"] == 0]
    rho_nr = nr[["bits", "phylop"]].corr(method="spearman").iloc[0, 1] if len(nr) > 20 else np.nan
    bins["decile"] = pd.qcut(bins["phylop"], 10, labels=False, duplicates="drop")
    rows = []
    for dcl, g in bins.groupby("decile"):
        v = g["bits"].values
        pt, lo, hi = ratio_ci(v, np.ones_like(v), rng)
        rows.append(dict(decile=int(dcl) + 1, phylop_mean=g["phylop"].mean(), bits=pt, ci_lo=lo, ci_hi=hi,
                         bins=len(v)))
    tp = pd.DataFrame(rows)
    tp.to_csv(f"{out}/table_phylop.csv", index=False)

    # 5. Wall clock on one core. Measured rows first; baselines are extrapolated from their per-step latency.
    base = pd.read_csv(a.baselines).assign(kind="extrapolated")
    extra = []
    if timing:
        extra.append({"model": f"{timing['model']} (this machine)", "us_per_base": timing["us_per_base"],
                      "source": "timing.json" + (", SIMDe build: not a paper timing" if timing.get(
                          "portable_build") else ""), "kind": "extrapolated"})
    base = pd.concat([pd.DataFrame(extra), base], ignore_index=True)
    cols = [(f"{d.chrom} ({n / 1e6:.1f} Mb)", n), ("hg38 test split (253.9 Mb)", TEST_SPLIT_LEN),
            ("genome (~3.1 Gb)", GENOME_LEN)]
    for col, L in cols:
        base[col] = [fmt_time(u * 1e-6 * L) for u in base["us_per_base"]]
    ks = meta.get("kernel_stream")
    if ks:  # the measured end-to-end pass over this chromosome
        row = {"model": f"{meta['model']} (measured, whole {d.chrom})", "us_per_base": ks["us_per_token"],
               "source": "meta.json kernel_stream", "kind": "measured", cols[0][0]: fmt_time(ks["seconds"])}
        for col, L in cols[1:]:
            row[col] = fmt_time(ks["us_per_token"] * 1e-6 * L)
        base = pd.concat([pd.DataFrame([row]), base], ignore_index=True)
    base.to_csv(f"{out}/table_wallclock.csv", index=False)

    # ---------------- Figures ----------------
    tw = min(a.track_width, max(1000, int((d.test_iv[1] - d.test_iv[0]).max()) - 1))
    w0 = pick_track(d, lab, phy, tw)
    title = f"{meta['model']}: per-base surprisal, state carried (held-out {d.chrom})"

    fig, ax = plt.subplots(3, 1, figsize=(7.2, 3.6), sharex=True, gridspec_kw={"height_ratios": [3, 0.8, 1.4]})
    h, lb = panel_track(ax, d, bs, lab, phy, w0, tw, title)
    ax[1].legend(h, lb, ncol=1, fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, out, "fig_track")

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.2, 1]})
    panel_annotation(ax[0], ta, bs[ok].mean(), "a  ")
    panel_phylop(ax[1], tp, rho_all, rho_nr, "b  ")
    fig.tight_layout()
    save(fig, out, "fig_annotation")

    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    panel_gap(ax, gap, W)
    save(fig, out, "fig_reset_gap")

    fig = plt.figure(figsize=(7.2, 6.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1], hspace=0.45)
    top = gs[0].subgridspec(3, 1, height_ratios=[3, 0.8, 1.4], hspace=0.1)
    tax = [fig.add_subplot(top[i]) for i in range(3)]
    for t in tax[:2]:
        t.sharex(tax[2])
        t.tick_params(labelbottom=False)
    h, lb = panel_track(tax, d, bs, lab, phy, w0, tw, "a  " + title)
    tax[1].legend(h, lb, ncol=1, fontsize=6.5, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    tax[0].set_title("a  " + title, fontsize=8, loc="left", pad=14)
    bot = gs[1].subgridspec(1, 3, width_ratios=[1.15, 1, 1], wspace=0.55)
    panel_annotation(fig.add_subplot(bot[0]), ta, bs[ok].mean(), "b  ")
    panel_phylop(fig.add_subplot(bot[1]), tp, rho_all, rho_nr, "c  ")
    panel_gap(fig.add_subplot(bot[2]), gap, W, "d  ")
    fig.axes[-2].set_title(f"c  by conservation\n(ρ = {rho_all:.2f}; {rho_nr:.2f} w/o repeats)", loc="left",
                           fontsize=8)
    save(fig, out, "fig_main")

    # ---------------- Summary ----------------
    held = "held-out species (every base is test)" if meta.get("held_out_species") else "held-out test intervals"
    with open(f"{out}/summary.md", "w") as f:
        f.write(f"# Whole-chromosome streaming: {d.chrom} ({meta['model']})\n\n")
        f.write(f"- Length {n:,} bases ({meta['non_n']:,} non-N); bits scored on {held}: {int(ok.sum()):,} bases "
                f"in {len(d.test_iv[0]):,} merged intervals\n")
        f.write(f"- Full-chromosome stream pass: {fmt_time(meta['stream_wall_seconds'])} wall clock")
        if ks:
            f.write(f" ({ks['seconds']:.1f} s in the kernel, {ks['us_per_token']:.2f} µs/base end to end)")
        f.write("\n")
        if timing:
            f.write(f"- Per-step latency (Section J protocol): {timing['us_per_base']:.2f} µs/base\n")
        if meta.get("portable_build") or (timing or {}).get("portable_build"):
            f.write("- **SIMDe build: the bits are the paper kernel's, the times are not paper timings.**\n")
        f.write("\n## Held-out bits\n\n" + md_table(tb, 4) + "\n\n")
        f.write(f"Carrying the state saves {tb.test_bits_per_base[0] - tb.test_bits_per_base[1]:.4f} bits/base. "
                f"Mean reset cost: {gap[1:17].mean():.4f} bits/base with 1-16 bases of context, "
                f"{gap[17:129].mean():.4f} with 17-128, {gap[129:].mean():.4f} with 129-{W - 1}. The last "
                f"log-spaced context bin costing over 0.001 bits/base ends at {horizon} bases (context horizon).\n\n")
        f.write("## Bits by annotation (block bootstrap over ≤1 kb blocks)\n\n" + md_table(ta) + "\n\n")
        f.write("## Bits by conservation\n\n")
        f.write(f"Spearman ρ(bits, phyloP) over 100 bp bins: {rho_all:.3f} (all bins), {rho_nr:.3f} (bins with no "
                f"repeat bases, n = {len(nr):,})\n\n" + md_table(tp) + "\n\n")
        f.write("## Time to stream on one CPU core\n\nMeasured rows ran here; the others are per-step latency × "
                "length (Table 8, Section L).\n\n" + md_table(base, 1) + "\n")
    print(open(f"{out}/summary.md").read())


if __name__ == "__main__":
    main()
