"""Turn per-base bits into the paper's tables, figures and summary.

Outputs (in --results):
  summary.md               timing, accuracy, annotation and conservation results
  table_bits.csv           held-out bits/base, reset vs stream
  table_reset_gap.csv      reset - stream bits by bases of context since the reset
  table_reset_ranges.csv   paired reset costs over context ranges with 95% CIs
  table_annotation.csv     bits/base by annotation class with 95% CIs
  table_phylop.csv         bits/base by phyloP decile with 95% CIs
  table_wallclock.csv      time to stream this chromosome, the hg38 test split and the genome, one core
  fig_main.(png|pdf)       the 4-panel paper figure: (a) track, (b) by annotation, (c) by phyloP, (d) reset gap
  fig_track / fig_annotation / fig_reset_gap   the same panels as separate files
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import Inputs, intervals_to_mask, window_position

CLASSES = ["Background", "SINE", "LINE", "Simple/low-complexity", "Other repeat", "CpG island"]
COLORS = ["#7f7f7f", "#E69F00", "#0072B2", "#CC79A7", "#009E73", "#D55E00"]
TEST_SPLIT_LEN = 253_885_440  # hg38 test split of the paper (Table 8, Section J), bases streamed
GENOME_LEN = 3.1e9  # hg38, approximate, N included

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})


def read_bed(path, chrom, names):
    df = pd.read_csv(path, sep="\t", header=None, comment="#")
    df = df.iloc[:, : len(names)]
    df.columns = names
    return df[df["chrom"] == chrom].reset_index(drop=True)


def md_table(df, digits=3):
    """DataFrame -> GitHub markdown, floats to `digits` places (no tabulate dependency)."""

    def cell(v):
        return (
            f"{v:.{digits}f}"
            if isinstance(v, (float, np.floating))
            else f"{v:,}"
            if isinstance(v, (int, np.integer))
            else str(v)
        )

    rows = [[cell(v) for v in r] for r in df.itertuples(index=False)]
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    return "\n".join([head, sep] + ["| " + " | ".join(r) + " |" for r in rows])


def rep_class(c):
    if c == "SINE":
        return 1
    if c == "LINE":
        return 2
    if c in ("Simple_repeat", "Low_complexity"):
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
    if s < 1:
        return f"{s * 1000:.1f} ms"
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
    classes = rm["cls"].map(rep_class)
    for k in (2, 1, 4, 3):  # later classes win where repeats overlap
        sub = rm[classes == k]
        lab[intervals_to_mask(sub["start"].values, sub["end"].values, n)] = k
    cpg = read_bed(a.cpg, chrom, ["chrom", "start", "end"])
    return lab, intervals_to_mask(cpg["start"].values, cpg["end"].values, n)


def pick_track(d, lab, cpg, phy, tw):
    """A test window that shows as many annotation classes and conserved bases as possible."""
    best, best_s = -np.inf, None
    for s0, e0 in zip(*d.test_iv):
        for w0 in range(s0 + 1, e0 - tw + 1, max(1, tw // 4)):
            if (d.codes[w0 : w0 + tw] == 4).mean() > 0.1:
                continue
            region = slice(w0, w0 + tw)
            score = len(np.unique(lab[region])) + int(cpg[region].any()) + np.mean(phy[region] > 2)
            if score > best:
                best, best_s = score, w0
    if best_s is None:
        raise ValueError("No test window with at least 90% ACGT")
    return best_s


# ---------------------------------------------------------------- panels
def panel_track(axs, d, bs, lab, cpg, phy, w0, tw, title):
    x = np.arange(w0, w0 + tw) / 1e3
    seg = bs[w0 : w0 + tw]
    sm = pd.Series(seg).rolling(50, center=True, min_periods=10).mean()
    axs[0].plot(x, seg, color="0.85", lw=0.3, rasterized=True)
    axs[0].plot(x, sm, color="k", lw=0.8)
    axs[0].axhline(2, color="0.5", ls=":", lw=0.6)
    axs[0].set_ylabel("surprisal\n(bits/base)")
    axs[0].set_ylim(0, max(4, np.nanpercentile(seg, 99.5)))
    axs[0].set_title(title, fontsize=8, loc="left")
    s, e, labels = runs(lab[w0 : w0 + tw])
    for s0, e0, k in zip(s, e, labels):
        if k > 0:
            axs[1].axvspan(x[s0], (w0 + e0) / 1e3, 0.54, 1, color=COLORS[k], lw=0)
    for start, end, island in zip(*runs(cpg[w0 : w0 + tw])):
        if island:
            axs[1].axvspan(x[start], (w0 + end) / 1e3, 0, 0.46, color=COLORS[5], lw=0)
    axs[1].set_ylim(0, 1)
    axs[1].set_yticks([0.23, 0.77], ["CpG", "Repeats"])
    axs[1].set_xlim(x[0], (w0 + tw) / 1e3)
    axs[2].fill_between(
        x, 0, pd.Series(phy[w0 : w0 + tw]).rolling(25, center=True, min_periods=5).mean(), color="#56B4E9", lw=0
    )
    axs[2].set_ylabel("phyloP")
    axs[2].set_xlabel(f"{d.chrom} position (kb)")
    present = [k for k in range(1, 5) if (lab[w0 : w0 + tw] == k).any()]
    if cpg[w0 : w0 + tw].any():
        present.append(5)
    return [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in present], [CLASSES[k] for k in present]


def panel_annotation(ax, ta, overall, tag=""):
    yy = np.arange(len(ta))
    ax.scatter(ta["bits"], yy, c=[COLORS[CLASSES.index(c)] for c in ta["cls"]], zorder=3, s=22)
    ax.hlines(yy, ta["ci_lo"], ta["ci_hi"], color="k", lw=0.8, zorder=4)
    for end in ("ci_lo", "ci_hi"):
        ax.vlines(ta[end], yy - 0.05, yy + 0.05, color="k", lw=0.65, zorder=4)
    ax.set_yticks(yy, ta["cls"])
    ax.invert_yaxis()
    ax.axvline(overall, color="0.5", ls=":", lw=0.8)
    ax.set_xlabel("held-out bits/base (95% CI)")
    ax.set_title(f"{tag}by annotation", loc="left", fontsize=8)


def panel_phylop(ax, tp, tag=""):
    ax.vlines(tp["decile"], tp["ci_lo"], tp["ci_hi"], color="k", lw=0.8)
    for end in ("ci_lo", "ci_hi"):
        ax.hlines(tp[end], tp["decile"] - 0.12, tp["decile"] + 0.12, color="k", lw=0.65)
    ax.plot(tp["decile"], tp["bits"], "o-", color="k", ms=2.2, lw=0.8)
    ax.set_xticks([1, 3, 5, 7, 10])
    ax.set_xlabel("phyloP decile (100 bp bins)")
    ax.set_ylabel("bits/base (95% CI)")
    ax.set_title(f"{tag}by conservation", loc="left", fontsize=8)


def panel_gap(ax, gap, W, tag=""):
    pp = np.arange(1, W + 1)
    ax.plot(pp, gap[1:], color="k", lw=0.8)
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set_xscale("log", base=2)
    ticks = [v for v in (1, 4, 16, 128, 1024) if v <= W]
    ax.set_xticks(ticks, labels=[str(v) for v in ticks])
    ax.set_xlabel("context since reset (bases)")
    ax.set_ylabel("reset − stream (bits/base)")
    ax.set_title(f"{tag}cost of dropping the state", loc="left", fontsize=8)


def block_stats(values, selected, rng, block_size=10_000):
    """Bootstrap contiguous 10 kb genomic blocks, keeping the observation-weighted mean."""
    starts = np.arange(0, len(values), block_size)
    counts = np.add.reduceat(selected, starts, dtype=np.int64)
    sums = np.add.reduceat(np.where(selected, values, 0), starts, dtype=float)
    keep = counts > 0
    mean, lo, hi = ratio_ci(sums[keep], counts[keep], rng)
    return {"bits": mean, "ci_lo": lo, "ci_hi": hi, "observations": int(counts.sum()), "blocks": int(keep.sum())}


def conservation(bits, phy, ok, lab, rng):
    """Pair means on the same bases. Reject any repeat overlap when computing repeat-free ρ."""
    starts = np.arange(0, len(bits), 100)
    covered = ok & np.isfinite(phy)
    counts = np.add.reduceat(covered, starts, dtype=int)
    keep = counts >= 80
    if not keep.any():
        raise ValueError("No 100 bp bins have 80 or more scored bases with phyloP")

    def average(values):
        sums = np.add.reduceat(np.where(covered, values, 0), starts, dtype=float)
        return np.divide(sums, counts, out=np.full_like(sums, np.nan), where=keep)

    mb, mp = average(bits), average(phy)
    nr = keep & (np.maximum.reduceat(lab, starts) == 0)
    rho_all = pd.Series(mb[keep]).corr(pd.Series(mp[keep]), method="spearman")
    rho_nr = pd.Series(mb[nr]).corr(pd.Series(mp[nr]), method="spearman") if nr.sum() >= 2 else np.nan
    deciles = pd.qcut(mp, 10, labels=False, duplicates="drop")
    if not np.isfinite(deciles).any():
        raise ValueError("Conservation deciles require varying phyloP means")
    rows = []
    for index in np.unique(deciles[keep]):
        sel = deciles == index
        rows.append(
            dict(decile=int(index) + 1, phylop_mean=mp[sel].mean(), **block_stats(mb, sel, rng, block_size=100))
        )
    return pd.DataFrame(rows), rho_all, rho_nr, int(nr.sum())


def wallclock(meta, reference):
    """One row per duration so no projection can be mistaken for a measured pass."""
    size = meta["model"].removeprefix("hg38_")
    rows = []
    scopes = [(f"{meta['chrom']} test union", "test_stream"), (meta["chrom"], "full_stream")]
    for scope, key in scopes:
        run = meta[key]
        rows.append(
            {
                "model": meta["model"],
                "scope": scope,
                "bases": run["tokens"],
                "us_per_base": run["mean_us"],
                "seconds": run["seconds"],
                "kind": "measured",
                "source": "ygg time",
            }
        )
    rates = [(meta["model"], meta["latency"]["median_us"], "local median")]
    rates.extend((r.model, r.us_per_base, r.source) for r in reference.itertuples() if r.size == size)
    for i, (name, us, source) in enumerate(rates):
        lengths = [("hg38 test", TEST_SPLIT_LEN), ("genome (~3.1 Gb)", int(GENOME_LEN))]
        if i:
            lengths = [(scope, meta[key]["tokens"]) for scope, key in scopes] + lengths
        for scope, length in lengths:
            rows.append(
                {
                    "model": name,
                    "scope": scope,
                    "bases": length,
                    "us_per_base": us,
                    "seconds": us * 1e-6 * length,
                    "kind": "projected",
                    "source": source,
                }
            )
    result = pd.DataFrame(rows)
    result["duration"] = result["seconds"].map(fmt_time)
    return result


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
    ap.add_argument("--baselines", default=Path(__file__).with_name("paper_cpu_us_per_base.csv"))
    ap.add_argument("--track-width", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out, rng = a.results, np.random.default_rng(a.seed)

    d = Inputs(a.fasta, a.chrom, a.folds, a.limit)
    n = d.n
    bs = np.load(f"{out}/bits_stream.npy")
    br = np.load(f"{out}/bits_reset.npy")
    phy = np.load(a.phylop, mmap_mode="r")[:n]
    meta = json.loads((Path(out) / "meta.json").read_text())
    ok = d.scored
    if (
        meta["chrom"] != d.chrom
        or meta["length"] != n
        or meta["scored_bases"] != ok.sum()
        or any(x.shape != (n,) for x in (bs, br, phy))
    ):
        raise ValueError("Inputs differ from the scored chromosome")
    if not np.isfinite(bs[ok]).all() or not np.isfinite(br[ok]).all():
        raise ValueError("Non-finite surprisal at a scored target")
    W = meta["window"]
    stream_mean = bs[ok].mean(dtype=float)
    tb = pd.DataFrame(
        {
            "protocol": [f"reset every {W} bases", "state carried"],
            "test_bits_per_base": [br[ok].mean(dtype=float), stream_mean],
            "test_bases": [int(ok.sum())] * 2,
        }
    )
    tb.to_csv(f"{out}/table_bits.csv", index=False)

    pos = window_position(d.test_iv, n, W)
    diff = br.astype(float) - bs
    cnt = np.bincount(pos[ok], minlength=W + 1)
    sums = np.bincount(pos[ok], weights=diff[ok], minlength=W + 1)
    gap = np.divide(sums, cnt, out=np.full_like(sums, np.nan), where=cnt > 0)
    pd.DataFrame({"context": np.arange(1, W + 1), "gap_bits": gap[1:], "bases": cnt[1:]}).to_csv(
        f"{out}/table_reset_gap.csv", index=False
    )
    rows = []
    for lo, hi in [(1, W), (1, 16), (17, 128), (129, W)]:
        if lo <= W:
            sel = ok & (pos >= lo) & (pos <= hi)
            rows.append(dict(context=f"{lo}–{min(hi, W)}", **block_stats(diff, sel, rng)))
    ranges = pd.DataFrame(rows)
    ranges.to_csv(f"{out}/table_reset_ranges.csv", index=False)
    del diff, pos, br

    lab, cpg = annotation_labels(a, d.chrom, n)
    rows = []
    for k, cls in enumerate(CLASSES):
        # Repeat and CpG tracks can overlap. Background is outside both tracks.
        sel = ok & (cpg if k == 5 else (lab == k))
        if k == 0:
            sel &= ~cpg
        if sel.any():
            rows.append(dict(cls=cls, **block_stats(bs, sel, rng)))
    ta = pd.DataFrame(rows)
    ta.to_csv(f"{out}/table_annotation.csv", index=False)

    tp, rho_all, rho_nr, n_nr = conservation(bs, phy, ok, lab, rng)
    tp.to_csv(f"{out}/table_phylop.csv", index=False)
    base = wallclock(meta, pd.read_csv(a.baselines))
    base.to_csv(f"{out}/table_wallclock.csv", index=False)

    tw = min(a.track_width, int((d.test_iv[1] - d.test_iv[0]).max()) - 1)
    if tw <= 0:
        ap.error("Track width must be positive")
    w0 = pick_track(d, lab, cpg, phy, tw)
    title = f"Yggdrasil {meta['model'].removeprefix('hg38_')} · per-base surprisal with state carried over {d.chrom}"

    fig, ax = plt.subplots(3, 1, figsize=(7.2, 3.6), sharex=True, gridspec_kw={"height_ratios": [3, 0.8, 1.4]})
    h, lb = panel_track(ax, d, bs, lab, cpg, phy, w0, tw, title)
    ax[1].legend(h, lb, ncol=1, fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, out, "fig_track")

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.2, 1]})
    panel_annotation(ax[0], ta, stream_mean, "a  ")
    panel_phylop(ax[1], tp, "b  ")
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
    h, lb = panel_track(tax, d, bs, lab, cpg, phy, w0, tw, "a  " + title)
    tax[1].legend(h, lb, ncol=1, fontsize=6.5, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    tax[0].set_title("a  " + title, fontsize=8, loc="left", pad=14)
    bot = gs[1].subgridspec(1, 3, width_ratios=[1.15, 1, 1], wspace=0.65)
    panel_annotation(fig.add_subplot(bot[0]), ta, stream_mean, "b  ")
    panel_phylop(fig.add_subplot(bot[1]), tp, "c  ")
    panel_gap(fig.add_subplot(bot[2]), gap, W, "d  ")
    save(fig, out, "fig_main")

    summary = Path(out) / "summary.md"
    with summary.open("w") as f:
        f.write(f"# Whole-chromosome streaming on {d.chrom} ({meta['model']})\n\n")
        f.write(f"One thread on {meta['cpu']}, core {meta['core']}. ")
        if meta["portable_build"]:
            f.write("Portable SIMDe build. Exclude timings from hardware comparisons. ")
        f.write(
            f"The uninterrupted pass took {fmt_time(meta['full_stream']['seconds'])} for {n:,} inputs "
            f"including {n - meta['non_n']:,} ambiguous bases. The concatenated test intervals took "
            f"{fmt_time(meta['test_stream']['seconds'])} for {meta['test_bases']:,} inputs. "
            f"Section J median latency was {meta['latency']['median_us']:.3f} µs/base. "
            f"Separately, scoring the full stream including temporary files and output took "
            f"{fmt_time(meta['stream']['wall_seconds'])}.\n\n"
        )
        f.write("## Held-out ACGT targets\n\n" + md_table(tb, 5) + "\n\n")
        f.write(
            "Reset minus carried bits per base by available context. Positive values favour carrying state. "
            "Intervals are 95% percentile bootstrap estimates over 10 kb genomic blocks.\n\n"
            + md_table(ranges, 5)
            + "\n\n"
        )
        f.write(
            f"## Annotation and conservation\n\nThe track shows {d.chrom} [{w0:,}, {w0 + tw:,}) in zero-based "
            "coordinates. CpG islands can also contain repeats.\n\n" + md_table(ta) + "\n\n"
        )
        f.write(
            f"Spearman ρ between mean bits and phyloP was {rho_all:.3f} over eligible 100 bp bins "
            f"and {rho_nr:.3f} over the {n_nr:,} bins without repeats.\n\n" + md_table(tp) + "\n\n"
        )
        f.write(
            "## Single-core wall clock\n\nOnly the two chromosome passes marked measured ran here. "
            "All other durations use latency times input length. Offline HyenaDNA scores entire windows.\n\n"
            + md_table(base, 3)
            + "\n"
        )
    print(summary.read_text())


if __name__ == "__main__":
    main()
