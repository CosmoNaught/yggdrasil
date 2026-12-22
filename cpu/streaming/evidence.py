"""Paired tests for chromosome replication, repeat enrichment and reset placement."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .analyze import md_table, plt, save
from .validation import CONDITIONS, JOBS

BLOCK = 100_000
GROUPS = ("Outside repeats", "In repeats")
COLORS = ("#496579", "#bd531d")
BINS = ((1, 16), (17, 128), (129, 1024), (1025, 2048), (2049, 4096), (4097, 8192))


def context(index, condition):
    """1-based context for a target at zero-based offset index. The input at a reset still has old logits."""
    period, phase = CONDITIONS[condition]
    return np.where(index <= phase, index, (index - phase - 1) % period + 1)


def collect(root, original=None):
    """Reduce paired losses in common blocks, never spanning an interval boundary."""
    iv = json.loads((root / "intervals.json").read_text())
    rep = np.load(root / "repeat.npy", mmap_mode="r")
    codes = np.load(root / "codes.npy", mmap_mode="r")
    files = {}
    for size, condition in JOBS:
        if original:
            if size == "medium" or condition not in ("carry", "reset"):
                continue
            mode = "stream" if condition == "carry" else "reset"
            path = original / f"hg38_{size}" / f"bits_{mode}.npy"
        else:
            path = root / f"{size}_{condition}.npy"
        files[f"{size}_{condition}"] = np.load(path, mmap_mode="r")
    blocks, curves = [], []
    for row in iv:
        chrom = row["chrom"]
        if original and chrom != "chr14":
            continue
        length = row["end"] - row["start"]
        offset = row["offset"]
        origin = row["start"] if original else offset
        for begin in range(0, length, BLOCK):
            end = min(begin + BLOCK, length)
            index = np.arange(begin, end)
            loc = slice(offset + begin, offset + end)
            valid = (index > 0) & (codes[loc] < 4)
            losses = {k: v[origin + begin : origin + end] for k, v in files.items()}
            if any(not np.isfinite(a[valid]).all() for a in losses.values()):
                raise ValueError(f"Invalid paired losses in {chrom}")
            group = rep[loc]
            sums = {"chrom": chrom}
            for i in range(2):
                sel = valid & (group == i)
                sums[f"n{i}"] = int(sel.sum())
                for k, values in losses.items():
                    sums[f"{k}{i}"] = values.sum(where=sel, dtype=float)
            blocks.append(sums)
            for condition in ("reset", "shift", "long"):
                key = f"large_{condition}"
                if key not in losses:
                    continue
                pos = context(index, condition)
                delta = losses[key].astype(float) - losses["large_carry"]
                # Isolated streams have identical state until the first internal reset.
                if not original:
                    initial = valid & (index == pos)
                    if np.any(delta[initial] != 0):
                        raise ValueError("Mismatched starting states")
                for lo, hi in BINS:
                    if hi > CONDITIONS[condition][0]:
                        break
                    mask = valid & (pos >= lo) & (pos <= hi)
                    if not original:
                        mask &= index > pos
                    for k, sel in enumerate((mask & ~group, mask & group, mask)):
                        if sel.any():
                            curves.append((chrom, condition, lo, hi, k, sel.sum(), delta.sum(where=sel)))
    return pd.DataFrame(blocks), pd.DataFrame(curves, columns=["chrom", "condition", "lo", "hi", "group", "n", "sum"])


def metrics(t):
    """All gains use identical targets. Shares weight groups by their number of bases."""
    n = t["n0"] + t["n1"]
    result = {"repeat_fraction": t["n1"] / n}
    sizes = [s for s in ("small", "medium", "large") if f"{s}_carry0" in t]
    for size in sizes:
        for mode in ("reset", "carry"):
            key = f"{size}_{mode}"
            result[key] = (t[key + "0"] + t[key + "1"]) / n
    comparisons = {"scaling": ("small_carry", "large_carry"), "carry": ("large_reset", "large_carry")}
    if "medium" in sizes:
        comparisons.update(
            small_medium=("small_carry", "medium_carry"),
            medium_large=("medium_carry", "large_carry"),
            shifted=("large_shift", "large_carry"),
            long=("large_long", "large_carry"),
        )
    for name, (a, b) in comparisons.items():
        x = t[a + "0"] - t[b + "0"]
        y = t[a + "1"] - t[b + "1"]
        result[name + "_outside"] = x / t["n0"]
        result[name + "_inside"] = y / t["n1"]
        result[name + "_all"] = (x + y) / n
        result[name + "_share"] = y / (x + y)
        result[name + "_contrast"] = result[name + "_inside"] - result[name + "_outside"]
    return result


def paired_summary(df, rng):
    """Resample whole genomic blocks jointly for both annotations and all model sizes."""
    x = df.drop(columns="chrom")
    estimates = metrics(x.sum())
    samples = []
    for _ in range(20):
        idx = rng.integers(0, len(x), (100, len(x)))
        samples.append(metrics(pd.DataFrame(x.to_numpy()[idx].sum(axis=1), columns=x.columns)))
    boot = pd.concat([pd.DataFrame(s) for s in samples], ignore_index=True)
    return pd.DataFrame({"estimate": estimates, "low": boot.quantile(0.025), "high": boot.quantile(0.975)})


def reset_summary(df, rng):
    rows = []
    for (condition, lo, hi, group), g in df.groupby(["condition", "lo", "hi", "group"]):
        count = g.n.to_numpy()
        total = g["sum"].to_numpy()
        idx = rng.integers(0, len(g), (2000, len(g)))
        low, high = np.quantile(total[idx].sum(1) / count[idx].sum(1), [0.025, 0.975])
        rows.append((condition, lo, hi, group, count.sum(), total.sum() / count.sum(), low, high))
    return pd.DataFrame(rows, columns=["condition", "lo", "hi", "group", "targets", "estimate", "low", "high"])


def draw(summary, curve, out, scope):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), layout="constrained")
    ax = axes[0]
    pairs = [("scaling", "Small → large")]
    if "medium_carry" in summary.index:
        pairs += [("small_medium", "Small → medium"), ("medium_large", "Medium → large")]
    else:
        pairs += [("carry", "Carry state\n(large)")]
    labels = ["1–16", "17–128", "129–1,024"]
    for i, (label, color, suffix) in enumerate(zip(GROUPS, COLORS, ("outside", "inside"))):
        rows = summary.loc[[name + "_" + suffix for name, _ in pairs]]
        x = np.arange(len(rows)) + (0.18 if i else -0.18)
        ax.bar(x, rows.estimate, width=0.33, color=color, label=label)
        ax.vlines(x, rows.low, rows.high, color="#222", lw=1.2)
        g = curve[(curve.condition == "reset") & (curve.group == i)].sort_values("lo")
        x = np.arange(len(g)) + (0.18 if i else -0.18)
        axes[1].bar(x, g.estimate, width=0.33, color=color)
        axes[1].vlines(x, g.low, g.high, color="#222", lw=1.2)
    ax.set_xticks(range(len(pairs)), [label.replace(" → ", " →\n") for _, label in pairs])
    ax.set_ylabel("Reduction in loss (bits/base)")
    ax.set_title("a   Paired loss differences", loc="left", weight="bold")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.set_ylim(top=max(0.01, ax.get_ylim()[1]) * 1.3)
    axes[1].set_xticks(range(3), labels)
    axes[1].set_ylabel("Reset − carried (bits/base)")
    axes[1].set_xlabel("Inputs since reset")
    axes[1].set_title("b   Reset cost for the large model", loc="left", weight="bold")
    for a in axes:
        a.axhline(0, color=".4", lw=0.6)
    fig.suptitle(scope, fontsize=10)
    save(fig, out, "fig_paired")


def analyze(root, out, original=None):
    out.mkdir(parents=True, exist_ok=True)
    blocks, curves = collect(root, original)
    rng = np.random.default_rng(14)
    selected = blocks.chrom == "chr14" if original else blocks.chrom != "chr14"
    selected_curves = curves.chrom == "chr14" if original else curves.chrom != "chr14"
    main = blocks[selected]
    summary = paired_summary(main, rng)
    summary.to_csv(out / "paired.csv", index_label="metric")
    curve = reset_summary(curves[selected_curves], rng)
    curve.to_csv(out / "context.csv", index=False)
    chrom_rows = []
    for chrom, g in blocks.groupby("chrom"):
        x = g.drop(columns="chrom").sum()
        chrom_rows.append({"chrom": chrom, "targets": int(x.n0 + x.n1), **metrics(x)})
    pd.DataFrame(chrom_rows).to_csv(out / "chromosomes.csv", index=False)
    if not original:
        omissions = []
        for chrom in sorted(main.chrom.unique()):
            x = main[main.chrom != chrom].drop(columns="chrom").sum()
            omissions.append({"omitted": chrom, **metrics(x)})
        pd.DataFrame(omissions).to_csv(out / "leave_one_out.csv", index=False)
    scope = "chr14 · uninterrupted chromosome" if original else "Replication · test intervals on 18 other chromosomes"
    draw(summary, curve, out, scope)
    count = int(main.n0.sum() + main.n1.sum())
    text = f"# {scope}\n\n{count:,} paired ACGT targets. Intervals use 2,000 paired bootstrap resamples of up to 100 kb.\n\n"
    text += "Scaling compares small minus large streaming loss. Carry compares large reset minus carried loss. "
    text += "Inside and outside refer to RepeatMasker. Share is the fraction of total net savings inside repeats. "
    text += "Contrast is the difference between the inside and outside per-base gains.\n\n"
    if not original:
        text += "All models start from zero at each merged test interval. chr14 is excluded from the pooled estimates. "
        text += "Shift moves 1,024-base reset boundaries by 512 bases. Long resets every 8,192 inputs.\n\n"
    text += md_table(summary.rename_axis("metric").reset_index(), 6) + "\n\n"
    text += "## Reset cost by available context\n\n"
    if not original:
        text += "These curves exclude the initial span before the first internal reset. The pooled means above include it.\n\n"
    text += md_table(curve[curve.group == 2].drop(columns="group"), 6) + "\n"
    (out / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path, help="run directory containing regions/")
    ap.add_argument("--original", type=Path, help="use original uninterrupted chr14 scores instead")
    a = ap.parse_args()
    analyze(a.root / "regions", a.root / ("discovery" if a.original else "replication"), a.original)
