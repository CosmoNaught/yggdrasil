"""Chromosome interval, reset alignment and CPU kernel regression tests."""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from cpu import export
from cpu.streaming.common import Inputs, merge_intervals, window_position, window_resets
from cpu.streaming.run import kernel, timed

BINARY = Path(os.environ.get("YGG", "cpu/ygg"))


def test_merge_and_windows():
    s, e = merge_intervals([10, 0, 5, 40, 50, -20, 24], [20, 8, 12, 50, 60, -2, 24], 45)
    assert s.tolist() == [0, 40] and e.tolist() == [20, 45]
    rst = window_resets((s, e), 45, 8)
    assert np.flatnonzero(rst).tolist() == [0, 8, 16, 40]
    pos = window_position((s, e), 45, 8)
    assert pos[[0, 7, 8, 9, 16, 17, 39, 40, 41]].tolist() == [0, 7, 8, 1, 8, 1, 0, 0, 1]


def test_scored_targets(tmp_path):
    fa, bed = tmp_path / "seq.fa", tmp_path / "folds.bed"
    fa.write_text(">other\nA\n>chr14\naCgTNNAGcc\n")
    bed.write_text("chr14\t1\t4\ttest\nchr14\t3\t6\ttest\nchr14\t8\t10\ttest\n")
    d = Inputs(fa, "chr14", bed)
    assert d.codes.tolist() == [0, 1, 2, 3, 4, 4, 0, 2, 1, 1]
    assert np.flatnonzero(d.scored).tolist() == [2, 3, 9]
    assert Inputs(fa, "chr14", bed, limit=7).test_iv[0].tolist() == [1]
    bed.write_text("chr14\t0\t5\ttrain\nchr14\t5\t10\ttest\n")
    with pytest.raises(ValueError, match="held out"):
        Inputs(fa, "chr14", bed)


@pytest.mark.skipif(not BINARY.exists(), reason="build the CPU kernel first")
def test_bits_match_kernel_score(tmp_path):
    """Check every target, including N and window boundaries, against independently reset logits."""
    model = tmp_path / "model.bin"
    cfg = export.KernelConfig(64, 8, 5, 5, 2, 8, 0)
    export.write(export.random_model(cfg), np.arange(5), model)
    m, w = 4, 1024
    t = np.random.default_rng(1).integers(0, 5, m * w + 1, dtype=np.uint8)
    x, y, r, b, logits = (tmp_path / name for name in ("x", "y", "r", "b", "logits"))
    t[:-1].astype(np.int32).tofile(x)
    t[1:].astype(np.int32).tofile(y)
    ref = kernel(BINARY, "score", model, x, y, m, w)
    kernel(BINARY, "logits", model, x, m, w, logits)
    lg = np.fromfile(logits, np.float32).reshape(-1, 5).astype(np.float64)
    expected = (np.logaddexp.reduce(lg, axis=1) - lg[np.arange(len(lg)), t[1:]]) / np.log(2)
    t.tofile(x)
    window_resets(([0], [len(t)]), len(t), w).tofile(r)
    kernel(BINARY, "bits", model, x, r, b)
    bits = np.fromfile(b, np.float32)
    assert np.isnan(bits[0])
    np.testing.assert_allclose(bits[1:], expected, atol=1e-6)
    assert bits[1:].mean(dtype=float) == pytest.approx(float(ref["bpc"]), abs=1e-6)
    trace = tmp_path / "trace.csv"
    timing = timed(BINARY, model, t, tmp_path, warm=1, segment=w, trace=trace)
    times = np.genfromtxt(trace, delimiter=",", names=True)
    np.testing.assert_array_equal(times["start"], 1 + np.arange(m) * w)
    np.testing.assert_array_equal(times["end"], times["start"] + w)
    assert np.all(times["ns_per_token"] > 0)
    assert timing["seconds"] >= np.sum(times["ns_per_token"] * w) * 1e-9
    assert timing["tokens"] == m * w and timing["seconds"] > 0
    # Exercise the non-seekable input path across multiple stdio buffers.
    stream = np.tile(t, 5)
    stream.tofile(x)
    np.zeros_like(stream).tofile(r)
    kernel(BINARY, "bits", model, x, r, b)
    result = subprocess.run([BINARY, "stream", model], input=stream.tobytes(), capture_output=True, check=True)
    np.testing.assert_array_equal(np.frombuffer(result.stdout, np.float32), np.fromfile(b, np.float32))
    assert result.stderr.splitlines()[-1].startswith(f"{len(stream)},".encode())
    r.write_bytes(b"")
    with pytest.raises(subprocess.CalledProcessError):
        kernel(BINARY, "bits", model, x, r, b)


def test_missing_phylop_and_overlapping_annotations(tmp_path):
    from types import SimpleNamespace

    pytest.importorskip("matplotlib")
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    from cpu.streaming.analyze import annotation_labels, conservation

    files = SimpleNamespace(rmsk=tmp_path / "rmsk", cpg=tmp_path / "cpg")
    files.rmsk.write_text("chr14\t0\t10\tAlu\tSINE\nchr14\t100\t110\tL1\tLINE\n")
    files.cpg.write_text("chr14\t0\t10\n")
    lab, cpg = annotation_labels(files, "chr14", 2000)
    assert lab[0] == 1 and cpg[0]
    phy = np.arange(2000, dtype=float)
    phy[100:110] = np.nan  # Repeat in a missing part of a bin still excludes the bin from repeat-free analysis.
    phy[200:221] = np.nan  # Too few pairs to keep this bin.
    table, rho, rho_nr, n_nr = conservation(-phy, phy, np.ones(2000, bool), lab, np.random.default_rng(0))
    assert table.observations.sum() == 19 and n_nr == 17
    assert rho == pytest.approx(-1) and rho_nr == pytest.approx(-1)


def test_measured_vs_projected():
    pytest.importorskip("matplotlib")
    pd = pytest.importorskip("pandas")
    from cpu.streaming.analyze import wallclock

    meta = {
        "model": "hg38_small",
        "chrom": "chr14",
        "latency": {"median_us": 2},
        "full_stream": {"tokens": 1_000_000, "seconds": 3, "mean_us": 3},
        "test_stream": {"tokens": 500_000, "seconds": 2, "mean_us": 4},
    }
    table = wallclock(meta, pd.read_csv("cpu/streaming/paper_cpu_us_per_base.csv"))
    measured = table[table.kind == "measured"]
    assert measured.seconds.tolist() == [2, 3]
    assert set(measured.scope) == {"chr14", "chr14 test union"}
    gru = table[(table.model == "GRU") & (table.scope == "chr14")]
    assert gru.kind.item() == "projected" and gru.seconds.item() == pytest.approx(9.4)


def test_report_compares_matching_runs(tmp_path):
    import json

    from cpu.streaming.report import report

    meta = {
        "chrom": "chr14",
        "length": 107_043_718,
        "test_bases": 86_442_732,
        "scored_bases": 86_442_727,
        "merged_intervals": 5,
        "window": 1024,
        "cpu": "test CPU",
        "portable_build": False,
        "latency": {"median_us": 1.5},
        "test_stream": {"seconds": 124},
        "full_stream": {"seconds": 180},
    }
    for size in ("small", "large"):
        run = tmp_path / f"hg38_{size}"
        run.mkdir()
        meta["model"] = run.name
        (run / "meta.json").write_text(json.dumps(meta))
        (run / "table_bits.csv").write_text("test_bits_per_base\n1.6\n1.5\n")
        (run / "table_reset_ranges.csv").write_text("context,bits\n1–1024,0.1\n1–16,0.2\n")
        (run / "table_wallclock.csv").write_text(
            "model,scope,duration\nGRU,chr14,30 min\nHyenaDNA (streaming),chr14,10 days\nHyenaDNA (offline),chr14,15 min\n"
        )
    text = report(tmp_path)
    assert "| small | 1.500 | 124.00 | 180.00 | 1.60000 | 1.50000 |" in text
    assert "10 days" in text and "+0.2000 at 1–16" in text
    meta["window"] = 512
    (tmp_path / "hg38_large/meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="window"):
        report(tmp_path)


def test_isolated_replication(tmp_path):
    import gzip

    from cpu.streaming.validation import regions, repeat_mask, resets

    bed = tmp_path / "split.bed"
    bed.write_text("chr1 3 6 test\nchr1 6 9 train\nchr1 1 5 test\nchr1 10 12 test\nchr2 3 5 test\n")
    tokens = np.array([2, 3, 4, 0, 1, 2, 3, 1, 2, 1, 1], np.uint8)
    iv, codes = regions(bed, tokens)
    assert codes.tolist() == [0, 1, 2, 3, 4, 1, 2, 1, 1]
    assert np.flatnonzero(resets(iv, len(codes), "carry")).tolist() == [0, 5, 7]
    table = tmp_path / "repeats.gz"
    with gzip.open(table, "wt") as f:
        f.write("0\t0\t0\t0\t0\tchr1\t4\t11\t0\n")
    assert np.flatnonzero(repeat_mask(iv, len(codes), table)).tolist() == [3, 4, 5]
    tokens[0] = 0
    with pytest.raises(ValueError, match="Inconsistent"):
        regions(bed, tokens)
    one = [{"offset": 0, "start": 1, "end": 10001}]
    assert np.flatnonzero(resets(one, 10000, "shift"))[:3].tolist() == [0, 512, 1536]
    assert np.flatnonzero(resets(one, 10000, "long")).tolist() == [0, 8192]


def test_paired_recovery_and_boundaries():
    pytest.importorskip("matplotlib")
    pytest.importorskip("pandas")
    from cpu.streaming.evidence import context, metrics

    assert context(np.array([0, 512, 513, 1536, 1537]), "shift").tolist() == [0, 512, 1, 1024, 1]
    assert context(np.array([8192, 8193]), "long").tolist() == [8192, 1]
    totals = {
        "n0": 3,
        "n1": 1,
        "small_carry0": 6,
        "small_carry1": 2,
        "large_carry0": 5,
        "large_carry1": 1,
        "small_reset0": 6,
        "small_reset1": 2,
        "large_reset0": 5,
        "large_reset1": 2,
    }
    m = metrics(totals)
    assert m["scaling_outside"] == pytest.approx(1 / 3)
    assert m["scaling_inside"] == 1 and m["scaling_share"] == 0.5
    assert m["carry_share"] == 1
