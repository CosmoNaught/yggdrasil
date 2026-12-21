"""python -m pytest chrom_streaming -q

The kernel test needs a built ygg_stream(_simde) and $YGG_RUNS/hg38_small.npz exported to build/hg38_small.bin
(./run_real.sh does both); it is skipped otherwise.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import merge_intervals, window_position, window_resets  # noqa: E402


def test_merge_and_windows():
    s, e = merge_intervals(np.array([10, 0, 5, 40]), np.array([20, 8, 12, 50]), 45)
    assert s.tolist() == [0, 40] and e.tolist() == [20, 45]
    rst = window_resets((s, e), 45, 8)
    assert np.flatnonzero(rst).tolist() == [0, 8, 16, 40]
    assert window_position((s, e), 45, 8)[[0, 7, 8, 17, 39, 41]].tolist() == [0, 7, 0, 1, 23, 1]


def kernel():
    b = next((p for p in (HERE / "ygg_stream", HERE / "ygg_stream_simde") if p.exists()), None)
    m = HERE / "build" / "hg38_small.bin"
    return (str(b), str(m)) if b and m.exists() else None


@pytest.mark.skipif(kernel() is None, reason="needs ygg_stream and build/hg38_small.bin")
def test_bits_match_kernel_score(tmp_path):
    """`ygg_stream bits` with a reset every T tokens equals the kernel's own windowed `score` (the paper's bits)."""
    binary, model = kernel()
    data = Path(os.environ.get("YGGDRASIL_DATA", HERE.parent / "data"))
    t = np.fromfile(data / "hg38" / "test.u8", np.uint8, count=20 * 1024 + 1)
    W, m = 1024, 20
    t.tofile(tmp_path / "x.u8")
    r = np.zeros(len(t), np.uint8)
    r[0:m * W:W] = 1
    r.tofile(tmp_path / "r.u8")
    t[:-1].astype(np.int32).tofile(tmp_path / "x.i32")
    t[1:].astype(np.int32).tofile(tmp_path / "y.i32")
    sc = subprocess.run([binary, "score", model, tmp_path / "x.i32", tmp_path / "y.i32", str(m), str(W)],
                        check=True, capture_output=True, text=True).stdout
    ref = float(sc.split("bpc=")[1].split()[0])
    subprocess.run([binary, "bits", model, tmp_path / "x.u8", tmp_path / "r.u8", tmp_path / "b.f32"], check=True,
                   capture_output=True)
    bits = np.fromfile(tmp_path / "b.f32", np.float32)
    assert np.isnan(bits[0]) and abs(bits[1:].astype(np.float64).mean() - ref) < 1e-5
