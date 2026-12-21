#!/usr/bin/env bash
# Whole-chromosome streaming with the timed 8-bit Yggdrasil kernel, after ./prep_real.sh <chrom>.
#   ./run_real.sh [chrom=chr14] [checkpoint=../results/hg38_large.npz]
#
# Builds the kernel (AVX-512 VNNI if the host has it, else the portable SIMDe build: same bits, no paper timings),
# exports the checkpoint to the int8 table-mode file once, then streams, times and analyses into results_<chrom>_<id>/.
# For the paper's times run on the paper's node type (Xeon Gold 6426Y), whole node reserved.
set -euo pipefail
cd "$(dirname "$0")"
CHR=${1:-chr14}
CKPT=${2:-../results/hg38_large.npz}
ID=$(basename "$CKPT" .npz)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
[ -s "real/$CHR.fa" ] || { echo "run ./prep_real.sh $CHR first" >&2; exit 1; }

if grep -q avx512_vnni /proc/cpuinfo; then make -s ygg_stream; BIN=./ygg_stream
else echo "no AVX-512 VNNI: portable build, bits only (times are not paper timings)"; make -s ygg_stream_simde
     BIN=./ygg_stream_simde; fi

MODEL=build/$ID.bin
[ -s "$MODEL" ] || (cd .. && python cpu/export.py --npz "$(realpath "chrom_streaming/$CKPT" 2>/dev/null || realpath "$CKPT")" \
                      --out "chrom_streaming/$MODEL" > /dev/null)

OUT=results_${CHR}_$ID
ARGS="--fasta real/$CHR.fa --chrom $CHR --folds real/folds.bed --model-bin $MODEL --binary $BIN"
taskset -c 0 python score_stream.py $ARGS --out "$OUT"
python time_step.py $ARGS --core 0 --out "$OUT"
python analyze.py --fasta "real/$CHR.fa" --chrom "$CHR" --folds real/folds.bed --rmsk "real/rmsk.$CHR.bed" \
                  --cpg "real/cpg.$CHR.bed" --phylop "real/phylop.$CHR.npy" --results "$OUT"
