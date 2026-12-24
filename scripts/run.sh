#!/bin/bash
# SASS, timing (A-B-B-A pairs) and Nsight Compute for the PTX files in ptx/.
# Needs ptxas, cuobjdump, nvcc and ncu. Locks the SM clock if passwordless sudo is available.
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd); cd "$HERE"; export PATH=/usr/local/cuda/bin:$PATH
OUT="$HERE/results-$(date -u +%Y%m%dT%H%M%SZ)"; mkdir -p "$OUT"/{sass,ncu}
VARIANTS="none splat memref both use-vector-alignment"
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv | tee "$OUT/gpu.csv"
ARCH=sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')
for v in $VARIANTS; do
  ptxas -arch="$ARCH" -O3 "ptx/$v.ptx" -o "$OUT/sass/$v.cubin" && cuobjdump -sass "$OUT/sass/$v.cubin" > "$OUT/sass/$v.sass"
  s="$OUT/sass/$v.sass"
  printf "%-22s LDG=%-4s LDG.128=%-4s STG=%-4s STG.128=%-4s\n" "$v" "$(grep -c 'LDG\.E' "$s")" "$(grep -c 'LDG\.E\.128' "$s")" \
    "$(grep -c 'STG\.E' "$s")" "$(grep -c 'STG\.E\.128' "$s")" | tee -a "$OUT/sass/summary.txt"
done
nvcc -O2 -o "$OUT/bench" scripts/bench.cpp -lcuda || exit 1
CLK=$(nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader,nounits | head -1 | tr -d ' ')
sudo -n nvidia-smi -lgc "$CLK,$CLK" || echo "clocks not locked"
echo "CSV,variant,file,run,M,reps,median_ms,min_ms,mean_ms,stddev_ms,correct,maxrel,pair,repeat" > "$OUT/timing.csv"
pair() {
  for rep in 1 2 3; do for M in 4096 4097 4099 4100; do
    "$OUT/bench" "ptx/$2.ptx" "ptx/$3.ptx" "$M" 50 > "$OUT/last.txt" || echo "FAIL $1 M=$M"
    grep '^CSV,' "$OUT/last.txt" | sed "s/\$/,$1,$rep/" >> "$OUT/timing.csv"
  done; done
}
pair none_vs_splat none splat
pair none_vs_memref none memref
pair memref_vs_both memref both
pair none_vs_both none both
pair both_vs_va both use-vector-alignment
for v in none splat memref both; do
  ncu --kernel-name matmul_kernel --launch-count 1 --section SpeedOfLight --section InstructionStats \
    --section MemoryWorkloadAnalysis --section SourceCounters "$OUT/bench" "ptx/$v.ptx" "ptx/$v.ptx" 4096 2 > "$OUT/ncu/$v.txt" 2>&1
done
sudo -n nvidia-smi -rgc
echo "done: $OUT"
