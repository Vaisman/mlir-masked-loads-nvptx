#!/bin/bash
# Lowers kernel/kernel_only.mlir to PTX.
# Usage: build.sh <mlir-opt> <mlir-translate> <opt> <llc> <out.ptx> [convert-vector-to-llvm options]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
MLIR_OPT=$1; TRANSLATE=$2; OPT=$3; LLC=$4; OUT=$5; VOPT=${6:-}
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
"$MLIR_OPT" "$HERE/../kernel/kernel_only.mlir" -pass-pipeline="builtin.module(gpu.module(expand-strided-metadata,lower-affine,convert-scf-to-cf,convert-vector-to-llvm$VOPT,convert-gpu-to-nvvm{use-bare-ptr-memref-call-conv=true},convert-ub-to-llvm,reconcile-unrealized-casts))" > "$TMP/wrapped.mlir"
python3 "$HERE/unwrap_gpu_module.py" < "$TMP/wrapped.mlir" > "$TMP/kernel.mlir"
"$TRANSLATE" --mlir-to-llvmir "$TMP/kernel.mlir" > "$TMP/kernel.ll"
"$OPT" -O3 -S "$TMP/kernel.ll" -o "$TMP/kernel.O3.ll"
"$LLC" -O3 -mcpu=sm_80 "$TMP/kernel.O3.ll" -o "$OUT"
