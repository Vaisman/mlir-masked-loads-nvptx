#!/bin/bash
# Lowers kernel/matmul.mlir to an outlined gpu.module (kernel/kernel_only.mlir).
# Usage: lower.sh <mlir-opt> > lowered.mlir
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
"$1" "$HERE/../kernel/matmul.mlir" -pass-pipeline='builtin.module(
  transform-interpreter,test-transform-dialect-erase-schedule,
  builtin.module(
    func.func(lower-vector-mask,lower-vector-multi-reduction),
    convert-vector-to-scf{full-unroll=true},canonicalize,cse,
    gpu-launch-sink-index-computations,gpu-kernel-outlining,canonicalize,cse))'
