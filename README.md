# Two small fixes, 4.8x on one kernel: masked loads from MLIR to SASS

A masked `linalg.matmul` kernel, compiled with upstream MLIR and run on an H100, read and wrote memory one float at a time.
Every row it touched was contiguous, 32-byte aligned, and either fully enabled or fully masked off, so 128-bit accesses
were possible all along. The compiler lost that information in two places:

- LLVM did not recognize that a row mask is uniform.
- MLIR dropped the alignment.

Either fix alone helps much less than both:

| | median time | speed-up |
|---|---|---|
| neither fix | 0.668 ms | 1.00x |
| uniform mask ([#245362](https://github.com/llvm/llvm-project/pull/245362)) | 0.612 ms | 1.09x |
| alignment ([#245537](https://github.com/llvm/llvm-project/pull/245537)) | 0.519 ms | 1.29x |
| **both** | **0.140 ms** | **4.79x** |

Both fixes are in LLVM main.

## The kernel

The kernel ([`matmul.mlir`](kernel/matmul.mlir)) computes `C += A * B` in f32 with K = 512, N = 256 and a dynamic M.
Each thread owns a 4x8 tile of C. At the bottom of C a tile can have fewer than 4 rows, so the Linalg vectorizer masks by
rows:

```mlir
%mask = vector.create_mask %rows, %c8 : vector<4x8xi1>
```

The 2-D accesses are then unrolled into rows. Each row gets its own mask, which is all true or all false.

## The mask

In LLVM IR, a masked row looks like this:

```llvm
%m = select i1 %c, <8 x i1> splat (i1 true), <8 x i1> zeroinitializer
%v = call <8 x float> @llvm.masked.load.v8f32.p0(ptr align 4 %p, <8 x i1> %m, <8 x float> poison)
```

NVPTX has no masked load for a variable mask, so `ScalarizeMaskedMemIntrin` expands it. If the mask is a splat, the pass
emits one branch around an ordinary vector load ([#104537](https://github.com/llvm/llvm-project/pull/104537)). To find out,
it calls `isSplatValue`, which also required the *condition* of a `select` to be a splat vector. Here the condition is a
scalar, so the answer was no, and each element got its own branch and its own load (PTX, comments removed):

```
        @%p6 bra        $L__BB0_4;
        ld.global.b32   %r623, [%rd21+-2048];
$L__BB0_4:
        @%p6 bra        $L__BB0_6;
        ld.global.b32   %r624, [%rd21+-2044];
$L__BB0_6:
        ...
```

A scalar condition picks one whole operand, so it is enough that both operands are splats. That is the fix in #245362.
It takes the kernel from 74 branches to 11 in PTX. The loads stay scalar, because with `align 4` the backend has to split
the vector load anyway.

## The alignment

The kernel does state its alignment:

```mlir
%Aa = memref.assume_alignment %A, 32 : memref<4100x512xf32>
```

`expand-strided-metadata` looked through this op when it expanded the subviews, and used `%A` directly. The result of
`assume_alignment` was then unused, and since the op is pure, it was deleted. The IR was still correct, only the alignment
was gone.

With #245537 the pass keeps using the result. The assumption reaches LLVM as `llvm.assume`, and `opt -O3` raises the masked
loads and stores from `align 4` to `align 32`. On its own, this gives wide accesses in PTX only for the rows that need no
mask: the reads of B, and the first row of each tile, which is always enabled.

## Together

| | PTX loads | PTX branches | SASS loads | SASS stores |
|---|---|---|---|---|
| neither fix | 128 scalar | 74 | 128 (none 128-bit) | 32 (none 128-bit) |
| uniform mask | 128 scalar | 11 | 128 (none 128-bit) | 32 (none 128-bit) |
| alignment | 48 scalar, 20 x 4 | 74 | 68 (38 are 128-bit) | 26 (2 are 128-bit) |
| **both** | **32 x 4** | **11** | **32 (all 128-bit)** | **8 (all 128-bit)** |

With one fix, LLVM still accesses masked rows one float at a time. It emits two 128-bit accesses per row only when it knows
both that the row mask is uniform and that the row is aligned. The PTX then has the same instructions as with
`convert-vector-to-llvm{use-vector-alignment=true}`, which assumes the alignment of the vector type and is not safe in
general.

SASS has more wide loads than PTX in the "alignment" row because `ptxas` merges the scalar loads of C. It does not do this
for the masked rows of A or for the masked stores.

Nsight Compute (M = 4096) reports 74-82% L2 throughput for all four variants and less than 3% DRAM throughput, so L2 traffic
is the likely limit. Its theoretical count of L2 sectors for global accesses drops from 254M to 140M with the alignment fix, and to
64M with both. The mask fix alone does not change it.

## What this does not show

- This is not a fast matmul. I mapped the threads by hand and used neither shared memory nor tensor cores. The kernel is
  limited by memory accesses, which makes their width matter more than it would in a compute-bound kernel.
- The mask fix alone is not always a win. `ptxas` already turns the per-element branches around loads into predicated loads.
  In this kernel the fix still removes the branches around the stores. A smaller synthetic kernel had only masked loads:
  there the fix alone gave no speed-up on a B300 or an H100 when any row was enabled, and was up to 3% slower. With the
  alignment known, it made that kernel about 2.7x faster on both (median, numbers in
  [#245362](https://github.com/llvm/llvm-project/pull/245362)).
- `memref.assume_alignment` is a promise made by whoever writes the IR. It holds here because the buffers are aligned and
  all row offsets are multiples of 32 bytes.

## Setup

H100 80GB HBM3, driver 580.196.07, CUDA 13.0, SM clock locked (1830 MHz observed). M is 4096, 4097, 4099 or 4100. The
variants ran in pairs in A-B-B-A order, 3 repeats, 50 timed launches per run. Before timing, each of the 240 runs is checked
against a CPU reference; all match. Speed-ups are computed per pair, so they differ slightly from the ratio of the median
times.

The PTX targets sm_80 and was compiled by the driver for the timing runs. The SASS is from `ptxas` for sm_90.

I measured on 2026-11-24, before the fixes landed. Rebuilt with the merged versions, all four variants give the same PTX
instructions.

## Reproduce

```bash
# linalg.matmul -> gpu.module; its gpu.module is kernel/kernel_only.mlir.
scripts/lower.sh <llvm-build>/bin/mlir-opt > lowered.mlir

# kernel_only.mlir -> PTX. An LLVM build with both fixes gives ptx/both.ptx.
B=<llvm-build>/bin
scripts/build.sh $B/mlir-opt $B/mlir-translate $B/opt $B/llc out.ptx

# SASS, timing and Nsight Compute for the PTX files in ptx/ (needs CUDA and a GPU).
scripts/run.sh
```

`none.ptx` and `splat.ptx` need an `mlir-opt` without #245537; `none.ptx` and `memref.ptx` need an `llc` without #245362.
`use-vector-alignment.ptx` needs `'{use-vector-alignment=true}'` as the last argument of `build.sh`.

| directory | content |
|---|---|
| `kernel/` | the input and the lowered `gpu.module` |
| `ptx/` | the measured PTX, and the LLVM IR without (`align4`) and with (`align32`) the alignment fix |
| `data/` | timings, clocks, SASS and Nsight Compute output |
| `scripts/` | lowering, build and benchmark |
