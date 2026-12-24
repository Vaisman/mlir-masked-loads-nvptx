// Dynamic-M matmul C = A * B (f32, K = 512, N = 256), vectorized with masks by
// MLIR's Linalg vectorizer. Only the thread mapping is written by hand: each
// thread owns a 4x8 tile of C; at the M boundary the tile has min(4, M - r0)
// rows, so the vectorizer masks the reads and the write by rows.
// 1025 row tiles x 32 column tiles = 32800 threads = 257 blocks of 128.
module attributes {gpu.container_module} {
  func.func @matmul(%A: memref<4100x512xf32>, %B: memref<512x256xf32>, %C: memref<4100x256xf32>, %M: index) {
    %c1 = arith.constant 1 : index
    %c128 = arith.constant 128 : index
    %g = arith.constant 257 : index
    gpu.launch blocks(%bx, %by, %bz) in (%gx = %g, %gy = %c1, %gz = %c1)
               threads(%tx, %ty, %tz) in (%sx = %c128, %sy = %c1, %sz = %c1) {
      %c0 = arith.constant 0 : index
      %c4 = arith.constant 4 : index
      %c8 = arith.constant 8 : index
      %cTN = arith.constant 32 : index
      %Aa = memref.assume_alignment %A, 32 : memref<4100x512xf32>
      %Ba = memref.assume_alignment %B, 32 : memref<512x256xf32>
      %Ca = memref.assume_alignment %C, 32 : memref<4100x256xf32>
      %t0 = arith.muli %bx, %c128 : index
      %t = arith.addi %t0, %tx : index
      %tr = arith.divui %t, %cTN : index
      %tc = arith.remui %t, %cTN : index
      %r0 = arith.muli %tr, %c4 : index
      %col0 = arith.muli %tc, %c8 : index
      %left = arith.subi %M, %r0 : index
      %rows = arith.minsi %left, %c4 : index
      %inr = arith.cmpi sgt, %rows, %c0 : index
      scf.if %inr {
        %sa = memref.subview %Aa[%r0, 0] [%rows, 512] [1, 1] : memref<4100x512xf32> to memref<?x512xf32, strided<[512, 1], offset: ?>>
        %sb = memref.subview %Ba[0, %col0] [512, 8] [1, 1] : memref<512x256xf32> to memref<512x8xf32, strided<[256, 1], offset: ?>>
        %sc = memref.subview %Ca[%r0, %col0] [%rows, 8] [1, 1] : memref<4100x256xf32> to memref<?x8xf32, strided<[256, 1], offset: ?>>
        linalg.matmul ins(%sa, %sb : memref<?x512xf32, strided<[512, 1], offset: ?>>, memref<512x8xf32, strided<[256, 1], offset: ?>>)
                      outs(%sc : memref<?x8xf32, strided<[256, 1], offset: ?>>)
      }
      gpu.terminator
    }
    return
  }
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %mm = transform.structured.match ops{["linalg.matmul"]} in %root : (!transform.any_op) -> !transform.any_op
    %t, %lk = transform.structured.tile_using_for %mm tile_sizes [0, 0, 8]
      : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.structured.vectorize %t vector_sizes [4, 8, 8] : !transform.any_op
    transform.yield
  }
}
