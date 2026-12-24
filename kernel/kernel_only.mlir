module attributes {gpu.container_module, llvm.target_triple = "nvptx64-nvidia-cuda"} {
gpu.module @matmul_kernel {
      gpu.func @matmul_kernel(%arg0: memref<4100x512xf32>, %arg1: memref<512x256xf32>, %arg2: memref<4100x256xf32>, %arg3: index) kernel attributes {known_block_size = array<i32: 128, 1, 1>, known_grid_size = array<i32: 257, 1, 1>} {
        %c512 = arith.constant 512 : index
        %c7 = arith.constant 7 : index
        %c6 = arith.constant 6 : index
        %c5 = arith.constant 5 : index
        %c3 = arith.constant 3 : index
        %c2 = arith.constant 2 : index
        %c1 = arith.constant 1 : index
        %0 = ub.poison : f32
        %c0 = arith.constant 0 : index
        %c8 = arith.constant 8 : index
        %c4 = arith.constant 4 : index
        %c32 = arith.constant 32 : index
        %c128 = arith.constant 128 : index
        %block_id_x = gpu.block_id x
        %thread_id_x = gpu.thread_id x
        %assume_align = memref.assume_alignment %arg0, 32 : memref<4100x512xf32>
        %assume_align_0 = memref.assume_alignment %arg1, 32 : memref<512x256xf32>
        %assume_align_1 = memref.assume_alignment %arg2, 32 : memref<4100x256xf32>
        %1 = arith.muli %block_id_x, %c128 : index
        %2 = arith.addi %1, %thread_id_x : index
        %3 = arith.divui %2, %c32 : index
        %4 = arith.remui %2, %c32 : index
        %5 = arith.muli %3, %c4 : index
        %6 = arith.muli %4, %c8 : index
        %7 = arith.subi %arg3, %5 : index
        %8 = arith.minsi %7, %c4 : index
        %9 = arith.cmpi sgt, %8, %c0 : index
        scf.if %9 {
          %subview = memref.subview %assume_align[%5, 0] [%8, 512] [1, 1] : memref<4100x512xf32> to memref<?x512xf32, strided<[512, 1], offset: ?>>
          %subview_2 = memref.subview %assume_align_0[0, %6] [512, 8] [1, 1] : memref<512x256xf32> to memref<512x8xf32, strided<[256, 1], offset: ?>>
          %subview_3 = memref.subview %assume_align_1[%5, %6] [%8, 8] [1, 1] : memref<4100x256xf32> to memref<?x8xf32, strided<[256, 1], offset: ?>>
          scf.for %arg4 = %c0 to %c512 step %c8 {
            %subview_4 = memref.subview %subview[0, %arg4] [%8, 8] [1, 1] : memref<?x512xf32, strided<[512, 1], offset: ?>> to memref<?x8xf32, strided<[512, 1], offset: ?>>
            %subview_5 = memref.subview %subview_2[%arg4, 0] [8, 8] [1, 1] : memref<512x8xf32, strided<[256, 1], offset: ?>> to memref<8x8xf32, strided<[256, 1], offset: ?>>
            %10 = vector.create_mask %8, %c8 : vector<4x8xi1>
            %11 = vector.extract %10[0] : vector<8xi1> from vector<4x8xi1>
            %12 = vector.transfer_read %subview_4[%c0, %c0], %0, %11 {in_bounds = [true]} : memref<?x8xf32, strided<[512, 1], offset: ?>>, vector<8xf32>
            %13 = vector.extract %10[1] : vector<8xi1> from vector<4x8xi1>
            %14 = vector.transfer_read %subview_4[%c1, %c0], %0, %13 {in_bounds = [true]} : memref<?x8xf32, strided<[512, 1], offset: ?>>, vector<8xf32>
            %15 = vector.extract %10[2] : vector<8xi1> from vector<4x8xi1>
            %16 = vector.transfer_read %subview_4[%c2, %c0], %0, %15 {in_bounds = [true]} : memref<?x8xf32, strided<[512, 1], offset: ?>>, vector<8xf32>
            %17 = vector.extract %10[3] : vector<8xi1> from vector<4x8xi1>
            %18 = vector.transfer_read %subview_4[%c3, %c0], %0, %17 {in_bounds = [true]} : memref<?x8xf32, strided<[512, 1], offset: ?>>, vector<8xf32>
            %19:8 = vector.to_elements %12 : vector<8xf32>
            %20:8 = vector.to_elements %14 : vector<8xf32>
            %21:8 = vector.to_elements %16 : vector<8xf32>
            %22:8 = vector.to_elements %18 : vector<8xf32>
            %23 = vector.from_elements %19#0, %19#1, %19#2, %19#3, %19#4, %19#5, %19#6, %19#7, %20#0, %20#1, %20#2, %20#3, %20#4, %20#5, %20#6, %20#7, %21#0, %21#1, %21#2, %21#3, %21#4, %21#5, %21#6, %21#7, %22#0, %22#1, %22#2, %22#3, %22#4, %22#5, %22#6, %22#7 : vector<4x8xf32>
            %24 = vector.broadcast %23 : vector<4x8xf32> to vector<8x4x8xf32>
            %25 = vector.transpose %24, [1, 0, 2] : vector<8x4x8xf32> to vector<4x8x8xf32>
            %26 = vector.transfer_read %subview_5[%c0, %c0], %0 {in_bounds = [true]} : memref<8x8xf32, strided<[256, 1], offset: ?>>, vector<8xf32>
            %27 = vector.transfer_read %subview_5[%c1, %c0], %0 {in_bounds = [true]} : memref<8x8xf32, strided<[256, 1], offset: ?>>, vector<8xf32>
            %28 = vector.transfer_read %subview_5[%c2, %c0], %0 {in_bounds = [true]} : memref<8x8xf32, strided<[256, 1], offset: ?>>, vector<8xf32>
            %29 = vector.transfer_read %subview_5[%c3, %c0], %0 {in_bounds = [true]} : memref<8x8xf32, strided<[256, 1], offset: ?>>, vector<8xf32>
            %30 = vector.transfer_read %subview_5[%c4, %c0], %0 {in_bounds = [true]} : memref<8x8xf32, strided<[256, 1], offset: ?>>, vector<8xf32>
            %31 = vector.transfer_read %subview_5[%c5, %c0], %0 {in_bounds = [true]} : memref<8x8xf32, strided<[256, 1], offset: ?>>, vector<8xf32>
            %32 = vector.transfer_read %subview_5[%c6, %c0], %0 {in_bounds = [true]} : memref<8x8xf32, strided<[256, 1], offset: ?>>, vector<8xf32>
            %33 = vector.transfer_read %subview_5[%c7, %c0], %0 {in_bounds = [true]} : memref<8x8xf32, strided<[256, 1], offset: ?>>, vector<8xf32>
            %34:8 = vector.to_elements %26 : vector<8xf32>
            %35:8 = vector.to_elements %27 : vector<8xf32>
            %36:8 = vector.to_elements %28 : vector<8xf32>
            %37:8 = vector.to_elements %29 : vector<8xf32>
            %38:8 = vector.to_elements %30 : vector<8xf32>
            %39:8 = vector.to_elements %31 : vector<8xf32>
            %40:8 = vector.to_elements %32 : vector<8xf32>
            %41:8 = vector.to_elements %33 : vector<8xf32>
            %42 = vector.from_elements %34#0, %34#1, %34#2, %34#3, %34#4, %34#5, %34#6, %34#7, %35#0, %35#1, %35#2, %35#3, %35#4, %35#5, %35#6, %35#7, %36#0, %36#1, %36#2, %36#3, %36#4, %36#5, %36#6, %36#7, %37#0, %37#1, %37#2, %37#3, %37#4, %37#5, %37#6, %37#7, %38#0, %38#1, %38#2, %38#3, %38#4, %38#5, %38#6, %38#7, %39#0, %39#1, %39#2, %39#3, %39#4, %39#5, %39#6, %39#7, %40#0, %40#1, %40#2, %40#3, %40#4, %40#5, %40#6, %40#7, %41#0, %41#1, %41#2, %41#3, %41#4, %41#5, %41#6, %41#7 : vector<8x8xf32>
            %43 = vector.broadcast %42 : vector<8x8xf32> to vector<4x8x8xf32>
            %44 = vector.transpose %43, [0, 2, 1] : vector<4x8x8xf32> to vector<4x8x8xf32>
            %45 = vector.transfer_read %subview_3[%c0, %c0], %0, %11 {in_bounds = [true]} : memref<?x8xf32, strided<[256, 1], offset: ?>>, vector<8xf32>
            %46 = vector.transfer_read %subview_3[%c1, %c0], %0, %13 {in_bounds = [true]} : memref<?x8xf32, strided<[256, 1], offset: ?>>, vector<8xf32>
            %47 = vector.transfer_read %subview_3[%c2, %c0], %0, %15 {in_bounds = [true]} : memref<?x8xf32, strided<[256, 1], offset: ?>>, vector<8xf32>
            %48 = vector.transfer_read %subview_3[%c3, %c0], %0, %17 {in_bounds = [true]} : memref<?x8xf32, strided<[256, 1], offset: ?>>, vector<8xf32>
            %49:8 = vector.to_elements %45 : vector<8xf32>
            %50:8 = vector.to_elements %46 : vector<8xf32>
            %51:8 = vector.to_elements %47 : vector<8xf32>
            %52:8 = vector.to_elements %48 : vector<8xf32>
            %53 = arith.mulf %25, %44 : vector<4x8x8xf32>
            %54 = vector.create_mask %c8, %8, %c8 : vector<8x4x8xi1>
            %55 = vector.transpose %53, [2, 0, 1] : vector<4x8x8xf32> to vector<8x4x8xf32>
            %56 = vector.shape_cast %54 : vector<8x4x8xi1> to vector<8x32xi1>
            %57 = vector.shape_cast %55 : vector<8x4x8xf32> to vector<8x32xf32>
            %58 = vector.from_elements %49#0, %49#1, %49#2, %49#3, %49#4, %49#5, %49#6, %49#7, %50#0, %50#1, %50#2, %50#3, %50#4, %50#5, %50#6, %50#7, %51#0, %51#1, %51#2, %51#3, %51#4, %51#5, %51#6, %51#7, %52#0, %52#1, %52#2, %52#3, %52#4, %52#5, %52#6, %52#7 : vector<32xf32>
            %59 = vector.extract %57[0] : vector<32xf32> from vector<8x32xf32>
            %60 = vector.extract %56[0] : vector<32xi1> from vector<8x32xi1>
            %61 = arith.addf %59, %58 : vector<32xf32>
            %62 = arith.select %60, %61, %58 : vector<32xi1>, vector<32xf32>
            %63 = vector.extract %57[1] : vector<32xf32> from vector<8x32xf32>
            %64 = vector.extract %56[1] : vector<32xi1> from vector<8x32xi1>
            %65 = arith.addf %63, %62 : vector<32xf32>
            %66 = arith.select %64, %65, %62 : vector<32xi1>, vector<32xf32>
            %67 = vector.extract %57[2] : vector<32xf32> from vector<8x32xf32>
            %68 = vector.extract %56[2] : vector<32xi1> from vector<8x32xi1>
            %69 = arith.addf %67, %66 : vector<32xf32>
            %70 = arith.select %68, %69, %66 : vector<32xi1>, vector<32xf32>
            %71 = vector.extract %57[3] : vector<32xf32> from vector<8x32xf32>
            %72 = vector.extract %56[3] : vector<32xi1> from vector<8x32xi1>
            %73 = arith.addf %71, %70 : vector<32xf32>
            %74 = arith.select %72, %73, %70 : vector<32xi1>, vector<32xf32>
            %75 = vector.extract %57[4] : vector<32xf32> from vector<8x32xf32>
            %76 = vector.extract %56[4] : vector<32xi1> from vector<8x32xi1>
            %77 = arith.addf %75, %74 : vector<32xf32>
            %78 = arith.select %76, %77, %74 : vector<32xi1>, vector<32xf32>
            %79 = vector.extract %57[5] : vector<32xf32> from vector<8x32xf32>
            %80 = vector.extract %56[5] : vector<32xi1> from vector<8x32xi1>
            %81 = arith.addf %79, %78 : vector<32xf32>
            %82 = arith.select %80, %81, %78 : vector<32xi1>, vector<32xf32>
            %83 = vector.extract %57[6] : vector<32xf32> from vector<8x32xf32>
            %84 = vector.extract %56[6] : vector<32xi1> from vector<8x32xi1>
            %85 = arith.addf %83, %82 : vector<32xf32>
            %86 = arith.select %84, %85, %82 : vector<32xi1>, vector<32xf32>
            %87 = vector.extract %57[7] : vector<32xf32> from vector<8x32xf32>
            %88 = vector.extract %56[7] : vector<32xi1> from vector<8x32xi1>
            %89 = arith.addf %87, %86 : vector<32xf32>
            %90 = arith.select %88, %89, %86 : vector<32xi1>, vector<32xf32>
            %91 = vector.shape_cast %90 : vector<32xf32> to vector<4x8xf32>
            %92 = vector.extract %91[0] : vector<8xf32> from vector<4x8xf32>
            vector.transfer_write %92, %subview_3[%c0, %c0], %11 {in_bounds = [true]} : vector<8xf32>, memref<?x8xf32, strided<[256, 1], offset: ?>>
            %93 = vector.extract %91[1] : vector<8xf32> from vector<4x8xf32>
            vector.transfer_write %93, %subview_3[%c1, %c0], %13 {in_bounds = [true]} : vector<8xf32>, memref<?x8xf32, strided<[256, 1], offset: ?>>
            %94 = vector.extract %91[2] : vector<8xf32> from vector<4x8xf32>
            vector.transfer_write %94, %subview_3[%c2, %c0], %15 {in_bounds = [true]} : vector<8xf32>, memref<?x8xf32, strided<[256, 1], offset: ?>>
            %95 = vector.extract %91[3] : vector<8xf32> from vector<4x8xf32>
            vector.transfer_write %95, %subview_3[%c3, %c0], %17 {in_bounds = [true]} : vector<8xf32>, memref<?x8xf32, strided<[256, 1], offset: ?>>
          }
        }
        gpu.return
      }
    }
}
