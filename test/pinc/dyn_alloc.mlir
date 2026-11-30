// RUN: pinc-opt \
// RUN:   --pinc-static-alloc %s \
// RUN: | FileCheck %s \
// RUN:   --implicit-check-not=memref.alloc \
// RUN:   --implicit-check-not=memref.dealloc

// CHECK: memref.global "private"
// CHECK: memref.global "private"

// CHECK-LABEL: @main
// CHECK: memref.get_global
// CHECK: memref.get_global
func.func public @main(%out1 : memref<16xf32>, %out2 : memref<32xf16>) -> (memref<16xf32>, memref<32xf16>){
  %cst0_f32 = arith.constant 0.000000e+00 : f32
  %cst0_f16 = arith.constant 0.000000e+00 : f16
  %1 = memref.alloc() : memref<16xf32>
  %2 = memref.alloc() : memref<32xf16>
  linalg.fill ins(%cst0_f32 : f32) outs(%1 : memref<16xf32>)
  linalg.fill ins(%cst0_f16 : f16) outs(%2 : memref<32xf16>)
  memref.copy %1, %out1 : memref<16xf32> to memref<16xf32>
  memref.copy %2, %out2 : memref<32xf16> to memref<32xf16>
  memref.dealloc %1 : memref<16xf32>
  memref.dealloc %2 : memref<32xf16>
  return %out1, %out2 : memref<16xf32>, memref<32xf16>
}
