// Compare the original indexed Metal projection and the static variant.
// Inputs cover all 32 tail sizes. Guard rows expose out-of-range writes.
import Foundation
import Metal

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let libraries = try CommandLine.arguments.dropFirst().map { path in
  try device.makeLibrary(source: String(contentsOfFile: path, encoding: .utf8), options: nil)
}
precondition(libraries.count == 2)
func buffer<T>(_ array: [T]) -> MTLBuffer {
  array.withUnsafeBytes {
    device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)!
  }
}
let rows = 32 * 33 / 2
var descriptors: [UInt32] = [32]
for size in 1...32 {
  descriptors += [UInt32(size % 2), UInt32(size * (size - 1) / 2), UInt32(size)]
}
let tpe = buffer(descriptors)
let ids = buffer((0..<rows).map { Int32(($0 * 19) % rows) })
for (type, bytes) in [
  ("iq1_s", 50), ("iq1_m", 56), ("iq2_xxs", 66), ("iq2_xs", 74), ("iq2_s", 82), ("iq3_xxs", 98),
] {
  for k in [512, 2048] {
    let channels = 64
    let stride = bytes * k / 256
    var packed = (0..<(2 * channels * stride)).map {
      UInt8(truncatingIfNeeded: $0 * 79 + ($0 >> 3) * 17 + 11)
    }
    for i in Swift.stride(from: 0, to: packed.count, by: bytes) {
      if type == "iq1_m" {
        for j in 0..<4 {
          let p = i + 49 + 2 * j
          packed[p] = (packed[p] & 15) | [0, 0, 0, 32][j]
        }
      } else {
        packed[i] = 0
        packed[i + 1] = 32
      }
    }
    let w = buffer(packed)
    let x = buffer((0..<(k * rows)).map { Float(($0 * 31) % 107 - 53) / 71 })
    let args: [UInt64] = [
      UInt64(k) + (256 << 32), UInt64(stride), UInt64(channels * stride), 0, 1, 4, UInt64(4 * k),
      UInt64(4 * k), 0, 8 + (UInt64(channels) << 32), 8 + (1 << 32) + (1 << 48),
    ]
    let params = buffer(args)
    var reference: [UInt32] = []
    for (i, lib) in libraries.enumerated() {
      let values = MTLFunctionConstantValues()
      var bounds = false
      values.setConstantValue(&bounds, type: .bool, index: 700)
      if i == 1 {
        var width = Int32(k)
        values.setConstantValue(&width, type: .int, index: 708)
      }
      let fn = try lib.makeFunction(
        name: "kernel_mul_mm_id_" + type + "_f32", constantValues: values)
      let pipeline = try device.makeComputePipelineState(function: fn)
      let out = buffer([UInt32](repeating: 0x7fc0_0000, count: (rows + 1) * channels))
      let cb = queue.makeCommandBuffer()!
      let encoder = cb.makeComputeCommandEncoder()!
      encoder.setComputePipelineState(pipeline)
      for (index, buf) in [params, w, x, tpe, ids, out].enumerated() {
        encoder.setBuffer(buf, offset: 0, index: index)
      }
      encoder.setThreadgroupMemoryLength(8192, index: 0)
      encoder.dispatchThreadgroups(
        MTLSize(width: 35, height: 1, depth: 1),
        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
      encoder.endEncoding()
      cb.commit()
      cb.waitUntilCompleted()
      precondition(cb.status == .completed)
      let result = Array(
        UnsafeBufferPointer(
          start: out.contents().assumingMemoryBound(to: UInt32.self), count: (rows + 1) * channels))
      precondition(result.suffix(channels).allSatisfy { $0 == 0x7fc0_0000 })
      precondition(result.dropLast(channels).allSatisfy { Float(bitPattern: $0).isFinite })
      if i == 0 {
        reference = result
      } else {
        precondition(reference == result, "Mismatch for \(type) at \(k)")
      }
    }
  }
}
print("384 Metal projection cases passed bit for bit")
