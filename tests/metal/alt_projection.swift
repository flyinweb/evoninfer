// AX-03. Compare single and alternating staging panels using aligned Q4_K and Q5_K projections.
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
for (type, bytes) in [("q4_K", 144), ("q5_K", 176)] {
  for (rows, channels) in [(64, 64), (128, 128), (2048, 64), (2048, 128)] {
    let k = channels == 128 ? 4096 : 2048
    let stride = bytes * k / 256
    var packed = (0..<(channels * stride)).map { UInt8(truncatingIfNeeded: $0 * 83 + $0 / 7) }
    for i in Swift.stride(from: 0, to: packed.count, by: bytes) {
      packed[i] = 0
      packed[i + 1] = 32
      packed[i + 2] = 0
      packed[i + 3] = 28
    }
    let w = buffer(packed)
    let x = buffer((0..<(k * rows)).map { Float(($0 * 31) % 107 - 53) / 71 })
    let args: [UInt64] = [
      UInt64(k) + (1 << 32), UInt64(stride), UInt64(channels * stride), 0, 1, 4,
      UInt64(4 * k), UInt64(4 * k * rows), 0, UInt64(channels) + (UInt64(rows) << 32), 65537,
    ]
    let params = buffer(args)
    let sentinel: UInt32 = 0x7fc0_0000
    var reference: [UInt32] = []
    // Reissue the alternating shader to exercise panel recycling under
    // different threadgroup schedules. Any stale tile invalidates the run.
    for i in [0, 1, 1, 1] {
      let lib = libraries[i]
      let values = MTLFunctionConstantValues()
      var tailK = k % 32 != 0
      var tailOut = rows % 32 != 0 || channels % 64 != 0
      var one: Int16 = 1
      values.setConstantValue(&tailK, type: .bool, index: 700)
      values.setConstantValue(&tailOut, type: .bool, index: 701)
      for index in 702...705 {
        values.setConstantValue(&one, type: .short, index: index)
      }
      let fn = try lib.makeFunction(name: (i == 1 ? "kernel_mul_mm_alt_" : "kernel_mul_mm_") + type + "_f32", constantValues: values)
      let pipeline = try device.makeComputePipelineState(function: fn)
      let out = buffer([UInt32](repeating: sentinel, count: (rows + 1) * channels))
      let cb = queue.makeCommandBuffer()!
      let encoder = cb.makeComputeCommandEncoder()!
      encoder.setComputePipelineState(pipeline)
      for (slot, buf) in [params, w, x, out].enumerated() {
        encoder.setBuffer(buf, offset: 0, index: slot)
      }
      encoder.setThreadgroupMemoryLength(i == 1 ? 12288 : 6144, index: 0)
      encoder.dispatchThreadgroups(
        MTLSize(width: rows / 32, height: (channels + 63) / 64, depth: 1),
        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
      encoder.endEncoding()
      cb.commit()
      cb.waitUntilCompleted()
      precondition(cb.status == .completed)
      let result = Array(UnsafeBufferPointer(
        start: out.contents().assumingMemoryBound(to: UInt32.self), count: (rows + 1) * channels))
      precondition(result.suffix(channels).allSatisfy { $0 == sentinel })
      precondition(result.dropLast(channels).allSatisfy { Float(bitPattern: $0).isFinite })
      if i == 0 {
        reference = result
      } else {
        precondition(reference == result, "Dense mismatch for \(type) at \(rows) rows")
      }
    }
    print(type, k, channels, rows)
  }
}
