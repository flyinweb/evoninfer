// Compare the original indexed Metal projection and the static variant.
// Inputs cover all 32 tail sizes. Guard rows expose out-of-range writes.
import Foundation
import Metal

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
// The optional diagnostic builds every combination of three independent
// function constants. Normal correctness runs use the actual candidate.
let timing = CommandLine.arguments.count == 4
let libraries = try CommandLine.arguments.dropFirst().prefix(2).map { path in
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
    let channels = timing ? (k == 512 ? 2048 : 512) : 64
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
    var pipelines: [MTLComputePipelineState] = []
    var outputs: [MTLBuffer] = []
    for i in 0..<(timing ? 9 : 2) {
      let lib = libraries[min(i, 1)]
      let values = MTLFunctionConstantValues()
      var bounds = false
      values.setConstantValue(&bounds, type: .bool, index: 700)
      if i > 0 {
        let mask = i - 1
        var width = Int32(!timing || mask & 1 != 0 ? k : 0)
        if timing {
          var lead = mask & 2 != 0
          var halfTile = mask & 4 != 0
          values.setConstantValue(&lead, type: .bool, index: 709)
          values.setConstantValue(&halfTile, type: .bool, index: 710)
        }
        values.setConstantValue(&width, type: .int, index: 708)
      }
      let fn = try lib.makeFunction(
        name: "kernel_mul_mm_id_" + type + "_f32", constantValues: values)
      let pipeline = try device.makeComputePipelineState(function: fn)
      let out = buffer([UInt32](repeating: 0x7fc0_0000, count: (rows + 1) * channels))
      pipelines.append(pipeline)
      outputs.append(out)
    }
    func dispatch(_ index: Int) -> Double {
      let cb = queue.makeCommandBuffer()!
      let encoder = cb.makeComputeCommandEncoder()!
      encoder.setComputePipelineState(pipelines[index])
      for (slot, buf) in [params, w, x, tpe, ids, outputs[index]].enumerated() {
        encoder.setBuffer(buf, offset: 0, index: slot)
      }
      encoder.setThreadgroupMemoryLength(8192, index: 0)
      encoder.dispatchThreadgroups(
        MTLSize(width: 35, height: channels / 64, depth: 1),
        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
      encoder.endEncoding()
      cb.commit()
      cb.waitUntilCompleted()
      precondition(cb.status == .completed)
      return (cb.gpuEndTime - cb.gpuStartTime) * 1e6
    }
    // Never use cold creation, compilation or validation for the timing result.
    for (i, out) in outputs.enumerated() {
      _ = dispatch(i)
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
    if timing {
      var samples = [[Double]](repeating: [], count: pipelines.count)
      for round in 0..<18 {
        for slot in pipelines.indices {
          let idx = ((round < 9 ? slot : 8 - slot) + round) % 9
          let us = dispatch(idx)
          precondition(us > 0 && us.isFinite)
          samples[idx].append(us)
        }
      }
      let result: [String: Any] = ["type": type, "k": k, "channels": channels,
                                   "gpu_us": samples, "bitwise": true]
      print(String(decoding: try JSONSerialization.data(withJSONObject: result), as: UTF8.self))
      fflush(stdout)
    }
  }
}
if !timing {
  print("384 Metal projection cases passed bit for bit")
}
