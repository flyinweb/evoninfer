// AX-03. Compare state and every attention element for Qwen4's recurrent projection.
import Foundation
import Metal

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
func buffer<T>(_ values: [T]) -> MTLBuffer {
  values.withUnsafeBytes {
    device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)!
  }
}

let pipelines = try CommandLine.arguments.dropFirst().map { path in
  let lib = try device.makeLibrary(source: String(contentsOfFile: path, encoding: .utf8), options: nil)
  let constants = MTLFunctionConstantValues()
  var dim: Int16 = 128
  var one: Int16 = 1
  var replay = false
  constants.setConstantValue(&dim, type: .short, index: 1600)
  constants.setConstantValue(&one, type: .short, index: 1601)
  constants.setConstantValue(&one, type: .short, index: 1602)
  constants.setConstantValue(&replay, type: .bool, index: 1603)
  let fn = try lib.makeFunction(name: "kernel_gated_delta_net_f32_4", constantValues: constants)
  return try device.makeComputePipelineState(function: fn)
}
precondition(pipelines.count == 3)

func inputs(_ count: Int, seed: Int) -> MTLBuffer {
  var x = UInt32(seed)
  var values = [Float](repeating: 0, count: count)
  for i in values.indices {
    x = x &* 1664525 &+ 1013904223
    values[i] = Float(Int(x >> 16) - 32768) / 524288
  }
  return buffer(values)
}

for tokens in [1, 127, 1024, 2048, 4096] {
  var words = [UInt32]()
  for h in [16, 16, 32] {
    words += [128, UInt32(h), UInt32(tokens), 1]
    for bytes in [4, 512, 512 * h, 512 * h * tokens] { words += [UInt32(bytes), 0] }
  }
  words += [2048, 2048, 4096, 4096, UInt32(tokens), 1, 1, 0]
  words += [UInt32](repeating: 0, count: 30)
  let params = buffer(words)
  let q = inputs(2048 * tokens, seed: 123)
  let k = inputs(2048 * tokens, seed: 456)
  let v = inputs(4096 * tokens, seed: 789)
  let g = buffer([Float](repeating: -0.01, count: 32 * tokens))
  let beta = buffer([Float](repeating: 0.45, count: 32 * tokens))
  let stateCount = 128 * 128 * 32
  let state = inputs(stateCount, seed: 987)
  let elements = tokens * 4096 + stateCount
  let sentinel: UInt32 = 0x7fc00000
  var reference: [UInt32] = []
  for (index, arm) in [0, 1, 2, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0].enumerated() {
    let output = buffer([UInt32](repeating: sentinel, count: elements + 128))
    let cb = queue.makeCommandBuffer()!
    let encoder = cb.makeComputeCommandEncoder()!
    encoder.setComputePipelineState(pipelines[arm])
    let buffers = [params, q, k, v, g, beta, state, output, output, q, q, q, q]
    for (slot, value) in buffers.enumerated() {
      encoder.setBuffer(value, offset: 0, index: slot)
    }
    encoder.dispatchThreadgroups(
      MTLSize(width: 32, height: 32, depth: 1),
      threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
    encoder.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    precondition(cb.status == .completed)
    let ptr = output.contents().assumingMemoryBound(to: UInt32.self)
    let data = UnsafeBufferPointer(start: ptr, count: elements)
    if reference.isEmpty {
      precondition(data.allSatisfy { Float(bitPattern: $0).isFinite })
      reference = Array(data)
    }
    let equal = reference.withUnsafeBytes { memcmp($0.baseAddress!, ptr, elements * 4) == 0 }
    let guardOK = (elements..<(elements + 128)).allSatisfy { ptr[$0] == sentinel }
    let ms = (cb.gpuEndTime - cb.gpuStartTime) * 1000
    print(tokens, index, arm, ms, equal, guardOK)
    fflush(stdout)
    precondition(equal && guardOK && ms > 0)
  }
}
