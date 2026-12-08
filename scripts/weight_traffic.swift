// swiftc -O scripts/weight_traffic.swift -o /tmp/evoninfer-weight-traffic
// /tmp/evoninfer-weight-traffic PATH_TO_QWEN4_4BIT > weight-traffic.json
import Foundation
import Metal

enum Failure: Error { case checkpoint, metal, mismatch }
guard CommandLine.arguments.count == 2 else { throw Failure.checkpoint }
let model = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let index = try JSONSerialization.jsonObject(with: Data(contentsOf:
    model.appendingPathComponent("model.safetensors.index.json"))) as? [String: Any]
guard let tensors = index?["weight_map"] as? [String: String],
      let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { throw Failure.metal }

// Read only the three named checkpoint tensors. Adjacent layers stay on disk.
func tensor(_ field: String, _ dims: [Int], _ type: String, _ bytes: Int) throws -> MTLBuffer {
    let name = "model.layers.0.mlp.switch_mlp.gate_proj." + field
    guard let file = tensors[name] else { throw Failure.checkpoint }
    let handle = try FileHandle(forReadingFrom: model.appendingPathComponent(file))
    defer { try? handle.close() }
    guard let size = try handle.read(upToCount: 8), size.count == 8 else { throw Failure.checkpoint }
    let headerLength = Int(size.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) })
    guard headerLength > 0, headerLength < 32 * 1024 * 1024,
          let header = try handle.read(upToCount: headerLength),
          let meta = (try JSONSerialization.jsonObject(with: header) as? [String: Any])?[name] as? [String: Any],
          meta["shape"] as? [Int] == dims, meta["dtype"] as? String == type,
          let offsets = meta["data_offsets"] as? [Int], offsets.count == 2,
          offsets[0] >= 0, offsets[1] - offsets[0] == bytes else { throw Failure.checkpoint }
    try handle.seek(toOffset: UInt64(8 + headerLength + offsets[0]))
    guard let data = try handle.read(upToCount: bytes), data.count == bytes else { throw Failure.checkpoint }
    guard let b = data.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: bytes, options: .storageModeShared) }) else { throw Failure.metal }
    return b
}
let experts = 256, chosen = 8, rows = 512, width = 2048, steps = 32
let wordCount = experts * rows * width / 8, groupCount = experts * rows * width / 64
let weights = try tensor("weight", [experts, rows, width/8], "U32", wordCount * 4)
let scales = try tensor("scales", [experts, rows, width/64], "BF16", groupCount * 2)
let biases = try tensor("biases", [experts, rows, width/64], "BF16", groupCount * 2)
let source = """
#include <metal_stdlib>
using namespace metal;
kernel void gate(device const uint *w [[buffer(0)]], device const ushort *s [[buffer(1)]],
                 device const ushort *b [[buffer(2)]], device const float *x [[buffer(3)]],
                 device float *y [[buffer(4)]], constant uint& first [[buffer(5)]],
                 uint pos [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = pos / 32, expert = ((first + row / 512) * 73u + 19u) % 256u;
    uint matrixRow = expert * 512u + row % 512u;
    float sum = 0.f;
    for (uint word = lane; word < 256u; word += 32u) {
        uint codes = w[matrixRow * 256u + word], g = matrixRow * 32u + word / 8u;
        float scale = as_type<float>(uint(s[g]) << 16), bias = as_type<float>(uint(b[g]) << 16);
        for (uint k = 0; k < 8; ++k) sum += x[word*8+k] * (scale * float((codes >> (k*4)) & 15u) + bias);
    }
    sum = simd_sum(sum);
    if (lane == 0) y[row] = sum;
}
"""
let options = MTLCompileOptions()
options.fastMathEnabled = false
let library = try device.makeLibrary(source: source, options: options)
guard let function = library.makeFunction(name: "gate") else { throw Failure.metal }
let pipe = try device.makeComputePipelineState(function: function)
let count = chosen * rows
guard pipe.threadExecutionWidth == 32,
      let x = device.makeBuffer(length: width*4, options: .storageModeShared),
      let y = device.makeBuffer(length: steps*count*4, options: .storageModeShared) else { throw Failure.metal }
let input = x.contents().bindMemory(to: Float.self, capacity: width)
for j in 0..<width { input[j] = Float(((j*37+j/67)%257)-128)/128 }
let w = weights.contents().bindMemory(to: UInt32.self, capacity: wordCount)
let s = scales.contents().bindMemory(to: UInt16.self, capacity: groupCount)
let b = biases.contents().bindMemory(to: UInt16.self, capacity: groupCount)
let output = y.contents().bindMemory(to: Float.self, capacity: steps*count)
func reference(_ matrixRow: Int) -> Double {
    var total = 0.0
    for j in 0..<width {
        let idx = matrixRow * (width/64) + j/64
        let scale = Double(Float(bitPattern: UInt32(s[idx]) << 16))
        let bias = Double(Float(bitPattern: UInt32(b[idx]) << 16))
        let q = (w[matrixRow * (width/8) + j/8] >> (4*(j%8))) & 15
        total += Double(input[j]) * (scale*Double(q)+bias)
    }
    return total
}
func run(rotating: Bool) throws -> Double {
    guard let cmd = queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() else { throw Failure.metal }
    enc.setComputePipelineState(pipe)
    for (i, buffer) in [weights, scales, biases, x].enumerated() { enc.setBuffer(buffer, offset: 0, index: i) }
    for step in 0..<steps {
        var first = UInt32(rotating ? step*chosen : 0)
        enc.setBuffer(y, offset: step*count*4, index: 4)
        enc.setBytes(&first, length: 4, index: 5)
        enc.dispatchThreads(MTLSize(width: count*32, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
    enc.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
    guard cmd.status == .completed, cmd.gpuEndTime > cmd.gpuStartTime else { throw Failure.metal }
    return (cmd.gpuEndTime - cmd.gpuStartTime) * 1e6 / Double(steps)
}
var samples = [[Double](), [Double]()], maxError = [0.0, 0.0]
for round in 0..<14 {
    for order in 0..<2 {
        let mode = (round+order)%2
        let us = try run(rotating: mode == 1)
        if round > 0 { samples[mode].append(us) }
        if round == 0 {
            // Check four spaced rows in every selected expert, at both route patterns.
            for step in 0..<steps { for k in 0..<chosen {
                let expert = (((mode == 1 ? step*chosen : 0) + k)*73+19)%experts
                for row in [0, 173, 321, 511] {
                    let expected = reference(expert*rows+row)
                    let observed = Double(output[step*count+k*rows+row])
                    let error = abs(expected - observed)
                    guard observed.isFinite, error < 0.0001 * (1 + abs(expected)) else { throw Failure.mismatch }
                    maxError[mode] = max(maxError[mode], error)
                }
            } }
        }
    }
}
let totalBytes = weights.length + scales.length + biases.length
let result: [[String: Any]] = ["repeat_eight", "rotate_all_256"].enumerated().map { i, name in
    ["pattern": name, "median_gpu_us_per_projection": samples[i].sorted()[samples[i].count/2],
     "gpu_us_per_projection": samples[i], "distinct_weight_bytes_per_32_dispatches": i == 0 ? totalBytes/32 : totalBytes,
     "max_sampled_abs_error": maxError[i]]
}
let report: [String: Any] = ["device": device.name, "tensor": "model.layers.0.mlp.switch_mlp.gate_proj",
    "workload": "Actual affine Q4 gate weights and BF16 metadata, synthetic activation and controlled routing. One token per dispatch.",
    "experts_per_dispatch": chosen, "rows_per_expert": rows, "columns": width, "timed_dispatches_per_sample": steps,
    "logical_weight_bytes_per_dispatch": totalBytes/32, "validated_outputs_per_pattern": steps*chosen*4,
    "variants": result]
print(String(decoding: try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]), as: UTF8.self))
