// Measure streaming traffic on one Mac with GPU timestamps and a checked result.
// Build with xcrun swiftc -O scripts/metal_bandwidth.swift -o .build/metal-bandwidth.
import Foundation
import Metal

enum Failure: Error { case unavailable, dispatch, result }

guard let gpu = MTLCreateSystemDefaultDevice(), let queue = gpu.makeCommandQueue() else {
  throw Failure.unavailable
}
let bytes = 256 << 20
let vectorCount = bytes / MemoryLayout<SIMD4<UInt32>>.stride
let warmups = 3
let samples = 11
guard let first = gpu.makeBuffer(length: bytes, options: .storageModeShared),
  let second = gpu.makeBuffer(length: bytes, options: .storageModeShared)
else { throw Failure.unavailable }
let source = """
  #include <metal_stdlib>
  using namespace metal;
  kernel void stream_read_write(device const uint4 *input [[buffer(0)]],
                                device uint4 *output [[buffer(1)]],
                                uint i [[thread_position_in_grid]]) {
      output[i] = input[i] + uint4(1);
  }
  """
let library = try gpu.makeLibrary(source: source, options: nil)
guard let function = library.makeFunction(name: "stream_read_write") else {
  throw Failure.unavailable
}
let pipeline = try gpu.makeComputePipelineState(function: function)
let words = bytes / MemoryLayout<UInt32>.size
let initial = first.contents().bindMemory(to: UInt32.self, capacity: words)
for i in 0..<words { initial[i] = UInt32(truncatingIfNeeded: i) &* 2_654_435_761 }
var input = first
var output = second
var seconds: [Double] = []
for i in 0..<(warmups + samples) {
  guard let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder()
  else { throw Failure.dispatch }
  encoder.setComputePipelineState(pipeline)
  encoder.setBuffer(input, offset: 0, index: 0)
  encoder.setBuffer(output, offset: 0, index: 1)
  encoder.dispatchThreads(
    MTLSize(width: vectorCount, height: 1, depth: 1),
    threadsPerThreadgroup: MTLSize(width: min(pipeline.maxTotalThreadsPerThreadgroup, 256), height: 1, depth: 1))
  encoder.endEncoding()
  command.commit()
  command.waitUntilCompleted()
  guard command.status == .completed, command.gpuEndTime > command.gpuStartTime else {
    throw Failure.dispatch
  }
  if i >= warmups { seconds.append(command.gpuEndTime - command.gpuStartTime) }
  swap(&input, &output)
}
let actual = input.contents().bindMemory(to: UInt32.self, capacity: words)
let probes = Array(stride(from: 0, to: words, by: 4093)) + [words - 1]
for i in probes {
  let expected = (UInt32(truncatingIfNeeded: i) &* 2_654_435_761) &+ UInt32(warmups + samples)
  guard actual[i] == expected else { throw Failure.result }
}
let moved = bytes * 2
let rates = seconds.map { Double(moved) / $0 / 1e9 }
let outputJSON: [String: Any] = [
  "device": gpu.name, "os": ProcessInfo.processInfo.operatingSystemVersionString,
  "buffer_bytes": bytes, "logical_bytes_per_dispatch": moved, "warmup_dispatches": warmups,
  "gpu_seconds": seconds, "median_logical_gb_per_second": rates.sorted()[rates.count / 2],
  "verified_words": probes.count,
  "counter_sets": (gpu.counterSets ?? []).map { $0.name },
  "scope": "Streaming read plus write, 512 MiB working set. GPU timestamp interval; logical bytes, not model DRAM transactions.",
]
let data = try JSONSerialization.data(withJSONObject: outputJSON, options: [.prettyPrinted, .sortedKeys])
FileHandle.standardOutput.write(data)
FileHandle.standardOutput.write(Data([10]))
