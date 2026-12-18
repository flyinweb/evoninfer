import Foundation
import Metal

let patch = try String(contentsOfFile: "native/evon-ple/thin-scatter.patch", encoding: .utf8)
let code = patch.components(separatedBy: "\n").filter {
  $0.hasPrefix("+") && !$0.hasPrefix("+++") && !$0.contains("ushort simd_width")
}.map { String($0.dropFirst()) }.joined(separator: "\n")
let source = """
  #include <metal_stdlib>
  using namespace metal;
  #define FOR_UNROLL for
  struct Args { int ne21; ulong nb21; };
  kernel void check_map(constant Args & args, device const char * src2, device char * htpe, device char * hids, threadgroup char * shmem [[threadgroup(0)]], ushort tpitg[[thread_position_in_threadgroup]], ushort simd_width[[threads_per_simdgroup]], ushort ntg[[threads_per_threadgroup]]) {
      constexpr int ne20=8;
      constexpr int FC_mul_mm_id_map0_ne02=256;
      \(code)
  }
  """
let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let library = try device.makeLibrary(source: source, options: nil)
let pipeline = try device.makeComputePipelineState(
  function: library.makeFunction(name: "check_map")!)
precondition(pipeline.threadExecutionWidth == 32)
for n in [32, 33, 128, 255, 256, 257, 512, 2048] {
  for mode in 0...4 {
    var ids = [Int32](repeating: -1, count: n * 10)
    var truth = Array(repeating: Set<Int32>(), count: 256)
    for t in 0..<n {
      for k in 0..<8 {
        let row = t * 8 + k
        let expert = [0, (t * 17 + k * 53) % 256, row % 7 == 0 ? -1 : row % 11, -1, row % 256][mode]
        ids[t * 10 + k] = Int32(expert)
        if expert >= 0 { truth[expert].insert(Int32(row)) }
      }
    }
    let tiles = device.makeBuffer(
      length: (1 + 3 * ((n * 8 + 31) / 32 + 255)) * 4, options: .storageModeShared)!
    let entries = device.makeBuffer(length: (n * 8 + 256) * 4, options: .storageModeShared)!
    let input = device.makeBuffer(bytes: ids, length: ids.count * 4, options: .storageModeShared)!
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipeline)
    var args = (UInt64(n), UInt64(40))
    enc.setBytes(&args, length: 16, index: 0)
    enc.setBuffer(input, offset: 0, index: 1)
    enc.setBuffer(tiles, offset: 0, index: 2)
    enc.setBuffer(entries, offset: 0, index: 3)
    enc.setThreadgroupMemoryLength(6144, index: 0)
    enc.dispatchThreadgroups(
      MTLSize(width: 1, height: 1, depth: 1),
      threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    precondition(cb.status == .completed)
    let desc = tiles.contents().assumingMemoryBound(to: UInt32.self)
    let indices = entries.contents().assumingMemoryBound(to: Int32.self)
    precondition(Int(desc[0]) == truth.reduce(0) { $0 + ($1.count + 31) / 32 })
    var position = 0
    for i in 0..<Int(desc[0]) {
      let expert = Int(desc[3 * i + 1])
      let offset = Int(desc[3 * i + 2])
      let size = Int(desc[3 * i + 3])
      precondition(
        expert < 256 && offset == position && size == min(32, truth[expert].count) && size > 0)
      for j in offset..<(offset + size) {
        precondition(truth[expert].remove(indices[j]) != nil)
      }
      position += size
    }
    precondition(truth.allSatisfy { $0.isEmpty })
  }
}
print("40 GPU routing cases passed")
