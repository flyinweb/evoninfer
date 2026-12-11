// Measure the real 8192 by 2048 MLX Q4 projection and its exact FP32 tiles.
import CryptoKit
import Foundation
import Metal

enum ProbeError: Error { case input, command, mismatch }
let compact = CommandLine.arguments.count == 4 && CommandLine.arguments[3] == "compact"
let palette = CommandLine.arguments.count == 4 && CommandLine.arguments[3] == "palette"
let modeKey = palette ? "palette" : (compact ? "compacted" : "expanded")
guard (CommandLine.arguments.count == 3 || compact || palette), let device = MTLCreateSystemDefaultDevice(),
      device.name == "Apple M2 Max", let queue = device.makeCommandQueue() else {
  throw ProbeError.input
}
let folder = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let reverse = CommandLine.arguments[2] == "reverse"
let hidden = 2048, features = 8192, maxRows = 2048
func load(_ name: String, _ length: Int) throws -> MTLBuffer {
  let data = try Data(contentsOf: folder.appendingPathComponent(name))
  guard data.count == length, let buf = data.withUnsafeBytes({ bytes in
    device.makeBuffer(bytes: bytes.baseAddress!, length: length, options: .storageModeShared)
  }) else { throw ProbeError.input }
  return buf
}
func allocate(_ length: Int) throws -> MTLBuffer {
  guard let buf = device.makeBuffer(length: length, options: .storageModeShared) else {
    throw ProbeError.command
  }
  return buf
}
let w = try load("weight", hidden * features / 2)
let scales = try load("scales", 2 * hidden * features / 64)
let biases = try load("biases", scales.length)
let expanded = try palette ? w : allocate(compact ? w.length + scales.length + biases.length : features * hidden * 4)
let groupIds = try palette ? load("palette-ids", scales.length) : scales
let table: MTLBuffer
if palette {
  let attrs = try FileManager.default.attributesOfItem(atPath: folder.appendingPathComponent("palette-f32").path)
  guard let size = attrs[.size] as? NSNumber, size.intValue >= 64, size.intValue <= 65536 * 64,
        size.intValue % 64 == 0 else { throw ProbeError.input }
  table = try load("palette-f32", size.intValue)
} else {
  table = biases
}
let input = try allocate(maxRows * hidden * 4)
let ordinary = try allocate(maxRows * features * 4)
let prepared = try allocate(ordinary.length)
let code = try String(contentsOf: folder.appendingPathComponent("probe.metal"), encoding: .utf8)
let options = MTLCompileOptions()
options.languageVersion = .version3_2
options.mathMode = .safe
let library = try device.makeLibrary(source: code, options: options)
func pipeline(_ name: String) throws -> MTLComputePipelineState {
  guard let kernel = library.makeFunction(name: name) else { throw ProbeError.input }
  return try device.makeComputePipelineState(function: kernel)
}
let q4 = try pipeline("measured_q4")
let alternate = try pipeline(palette ? "measured_palette" : (compact ? "measured_packed" : "measured_expanded"))
func measure(_ body: (MTLComputeCommandEncoder) -> Void) throws -> Double {
  guard let cmd = queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() else {
    throw ProbeError.command
  }
  body(enc)
  enc.endEncoding()
  cmd.commit()
  cmd.waitUntilCompleted()
  guard cmd.status == .completed, cmd.gpuEndTime > cmd.gpuStartTime else {
    throw cmd.error ?? ProbeError.command
  }
  return (cmd.gpuEndTime - cmd.gpuStartTime) * 1000
}
func emit(_ value: [String: Any]) throws {
  var bytes = try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys])
  bytes.append(10)
  FileHandle.standardOutput.write(bytes)
}
if palette {
  try emit(["event": "prepared", "device": device.name, "reverse": reverse,
            "packed_bytes": w.length + scales.length + biases.length,
            "palette_bytes": w.length + groupIds.length + table.length])
} else {
  let pack = try pipeline(compact ? "pack_dense_q4" : "expand_q4")
  let prepMs = try measure { enc in
    enc.setComputePipelineState(pack)
    for (i, buffer) in [w, scales, biases, expanded].enumerated() {
      enc.setBuffer(buffer, offset: 0, index: i)
    }
    enc.dispatchThreads(MTLSize(width: expanded.length / 4, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
  }
  try emit(["event": "prepared", "device": device.name, "reverse": reverse,
            "packed_bytes": w.length + scales.length + biases.length, (compact ? "tile_bytes" : "expanded_bytes"): expanded.length,
            "prepare_gpu_ms": prepMs])
  let packedWords = w.contents().bindMemory(to: UInt8.self, capacity: w.length)
  let scaleBits = scales.contents().bindMemory(to: UInt16.self, capacity: scales.length / 2)
  let biasBits = biases.contents().bindMemory(to: UInt16.self, capacity: biases.length / 2)
  let tiles = expanded.contents().assumingMemoryBound(to: Float.self)
  let words = expanded.contents().assumingMemoryBound(to: UInt32.self)
  var wrong = 0
  for out in 0..<features {
    for group in 0..<(hidden / 64) {
      let g = out * (hidden / 64) + group
      if compact {
        let start = ((out / 32) * (hidden / 64) + group) * 288
        let row = out % 32, meta = UInt32(scaleBits[g]) | (UInt32(biasBits[g]) << 16)
        let bytes = UnsafeRawPointer(expanded.contents())
        if words[start + 256 + row] != meta ||
            memcmp(bytes + (start + row * 4) * 4, packedWords + g * 32, 16) != 0 ||
            memcmp(bytes + (start + 128 + row * 4) * 4, packedWords + g * 32 + 16, 16) != 0 {
          wrong += 64
        }
        continue
      }
      let scale = Float(bitPattern: UInt32(scaleBits[g]) << 16)
      let bias = Float(bitPattern: UInt32(biasBits[g]) << 16)
      let base = ((out / 32) * (hidden / 64) + group) * 2048 + (out % 32) * 64
      for col in 0..<64 {
        let byte = packedWords[g * 32 + col / 2]
        let code = (byte >> (4 * (col % 2))) & 15
        if bias.addingProduct(Float(code), scale).bitPattern != tiles[base + col].bitPattern {
          wrong += 1
        }
      }
    }
  }
  try emit(["event": "weights", "compared": features * hidden, "different": wrong])
  guard wrong == 0 else { throw ProbeError.mismatch }
}
let x = input.contents().bindMemory(to: Float.self, capacity: maxRows * hidden)
func run(rows: Int, cached: Bool) throws -> Double {
  var shape = SIMD3<UInt32>(UInt32(rows), UInt32(hidden), UInt32(features))
  return try measure { enc in
    enc.setComputePipelineState(cached ? alternate : q4)
    enc.setBuffer(cached ? expanded : w, offset: 0, index: 0)
    if !cached || compact || palette {
      enc.setBuffer(cached ? groupIds : scales, offset: 0, index: 1)
      enc.setBuffer(cached ? table : biases, offset: 0, index: 2)
    }
    enc.setBuffer(input, offset: 0, index: 3)
    enc.setBuffer(cached ? prepared : ordinary, offset: 0, index: 4)
    enc.setBytes(&shape, length: MemoryLayout.size(ofValue: shape), index: 5)
    enc.dispatchThreadgroups(MTLSize(width: ((rows + 63) / 64) * (features / 32), height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
  }
}
for rows in (reverse ? [2048, 1189, 512] : [512, 1189, 2048]) {
  let count = rows * features, bytes = count * 4
  for i in 0..<(rows * hidden) {
    let v = ((i * (reverse ? 41 : 37) + i / 67 + rows) % 257) - 128
    x[i] = Float(v) / 128
  }
  memset(ordinary.contents(), 0xff, bytes)
  memset(prepared.contents(), 0x7f, bytes)
  for choice in [reverse, !reverse] {
    let ms = try run(rows: rows, cached: choice)
    try emit(["event": "warmup", "rows": rows, modeKey: choice, "gpu_ms": ms])
  }
  let control = ordinary.contents().bindMemory(to: Float.self, capacity: count)
  let finite = (0..<count).allSatisfy { control[$0].isFinite }
  let same = memcmp(ordinary.contents(), prepared.contents(), bytes) == 0
  try emit(["event": "oracle", "rows": rows, "output_count": count, "finite": finite, "same_bits": same])
  guard finite, same else { throw ProbeError.mismatch }
  let hash = SHA256.hash(data: Data(bytesNoCopy: ordinary.contents(), count: bytes, deallocator: .none))
    .map { String(format: "%02x", $0) }.joined()
  for mode in [reverse, !reverse, !reverse, reverse, !reverse, reverse, reverse, !reverse] {
    let ms = try run(rows: rows, cached: mode)
    let identical = memcmp(ordinary.contents(), prepared.contents(), bytes) == 0
    try emit(["event": "timing", "rows": rows, modeKey: mode, "gpu_ms": ms, "same_bits": identical])
    guard identical else { throw ProbeError.mismatch }
  }
  try emit(["event": "complete", "rows": rows, "sha256": hash])
}
