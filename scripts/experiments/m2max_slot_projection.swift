// Four private conversations use one immutable QKV matrix. All timings include GPU copy and scatter.
import CryptoKit
import Foundation
import Metal

enum ProbeError: Error { case input, command, mismatch }
guard CommandLine.arguments.count == 3, let device = MTLCreateSystemDefaultDevice(),
      device.name == "Apple M2 Max", let queue = device.makeCommandQueue() else { throw ProbeError.input }
let folder = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let reverse = CommandLine.arguments[2] == "reverse"
let hidden = 2048, features = 8192
func emit(_ value: [String: Any]) throws {
  var data = try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys])
  data.append(10)
  FileHandle.standardOutput.write(data)
}
func allocate(_ size: Int) throws -> MTLBuffer {
  guard let b = device.makeBuffer(length: size, options: .storageModeShared) else { throw ProbeError.command }
  return b
}
func load(_ name: String, _ size: Int) throws -> MTLBuffer {
  let data = try Data(contentsOf: folder.appendingPathComponent(name))
  guard data.count == size else { throw ProbeError.input }
  let b = try allocate(size)
  data.copyBytes(to: b.contents().assumingMemoryBound(to: UInt8.self), count: size)
  return b
}
let w = try load("weight", hidden * features / 2)
let scales = try load("scales", 2 * hidden * features / 64)
let biases = try load("biases", scales.length)
let options = MTLCompileOptions()
options.languageVersion = .version3_2
options.mathMode = .safe
let source = try String(contentsOf: folder.appendingPathComponent("slot.metal"), encoding: .utf8)
let library = try device.makeLibrary(source: source, options: options)
func pipeline(_ name: String) throws -> MTLComputePipelineState {
  guard let f = library.makeFunction(name: name) else { throw ProbeError.input }
  return try device.makeComputePipelineState(function: f)
}
let narrow = try pipeline("short_projection"), wide = try pipeline("long_projection")
let cases = [[31, 31, 31, 31], [29, 30, 31, 34], [29, 32, 33, 34]]
for order in (reverse ? Array(cases.reversed()) : cases) {
  let total = order.reduce(0, +)
  let inputs = try order.map { try allocate($0 * hidden * 4) }
  let reference = try order.map { try allocate($0 * features * 4) }
  let results = try order.map { try allocate($0 * features * 4) }
  let joinedInput = try allocate(total * hidden * 4), joinedOutput = try allocate(total * features * 4)
  for (slot, buffer) in inputs.enumerated() {
    let n = buffer.length / 4
    let x = buffer.contents().assumingMemoryBound(to: Float.self)
    for i in 0..<n { x[i] = Float(((i * (reverse ? 43 : 37) + i / 67 + slot * 61) % 257) - 128) / 128 }
  }
  func transfer(_ cmd: MTLCommandBuffer, gather: Bool) throws {
    guard let e = cmd.makeBlitCommandEncoder() else { throw ProbeError.command }
    var offset = 0
    for slot in order.indices {
      let buffer = gather ? inputs[slot] : results[slot]
      if gather {
        e.copy(from: buffer, sourceOffset: 0, to: joinedInput, destinationOffset: offset, size: buffer.length)
      } else {
        e.copy(from: joinedOutput, sourceOffset: offset, to: buffer, destinationOffset: 0, size: buffer.length)
      }
      offset += buffer.length
    }
    e.endEncoding()
  }
  func project(_ enc: MTLComputeCommandEncoder, _ x: MTLBuffer, _ y: MTLBuffer, _ rows: Int, wideTile: Bool) {
    var shape = SIMD3<UInt32>(UInt32(rows), UInt32(hidden), UInt32(features))
    enc.setComputePipelineState(wideTile ? wide : narrow)
    for (i, buf) in [w, scales, biases, x, y].enumerated() { enc.setBuffer(buf, offset: 0, index: i) }
    enc.setBytes(&shape, length: MemoryLayout.size(ofValue: shape), index: 5)
    let m = wideTile ? 64 : 32, n = wideTile ? 32 : 16
    enc.dispatchThreadgroups(MTLSize(width: ((rows + m - 1) / m) * (features / n), height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
  }
  func run(_ mode: String) throws -> Double {
    guard let cmd = queue.makeCommandBuffer() else { throw ProbeError.command }
    if mode != "separate" { try transfer(cmd, gather: true) }
    guard let enc = cmd.makeComputeCommandEncoder() else { throw ProbeError.command }
    if mode == "separate" {
      for slot in order.indices { project(enc, inputs[slot], reference[slot], order[slot], wideTile: false) }
    } else {
      project(enc, joinedInput, joinedOutput, total, wideTile: mode == "wide")
    }
    enc.endEncoding()
    if mode != "separate" { try transfer(cmd, gather: false) }
    cmd.commit()
    cmd.waitUntilCompleted()
    guard cmd.status == .completed, cmd.gpuEndTime > cmd.gpuStartTime else { throw cmd.error ?? ProbeError.command }
    return (cmd.gpuEndTime - cmd.gpuStartTime) * 1000
  }
  func measure(_ mode: String, warm: Bool) throws {
    let buffers = mode == "separate" ? reference : results
    for b in buffers { memset(b.contents(), 0xff, b.length) }
    let ms = try run(mode)
    var changed = [Int]()
    for slot in order.indices {
      let n = order[slot] * features
      let left = reference[slot].contents().assumingMemoryBound(to: UInt32.self)
      let right = buffers[slot].contents().assumingMemoryBound(to: UInt32.self)
      var different = 0
      for i in 0..<n {
        if left[i] != right[i] || !Float(bitPattern: right[i]).isFinite { different += 1 }
      }
      changed.append(different)
    }
    try emit(["widths": order, "mode": mode, "warmup": warm, "gpu_ms": ms, "different_per_slot": changed])
  }
  for mode in ["separate", "narrow", "wide"] { try measure(mode, warm: true) }
  let schedule = ["separate","narrow","wide","wide","narrow","separate",
                  "wide","separate","narrow","narrow","separate","wide"]
  for mode in (reverse ? Array(schedule.reversed()) : schedule) { try measure(mode, warm: false) }
  let hashes = reference.map { buf in
    SHA256.hash(data: Data(bytesNoCopy: buf.contents(), count: buf.length, deallocator: .none))
      .map { String(format: "%02x", $0) }.joined()
  }
  try emit(["widths": order, "slot_reference_sha256": hashes, "gather_bytes": joinedInput.length,
            "scatter_bytes": joinedOutput.length])
}
