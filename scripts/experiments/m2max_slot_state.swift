// Exercise a real Qwen4 GDN boundary with four private, persistent slots.
import CryptoKit
import Foundation
import Metal

enum ProbeError: Error { case configuration, buffer, command }
func require<T>(_ value: T?) throws -> T {
  guard let value else { throw ProbeError.configuration }
  return value
}
let gpu = try require(MTLCreateSystemDefaultDevice())
let directStudy = CommandLine.arguments.count == 5
let slotCount = directStudy ? try require(Int(CommandLine.arguments[4])) : 4
guard (2...4).contains(slotCount), (directStudy || CommandLine.arguments.count == 4), gpu.name == "Apple M2 Max" else { throw ProbeError.configuration }
let queue = try require(gpu.makeCommandQueue())
let directory = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let archive = try gpu.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[2]))
let reverse = CommandLine.arguments[3] == "reverse"
let options = MTLCompileOptions()
options.languageVersion = .version3_2
options.mathMode = .safe
let q4 = try gpu.makeLibrary(source: String(contentsOf: directory.appendingPathComponent("slot.metal"), encoding: .utf8),
                             options: options)
let hidden = 2048, features = 8192, heads = 32, headWidth = 128, capacity = 40
let widths = [[29, 30, 31, 34], [31, 32, 34, 29]].map { Array($0.prefix(slotCount)) }
let positions = [39, 80, 167, 306]
let mutatedSlot = 1

func emit(_ value: [String: Any]) throws {
  var data = try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys])
  data.append(10)
  FileHandle.standardOutput.write(data)
}
func buffer(_ bytes: Int) throws -> MTLBuffer {
  guard let b = gpu.makeBuffer(length: bytes, options: .storageModeShared) else { throw ProbeError.buffer }
  return b
}
func load(_ file: String, _ bytes: Int) throws -> MTLBuffer {
  let data = try Data(contentsOf: directory.appendingPathComponent(file))
  guard data.count == bytes else { throw ProbeError.buffer }
  let b = try buffer(bytes)
  data.copyBytes(to: b.contents().assumingMemoryBound(to: UInt8.self), count: bytes)
  return b
}
func function(_ lib: MTLLibrary, _ name: String) throws -> MTLComputePipelineState {
  guard let f = lib.makeFunction(name: name) else { throw ProbeError.configuration }
  return try gpu.makeComputePipelineState(function: f)
}
let narrow = try function(q4, "short_projection"), wide = try function(q4, "long_projection")
let direct = directStudy ? try function(q4, "direct_slot_projection") : nil
let conv = try function(archive, "mk_gdn_conv_silu_parallel32")
let tail = try function(archive, "mk_gdn_ring_update_tail")
let delta = try function(archive, "mk_m1_gdn_prefill_c8_8s_4dv")
let convWeight = try load("conv1d.weight", features * 4 * 2)
let decay = try load("A_log", heads * 2), bias = try load("dt_bias", heads * 2)
func matrix(_ prefix: String, _ columns: Int) throws -> [MTLBuffer] {
  try [load(prefix + "weight", columns * hidden / 2),
       load(prefix + "scales", columns * hidden / 64 * 2), load(prefix + "biases", columns * hidden / 64 * 2)]
}
let projection = try matrix("", features), aGate = try matrix("in_proj_a.", heads), bGate = try matrix("in_proj_b.", heads)

// Byte-for-byte mirror of MK in kernels.metal and Params in gpu.zig.
struct Params {
  var w, s, b: UInt64
  var rows, row0, pos, padR, x, xs, y, ys, z, zs: UInt32
  var n, m, dtype, bits, group, sdtype, bdtype, flags: UInt32
  var heads, kvHeads, dim, window, capacity, taps, rot, every: UInt32
  var kind, actA, actB, padK: UInt32
  var eps, scale, padF0, padF1: Float
  init() {
    (w,s,b) = (0,0,0)
    (rows,row0,pos,padR,x,xs,y,ys,z,zs) = (0,0,0,0,0,0,0,0,0,0)
    (n,m,dtype,bits,group,sdtype,bdtype,flags) = (0,0,0,0,0,0,0,0)
    (heads,kvHeads,dim,window,capacity,taps,rot,every) = (0,0,0,0,0,0,0,0)
    (kind,actA,actB,padK) = (0,0,0,0)
    (eps,scale,padF0,padF1) = (0,0,0,0)
  }
}
guard MemoryLayout<Params>.size == 160 else { throw ProbeError.configuration }
func groups(_ n: Int) -> MTLSize { MTLSize(width: n, height: 1, depth: 1) }
func encoder(_ cmd: MTLCommandBuffer) throws -> MTLComputeCommandEncoder {
  guard let enc = cmd.makeComputeCommandEncoder() else { throw ProbeError.command }
  return enc
}
func blitter(_ cmd: MTLCommandBuffer) throws -> MTLBlitCommandEncoder {
  guard let enc = cmd.makeBlitCommandEncoder() else { throw ProbeError.command }
  return enc
}
func project(_ enc: MTLComputeCommandEncoder, _ weights: [MTLBuffer], _ x: MTLBuffer,
             _ y: MTLBuffer, at offset: Int = 0, rows: Int, columns: Int, packed: Bool) {
  let m = packed ? 64 : 32, n = packed ? 32 : 16
  var shape = SIMD3<UInt32>(UInt32(rows), UInt32(hidden), UInt32(columns))
  enc.setComputePipelineState(packed ? wide : narrow)
  for (i, b) in (weights + [x, y]).enumerated() { enc.setBuffer(b, offset: i == 4 ? offset * 4 : 0, index: i) }
  enc.setBytes(&shape, length: MemoryLayout.size(ofValue: shape), index: 5)
  enc.dispatchThreadgroups(groups(((rows + m - 1) / m) * (columns / n)), threadsPerThreadgroup: groups(64))
}
func recurrentOp(_ enc: MTLComputeCommandEncoder, _ kernel: MTLComputePipelineState,
                 _ buffers: [MTLBuffer], _ params: inout Params, _ threadgroups: Int) {
  enc.setComputePipelineState(kernel)
  for (i, b) in buffers.enumerated() { enc.setBuffer(b, offset: 0, index: i) }
  enc.setBytes(&params, length: MemoryLayout<Params>.size, index: 8)
  enc.dispatchThreadgroups(groups(threadgroups), threadsPerThreadgroup: groups(256))
}
func initialize(_ b: MTLBuffer, seed: Int, multiplier: Int) {
  let p = b.contents().assumingMemoryBound(to: Float.self)
  for i in 0..<(b.length / 4) { p[i] = Float((i * multiplier + i / 67 + seed) % 257 - 128) / 128 }
}
struct PrivateState {
  let ring, recurrent: MTLBuffer
  init(slot: Int) throws {
    ring = try buffer(capacity * features * 4)
    recurrent = try buffer(heads * headWidth * headWidth * 4)
    initialize(ring, seed: slot * 37 + 51, multiplier: 7)
    initialize(recurrent, seed: slot * 37 + 67, multiplier: 3)
  }
}
struct Turn {
  let rows, convolution, a, b, answer: Int
  let input, arena: MTLBuffer
  init(slot: Int, step: Int, perturb: Bool) throws {
    rows = widths[step][slot]
    convolution = rows * features
    a = 2 * convolution
    b = a + rows * heads
    answer = b + rows * heads
    input = try buffer(rows * hidden * 4)
    arena = try buffer((answer + rows * heads * headWidth) * 4)
    let salt = perturb && step == 0 && slot == mutatedSlot ? 101 : 0
    initialize(input, seed: slot * 61 + step * 19 + salt, multiplier: reverse ? 43 : 37)
    memset(arena.contents(), 0xff, arena.length)
  }
}
struct SlotDigest: Equatable {
  let arena, output, ring, state: String
  let nonfinite: Int
  var json: [String: Any] {
    ["arena": arena, "output": output, "ring": ring, "state": state, "nonfinite_words": nonfinite]
  }
}
func digest(_ b: MTLBuffer, at first: Int = 0) -> String {
  let data = Data(bytesNoCopy: b.contents().advanced(by: first * 4), count: b.length - first * 4, deallocator: .none)
  return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}
func summarize(_ turn: Turn, _ slot: PrivateState) -> SlotDigest {
  var invalid = 0
  for b in [turn.arena, slot.recurrent, slot.ring] {
    let p = b.contents().assumingMemoryBound(to: Float.self)
    for i in 0..<(b.length / 4) where !p[i].isFinite { invalid += 1 }
  }
  return SlotDigest(arena: digest(turn.arena), output: digest(turn.arena, at: turn.answer),
                    ring: digest(slot.ring), state: digest(slot.recurrent), nonfinite: invalid)
}
func run(mode: String, perturb: Bool, trial: Int) throws -> [[SlotDigest]] {
  let privateStates = try (0..<slotCount).map { try PrivateState(slot: $0) }
  var digests = [[SlotDigest]]()
  for step in widths.indices {
    let turns = try (0..<slotCount).map { try Turn(slot: $0, step: step, perturb: perturb) }
    let total = widths[step].reduce(0, +)
    guard let cmd = queue.makeCommandBuffer() else { throw ProbeError.command }
    if mode == "direct" {
      let enc = try encoder(cmd)
      enc.setComputePipelineState(try require(direct))
      for (i, b) in projection.enumerated() { enc.setBuffer(b, offset: 0, index: i) }
      var ends = SIMD4<UInt32>(repeating: UInt32(total))
      var row = 0
      for i in 0..<4 {
        // Empty lanes bind a valid buffer; the cumulative bounds guard every access.
        let t = turns[min(i, slotCount - 1)]
        enc.setBuffer(t.input, offset: 0, index: 3 + i)
        enc.setBuffer(t.arena, offset: 0, index: 7 + i)
        if i < slotCount {
          row += t.rows
          ends[i] = UInt32(row)
        }
      }
      enc.setBytes(&ends, length: MemoryLayout.size(ofValue: ends), index: 11)
      enc.dispatchThreadgroups(groups(((total + 63) / 64) * (features / 32)), threadsPerThreadgroup: groups(64))
      enc.endEncoding()
    } else if mode == "packed" {
      let x = try buffer(total * hidden * 4), y = try buffer(total * features * 4)
      let gather = try blitter(cmd)
      var row = 0
      for t in turns {
        gather.copy(from: t.input, sourceOffset: 0, to: x, destinationOffset: row * hidden * 4, size: t.input.length)
        row += t.rows
      }
      gather.endEncoding()
      let enc = try encoder(cmd)
      project(enc, projection, x, y, rows: total, columns: features, packed: true)
      enc.endEncoding()
      let scatter = try blitter(cmd)
      row = 0
      for t in turns {
        scatter.copy(from: y, sourceOffset: row * features * 4, to: t.arena, destinationOffset: 0, size: t.rows * features * 4)
        row += t.rows
      }
      scatter.endEncoding()
    } else {
      let enc = try encoder(cmd)
      for t in turns { project(enc, projection, t.input, t.arena, rows: t.rows, columns: features, packed: false) }
      enc.endEncoding()
    }
    let enc = try encoder(cmd)
    for (i, t) in turns.enumerated() {
      let slot = privateStates[i]
      project(enc, aGate, t.input, t.arena, at: t.a, rows: t.rows, columns: heads, packed: false)
      project(enc, bGate, t.input, t.arena, at: t.b, rows: t.rows, columns: heads, packed: false)
      var c = Params()
      c.rows = UInt32(t.rows)
      c.pos = UInt32(positions[i] + (step == 0 ? 0 : widths[0][i]))
      c.n = UInt32(features)
      c.xs = c.n
      c.y = UInt32(t.convolution)
      c.ys = c.n
      c.dtype = 2
      c.capacity = UInt32(capacity)
      c.taps = 4
      recurrentOp(enc, conv, [slot.ring, convWeight, t.arena], &c, ((t.rows + 31) / 32) * features / 256)
      c.rows = 3
      c.row0 = UInt32(t.rows - 3)
      recurrentOp(enc, tail, [slot.ring, t.arena], &c, 3 * features / 256)
      var g = Params()
      g.rows = UInt32(t.rows)
      g.dtype = 2
      g.sdtype = 2
      g.x = UInt32(t.convolution)
      g.xs = UInt32(features)
      g.y = UInt32(t.a)
      g.z = UInt32(t.b)
      g.ys = UInt32(heads)
      g.zs = g.ys
      g.every = UInt32(t.answer)
      g.padK = UInt32(heads * headWidth)
      g.heads = UInt32(heads)
      g.kvHeads = 16
      g.dim = UInt32(headWidth)
      g.m = g.dim
      g.eps = 1e-6
      recurrentOp(enc, delta, [decay, bias, t.arena, slot.recurrent], &g, heads * headWidth / 32)
    }
    enc.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()
    guard cmd.status == .completed, cmd.gpuEndTime > cmd.gpuStartTime else { throw cmd.error ?? ProbeError.command }
    let states = zip(turns, privateStates).map(summarize)
    try emit(["event": "turn", "trial": trial, "mode": mode,
              "perturb": perturb, "turn": step + 1, "widths": widths[step],
              "gpu_ms": (cmd.gpuEndTime - cmd.gpuStartTime) * 1000, "slots": states.map(\.json)])
    digests.append(states)
  }
  return digests
}

var reference = [[SlotDigest]](), paired = true, repeatable = true, finite = true, isolated = true, affected = true
for trial in 0...4 {
  let perturb = trial == 4
  var values = [String: [[SlotDigest]]]()
  let modes = directStudy ? ["separate", "packed", "direct"] : ["separate", "packed"]
  let shift = directStudy ? trial % modes.count : 0
  var order = Array(modes[shift...] + modes[..<shift])
  if (directStudy ? reverse : ((trial % 2 != 0) != reverse)) { order.reverse() }
  for mode in order {
    values[mode] = try run(mode: mode, perturb: perturb, trial: trial)
  }
  guard let separate = values["separate"], let combined = values[directStudy ? "direct" : "packed"] else {
    throw ProbeError.configuration
  }
  for result in values.values {
    paired = paired && separate == result
    finite = finite && result.joined().allSatisfy { $0.nonfinite == 0 }
  }
  if trial == 0 { reference = separate }
  if !perturb { repeatable = repeatable && separate == reference }
  if perturb {
    for step in widths.indices {
      for i in 0..<slotCount where i != mutatedSlot { isolated = isolated && combined[step][i] == reference[step][i] }
      affected = affected && combined[step][mutatedSlot].output != reference[step][mutatedSlot].output
    }
  }
}
try emit(["event": "verdict", "matched_all_serial_bytes": paired, "repeatable": repeatable,
          "all_finite": finite, "other_slots_unchanged": isolated, "changed_slot_both_turns": affected])
