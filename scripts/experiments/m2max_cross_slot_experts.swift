// Replay the reference Mac's layer-zero Q4 gate/up kernels on real per-lane buffers.
import Foundation
import Metal

enum ProbeError: Error { case arguments, device, buffer, pipeline, command, shape }

func require<T>(_ value: T?, _ error: ProbeError) throws -> T {
    guard let value else { throw error }
    return value
}

let args = CommandLine.arguments
guard args.count == 5, let lanes = Int(args[3]), (2...4).contains(lanes),
      ["forward", "reverse"].contains(args[4]) else { throw ProbeError.arguments }
let directory = URL(fileURLWithPath: args[1], isDirectory: true)
let device = try require(MTLCreateSystemDefaultDevice(), .device)
guard device.name == "Apple M2 Max" else { throw ProbeError.device }
let queue = try require(device.makeCommandQueue(), .device)
let library = try device.makeLibrary(URL: URL(fileURLWithPath: args[2]))
let rows = 31, hidden = 2048, experts = 256, topK = 8, inter = 512
let outputWidth = topK * inter

func buffer(_ size: Int) throws -> MTLBuffer {
    try require(device.makeBuffer(length: size, options: .storageModeShared), .buffer)
}
func data(_ name: String, _ size: Int) throws -> Data {
    let value = try Data(contentsOf: directory.appendingPathComponent(name), options: .mappedIfSafe)
    guard value.count == size else { throw ProbeError.shape }
    return value
}
func pipeline(_ name: String) throws -> MTLComputePipelineState {
    try device.makeComputePipelineState(function: require(library.makeFunction(name: name), .pipeline))
}
func emit(_ value: [String: Any]) throws {
    var json = try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys])
    json.append(10)
    FileHandle.standardOutput.write(json)
}
let grouping = try pipeline("mk_mlx_moe_group_routes_tasks_b4_wide")
let kernels = try [
    "mk_mlx_moe_gate_up_q4_sk2_64_wb1_fp32_al16",
    "mk_mlx_moe_gate_up_q4_sk2_64_wb2_fp32_al16",
    "mk_mlx_moe_gate_up_q4_sk2_64_wb3_fp32_al16",
    "mk_mlx_moe_gate_up_q4_wb4_regmma_fp32",
].map(pipeline)

var weights: [MTLBuffer] = []
for matrix in ["gate_proj", "up_proj"] {
    for (field, size) in [("weight", experts * inter * hidden / 2),
                          ("scales", experts * inter * hidden / 64 * 2),
                          ("biases", experts * inter * hidden / 64 * 2)] {
        let bytes = try data(matrix + "." + field, size)
        let destination = try buffer(size)
        bytes.copyBytes(to: destination.contents().assumingMemoryBound(to: UInt8.self), count: size)
        weights.append(destination)
    }
}

// Layouts match Params, Mat and ParamsX in src/mega/gpu.zig.
struct Params {
    var w: UInt64 = 0, s: UInt64 = 0, b: UInt64 = 0
    var rows: UInt32 = 0, row0: UInt32 = 0, pos: UInt32 = 0, padR: UInt32 = 0
    var x: UInt32 = 0, xs: UInt32 = 0, y: UInt32 = 0, ys: UInt32 = 0, z: UInt32 = 0, zs: UInt32 = 0
    var n: UInt32 = 0, m: UInt32 = 0, dtype: UInt32 = 0, bits: UInt32 = 0, group: UInt32 = 0
    var sdtype: UInt32 = 0, bdtype: UInt32 = 0, flags: UInt32 = 0
    var heads: UInt32 = 0, kvHeads: UInt32 = 0, dim: UInt32 = 0, window: UInt32 = 0
    var capacity: UInt32 = 0, taps: UInt32 = 0, rot: UInt32 = 0, every: UInt32 = 0
    var kind: UInt32 = 0, actA: UInt32 = 0, actB: UInt32 = 0, padK: UInt32 = 0
    var eps: Float = 0, scale: Float = 0, padF0: Float = 0, padF1: Float = 0
}
struct Mat {
    var w: UInt64 = 0, s: UInt64 = 0, b: UInt64 = 0
    var m: UInt32 = 0, y: UInt32 = 0, ys: UInt32 = 0, sdtype: UInt32 = 0, bdtype: UInt32 = 0, pad: UInt32 = 0
}
struct ParamsX {
    var p = Params()
    var gate = Mat(m: 512, sdtype: 2, bdtype: 2), up = Mat(m: 512, sdtype: 2, bdtype: 2)
    var unused0 = Mat(), unused1 = Mat(), unused2 = Mat(), unused3 = Mat()
    var count: UInt32 = 0, actA: UInt32 = 0, actB: UInt32 = 0, kind: UInt32 = 0
}
guard MemoryLayout<Params>.size == 160, MemoryLayout<ParamsX>.size == 464 else { throw ProbeError.shape }

struct Arena {
    let count: Int, routesOffset: Int, outputOffset: Int, bytes: MTLBuffer, tasks: MTLBuffer
    init(_ n: Int) throws {
        count = n
        routesOffset = n * hidden * 4
        outputOffset = routesOffset + n * topK * 4
        bytes = try buffer(outputOffset + n * outputWidth * 4)
        tasks = try buffer(6400 * 4)
    }
    func poison() { memset(bytes.contents() + outputOffset, 0xff, count * outputWidth * 4) }
    func encode(_ cmd: MTLCommandBuffer) throws {
        let enc = try require(cmd.makeComputeCommandEncoder(dispatchType: .concurrent), .command)
        let unit = MTLSize(width: 1, height: 1, depth: 1)
        var g = Params(rows: UInt32(count), padR: 128, x: UInt32(routesOffset / 4), xs: 8,
                       heads: 8, dim: 256, taps: 256, kind: 16)
        enc.setComputePipelineState(grouping)
        enc.setBuffer(bytes, offset: 0, index: 0)
        enc.setBuffer(tasks, offset: 0, index: 1)
        enc.setBytes(&g, length: MemoryLayout<Params>.size, index: 8)
        enc.dispatchThreadgroups(unit, threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)
        var xp = ParamsX()
        xp.p = Params(rows: UInt32(count), xs: 2048, y: UInt32(outputOffset / 4), ys: 4096,
                      z: UInt32(routesOffset / 4), zs: 8, n: 2048, m: 512, bits: 4, group: 64, heads: 8, dim: 256)
        for (i, b) in (weights + [bytes, tasks]).enumerated() { enc.setBuffer(b, offset: 0, index: i) }
        enc.setBytes(&xp, length: MemoryLayout<ParamsX>.size, index: 8)
        for (i, offset) in [0, 12, 24, 112].enumerated() {
            enc.setComputePipelineState(kernels[i])
            enc.dispatchThreadgroups(indirectBuffer: tasks, indirectBufferOffset: offset,
                                     threadsPerThreadgroup: MTLSize(width: i == 0 ? 32 : 128, height: 1, depth: 1))
        }
        enc.endEncoding()
    }
}
var inputs: [Arena] = [], references: [[Float]] = []
for i in 1...lanes {
    let input = try Arena(rows)
    let x = try data("lane-\(i)-x", rows * hidden * 4)
    let routes = try data("lane-\(i)-routes", rows * topK * 4)
    x.copyBytes(to: input.bytes.contents().assumingMemoryBound(to: UInt8.self), count: x.count)
    routes.copyBytes(to: (input.bytes.contents() + input.routesOffset).assumingMemoryBound(to: UInt8.self), count: routes.count)
    references.append(try data("lane-\(i)-out", rows * outputWidth * 4).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) })
    inputs.append(input)
}
let combined = try Arena(lanes * rows)

func run(_ pooled: Bool, pair: Int, warmup: Bool) throws {
    inputs.forEach { $0.poison() }
    if pooled { combined.poison() }
    let start = DispatchTime.now().uptimeNanoseconds
    let cmd = try require(queue.makeCommandBuffer(), .command)
    if pooled {
        let pack = try require(cmd.makeBlitCommandEncoder(), .command)
        for (i, a) in inputs.enumerated() {
            pack.copy(from: a.bytes, sourceOffset: 0, to: combined.bytes, destinationOffset: i * rows * hidden * 4,
                      size: rows * hidden * 4)
            pack.copy(from: a.bytes, sourceOffset: a.routesOffset, to: combined.bytes,
                      destinationOffset: combined.routesOffset + i * rows * topK * 4, size: rows * topK * 4)
        }
        pack.endEncoding()
        try combined.encode(cmd)
        let scatter = try require(cmd.makeBlitCommandEncoder(), .command)
        for (i, a) in inputs.enumerated() {
            scatter.copy(from: combined.bytes, sourceOffset: combined.outputOffset + i * rows * outputWidth * 4,
                         to: a.bytes, destinationOffset: a.outputOffset, size: rows * outputWidth * 4)
        }
        scatter.endEncoding()
    } else {
        for a in inputs { try a.encode(cmd) }
    }
    let submitted = DispatchTime.now().uptimeNanoseconds
    cmd.commit()
    cmd.waitUntilCompleted()
    let done = DispatchTime.now().uptimeNanoseconds
    guard cmd.status == .completed else { throw cmd.error ?? ProbeError.command }
    let decisions: [[String: Any]] = inputs.enumerated().map { i, a in
        let actual = (a.bytes.contents() + a.outputOffset).assumingMemoryBound(to: Float.self)
        var maxError: Float = 0, maxReference: Float = 0, differing = 0, outside = 0, nonfinite = 0
        for (j, expected) in references[i].enumerated() {
            let value = actual[j]
            guard expected.isFinite && value.isFinite else { nonfinite += 1; continue }
            let diff = abs(value - expected)
            maxError = max(maxError, diff)
            maxReference = max(maxReference, abs(expected))
            if value.bitPattern != expected.bitPattern { differing += 1 }
            if diff > 0.0001 + 0.001 * abs(expected) { outside += 1 }
        }
        return ["ticket": i + 1, "values": references[i].count, "bit_differences": differing,
                "nonfinite": nonfinite, "outside_tolerance": outside, "max_abs_error": maxError,
                "max_abs_reference": maxReference]
    }
    let tables = pooled ? [combined] : inputs
    let buckets = tables.map { a in Array(UnsafeBufferPointer(start: a.tasks.contents().assumingMemoryBound(to: UInt32.self) + 24, count: 4)) }
    try emit(["pooled": pooled, "pair": pair, "warmup": warmup, "lanes": lanes,
              "gpu_ms": (cmd.gpuEndTime - cmd.gpuStartTime) * 1000,
              "wall_ms": Double(done - submitted) / 1e6, "including_encode_ms": Double(done - start) / 1e6,
              "buckets": buckets, "verdicts": decisions])
}
let reversed = args[4] == "reverse"
for pair in 0...6 {
    let pooledFirst = (pair % 2 == 1) != reversed
    try run(pooledFirst, pair: pair, warmup: pair == 0)
    try run(!pooledFirst, pair: pair, warmup: pair == 0)
}
