// Compare the production Q4 tile, dense MPS, BLAS and disjoint CPU/GPU output columns.
import Accelerate
import CryptoKit
import Foundation
import Metal
import MetalPerformanceShaders

enum ProbeFailure: Error { case inputs, allocation, gpu, invalidOutput }
guard CommandLine.arguments.count == 3, let device = MTLCreateSystemDefaultDevice(),
      device.name == "Apple M2 Max", MPSSupportsMTLDevice(device), let queue = device.makeCommandQueue() else { throw ProbeFailure.inputs }
let folder = URL(fileURLWithPath: CommandLine.arguments[1])
let reverse = CommandLine.arguments[2] == "reverse"
let hidden = 2048, features = 8192, maxRows = 2048
func buffer(_ bytes: Int) throws -> MTLBuffer {
  guard let result = device.makeBuffer(length: bytes, options: .storageModeShared) else { throw ProbeFailure.allocation }
  return result
}
func load(_ name: String, _ size: Int) throws -> MTLBuffer {
  let bytes = try Data(contentsOf: folder.appendingPathComponent(name))
  guard bytes.count == size else { throw ProbeFailure.inputs }
  let result = try buffer(size)
  bytes.copyBytes(to: result.contents().assumingMemoryBound(to: UInt8.self), count: size)
  return result
}
func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) * 1e-6 }
func emit(_ value: [String: Any]) throws {
  var raw = try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys])
  raw.append(10)
  FileHandle.standardOutput.write(raw)
}
func hash(_ buf: MTLBuffer, count: Int) -> String {
  SHA256.hash(data: Data(bytesNoCopy: buf.contents(), count: count, deallocator: .none)).map { String(format: "%02x", $0) }.joined()
}
let w = try load("weight", hidden * features / 2)
let s = try load("scales", hidden * features / 32)
let b = try load("biases", s.length)
let weight = try buffer(hidden * features * 4), source = try buffer(maxRows * hidden * 4)
let reference = try buffer(maxRows * features * 4), result = try buffer(reference.length)
let cpuPart = try buffer(maxRows * (features / 4) * 4)
let wf = weight.contents().assumingMemoryBound(to: Float.self), codes = w.contents().assumingMemoryBound(to: UInt8.self)
let scales = s.contents().assumingMemoryBound(to: UInt16.self), biases = b.contents().assumingMemoryBound(to: UInt16.self)
let prep = now()
for group in 0..<(hidden * features / 64) {
  let sc = Float(bitPattern: UInt32(scales[group]) << 16), bias = Float(bitPattern: UInt32(biases[group]) << 16)
  for j in 0..<32 {
    let packed = codes[group * 32 + j], col = group * 64 + 2 * j
    wf[col] = bias.addingProduct(Float(packed & 15), sc)
    wf[col + 1] = bias.addingProduct(Float(packed >> 4), sc)
  }
}
let prepMs = now() - prep
try emit(["event": "prepared", "expanded_bytes": weight.length, "original_bytes": w.length + s.length + b.length, "prepare_cpu_ms": prepMs, "dense_sha256": hash(weight, count: weight.length), "reverse": reverse, "device": device.name])
let metalSource = try String(contentsOf: folder.appendingPathComponent("cooperative.metal"), encoding: .utf8)
let options = MTLCompileOptions()
options.languageVersion = .version3_2
options.mathMode = .safe
let library = try device.makeLibrary(source: metalSource, options: options)
guard let function = library.makeFunction(name: "cooperative_q4") else { throw ProbeFailure.inputs }
let kernel = try device.makeComputePipelineState(function: function)
let x = source.contents().assumingMemoryBound(to: Float.self)
let cpu = cpuPart.contents().assumingMemoryBound(to: Float.self)
let output = result.contents().assumingMemoryBound(to: Float.self)
func matrix(_ buffer: MTLBuffer, _ rows: Int, _ cols: Int) -> MPSMatrix {
  let d = MPSMatrixDescriptor(rows: rows, columns: cols, rowBytes: cols * 4, dataType: .float32)
  return MPSMatrix(buffer: buffer, descriptor: d)
}
let rhs = matrix(weight, features, hidden)
func compare(_ rows: Int) throws -> [String: Any] {
  let ref = reference.contents().assumingMemoryBound(to: Float.self)
  var changed = 0, rowIDs = 0, maximum = 0.0, sum = 0.0, norm = 0.0
  for r in 0..<rows {
    let start = r * features
    var refMax = start, gotMax = start
    for i in start..<(start + features) {
      guard ref[i].isFinite, output[i].isFinite else { throw ProbeFailure.invalidOutput }
      if ref[i].bitPattern != output[i].bitPattern { changed += 1 }
      let d = Double(output[i]) - Double(ref[i])
      maximum = max(maximum, abs(d))
      sum += d * d
      norm += Double(ref[i]) * Double(ref[i])
      if ref[i] > ref[refMax] { refMax = i }
      if output[i] > output[gotMax] { gotMax = i }
    }
    if refMax != gotMax { rowIDs += 1 }
  }
  return ["changed_words": changed, "max_abs": maximum, "relative_l2": sqrt(sum / max(norm, 1e-300)), "changed_row_argmax": rowIDs, "words": rows * features]
}
enum Route: String, CaseIterable { case native, mps, blas, split8, split4 }
for rows in (reverse ? [2048, 1189, 512] : [512, 1189, 2048]) {
  for i in 0..<(rows * hidden) { x[i] = Float(((i * (reverse ? 41 : 37) + i / 67 + rows) % 257) - 128) / 128 }
  let lhs = matrix(source, rows, hidden), dst = matrix(result, rows, features)
  let product = MPSMatrixMultiplication(device: device, transposeLeft: false, transposeRight: true, resultRows: rows, resultColumns: features, interiorColumns: hidden, alpha: 1, beta: 0)
  func run(_ mode: Route, into destination: MTLBuffer) throws -> [String: Any] {
    let cols: Int
    switch mode { case .split8: cols = features / 8; case .split4: cols = features / 4; case .blas: cols = features; default: cols = 0 }
    let start = now()
    var command: MTLCommandBuffer?
    if mode != .blas {
      guard let cmd = queue.makeCommandBuffer() else { throw ProbeFailure.gpu }
      if mode == .mps {
        product.encode(commandBuffer: cmd, leftMatrix: lhs, rightMatrix: rhs, resultMatrix: dst)
      } else {
        guard let enc = cmd.makeComputeCommandEncoder() else { throw ProbeFailure.gpu }
        enc.setComputePipelineState(kernel)
        for (i, buf) in [w, s, b, source, destination].enumerated() { enc.setBuffer(buf, offset: 0, index: i) }
        var shape = SIMD2<UInt32>(UInt32(rows), UInt32(cols))
        enc.setBytes(&shape, length: MemoryLayout.size(ofValue: shape), index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (rows + 63) / 64 * ((features - cols) / 32), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()
      }
      cmd.commit()
      command = cmd
    }
    let cpuStart = now()
    if cols > 0 {
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, Int32(rows), Int32(cols), Int32(hidden), 1, x, Int32(hidden), wf, Int32(hidden), 0, cols == features ? output : cpu, Int32(cols))
    }
    let cpuMs = now() - cpuStart
    var gpuMs = 0.0
    if let cmd = command {
      cmd.waitUntilCompleted()
      guard cmd.status == .completed, cmd.gpuEndTime > cmd.gpuStartTime else { throw cmd.error ?? ProbeFailure.gpu }
      gpuMs = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000
    }
    let mergeStart = now()
    if cols > 0 && cols < features {
      for r in 0..<rows { memcpy(output + r * features, cpu + r * cols, cols * 4) }
    }
    let stop = now()
    return ["route": mode.rawValue, "cpu_columns": cols, "wall_ms": stop - start, "cpu_call_ms": cols == 0 ? 0 : cpuMs, "gpu_ms": gpuMs, "merge_ms": cols > 0 && cols < features ? stop - mergeStart : 0]
  }
  var referenceTiming = try run(.native, into: reference)
  let referenceHash = hash(reference, count: rows * features * 4)
  referenceTiming["event"] = "reference"
  referenceTiming["rows"] = rows
  referenceTiming["reference_sha256"] = referenceHash
  try emit(referenceTiming)
  let order = reverse ? Array(Route.allCases.reversed()) : Route.allCases
  for round in 0..<5 {
    for mode in (round % 2 == 0 ? order : Array(order.reversed())) {
      memset(result.contents(), 0xff, rows * features * 4)
      var row = try run(mode, into: result)
      row.merge(try compare(rows)) { _, v in v }
      row["event"] = round == 0 ? "warmup" : "timing"
      row["round"] = round
      row["rows"] = rows
      row["reference_sha256"] = referenceHash
      row["output_sha256"] = hash(result, count: rows * features * 4)
      try emit(row)
    }
  }
}
