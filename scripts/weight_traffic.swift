// swiftc -O scripts/weight_traffic.swift -o /tmp/evoninfer-weight-traffic
// /tmp/evoninfer-weight-traffic PATH_TO_QWEN4_4BIT > weight-traffic.json
// Add --literals to compare buffered and embedded real expert rows.
// Add --packed-q4 FILE to test an interleaved group-64 Metal layout.
import Foundation
import Metal

enum Failure: Error { case checkpoint, metal, mismatch }
guard
  CommandLine.arguments.count == 2
    || (CommandLine.arguments.count == 3 && CommandLine.arguments[2] == "--literals")
    || (CommandLine.arguments.count == 4 && CommandLine.arguments[2] == "--packed-q4")
else { throw Failure.checkpoint }
let model = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let index =
  try JSONSerialization.jsonObject(
    with: Data(
      contentsOf:
        model.appendingPathComponent("model.safetensors.index.json"))) as? [String: Any]
guard let tensors = index?["weight_map"] as? [String: String],
  let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue()
else { throw Failure.metal }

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
    let meta = (try JSONSerialization.jsonObject(with: header) as? [String: Any])?[name]
      as? [String: Any],
    meta["shape"] as? [Int] == dims, meta["dtype"] as? String == type,
    let offsets = meta["data_offsets"] as? [Int], offsets.count == 2,
    offsets[0] >= 0, offsets[1] - offsets[0] == bytes
  else { throw Failure.checkpoint }
  try handle.seek(toOffset: UInt64(8 + headerLength + offsets[0]))
  guard let data = try handle.read(upToCount: bytes), data.count == bytes else {
    throw Failure.checkpoint
  }
  guard
    let b = data.withUnsafeBytes({
      device.makeBuffer(bytes: $0.baseAddress!, length: bytes, options: .storageModeShared)
    })
  else { throw Failure.metal }
  return b
}
let experts = 256
let chosen = 8
let rows = 512
let width = 2048
let steps = 32
let wordCount = experts * rows * width / 8
let groupCount = experts * rows * width / 64
let weights = try tensor("weight", [experts, rows, width / 8], "U32", wordCount * 4)
let scales = try tensor("scales", [experts, rows, width / 64], "BF16", groupCount * 2)
let biases = try tensor("biases", [experts, rows, width / 64], "BF16", groupCount * 2)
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
if #available(macOS 15.0, *) {
  options.mathMode = .safe
} else {
  options.fastMathEnabled = false
}
let library = try device.makeLibrary(source: source, options: options)
guard let function = library.makeFunction(name: "gate") else { throw Failure.metal }
let pipe = try device.makeComputePipelineState(function: function)
let count = chosen * rows
guard pipe.threadExecutionWidth == 32,
  let x = device.makeBuffer(length: width * 4, options: .storageModeShared),
  let y = device.makeBuffer(length: steps * count * 4, options: .storageModeShared)
else { throw Failure.metal }
let input = x.contents().bindMemory(to: Float.self, capacity: width)
for j in 0..<width { input[j] = Float(((j * 37 + j / 67) % 257) - 128) / 128 }
let w = weights.contents().bindMemory(to: UInt32.self, capacity: wordCount)
let s = scales.contents().bindMemory(to: UInt16.self, capacity: groupCount)
let b = biases.contents().bindMemory(to: UInt16.self, capacity: groupCount)
let output = y.contents().bindMemory(to: Float.self, capacity: steps * count)
func reference(_ matrixRow: Int) -> Double {
  var total = 0.0
  for j in 0..<width {
    let idx = matrixRow * (width / 64) + j / 64
    let scale = Double(Float(bitPattern: UInt32(s[idx]) << 16))
    let bias = Double(Float(bitPattern: UInt32(b[idx]) << 16))
    let q = (w[matrixRow * (width / 8) + j / 8] >> (4 * (j % 8))) & 15
    total += Double(input[j]) * (scale * Double(q) + bias)
  }
  return total
}
func run(rotating: Bool, pipeline: MTLComputePipelineState = pipe, weightBuffer: MTLBuffer = weights) throws -> Double {
  guard let cmd = queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() else {
    throw Failure.metal
  }
  enc.setComputePipelineState(pipeline)
  for (i, buffer) in [weightBuffer, scales, biases, x].enumerated() {
    enc.setBuffer(buffer, offset: 0, index: i)
  }
  for step in 0..<steps {
    var first = UInt32(rotating ? step * chosen : 0)
    enc.setBuffer(y, offset: step * count * 4, index: 4)
    enc.setBytes(&first, length: 4, index: 5)
    enc.dispatchThreads(
      MTLSize(width: count * 32, height: 1, depth: 1),
      threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
  }
  enc.endEncoding()
  cmd.commit()
  cmd.waitUntilCompleted()
  guard cmd.status == .completed, cmd.gpuEndTime > cmd.gpuStartTime else { throw Failure.metal }
  return (cmd.gpuEndTime - cmd.gpuStartTime) * 1e6 / Double(steps)
}
// Compare embedded production coefficients at the full 2,048-column width.
// The same body is compiled with buffer bindings and with Metal global constants.
func literalProbe() throws {
  let expert = 19
  let wordsPerRow = width / 8
  let groupsPerRow = width / 64
  var cases = [[String: Any]]()
  func constants<T: FixedWidthInteger>(_ data: UnsafeMutablePointer<T>, start: Int, size: Int)
    -> String
  {
    (start..<(start + size)).map { "0x" + String(data[$0], radix: 16) + "u" }.joined(separator: ",")
  }
  let body = """
        uint row = pos / 32u;
        float sum = 0.f;
        for (uint word=lane; word<256u; word+=32u) {
            uint codes=w[row*256u+word], g=row*32u+word/8u;
            float scale=as_type<float>(uint(s[g])<<16), bias=as_type<float>(uint(b[g])<<16);
            for(uint k=0;k<8;++k) sum+=x[word*8+k]*(scale*float((codes>>(k*4))&15u)+bias);
        }
        sum=simd_sum(sum); if(lane==0) y[row]=sum;
    """
  for height in [8, 64, 512] {
    let firstRow = expert * rows
    let values = constants(w, start: firstRow * wordsPerRow, size: height * wordsPerRow)
    let scaleValues = constants(s, start: firstRow * groupsPerRow, size: height * groupsPerRow)
    let biasValues = constants(b, start: firstRow * groupsPerRow, size: height * groupsPerRow)
    let literal =
      "constant uint w[]={" + values + "};\nconstant ushort s[]={" + scaleValues
      + "};\nconstant ushort b[]={" + biasValues + "};\n"
    let args =
      "device const uint *w [[buffer(0)]],device const ushort *s [[buffer(1)]],device const ushort *b [[buffer(2)]],"
    let suffix =
      "device const float *x [[buffer(3)]],device float *y [[buffer(4)]],uint pos [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){\n"
      + body + "\n}"
    var pipelines = [MTLComputePipelineState]()
    var sourceSizes = [Int]()
    var compileMs = [Double]()
    var entry: [String: Any] = [
      "rows": height, "columns": width, "expert_index": expert,
      "weight_and_metadata_bytes": height * (wordsPerRow * 4 + groupsPerRow * 4),
    ]
    for embedded in [false, true] {
      let code =
        "#include <metal_stdlib>\nusing namespace metal;\n" + (embedded ? literal : "")
        + "kernel void gate(" + (embedded ? "" : args) + suffix
      sourceSizes.append(code.utf8.count)
      let start = ProcessInfo.processInfo.systemUptime
      do {
        let lib = try device.makeLibrary(source: code, options: options)
        guard let f = lib.makeFunction(name: "gate") else { throw Failure.metal }
        pipelines.append(try device.makeComputePipelineState(function: f))
        compileMs.append((ProcessInfo.processInfo.systemUptime - start) * 1000)
      } catch {
        entry["compile_failure"] =
          (error as NSError).localizedDescription.components(separatedBy: .newlines).prefix(2)
          .joined(separator: " ").prefix(300).description
        break
      }
    }
    entry["shader_source_bytes_buffered_then_embedded"] = sourceSizes
    entry["library_and_pipeline_setup_ms"] = compileMs
    guard pipelines.count == 2 else {
      cases.append(entry)
      continue
    }
    let repeats = 32
    var times = [[Double](), [Double]()]
    var bitwiseReference = [UInt32]()
    var maxAbs = 0.0
    for round in 0..<18 {
      for order in 0..<2 {
        let variant = (order + round) % 2
        guard let cmd = queue.makeCommandBuffer(), let encoder = cmd.makeComputeCommandEncoder()
        else { throw Failure.metal }
        encoder.setComputePipelineState(pipelines[variant])
        if variant == 0 {
          encoder.setBuffer(weights, offset: firstRow * wordsPerRow * 4, index: 0)
          encoder.setBuffer(scales, offset: firstRow * groupsPerRow * 2, index: 1)
          encoder.setBuffer(biases, offset: firstRow * groupsPerRow * 2, index: 2)
        }
        encoder.setBuffer(x, offset: 0, index: 3)
        for step in 0..<repeats {
          // Keep all write offsets 256-byte aligned even for eight output rows.
          encoder.setBuffer(y, offset: step * max(height, 64) * 4, index: 4)
          encoder.dispatchThreads(
            MTLSize(width: height * 32, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        encoder.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed, cmd.gpuEndTime > cmd.gpuStartTime else {
          throw Failure.metal
        }
        if round < 3 {
          if round == 0 {
            let bits = (0..<height).map { output[$0].bitPattern }
            if variant == 0 {
              bitwiseReference = bits
            } else if bits != bitwiseReference {
              throw Failure.mismatch
            }
            for i in 0..<height {
              let expected = reference(firstRow + i)
              let v = Double(output[i])
              let error = abs(v - expected)
              maxAbs = max(maxAbs, error)
              guard v.isFinite, error < 0.0001 * (1 + abs(expected)) else { throw Failure.mismatch }
            }
          }
        } else {
          times[variant].append((cmd.gpuEndTime - cmd.gpuStartTime) * 1e6 / Double(repeats))
        }
      }
    }
    entry["gpu_us_per_dispatch"] = times
    entry["median_us_buffered_then_embedded"] = times.map { $0.sorted()[$0.count / 2] }
    entry["bit_identical_outputs"] = true
    entry["max_cpu_abs_error"] = maxAbs
    cases.append(entry)
  }
  let report: [String: Any] = [
    "device": device.name, "tensor": "model.layers.0.mlp.switch_mlp.gate_proj",
    "schedule":
      "One real expert slice, identical synthetic activation. Repeated warm dispatches. Metal constant arrays embed codes and both BF16 metadata tensors. No GPU disassembly or DRAM counters.",
    "dispatches_per_sample": 32,
    "order": "Alternating order, 3 warmup rounds, 15 timed samples per variant.", "cases": cases,
  ]
  print(
    String(
      decoding: try JSONSerialization.data(
        withJSONObject: report, options: [.prettyPrinted, .sortedKeys]), as: UTF8.self))
}
if CommandLine.arguments.last == "--literals" {
  try literalProbe()
  exit(0)
}

func packedProbe(sourceURL: URL) throws {
  let shader = try String(contentsOf: sourceURL, encoding: .utf8)
  let packedBytes = weights.length + scales.length + biases.length
  guard let packed = device.makeBuffer(length: packedBytes, options: .storageModeShared) else {
    throw Failure.metal
  }
  var pipelines = [pipe]
  var packMilliseconds = 0.0
  for flag in [0, 1] {
    let lib = try device.makeLibrary(source: "#define EVON_BROADCAST \(flag)\n" + shader, options: options)
    guard let function = lib.makeFunction(name: "gate") else { throw Failure.metal }
    let pipeline = try device.makeComputePipelineState(function: function)
    guard pipeline.threadExecutionWidth == 32 else { throw Failure.metal }
    pipelines.append(pipeline)
    if flag == 0 {
      guard let pack = lib.makeFunction(name: "pack_groups"), let cmd = queue.makeCommandBuffer(),
        let enc = cmd.makeComputeCommandEncoder() else { throw Failure.metal }
      let prepare = try device.makeComputePipelineState(function: pack)
      enc.setComputePipelineState(prepare)
      for (i, buffer) in [weights, scales, biases, packed].enumerated() {
        enc.setBuffer(buffer, offset: 0, index: i)
      }
      enc.dispatchThreads(MTLSize(width: packedBytes / 4, height: 1, depth: 1),
        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
      enc.endEncoding()
      cmd.commit()
      cmd.waitUntilCompleted()
      guard cmd.status == .completed && cmd.gpuEndTime > cmd.gpuStartTime else { throw Failure.metal }
      packMilliseconds = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000
    }
  }
  let layouts = ["original", "interleaved", "interleaved-broadcast"]
  var measurements = [[String: Any]]()
  for rotating in [false, true] {
    _ = try run(rotating: rotating)
    let byteCount = steps * count * MemoryLayout<Float>.stride
    let expected = Data(bytes: y.contents(), count: byteCount)
    var samples = [[Double](), [Double](), [Double]()]
    for round in 0..<15 {
      for n in 0..<3 {
        let variant = round.isMultiple(of: 2) ? (round + n) % 3 : (round + 3 - n) % 3
        let us = try run(rotating: rotating, pipeline: pipelines[variant],
          weightBuffer: variant == 0 ? weights : packed)
        guard expected.withUnsafeBytes({ memcmp($0.baseAddress!, y.contents(), byteCount) == 0 })
        else { throw Failure.mismatch }
        if round >= 3 { samples[variant].append(us) }
      }
    }
    for (i, layout) in layouts.enumerated() {
      let sorted = samples[i].sorted()
      measurements.append(["pattern": rotating ? "rotate_all_256" : "repeat_eight", "layout": layout,
        "gpu_us_per_projection": samples[i], "median_gpu_us": (sorted[5] + sorted[6]) / 2])
    }
  }
  let report: [String: Any] = ["device": device.name, "weights": "model.layers.0.mlp.switch_mlp.gate_proj",
    "source_bytes": packedBytes, "extra_resident_bytes": packed.length, "pack_gpu_ms": packMilliseconds,
    "outputs_compared_per_sample": steps * count, "dispatches_per_sample": steps,
    "activations": "Fixed synthetic FP32 inputs across all weights and layouts.",
    "verified_every_output_bit": true, "measurements": measurements]
  print(String(decoding: try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]),
    as: UTF8.self))
}
if CommandLine.arguments.count == 4 {
  try packedProbe(sourceURL: URL(fileURLWithPath: CommandLine.arguments[3]))
  exit(0)
}

var samples = [[Double](), [Double]()]
var maxError = [0.0, 0.0]
for round in 0..<14 {
  for order in 0..<2 {
    let mode = (round + order) % 2
    let us = try run(rotating: mode == 1)
    if round > 0 { samples[mode].append(us) }
    if round == 0 {
      // Check four spaced rows in every selected expert, at both route patterns.
      for step in 0..<steps {
        for k in 0..<chosen {
          let expert = (((mode == 1 ? step * chosen : 0) + k) * 73 + 19) % experts
          for row in [0, 173, 321, 511] {
            let expected = reference(expert * rows + row)
            let observed = Double(output[step * count + k * rows + row])
            let error = abs(expected - observed)
            guard observed.isFinite, error < 0.0001 * (1 + abs(expected)) else {
              throw Failure.mismatch
            }
            maxError[mode] = max(maxError[mode], error)
          }
        }
      }
    }
  }
}
let totalBytes = weights.length + scales.length + biases.length
let result: [[String: Any]] = ["repeat_eight", "rotate_all_256"].enumerated().map { i, name in
  [
    "pattern": name, "median_gpu_us_per_projection": samples[i].sorted()[samples[i].count / 2],
    "gpu_us_per_projection": samples[i],
    "distinct_weight_bytes_per_32_dispatches": i == 0 ? totalBytes / 32 : totalBytes,
    "max_sampled_abs_error": maxError[i],
  ]
}
let report: [String: Any] = [
  "device": device.name, "tensor": "model.layers.0.mlp.switch_mlp.gate_proj",
  "workload":
    "Actual affine Q4 gate weights and BF16 metadata, synthetic activation and controlled routing. One token per dispatch.",
  "experts_per_dispatch": chosen, "rows_per_expert": rows, "columns": width,
  "timed_dispatches_per_sample": steps,
  "logical_weight_bytes_per_dispatch": totalBytes / 32,
  "validated_outputs_per_pattern": steps * chosen * 4,
  "variants": result,
]
print(
  String(
    decoding: try JSONSerialization.data(
      withJSONObject: report, options: [.prettyPrinted, .sortedKeys]), as: UTF8.self))
