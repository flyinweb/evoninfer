// Compare every compiled DFlash2 convolution coefficient with the raw checkpoint.
import Foundation
import Metal

enum CheckError: Error {
  case arguments, oracleLayout, metalUnavailable, allocation, execution
  case coefficient(bank: Int, word: Int)
}

func check() throws {
  let args = CommandLine.arguments
  guard args.count == 3 else { throw CheckError.arguments }
  let tables = try String(contentsOfFile: args[1], encoding: .utf8)
  let oracle = try Data(contentsOf: URL(fileURLWithPath: args[2]))
  let banks = 10, words = 8192, vectors = words / 4
  let header = banks * MemoryLayout<UInt64>.size
  guard oracle.count == header + banks * words * 2 else { throw CheckError.oracleLayout }
  guard let device = MTLCreateSystemDefaultDevice(), device.name == "Apple M2 Max",
        let queue = device.makeCommandQueue() else { throw CheckError.metalUnavailable }
  let source = """
    #include <metal_stdlib>
    using namespace metal;
    inline float4 mk_fast_load4(device const uchar*, ulong, uint, uint) {
      return as_type<float4>(uint4(0x7fc0abcd));
    }
    """ + "\n" + tables + """

    kernel void verify_qwen4_constants(device const ulong *offsets [[buffer(0)]],
                                        device uint4 *out [[buffer(1)]],
                                        uint i [[thread_position_in_grid]]) {
      out[i] = as_type<uint4>(qwen4_m2max_conv_weight(
          (device const uchar*)offsets, offsets[i / 2048u], 2u, i % 2048u));
    }
    """
  let options = MTLCompileOptions()
  if #available(macOS 15, *) { options.mathMode = .safe }
  let library = try device.makeLibrary(source: source, options: options)
  guard let function = library.makeFunction(name: "verify_qwen4_constants")
  else { throw CheckError.metalUnavailable }
  let pipeline = try device.makeComputePipelineState(function: function)
  let offsets = oracle.withUnsafeBytes { data in
    (0..<banks).map { i in UInt64(littleEndian: data.loadUnaligned(fromByteOffset: i * 8, as: UInt64.self)) }
  } + [UInt64.max]
  let total = (banks + 1) * vectors
  let input = offsets.withUnsafeBufferPointer { values in
    device.makeBuffer(bytes: values.baseAddress!, length: values.count * 8, options: .storageModeShared)
  }
  guard let input, let output = device.makeBuffer(length: total * 16, options: .storageModeShared),
        let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder()
  else { throw CheckError.allocation }
  encoder.setComputePipelineState(pipeline)
  encoder.setBuffer(input, offset: 0, index: 0)
  encoder.setBuffer(output, offset: 0, index: 1)
  encoder.dispatchThreads(MTLSize(width: total, height: 1, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: pipeline.threadExecutionWidth, height: 1, depth: 1))
  encoder.endEncoding()
  command.commit()
  command.waitUntilCompleted()
  guard command.status == .completed else { throw command.error ?? CheckError.execution }
  let actual = output.contents().bindMemory(to: UInt32.self, capacity: total * 4)
  try oracle.withUnsafeBytes { source in
    for i in 0..<(total * 4) {
      let expected: UInt32
      if i < banks * words {
        let value = source.loadUnaligned(fromByteOffset: header + i * 2, as: UInt16.self)
        expected = UInt32(UInt16(littleEndian: value)) << 16
      } else {
        expected = 0x7fc0abcd
      }
      guard actual[i] == expected else { throw CheckError.coefficient(bank: i / words, word: i % words) }
    }
  }
  let result = ["coefficient_words": banks * words, "fallback_words": words]
  FileHandle.standardOutput.write(try JSONEncoder().encode(result) + Data("\n".utf8))
}

do {
  try check()
} catch {
  FileHandle.standardError.write(Data("Qwen4 weight verification failed: \(error)\n".utf8))
  exit(1)
}
