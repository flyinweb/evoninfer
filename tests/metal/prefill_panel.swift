// Charge every dispatch, including transient panel creation when enabled.
import Foundation
import Metal

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let source = try String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8)
let library = try device.makeLibrary(source: source, options: nil)
let direct = CommandLine.arguments[3] == "--direct"
let variants: [MTLLibrary] = try direct ? ["scheduled", "direct"].map {
  let text = try String(contentsOfFile: CommandLine.arguments[1] + "." + $0, encoding: .utf8)
  return try device.makeLibrary(source: text, options: nil)
} : []
let pack = try FileHandle(forReadingFrom: URL(fileURLWithPath: CommandLine.arguments[2]))

func buffer<T>(_ values: [T]) -> MTLBuffer {
  values.withUnsafeBytes {
    device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)!
  }
}
func pipeline(_ name: String, _ constants: MTLFunctionConstantValues? = nil) throws -> MTLComputePipelineState {
  let fn = try constants.map { try library.makeFunction(name: name, constantValues: $0) }
    ?? library.makeFunction(name: name)!
  return try device.makeComputePipelineState(function: fn)
}
func dispatch(_ cb: MTLCommandBuffer, _ op: MTLComputePipelineState, _ buffers: [MTLBuffer],
              _ width: Int, _ height: Int = 1, scratch: Int = 0) {
  let encoder = cb.makeComputeCommandEncoder()!
  encoder.setComputePipelineState(op)
  for (i, buf) in buffers.enumerated() { encoder.setBuffer(buf, offset: 0, index: i) }
  if scratch > 0 { encoder.setThreadgroupMemoryLength(scratch, index: 0) }
  encoder.dispatchThreadgroups(MTLSize(width: width, height: height, depth: 1),
                              threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
  encoder.endEncoding()
}

func probe(_ format: String, _ k: Int, _ channels: Int, _ offset: UInt64, _ rows: Int) throws {
  let stride = format == "q8_0" ? k / 32 * 34 : k / 256 * (format == "q4_K" ? 144 : 176)
  try pack.seek(toOffset: offset)
  let data = try pack.read(upToCount: channels * stride)!
  precondition(data.count == channels * stride)
  let w = buffer([UInt8](data))
  let x = buffer((0..<(k * rows)).map { Float(($0 * 31 + $0 / 7) % 107 - 53) / 71 })
  let params = buffer([UInt64(k) + (1 << 32), UInt64(stride), UInt64(channels * stride), 0, 1, 4,
                       UInt64(4 * k), UInt64(4 * k * rows), 0, UInt64(channels) + (UInt64(rows) << 32), 65537])
  let shape = buffer([UInt32(k), UInt32(channels)])
  let values = MTLFunctionConstantValues()
  var no = false
  var one: Int16 = 1
  for index in 700...701 { values.setConstantValue(&no, type: .bool, index: index) }
  for index in 702...705 { values.setConstantValue(&one, type: .short, index: index) }
  let baseline = try pipeline("kernel_mul_mm_" + format + "_f32", values)
  let dense = try [baseline] + variants.map {
    let fn = try $0.makeFunction(name: "kernel_mul_mm_" + format + "_f32", constantValues: values)
    return try device.makeComputePipelineState(function: fn)
  }
  let expand = direct ? nil : try pipeline("evon_expand_" + format)
  let input = direct ? nil : try pipeline("evon_input")
  let project = direct ? [] : try [16, 32].map { try pipeline("evon_project_" + String($0)) }
  let a = direct ? nil : device.makeBuffer(length: k * channels * 2, options: .storageModePrivate)!
  let b = direct ? nil : device.makeBuffer(length: k * rows * 2, options: .storageModePrivate)!
  let n = rows * channels
  let ref = buffer([UInt32](repeating: 0x7fc00000, count: n + 128))
  let out = buffer([UInt32](repeating: 0x7fc00000, count: n + 128))
  for (index, arm) in ([0,1,2] + Array(repeating: [0,1,2,2,1,0], count: 3).flatMap { $0 }).enumerated() {
    let dst = index == 0 ? ref : out
    if index != 0 { memset(dst.contents(), 0xff, n*4) }
    let cb = queue.makeCommandBuffer()!
    if direct || arm == 0 {
      dispatch(cb, dense[arm], [params, w, x, dst], rows/32, channels/64,
               scratch: arm == 2 ? 4096 : 6144)
    } else {
      dispatch(cb, expand!, [shape,w,a!], k*channels/16/128)
      dispatch(cb, input!, [shape,x,b!], k*rows/4/128)
      dispatch(cb, project[arm-1], [shape,a!,b!,dst], channels/64, rows/(32*arm))
    }
    cb.commit()
    cb.waitUntilCompleted()
    precondition(cb.status == .completed)
    let ptr = dst.contents().assumingMemoryBound(to: UInt32.self)
    let valid = index == 0 ? UnsafeBufferPointer(start: ptr, count:n).allSatisfy { Float(bitPattern:$0).isFinite }
      : memcmp(ref.contents(), ptr, n*4) == 0
    let guardOK = (n..<(n+128)).allSatisfy { ptr[$0] == 0x7fc00000 }
    let ms = (cb.gpuEndTime - cb.gpuStartTime)*1000
    print(format, k, channels, rows, index, arm, ms, valid, guardOK, (a?.length ?? 0) + (b?.length ?? 0))
    fflush(stdout)
    precondition(valid && guardOK && ms > 0)
  }
}
for args in CommandLine.arguments.dropFirst(direct ? 4 : 3) {
  let parts = args.split(separator: ",")
  try autoreleasepool {
    try probe(String(parts[0]), Int(parts[1])!, Int(parts[2])!, UInt64(parts[3])!, Int(parts[4])!)
  }
}
