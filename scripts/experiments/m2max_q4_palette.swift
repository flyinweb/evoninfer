// Construct a lossless FP32 lookup table from the real Q4 affine groups.
import Foundation

enum PaletteError: Error { case dimensions, nonFinite, indexWidth, mismatch }

guard CommandLine.arguments.count == 2 else { throw PaletteError.dimensions }
let folder = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let groups = 8192 * 2048 / 64
func load<T>(_ name: String, as type: T.Type, count: Int) throws -> [T] {
  let data = try Data(contentsOf: folder.appendingPathComponent(name))
  guard data.count == count * MemoryLayout<T>.stride else { throw PaletteError.dimensions }
  return data.withUnsafeBytes { bytes in
    (0..<count).map { bytes.loadUnaligned(fromByteOffset: $0 * MemoryLayout<T>.stride, as: T.self) }
  }
}
func write<T>(_ values: [T], _ name: String) throws {
  try values.withUnsafeBytes { bytes in
    try Data(bytes).write(to: folder.appendingPathComponent(name), options: .atomic)
  }
}
func emit(_ fields: [String: Any]) throws {
  var bytes = try JSONSerialization.data(withJSONObject: fields, options: [.sortedKeys])
  bytes.append(10)
  FileHandle.standardOutput.write(bytes)
}
let packed = try load("weight", as: UInt8.self, count: groups * 32)
let scales = try load("scales", as: UInt16.self, count: groups)
let biases = try load("biases", as: UInt16.self, count: groups)
let start = DispatchTime.now().uptimeNanoseconds
var pairs = [UInt32: Int](), indices = [UInt16](), palette = [Float]()
var counts = [Int]()
indices.reserveCapacity(groups)
for group in 0..<groups {
  let key = UInt32(scales[group]) | UInt32(biases[group]) << 16
  let index: Int
  if let existing = pairs[key] {
    index = existing
  } else {
    index = pairs.count
    pairs[key] = index
    counts.append(0)
    let scale = Float(bitPattern: UInt32(scales[group]) << 16)
    let bias = Float(bitPattern: UInt32(biases[group]) << 16)
    for code in 0..<16 {
      let value = bias.addingProduct(Float(code), scale)
      guard value.isFinite else { throw PaletteError.nonFinite }
      palette.append(value)
    }
  }
  counts[index] += 1
  if index <= Int(UInt16.max) { indices.append(UInt16(index)) }
}
let buildMs = Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
let sorted = counts.sorted(by: >)
try emit(["event": "layout", "groups": groups, "distinct_affine_pairs": pairs.count,
          "index_bytes": indices.count * 2, "table_bytes": palette.count * 4,
          "weight_bytes": packed.count, "original_bytes": packed.count + groups * 4,
          "top_64_group_count": sorted.prefix(64).reduce(0,+), "prepare_cpu_ms": buildMs])
guard indices.count == groups else { throw PaletteError.indexWidth }
var different = 0, exactHalf = 0
for group in 0..<groups {
  let scale = Float(bitPattern: UInt32(scales[group]) << 16)
  let bias = Float(bitPattern: UInt32(biases[group]) << 16)
  let base = Int(indices[group]) * 16
  for col in 0..<64 {
    let byte = packed[group * 32 + col / 2]
    let nibble = Int((byte >> ((col & 1) * 4)) & 15)
    let expected = bias.addingProduct(Float(nibble), scale)
    if expected.bitPattern != palette[base + nibble].bitPattern { different += 1 }
    if Float(Float16(expected)).bitPattern == expected.bitPattern { exactHalf += 1 }
  }
}
try emit(["event": "weights", "compared": groups * 64, "different": different,
          "exact_fp16": exactHalf])
guard different == 0 else { throw PaletteError.mismatch }
try write(indices, "palette-ids")
try write(palette, "palette-f32")
