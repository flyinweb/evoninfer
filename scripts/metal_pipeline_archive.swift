// Build or verify an on-device binary archive for the production Metal library.
import CryptoKit
import Foundation
import Metal

enum ProbeError: Error {
  case arguments, sourceDeclaration, noMetalDevice, archiveAlreadyExists
}

func productionSource(at directory: URL) throws -> String {
  let zig = try String(contentsOf: directory.appendingPathComponent("gpu.zig"), encoding: .utf8)
  guard let start = zig.range(of: "pub const source = "),
        let end = zig[start.upperBound...].range(of: ";\n") else {
    throw ProbeError.sourceDeclaration
  }
  let expression = zig[start.upperBound..<end.lowerBound].split(separator: "\n").map {
    $0.components(separatedBy: "//")[0].trimmingCharacters(in: .whitespaces)
  }.joined()
  let operands = expression.components(separatedBy: "++").map {
    $0.trimmingCharacters(in: .whitespaces)
  }
  var source = ""
  for operand in operands {
    if operand == #""\n""# {
      source.append("\n")
    } else {
      let prefix = #"@embedFile(""#
      let suffix = #"")"#
      guard operand.hasPrefix(prefix), operand.hasSuffix(suffix) else {
        throw ProbeError.sourceDeclaration
      }
      let file = String(operand.dropFirst(prefix.count).dropLast(suffix.count))
      guard file.hasSuffix(".metal"), !file.contains("/") else { throw ProbeError.sourceDeclaration }
      source += try String(contentsOf: directory.appendingPathComponent(file), encoding: .utf8)
    }
  }
  guard !source.isEmpty else { throw ProbeError.sourceDeclaration }
  return source
}

func run() throws -> Bool {
  let args = CommandLine.arguments
  guard args.count >= 3 else { throw ProbeError.arguments }
  let localProfile = ["qwen4-build", "qwen4-check"].contains(args[1])
  guard (localProfile && args.count == 6) || (args[1] == "empty-control" && args.count == 3)
          || (["build", "check"].contains(args[1]) && args.count == 4) else {
    FileHandle.standardError.write(Data("Usage: build|check DIRECTORY ARCHIVE, empty-control DIRECTORY, or qwen4-build|qwen4-check DIRECTORY ARCHIVE NAMES COEFFICIENTS\n".utf8))
    throw ProbeError.arguments
  }
  let building = args[1] == "build" || args[1] == "qwen4-build"
  let emptyControl = args[1] == "empty-control"
  let path = emptyControl ? nil : URL(fileURLWithPath: args[3])
  if building, let path, FileManager.default.fileExists(atPath: path.path) {
    throw ProbeError.archiveAlreadyExists
  }
  guard let device = MTLCreateSystemDefaultDevice() else { throw ProbeError.noMetalDevice }
  let base = try productionSource(at: URL(fileURLWithPath: args[2], isDirectory: true))
  var source = base
  var selected: [String]?
  if localProfile {
    guard device.name == "Apple M2 Max", ProcessInfo.processInfo.physicalMemory == 96 << 30 else {
      throw ProbeError.noMetalDevice
    }
    let names = try String(contentsOfFile: args[4], encoding: .utf8).split(whereSeparator: \.isNewline).map(String.init)
    guard !names.isEmpty, Set(names).count == names.count else { throw ProbeError.arguments }
    selected = names.sorted()
    let suffix = try String(contentsOfFile: args[5], encoding: .utf8)
    source = "#define EVONINFER_QWEN4_M2MAX 1\n" + (suffix.isEmpty ? "" : "#define EVONINFER_QWEN4_M2MAX_LITERALS 1\n") + base + "\n" + suffix
  }
  let options = MTLCompileOptions()
  if #available(macOS 15.0, *) {
    options.mathMode = .safe
    if options.languageVersion.rawValue < MTLLanguageVersion.version3_2.rawValue {
      options.languageVersion = .version3_2
    }
  }
  let archiveDescriptor = MTLBinaryArchiveDescriptor()
  if !building && !emptyControl { archiveDescriptor.url = path }
  let archive = try device.makeBinaryArchive(descriptor: archiveDescriptor)
  let library = try device.makeLibrary(source: source, options: options)
  let names = selected ?? library.functionNames.sorted()
  var failures: [String: String] = [:]
  var kernels = 0
  var lookupErrors = 0
  var pipelineErrors = 0
  for name in names {
    autoreleasepool {
      guard let function = library.makeFunction(name: name) else {
        lookupErrors += 1
        failures[name] = "Function lookup failed"
        return
      }
      guard function.functionType == .kernel else { return }
      kernels += 1
      let descriptor = MTLComputePipelineDescriptor()
      descriptor.computeFunction = function
      do {
        if building {
          try archive.addComputePipelineFunctions(descriptor: descriptor)
        } else {
          descriptor.binaryArchives = [archive]
          _ = try device.makeComputePipelineState(descriptor: descriptor, options: .failOnBinaryArchiveMiss, reflection: nil)
        }
      } catch {
        pipelineErrors += 1
        if !emptyControl || failures.count < 3 {
          let nsError = error as NSError
          failures[name] = "\(nsError.domain) (\(nsError.code)): \(nsError.localizedDescription)"
        }
      }
    }
  }
  if building, let path { try archive.serialize(to: path) }
  let result: [String: Any] = [
    "action": args[1], "gpu": device.name, "exported_functions": library.functionNames.count,
    "selected_functions": names.count, "compute_functions": kernels,
    "function_lookup_errors": lookupErrors, "pipeline_errors": pipelineErrors,
    "failed_functions": failures, "source_bytes": source.utf8.count,
    "source_sha256": SHA256.hash(data: Data(source.utf8)).map { String(format: "%02x", $0) }.joined(),
    "base_sha256": SHA256.hash(data: Data(base.utf8)).map { String(format: "%02x", $0) }.joined(),
    "archive_bytes": try path?.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0,
  ]
  let data = try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
  FileHandle.standardOutput.write(data + Data("\n".utf8))
  return kernels > 0 && lookupErrors == 0 && (emptyControl ? pipelineErrors == kernels : failures.isEmpty)
}

do {
  exit(try run() ? 0 : 1)
} catch {
  FileHandle.standardError.write(Data("Archive probe failed: \(error)\n".utf8))
  exit(1)
}
