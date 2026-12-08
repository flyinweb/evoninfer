// Compare Metal specialization and fusion without loading any model checkpoint.
// Run: swift scripts/metal_specialization.swift > metal-specialization.json
import Foundation
import Metal

enum ProbeError: Error { case unavailable, allocation, execution, incorrect(String) }
guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
    throw ProbeError.unavailable
}
let width: UInt32 = 64
let rows = 16384
let repeats = 6
let weights: [UInt32] = [0x5a3c80f1, 0xb27491e6, 0xda492f06, 0x159ab0e3,
                         0x0bd9267e, 0x8fd605a1, 0xe7192b34, 0xb9a520d8]
let words = weights.map { String(format: "0x%08xu", $0) }.joined(separator: ",")
let source = """
#include <metal_stdlib>
using namespace metal;
constant uint fixedWidth [[function_constant(0)]];
constant uint bakedWeights[8] = {\(words)};
inline float activate(float v) { return v / (1.f + exp(-v)); }
inline float dotRow(device const float* x, constant const uint* w, uint n) {
    float sum = 0;
    for (uint j=0; j<n; ++j) {
        int q = int((w[j/8] >> (4*(j%8))) & 15u) - 8;
        sum += x[j] * (float(q) * .0625f);
    }
    return sum + .125f;
}
kernel void linear(device const float* x [[buffer(0)]], constant const uint* w [[buffer(1)]], device float* y [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    y[i] = dotRow(x+i*n,w,n);
}
kernel void activation(device const float* x [[buffer(0)]], device float* y [[buffer(2)]], uint i [[thread_position_in_grid]]) { y[i]=activate(x[i]); }
kernel void fused(device const float* x [[buffer(0)]], constant const uint* w [[buffer(1)]], device float* y [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    y[i] = activate(dotRow(x+i*n,w,n));
}
kernel void specialized(device const float* x [[buffer(0)]], constant const uint* w [[buffer(1)]], device float* y [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    y[i] = activate(dotRow(x+i*fixedWidth,w,fixedWidth));
}
kernel void literal(device const float* x [[buffer(0)]], device float* y [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    y[i] = activate(dotRow(x+i*fixedWidth,bakedWeights,fixedWidth));
}
"""
let options = MTLCompileOptions()
options.fastMathEnabled = false
let library = try device.makeLibrary(source: source, options: options)
var shape = width
let constants = MTLFunctionConstantValues()
constants.setConstantValue(&shape, type: .uint, index: 0)
let functions = ["linear", "activation", "fused", "specialized", "literal"]
var pipes: [String: MTLComputePipelineState] = [:]
for name in functions {
    let variant = ["specialized", "literal"].contains(name)
    let f = variant ? try library.makeFunction(name: name, constantValues: constants) : library.makeFunction(name: name)
    guard let f else { throw ProbeError.unavailable }
    pipes[name] = try device.makeComputePipelineState(function: f)
}
func buffer(_ bytes: Int) throws -> MTLBuffer {
    guard let b = device.makeBuffer(length: bytes, options: .storageModeShared) else { throw ProbeError.allocation }
    return b
}
let input = try buffer(rows*Int(width)*4), packed = try buffer(weights.count*4)
let middle = try buffer(rows*4), output = try buffer(rows*4)
let x = input.contents().bindMemory(to: Float.self, capacity: rows*Int(width))
let y = output.contents().bindMemory(to: Float.self, capacity: rows)
weights.withUnsafeBytes { source in packed.contents().copyMemory(from: source.baseAddress!, byteCount: source.count) }
var golden = [Float](repeating: 0, count: rows)
for i in 0..<rows {
    var sum: Float = 0
    for j in 0..<Int(width) {
        let idx = i*Int(width)+j
        x[idx] = Float(((idx*37+idx/67)%257)-128)/128
        let q = Int((weights[j/8] >> (4*(j%8))) & 15) - 8
        sum += x[idx] * (Float(q)/16)
    }
    let v = sum + 0.125
    golden[i] = v/(1+exp(-v))
}
let variants = ["two_dispatches","fused_dynamic","fused_fixed_width","fused_literal_weights"]
let stages = [["linear","activation"],["fused"],["specialized"],["literal"]]
func run(_ index: Int) throws -> Double {
    guard let command=queue.makeCommandBuffer() else {throw ProbeError.allocation}
    for _ in 0..<repeats {
        for stage in stages[index] {
            guard let encoder=command.makeComputeCommandEncoder(), let pipe=pipes[stage] else {throw ProbeError.allocation}
            encoder.setComputePipelineState(pipe)
            encoder.setBuffer(stage=="activation" ? middle : input, offset:0, index:0)
            encoder.setBuffer(packed,offset:0,index:1)
            encoder.setBuffer(stage=="linear" ? middle : output,offset:0,index:2)
            encoder.setBytes(&shape,length:4,index:3)
            encoder.dispatchThreads(MTLSize(width:rows,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:128,height:1,depth:1))
            encoder.endEncoding()
        }
    }
    command.commit(); command.waitUntilCompleted()
    guard command.status == .completed else {throw command.error ?? ProbeError.execution}
    return (command.gpuEndTime-command.gpuStartTime)*1000/Double(repeats)
}
var timings=Array(repeating:[Double](),count:variants.count)
var errors=[Double](repeating:0,count:variants.count)
for round in 0..<12 {
    for offset in 0..<variants.count {
        let arm=(offset+round)%variants.count
        let ms=try run(arm)
        guard ms>0 else {throw ProbeError.execution}
        if round>0 {timings[arm].append(ms)}
        if round==0 {
            for i in 0..<rows {
                guard y[i].isFinite else {throw ProbeError.incorrect(variants[arm])}
                errors[arm]=max(errors[arm],Double(abs(y[i]-golden[i])))
            }
            guard errors[arm]<0.00001 else {throw ProbeError.incorrect(variants[arm])}
        }
    }
}
let results:[[String:Any]]=variants.indices.map { i in
    let ordered=timings[i].sorted()
    return ["variant":variants[i],"gpu_ms_per_batch":timings[i],"median_gpu_ms":ordered[ordered.count/2],"max_abs_error":errors[i]]
}
let report:[String:Any]=["device":device.name,"rows":rows,"width":Int(width),"distinct_weight_bytes":weights.count*4,"gpu_repetitions_per_sample":repeats,"workload":"One shared synthetic affine Q4 weight tile, projection plus SiLU. No model checkpoint loaded.","variants":results]
let data=try JSONSerialization.data(withJSONObject:report,options:[.prettyPrinted,.sortedKeys])
print(String(decoding:data,as:UTF8.self))
