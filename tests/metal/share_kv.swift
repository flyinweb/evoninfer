// AX-03. Compare sparse attention with 1, 2 and 4 heads per threadgroup.
// Each participating head must produce exactly the reference float bits.
import Foundation
import Metal

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let tokens = 28672, selected = 2051, padded = 2080, dim = 256, heads = 16
let registers = CommandLine.arguments.last == "--registers"
let libraries = try CommandLine.arguments.dropFirst().prefix(2).map {
    try device.makeLibrary(source: String(contentsOfFile: $0, encoding: .utf8), options: nil)
}
let order = [1, 2, 4] + Array(repeating: [1, 2, 4, 4, 2, 1], count: 3).flatMap { $0 }

func buffer(_ length: Int) -> MTLBuffer {
    device.makeBuffer(length: length, options: .storageModeShared)!
}

func pipeline(_ group: Int) throws -> MTLComputePipelineState {
    if registers && group > 1 {
        let fn = libraries[1].makeFunction(name: "evon_sparse_" + String(group))!
        return try device.makeComputePipelineState(function: fn)
    }
    let values = MTLFunctionConstantValues()
    for i in 0...6 {
        var enabled = i == 0 || i == 5
        values.setConstantValue(&enabled, type: .bool, index: 400+i)
    }
    for (i, value) in [512, 512, 4, 1].enumerated() {
        var v = Int32(value)
        values.setConstantValue(&v, type: .int, index: 420+i)
    }
    let name = "kernel_flash_attn_ext_vec_f16_dk256_dv256" + (group == 1 ? "" : "_q\(group)_ne1")
    let fn = try libraries[group == 1 ? 0 : 1].makeFunction(name: name, constantValues: values)
    return try device.makeComputePipelineState(function: fn)
}

func params(_ n: Int) -> MTLBuffer {
    // ggml_metal_kargs_flash_attn_ext_vec, interleaved [token, head, channel].
    let b = buffer(192)
    memset(b.contents(), 0, 192)
    let p = b.contents().assumingMemoryBound(to: UInt32.self)
    let qStride = heads * dim * 4
    for (index,value) in [0:n, 1:heads, 2:1, 4:qStride, 6:dim*4, 8:n*qStride,
                          10:padded, 11:2, 12:1, 13:512, 14:1024, 16:512, 18:tokens*1024,
                          20:512, 22:1024, 24:512, 26:tokens*1024, 28:n, 29:1, 30:1,
                          32:tokens*2, 34:n*tokens*2, 36:n*tokens*2, 38:heads, 39:n, 40:1,
                          45:16, 47:padded] {
        p[index] = UInt32(value)
    }
    p[41] = Float(0.0625).bitPattern
    return b
}

func probe(_ n: Int) throws {
    let count = n*heads*dim
    let k = buffer(tokens*1024), v = buffer(tokens*1024), q = buffer(count*4)
    let keys = k.contents().assumingMemoryBound(to: Float16.self)
    let vals = v.contents().assumingMemoryBound(to: Float16.self)
    let queries = q.contents().assumingMemoryBound(to: Float.self)
    for i in 0..<(tokens*512) {
        keys[i] = Float16(Float((i*71 + i/29) % 211 - 105)/117)
        vals[i] = Float16(Float((i*13 + i/73) % 307 - 153)/163)
    }
    for i in 0..<count { queries[i] = Float((i*37 + i/17) % 223 - 111)/129 }
    let ids = buffer(n*padded*4), mask = buffer(n*tokens*2)
    let list = ids.contents().assumingMemoryBound(to: Int32.self)
    let bias = mask.contents().assumingMemoryBound(to: Float16.self)
    bias.initialize(repeating: -.infinity, count: n*tokens)
    list.initialize(repeating: -1, count: n*padded)
    for t in 0..<n {
        // Sorted, token-dependent rows with padding and deliberate short tails.
        let live = t % 257 == 0 ? 1 : selected - (t % 4)
        for j in 0..<live {
            let row = (j*(tokens-n) + (t*79) % (tokens-n))/selected + t
            list[t*padded+j] = Int32(row)
            bias[t*tokens+row] = -Float16((j+t)%5)/16
        }
    }
    let args = params(n)
    let pipelines = try [1: pipeline(1), 2: pipeline(2), 4: pipeline(4)]
    let reference = buffer(count*4+512), output = buffer(count*4+512)
    for (i,group) in order.enumerated() {
        let dst = i == 0 ? reference : output
        memset(dst.contents(), 0xff, dst.length)
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipelines[group]!)
        for (slot,b) in [args,q,k,v,mask,args,args,dst,ids].enumerated() {
            enc.setBuffer(b, offset: 0, index: slot)
        }
        let scratch = registers && group > 1 ? 4128 : 7168*group+512
        precondition(scratch <= device.maxThreadgroupMemoryLength)
        enc.setThreadgroupMemoryLength(scratch, index: 0)
        enc.dispatchThreadgroups(MTLSize(width: n, height: registers ? heads : heads/group, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        precondition(cb.status == .completed)
        let ptr = dst.contents().assumingMemoryBound(to: UInt32.self)
        let same = i == 0 ? UnsafeBufferPointer(start:ptr,count:count).allSatisfy { Float(bitPattern:$0).isFinite }
            : memcmp(ptr,reference.contents(),count*4) == 0
        let intact = (count..<(count+128)).allSatisfy { ptr[$0] == UInt32.max }
        var single = true
        for t in stride(from: 0, to: n, by: 257) {
            for h in 0..<heads {
                for d in 0..<dim {
                    let offset = Int(list[t*padded])*512 + (h/8)*dim + d
                    if Float(bitPattern:ptr[(t*heads+h)*dim+d]) != Float(vals[offset]) { single = false }
                }
            }
        }
        let ms = (cb.gpuEndTime-cb.gpuStartTime)*1000
        print(n, i, group, ms, same, intact, single, scratch)
        fflush(stdout)
        if !same {
            let ref = reference.contents().assumingMemoryBound(to: UInt32.self)
            var mismatches = 0
            var error: Float = 0
            for j in 0..<count where ptr[j] != ref[j] {
                mismatches += 1
                error = max(error, abs(Float(bitPattern: ptr[j])-Float(bitPattern: ref[j])))
            }
            print("bit mismatches", mismatches, "maximum absolute error", error)
            fflush(stdout)
        }
        precondition(same && intact && single && ms > 0)
    }
}

for n in [2048,1024] { try autoreleasepool { try probe(n) } }
