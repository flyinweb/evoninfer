// AX-03. Correctness only. The harness supplies the original library and ABI helpers.
// Check the measured shader against a scalar Double softmax over half operands.
let counts = [0, 1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 2047, 2048, 2049, 2050, 2051]
let matrix = try pipeline(8)

func checkRows(_ n: Int, _ width: Int) throws {
    let limits = counts.filter { $0 <= min(width, selected) }
    let size = n * heads * dim
    let keyStride = 544, valStride = 576, queryStride = heads * dim + 32
    let k = buffer(tokens * keyStride * 2), v = buffer(tokens * valStride * 2)
    let q = buffer(n * queryStride * 4), mask = buffer(n * tokens * 2)
    let ids = buffer(n * width * 4), result = buffer(size * 4 + 1024)
    let keys = k.contents().assumingMemoryBound(to: Float16.self)
    let vals = v.contents().assumingMemoryBound(to: Float16.self)
    let queries = q.contents().assumingMemoryBound(to: Float.self)
    let bias = mask.contents().assumingMemoryBound(to: Float16.self)
    let list = ids.contents().assumingMemoryBound(to: Int32.self)
    let bits = result.contents().assumingMemoryBound(to: UInt32.self)
    let args = params(n)
    let p = args.contents().assumingMemoryBound(to: UInt32.self)
    p[4] = UInt32(queryStride * 4)
    p[8] = UInt32(n * queryStride * 4)
    p[10] = UInt32(width)
    p[14] = UInt32(keyStride * 2)
    p[18] = UInt32(tokens * keyStride * 2)
    p[22] = UInt32(valStride * 2)
    p[26] = UInt32(tokens * valStride * 2)
    p[47] = UInt32(width)
    // Non-finite padding exposes accidental dense loads or mismatched strides.
    memset(k.contents(), 0xff, k.length)
    memset(v.contents(), 0xff, v.length)
    memset(q.contents(), 0xff, q.length)
    memset(result.contents(), 0xff, result.length)
    bias.initialize(repeating: -.infinity, count: n * tokens)
    list.initialize(repeating: -1, count: n * width)
    for t in 0..<tokens {
        for d in 0..<512 {
            keys[t * keyStride + d] = Float16(Float((t * 53 + d * 31 + d/7) % 127 - 63) / 64)
            vals[t * valStride + d] = Float16(Float((t * 43 + d * 29 + d/5) % 137 - 68) / 72)
        }
    }
    for t in 0..<n {
        for d in 0..<(heads * dim) {
            queries[t * queryStride + d] = Float((t * 59 + d * 71 + d/13) % 157 - 78) / 79
        }
        let live = limits[t % limits.count]
        for j in 0..<live {
            let token = live == 1 ? tokens - 1 : j * (tokens - 1) / (live - 1)
            list[t * width + j] = Int32(token)
            bias[t * tokens + token] = j % 13 == 5 ? -.infinity : -Float16((j + t) % 9) / 8
        }
    }
    let command = queue.makeCommandBuffer()!
    let encoder = command.makeComputeCommandEncoder()!
    encoder.setComputePipelineState(matrix)
    for (index, b) in [args,q,k,v,mask,args,args,result,ids].enumerated() {
        encoder.setBuffer(b, offset: index == 7 ? 512 : 0, index: index)
    }
    encoder.dispatchThreadgroups(MTLSize(width: n, height: 2, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    guard command.status == .completed else { throw command.error ?? CocoaError(.fileReadUnknown) }
    let intact = (0..<128).allSatisfy { bits[$0] == UInt32.max && bits[size+128+$0] == UInt32.max }
    let output = result.contents().advanced(by: 512).assumingMemoryBound(to: Float.self)
    let finite = (0..<size).allSatisfy { output[$0].isFinite }
    var peak = 0.0, error = 0.0, power = 0.0, exact = true
    let rows = Array(limits.indices) + [n/2, n-1]
    for t in rows {
        let live = limits[t % limits.count]
        for h in 0..<heads {
            let offset = (h/8) * dim
            var logits = [Double]()
            for j in 0..<live {
                let token = Int(list[t * width + j])
                var dot = 0.0
                for d in 0..<dim {
                    let x = Float16(queries[t * queryStride + h * dim + d])
                    dot += Double(x) * Double(keys[token * keyStride + offset + d])
                }
                logits.append(dot / 16 + Double(bias[t * tokens + token]))
            }
            let maximum = logits.max() ?? 0
            let weights = logits.map { exp($0 - maximum) }
            let normalizer = weights.reduce(0, +)
            var expected = [Double](repeating: 0, count: dim)
            for j in 0..<live {
                let token = Int(list[t * width + j])
                for d in 0..<dim {
                    expected[d] += weights[j] * Double(vals[token * valStride + offset + d])
                }
            }
            for d in 0..<dim {
                let y = live == 0 ? 0 : expected[d] / normalizer
                let diff = Double(output[(t * heads + h) * dim + d]) - y
                if live <= 1 && diff != 0 { exact = false }
                peak = max(peak, abs(diff))
                error += diff * diff
                power += y * y
            }
        }
    }
    print(n, width, rows.count, size, peak, sqrt(error / power), finite, intact, exact)
    fflush(stdout)
}

for n in [1024, 2048] {
    for width in [32, 64, 2080] {
        try autoreleasepool { try checkRows(n, width) }
    }
}
