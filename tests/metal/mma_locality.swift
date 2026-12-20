// AX-03. Only the physical addresses of identical KV replicas may change.
func measureLocality() throws {
    let n = 2048, copies = 13, count = n * heads * dim, guardBytes = 512
    precondition(selected * copies <= tokens && copies <= n)
    let k = buffer(tokens * 1024), v = buffer(tokens * 1024), q = buffer(count * 4)
    let keys = k.contents().assumingMemoryBound(to: Float16.self)
    let values = v.contents().assumingMemoryBound(to: Float16.self)
    let queries = q.contents().assumingMemoryBound(to: Float.self)
    for j in 0..<selected {
        for d in 0..<512 {
            let i = j * 512 + d
            let key = Float16(Float((i * 71 + i / 29) % 211 - 105) / 117)
            let value = Float16(Float((i * 13 + i / 73) % 307 - 153) / 163)
            for r in 0..<copies {
                let index = (j * copies + r) * 512 + d
                keys[index] = key
                values[index] = value
            }
        }
    }
    for i in 0..<count { queries[i] = Float((i * 37 + i / 17) % 223 - 111) / 129 }
    let ids = buffer(n * padded * 4), mask = buffer(n * tokens * 2)
    memset(mask.contents(), 0, mask.length)
    let list = ids.contents().assumingMemoryBound(to: Int32.self)
    list.initialize(repeating: -1, count: n * padded)
    let args = params(n), pso = try pipeline(8)
    let reference = buffer(count * 4 + 2 * guardBytes)
    let destination = buffer(reference.length)
    func dispatch(_ pass: Int, _ position: Int, _ arm: Int, _ replicas: Int) {
        for t in 0..<n {
            for j in 0..<selected {
                // Identical sorted logical keys. Both arms stride over 13 copies.
                list[t * padded + j] = Int32(j * copies + (t + j) % replicas)
            }
        }
        let dst = pass == 0 ? reference : destination
        memset(dst.contents(), 0xff, dst.length)
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pso)
        for (i, b) in [args, q, k, v, mask, args, args, dst, ids].enumerated() {
            enc.setBuffer(b, offset: i == 7 ? guardBytes : 0, index: i)
        }
        enc.dispatchThreadgroups(MTLSize(width: n, height: heads / 8, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        precondition(cb.status == .completed)
        let output = dst.contents().advanced(by: guardBytes)
        let words = output.assumingMemoryBound(to: Float.self)
        let finite = (0..<count).allSatisfy { words[$0].isFinite }
        let same = memcmp(output, reference.contents().advanced(by: guardBytes), count * 4) == 0
        let bytes = dst.contents().assumingMemoryBound(to: UInt8.self)
        let safe = (0..<guardBytes).allSatisfy { bytes[$0] == 255 && bytes[dst.length - 1 - $0] == 255 }
        let ms = (cb.gpuEndTime - cb.gpuStartTime) * 1000
        print(pass, position, arm, replicas, selected * replicas, ms, finite, same, safe,
              ProcessInfo.processInfo.thermalState.rawValue)
        fflush(stdout)
        precondition(finite && same && safe && ms.isFinite && ms > 0)
    }
    dispatch(0, 0, 0, 2)
    dispatch(0, 0, 1, copies)
    for pass in [1, 2] {
        for step in 0..<12 {
            let pos = pass == 1 ? step : 11 - step
            for arm in pass == 1 ? [0, 1] : [1, 0] {
                autoreleasepool { dispatch(pass, pos, arm, arm == 0 ? 2 : pos + 2) }
            }
        }
    }
}

try measureLocality()
