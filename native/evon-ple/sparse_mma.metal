// AX-03. One SIMD group owns one query row and its eight sibling heads.
// Private F16 QSA study. A single mask and sorted sparse list are required.
kernel void evon_sparse_mma(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * queries,
        device const char * keys,
        device const char * values,
        device const char * mask,
        device const char * unused_sinks,
        device const char * unused_pad,
        device float2 * output,
        device const int * indices,
        uint3 pos [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const ushort r = ((lane/4) & 4) + ((lane/2) % 4);
    const ushort c = ((lane/4) & 2)*2 + (lane % 2)*2;
    // Lane holding (c, r) before transposing the 8x8 score tile.
    const ushort src = (c & 4)*4 + (c & 3)*2 + (r & 4)*2 + ((r & 2)/2);
    const uint row = pos.x;
    const uint head = pos.y*8;
    queries += row*args.nb01 + (head+c)*args.nb02;
    keys += pos.y*args.nb12;
    values += pos.y*args.nb22;
    const device half * bias = (device const half *)(mask + row*args.nb31);
    indices += row*args.n_kv_max_padded;

    simdgroup_half8x8 qt[32];
    simdgroup_float8x8 accum[32];
    FOR_UNROLL (ushort d = 0; d < 32; ++d) {
        qt[d].thread_elements()[0] = half(((device const float *)queries)[8*d+r]);
        qt[d].thread_elements()[1] = half(((device const float *)(queries+args.nb02))[8*d+r]);
        accum[d] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    float maximum = -FLT_MAX;
    float total = 0;
    for (int begin = 0; begin < args.ne11; begin += 32) {
        if (indices[begin] < 0) { continue; }
        float2 scores[4];
        float peak = maximum;
        FOR_UNROLL (ushort tile = 0; tile < 4; ++tile) {
            const device int * list = indices + begin + 8*tile;
            const int id = list[r];
            const device half * k = (device const half *)(keys + max(id,0)*args.nb11);
            simdgroup_float8x8 prod = make_filled_simdgroup_matrix<float, 8>(0.0f);
            FOR_UNROLL (ushort d = 0; d < 32; ++d) {
                simdgroup_half8x8 km;
                km.thread_elements()[0] = k[8*d+c];
                km.thread_elements()[1] = k[8*d+c+1];
                simdgroup_multiply_accumulate(prod, km, qt[d], prod);
            }
            const float2 pair(prod.thread_elements()[0], prod.thread_elements()[1]);
            const float2 low = simd_shuffle(pair, src);
            const float2 high = simd_shuffle(pair, ushort(src+2));
            const int left = list[c], right = list[c+1];
            const float2 score = float2(low[r&1], high[r&1])*args.scale;
            scores[tile] = float2(left < 0 ? -INFINITY : score.x + float(bias[left]),
                                  right < 0 ? -INFINITY : score.y + float(bias[right]));
            peak = max(peak, max(scores[tile].x, scores[tile].y));
        }
        peak = max(peak, simd_shuffle_xor(peak, 1));
        peak = max(peak, simd_shuffle_xor(peak, 8));
        const float rescale = exp(maximum-peak);
        maximum = peak;
        float part = 0;
        FOR_UNROLL (ushort tile = 0; tile < 4; ++tile) {
            const float2 p = exp(scores[tile]-peak);
            part += p.x + p.y;
            simdgroup_float8x8 pm;
            pm.thread_elements()[0] = p.x;
            pm.thread_elements()[1] = p.y;
            const int id = indices[begin + 8*tile+r];
            const device half * v = (device const half *)(values + max(id,0)*args.nb21);
            FOR_UNROLL (ushort d = 0; d < 32; ++d) {
                if (tile == 0) {
                    accum[d].thread_elements()[0] *= rescale;
                    accum[d].thread_elements()[1] *= rescale;
                }
                simdgroup_float8x8 vm;
                vm.thread_elements()[0] = float(v[8*d+c]);
                vm.thread_elements()[1] = float(v[8*d+c+1]);
                simdgroup_multiply_accumulate(accum[d], pm, vm, accum[d]);
            }
        }
        part += simd_shuffle_xor(part, 1);
        part += simd_shuffle_xor(part, 8);
        total = total*rescale + part;
    }
    const float norm = total > 0 ? 1.0f/total : 0;
    FOR_UNROLL (ushort d = 0; d < 32; ++d) {
        output[(row*16 + head+r)*128 + d*4+c/2] =
            float2(accum[d].thread_elements()[0], accum[d].thread_elements()[1])*norm;
    }
}
