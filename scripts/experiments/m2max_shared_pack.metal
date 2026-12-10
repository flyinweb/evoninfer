// 32 rows by 64 coefficients. Each half tile is read as 64 adjacent uint2s.
kernel void pack_dense_q4(
    device const uint *w [[buffer(0)]], device const ushort *s [[buffer(1)]],
    device const ushort *b [[buffer(2)]], device uint *packed [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
    const uint tile = idx / 288u, cell = idx % 288u;
    const uint block = tile & 31u, row_tile = tile / 32u;
    if (cell >= 256u) {
        const uint row = row_tile * 32u + cell - 256u;
        const uint group = row * 32u + block;
        packed[idx] = uint(s[group]) | (uint(b[group]) << 16);
    } else {
        const uint sub = cell & 127u;
        const uint row = row_tile * 32u + sub / 4u;
        packed[idx] = w[row * 256u + block * 8u + (cell / 128u) * 4u + sub % 4u];
    }
}
