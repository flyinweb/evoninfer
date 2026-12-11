//! Optional immutable layout for short routed Qwen4 projections on M2 Max.
//! A tile contains four unmodified group-64 vectors and their BF16 fields.
const std = @import("std");
const weights = @import("weights");
const metal = weights.metal;
const ir = @import("ir.zig");

extern "c" fn fm_model_allocated(*anyopaque) u64;
extern "c" fn fm_model_admission_limit(*anyopaque) u64;

const layers = 4;
const tiles = 256 * 512 * (2048 / 256);
const pair_bytes = tiles * 288;
const reserve = 1024 * 1024 * 1024;

const Matrix = struct {
    codes: []const u8,
    scales: []const u8,
    biases: []const u8,

    fn bytes(buffer: metal.Buffer, offset: usize, len: usize) ?[]const u8 {
        if (offset > buffer.len or len > buffer.len - offset) return null;
        return buffer.structs(u8)[offset..][0..len];
    }

    fn bind(w: weights.Weight) ?Matrix {
        const q = w.quant orelse return null;
        if (w.tensor.shape.len != 3 or w.tensor.shape[0] != 256 or
            w.tensor.shape[1] != 512 or w.tensor.shape[2] != 2048 or
            q.bits != 4 or q.group_size != 64 or q.scale_dtype != 2 or q.bias_dtype != 2) return null;
        return .{
            .codes = bytes(w.buffer, w.tensor.offset, tiles * 128) orelse return null,
            .scales = bytes(q.scales, q.scale_offset, tiles * 8) orelse return null,
            .biases = bytes(q.biases, q.bias_offset, tiles * 8) orelse return null,
        };
    }

    fn copyTile(self: Matrix, index: usize, dst: []u8) void {
        @memcpy(dst[0..128], self.codes[index * 128 ..][0..128]);
        for (0..4) |g| {
            const src = index * 8 + g * 2;
            @memcpy(dst[128 + 4 * g ..][0..2], self.scales[src..][0..2]);
            @memcpy(dst[130 + 4 * g ..][0..2], self.biases[src..][0..2]);
        }
    }
};

pub const Cache = struct {
    const Entry = struct { gate: u32, up: u32, buffer: metal.Buffer };
    entries: [layers]Entry = undefined,
    count: usize = 0,
    owns: bool = true,

    pub fn borrowed(self: Cache) Cache {
        var copy = self;
        copy.owns = false;
        return copy;
    }

    pub fn deinit(self: *Cache) void {
        if (self.owns) for (self.entries[0..self.count]) |entry| entry.buffer.deinit();
        self.count = 0;
    }

    pub fn size(self: *const Cache) usize {
        return self.count * pair_bytes;
    }

    pub fn find(self: *const Cache, gate: u32, up: u32) ?metal.Buffer {
        for (self.entries[0..self.count]) |entry| {
            if (entry.gate == gate and entry.up == up) return entry.buffer;
        }
        return null;
    }

    pub fn init(ctx: metal.Context, program: *const ir.Program, bound: []const weights.Weight) Cache {
        var result: Cache = .{};
        const option = std.c.getenv("EVON_M2_SHORT_EXPERT_LAYOUT") orelse return result;
        if (!std.mem.eql(u8, std.mem.span(option), "1")) return result;
        const limit = @min(ctx.recommendedWorkingSetSize(), fm_model_admission_limit(ctx.handle));
        for (program.ops) |op| {
            if (op != .mlx_expert_gate_up) continue;
            const e = op.mlx_expert_gate_up;
            if (e.experts != 256 or e.top_k != 8 or e.x.width != 2048 or e.out.width != 4096 or
                result.find(e.gate_w, e.up_w) != null) continue;
            if (result.count == layers or limit -| fm_model_allocated(ctx.handle) < reserve + pair_bytes) break;
            const gate = Matrix.bind(bound[e.gate_w]) orelse continue;
            const up = Matrix.bind(bound[e.up_w]) orelse continue;
            const buffer = ctx.allocBytes(pair_bytes) catch break;
            const dst = buffer.structs(u8);
            for (0..tiles) |i| {
                gate.copyTile(i, dst[i * 288 ..][0..144]);
                up.copyTile(i, dst[i * 288 + 144 ..][0..144]);
            }
            result.entries[result.count] = .{ .gate = e.gate_w, .up = e.up_w, .buffer = buffer };
            result.count += 1;
        }
        return result;
    }
};
