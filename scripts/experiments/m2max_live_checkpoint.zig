//! Short-lived rollback storage for a verified continuation on unified memory.
const std = @import("std");
const exec = @import("exec.zig");
const prefix = @import("prompt_prefix.zig");

extern "c" fn fm_prefix_pressure() c_int;
extern "c" fn fm_model_allocated(*anyopaque) u64;
extern "c" fn fm_model_admission_limit(*anyopaque) u64;
extern "c" fn nano_slot_fits(u64, u64, u64) bool;

pub const Checkpoint = struct {
    position: u32,
    data: []f32,

    /// At one position a sequence span is empty. A pooled index retains its
    /// incomplete group, a ring its readable rows, and a recurrent state all
    /// its values. The speculative forward writes no draft KV before acceptance.
    pub fn capture(a: std.mem.Allocator, engine: *exec.Engine) !?Checkpoint {
        if (!prefix.linked or fm_prefix_pressure() >= 4) return null;
        const position = engine.position;
        var words: usize = 0;
        for (engine.program.states, engine.caches) |state, optional| {
            const buffer = optional orelse continue;
            const len = buffer.floats().len;
            const span = prefix.stateSpan(state, len / state.width, len, position, position);
            words = try std.math.add(usize, words, span.first + span.second);
        }
        const bytes = try std.math.mul(usize, words, @sizeOf(f32));
        if (bytes > 256 << 20 or !nano_slot_fits(fm_model_admission_limit(engine.ctx.handle),
            fm_model_allocated(engine.ctx.handle), bytes)) return null;
        const data = a.alloc(f32, words) catch return null;
        errdefer a.free(data);
        try engine.d2Settle();
        try engine.flushGdnTape();
        try engine.ctx.finish();
        var offset: usize = 0;
        for (engine.program.states, engine.caches) |state, optional| {
            const buffer = optional orelse continue;
            const values = buffer.floats();
            const span = prefix.stateSpan(state, values.len / state.width, values.len, position, position);
            const count = span.first + span.second;
            span.pack(data[offset..][0..count], values);
            offset += count;
        }
        return .{ .position = position, .data = data };
    }

    pub fn restore(self: Checkpoint, engine: *exec.Engine) !void {
        try engine.d2Settle();
        try engine.ctx.finish();
        var offset: usize = 0;
        for (engine.program.states, engine.caches) |state, optional| {
            const buffer = optional orelse continue;
            const values = buffer.floats();
            const span = prefix.stateSpan(state, values.len / state.width, values.len, self.position, self.position);
            const count = span.first + span.second;
            if (count > self.data.len - offset) return error.InvalidRollbackExtent;
            span.unpack(values, self.data[offset..][0..count]);
            offset += count;
        }
        if (offset != self.data.len) return error.InvalidRollbackExtent;
        try engine.syncDerivedCaches(self.position);
    }

    pub fn deinit(self: Checkpoint, a: std.mem.Allocator) void {
        a.free(self.data);
    }
};
