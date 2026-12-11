//! Bounded Darwin read-ahead for dense Qwen text projections at model load.
const std = @import("std");
const metal = @import("metal.zig");
const st = @import("safetensors.zig");

extern "c" fn getpagesize() c_int;
extern "c" fn fm_weight_read_ahead([*]u8, usize) c_int;

const Range = struct {
    lo: usize,
    hi: usize,

    fn less(_: void, a: Range, b: Range) bool {
        return a.lo < b.lo;
    }
};

fn sharedProjection(name: []const u8) bool {
    if (!std.mem.startsWith(u8, name, "model.layers.")) return false;
    inline for (.{ ".linear_attn.", ".self_attn.", ".mlp.shared_expert.", ".mlp.gate." }) |path| {
        if (std.mem.indexOf(u8, name, path) != null) return true;
    }
    return false;
}

pub const Advice = struct {
    bytes: usize = 0,
    calls: usize = 0,

    pub fn submit(self: *Advice, allocator: std.mem.Allocator, mapping: metal.Mapping, header: *const st.Header) !void {
        const flag = std.c.getenv("EVON_M2_WEIGHT_ADVICE") orelse return;
        if (!std.mem.eql(u8, std.mem.span(flag), "1")) return;
        const page: usize = @intCast(getpagesize());
        var ranges: std.ArrayList(Range) = .empty;
        defer ranges.deinit(allocator);
        var it = header.tensors.iterator();
        while (it.next()) |entry| {
            const tensor = entry.value_ptr.*;
            if (!sharedProjection(entry.key_ptr.*) or tensor.len == 0) continue;
            const end = try std.math.add(usize, tensor.offset, tensor.len);
            const hi = (try std.math.add(usize, end, page - 1)) & ~(page - 1);
            if (end > mapping.bytes.len or hi > mapping.mapped_length) return error.InvalidWeightAdviceRange;
            try ranges.append(allocator, .{ .lo = tensor.offset & ~(page - 1), .hi = hi });
        }
        std.mem.sort(Range, ranges.items, {}, Range.less);
        var index: usize = 0;
        while (index < ranges.items.len) {
            var range = ranges.items[index];
            index += 1;
            while (index < ranges.items.len and ranges.items[index].lo <= range.hi) : (index += 1) {
                range.hi = @max(range.hi, ranges.items[index].hi);
            }
            const len = range.hi - range.lo;
            if (len > (@as(usize, 1) << 30) - self.bytes) return error.WeightAdviceBudgetExceeded;
            if (fm_weight_read_ahead(mapping.bytes.ptr + range.lo, len) != 0) return error.WeightAdviceFailed;
            self.bytes += len;
            self.calls += 1;
        }
    }
};
